#!/usr/bin/env bash
# Moves the editor's runtime for a release's major version to that release, as
# in "Editor runtimes" in RELEASE_CHECKLIST.md. Only a major the editor already
# has a runtime for is moved. A new major is added by hand.
#
# Reads VERSION (X.Y.Z or vX.Y.Z) and GITHUB_REPOSITORY from bump_runtime.yml,
# and needs GH_TOKEN for gh. Once the runtime has moved, writes to
# $GITHUB_OUTPUT:
#   version=X.Y.Z, major=X
#   examples=by-hand   the release ships no examples, so runtimes/vX/ still
#                      has the previous release's
set -euo pipefail

VERSION="${VERSION#v}"
if ! [[ "$VERSION" =~ ^([0-9]+)\.[0-9]+\.[0-9]+$ ]]; then
  echo "::error::$VERSION is not X.Y.Z"
  exit 1
fi
major="${BASH_REMATCH[1]}"

# Running this again for an older release must not move the runtime back.
newest_of_major=$(gh release list -R "$GITHUB_REPOSITORY" --limit 1000 \
    --exclude-drafts --exclude-pre-releases --json tagName \
    --jq '.[].tagName' |
  grep -E "^v$major\.[0-9]+\.[0-9]+$" | sort -V | tail -1 || true)
if [ "v$VERSION" != "$newest_of_major" ]; then
  echo "::notice::v$VERSION is not the newest full release of v$major ($newest_of_major), so the runtime stays"
  exit 0
fi

cd "$(dirname "$0")/../bindings/wasm/examples/editor"

has_alias() {
  node -e "process.exit(require('./package.json').dependencies['$1'] ? 0 : 1)"
}

if ! has_alias "manifold-3d-v$major"; then
  echo "::notice::The editor has no v$major runtime. A new major is added by hand, see Editor runtimes in RELEASE_CHECKLIST.md"
  exit 0
fi
# A 3.x runtime is all manifold-3d. From 4.0 on, the worker comes from
# manifold-cad.
packages=(manifold-3d)
worker="manifold-3d-v$major"
if has_alias "manifold-cad-v$major"; then
  packages+=(manifold-cad)
  worker="manifold-cad-v$major"
fi

# publish_npm builds the WASM before it publishes, so a release can get here
# well before its packages are on npm.
on_npm() {
  [ "$(npm view "$1@$VERSION" version 2> /dev/null)" = "$VERSION" ]
}
for package in "${packages[@]}"; do
  minutes=0
  until on_npm "$package"; do
    if [ "$minutes" -ge 60 ]; then
      echo "::error::$package@$VERSION is still not on npm after an hour"
      exit 1
    fi
    sleep 60
    minutes=$((minutes + 1))
  done
done

specs=()
for package in "${packages[@]}"; do
  specs+=("$package-v$major@npm:$package@$VERSION")
done
# npm 11 matches CI, so the lock does not churn.
npx npm@11 install --save-exact --ignore-scripts "${specs[@]}"

{
  echo "version=$VERSION"
  echo "major=$major"
  if [ -f "node_modules/$worker/examples/examples.json" ]; then
    rm -rf "runtimes/v$major"
  elif [ -d "runtimes/v$major" ]; then
    echo "examples=by-hand"
  fi
} >> "$GITHUB_OUTPUT"
