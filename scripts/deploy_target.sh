#!/usr/bin/env bash
# Picks what deploy.yml deploys, and writes it to $GITHUB_OUTPUT:
#   site=true      deploy the site to the gh-pages root
#   docs=<dir>     deploy the docs to <dir>
#   current=true   also deploy the docs to docs/
# No docs output means nothing is deployed.
#
# Reads GITHUB_EVENT_NAME, GITHUB_REPOSITORY and GITHUB_OUTPUT from Actions,
# REF (master or a vX.Y.Z tag) and RUN_SHA (the CI run's commit on
# workflow_run). Needs GH_TOKEN for gh.
set -euo pipefail

# A CI run deploys only if its commit is master's newest one to pass CI.
if [ "$GITHUB_EVENT_NAME" = workflow_run ]; then
  newest=$(gh api "repos/$GITHUB_REPOSITORY/actions/workflows/manifold.yml/runs?branch=master&event=push&status=success&per_page=1" \
    --jq '.workflow_runs[0].head_sha')
  if [ "$newest" != "$RUN_SHA" ]; then
    echo "::notice::$RUN_SHA is not master's newest green commit ($newest), so it is not deployed"
    exit 0
  fi
fi

if [ "$GITHUB_EVENT_NAME" = workflow_run ] || [ "$REF" = master ]; then
  echo "site=true" >> "$GITHUB_OUTPUT"
  echo "docs=docs/alpha" >> "$GITHUB_OUTPUT"
  exit 0
fi

if ! [[ "$REF" =~ ^v([0-9]+)\.[0-9]+\.[0-9]+$ ]]; then
  echo "::error::$REF is not master or a vX.Y.Z release tag"
  exit 1
fi
major="${BASH_REMATCH[1]}"

# A release deploys only if it is the newest full release of its major.
releases=$(gh release list -R "$GITHUB_REPOSITORY" --limit 1000 \
    --exclude-drafts --exclude-pre-releases --json tagName \
    --jq '.[].tagName' |
  grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V) ||
  { echo "::error::no full vX.Y.Z releases listed"; exit 1; }
newest_of_major=$(grep "^v$major\." <<< "$releases" | tail -1 || true)
if [ "$REF" != "$newest_of_major" ]; then
  echo "::error::$REF is not the newest full vX.Y.Z release of v$major ($newest_of_major)"
  exit 1
fi
echo "docs=docs/v$major" >> "$GITHUB_OUTPUT"
# The newest major's docs also go to docs/.
if [ "$(tail -1 <<< "$releases" | cut -d. -f1)" = "v$major" ]; then
  echo "current=true" >> "$GITHUB_OUTPUT"
fi
