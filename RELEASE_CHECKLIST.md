1. Go through Github issues to verify bugs have been fixed and closed.
1. Verify [ManifoldCAD.org](https://manifoldcad.org/), which is the latest master build, with alpha picked next to Run - check a few examples, run them, download a GLB and a 3MF.
1. Verify our three.js [example](https://manifoldcad.org/three) is functional.
1. Verify our model-viewer [example](https://manifoldcad.org/model-viewer) is functional - select Union and Intersection.
1. Verify [make-manifold](https://manifoldcad.org/make-manifold) is functional. Try dropping [DragonAttenuation.glb](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/DragonAttenuation/glTF-Binary/DragonAttenuation.glb) in and verify you can select "View Manifold GLB" and that the dragon is still present while the backdrop is removed. Download the GLB.
1. Run the Prepare release workflow from the Actions tab with the new version number. It runs scripts/set_version.py, which sets the version in every file that carries it, and opens a PR.
1. CI on that PR waits for approval, since a workflow opened it. Select "Approve workflows to run" in the PR's merge box. PR CI doesn't build wheels, so also run the build_wheels workflow from the Actions tab on the PR's branch with publish unchecked. Once both pass, merge.
1. Wait for CI on the merge commit to pass. The release's docs deploy uses that run's build and fails without it. If the run was cancelled because another PR merged right after, re-run it.
1. On Github, draft a new release, make a new tag with the version number on the merge commit, add release notes, and publish.
1. The rust_publish action waits for approval of its `crates-io` environment. Approve it under Actions once its package job passes. A branch without `rust-publish.yml`, such as v3's, publishes no Rust crates.
1. Check the Actions and verify that Deploy documentation and the PyPI, npm and crates.io publishing actions ran successfully. The npm action publishes `manifold-3d` first, then `manifold-cad`; if it fails part way, re-run it, since versions already on npm are skipped.
1. Verify the npm [manifold-3d](https://www.npmjs.com/package/manifold-3d?activeTab=code) package looks good - unpacked size should be under 1MB, with no dependencies.
1. Verify the npm [manifold-cad](https://www.npmjs.com/package/manifold-cad?activeTab=code) package looks good - unpacked size should be around 2MB, and it should depend on exactly the `manifold-3d` version just released.
1. Verify PyPI [package](https://pypi.org/project/manifold3d/#files) looks good - a bunch of built distributions ranging from ~600kB to ~1.1MB.
1. Verify crates.io has the new version of [manifold3d-sys](https://crates.io/crates/manifold3d-sys), [manifold3d](https://crates.io/crates/manifold3d), [manifold-csg-sys](https://crates.io/crates/manifold-csg-sys) and [manifold-csg](https://crates.io/crates/manifold-csg). If the publish failed part way, re-run the failed run, since versions already on crates.io are skipped.
1. Publishing an X.Y.0 release from master also opens a PR that moves master to the next X.(Y+1).0-alpha.0. Once the checks above pass, approve its workflows and merge it. If no PR appears, run Prepare release on master with `X.(Y+1).0-alpha.0`.
1. If this is the newest release of its major, the Bump editor runtime workflow opens a PR to master that moves the editor's runtime for this major to it, once it is on npm. Approve its workflows and merge it. manifoldcad.org runs the new release once that merges. A new major has no runtime to move yet, so add its runtime by hand, as in [Editor runtimes](#editor-runtimes).
1. If there's a problem with release deployment, the release workflows can be triggered separately, manually for any branch, under the Actions tab. Deploy documentation takes only master or a release tag, see [Deploying manually](#deploying-manually).

## Patch releases

Patch releases come from a release branch named `vX.Y-release`, e.g.
`v4.0-release` for 4.0.x. Cut it from the X.Y.0 tag when the first patch is
needed, and delete the previous line's branch of the same major version once
a new X.Y.0 ships, so only the latest line of each major has one. CI runs on
branches named `v*-release`. Release branches stay at their last release
between patches, with no -alpha suffix.

Fixes reach the release branch as PRs against it. They can go in one by one,
or several at once as one commit per fix, as long as each references the
master PRs it comes from.

A published release runs the workflows from the tagged commit, not from
master. If master's release workflows have changed since the branch was cut
(for example `build_wheels.yml` picking up a new Python version), copy them
to the branch before releasing. A branch without `rust-publish.yml` does not
publish the Rust crates. It also needs `bindings/rust` and the Rust parts of
`scripts/set_version.py`. The v3 line's branch, `v3.5.2-release`, has a
`deploy.yml` that does not deploy releases. After a v3 release, deploy its
docs by hand with its tag, as in [Deploying manually](#deploying-manually).

Then follow the checklist above, with these differences:

- Run Prepare release with "Use workflow from" set to the release branch. The
  PR it opens then targets that branch.
- Tag the merge commit on the release branch.
- The release deploys its docs to `docs/vX/`, and to `docs/` only if no
  newer major version has been released. For a release that is not the
  newest of its major version, such as 4.0.5 after 4.1.0, the deploy job
  fails on purpose and leaves the site as it was. npm tags it `latest`, the
  same as an X.Y.0. That is only right while this line is the newest. The
  workflows don't support patching an older line on npm yet: npm 11 refuses
  to publish a lower version as `latest`.

## Adding wheels to a published release

PyPI only accepts new files for a release during its first 14 days. Within
that window, to add files a release is missing, such as wheels for a new Python
version, run the build_wheels workflow from the Actions tab on master with
`tag` set to the release (e.g. `v3.5.4`). It builds that tag's source with
master's workflow. Run it once with publish unchecked to check the build, then
again with publish checked. PyPI only accepts files it doesn't already have, so
existing files are never replaced. After 14 days, make a patch release instead.

## Where the site is published

`manifoldcad.org` is served from the `gh-pages` branch:

| Path | Updated | Contents |
| --- | --- | --- |
| `/` (root) | every master commit that passes CI | the editor, the examples and the benchmark dashboard, built from master |
| `docs/alpha/` | every master commit that passes CI | master's C++ and TypeScript docs |
| `docs/vX/` | each release that is the newest of major version X | that release's docs |
| `docs/` | each release that is the newest of the newest major version | the same docs as its `docs/vX/`, for older links |

The editor runs each major version's scripts on that version's runtime, which
the version picker next to Run chooses. See [Editor runtimes](#editor-runtimes).
Its Docs link follows the picked version.

The root and `docs/` deploys overwrite in place, because erasing them would
take the directories below them along. `docs/alpha/` and `docs/vX/` are
erased before each deploy, so each holds exactly one build. A GitHub release
marked as a prerelease is not deployed. A vX.Y.Z release deploys once it is
changed to a full release. A release candidate tag never deploys.

## Editor runtimes

A runtime is what runs scripts in the editor: the worker that bundles and
evaluates them, its `manifold.wasm`, its API types and its examples. `alpha`
is the editor's own build from master. Each released major version has a
runtime copied from npm at build time:

- `bindings/wasm/examples/editor/package.json` pins it with npm aliases,
  `manifold-3d-vX` for 3.x, and `manifold-cad-vX` with its matching
  `manifold-3d-vX` from 4.0 on.
- `runtimes` in `bindings/wasm/examples/editor/vite.config.js` lists the files
  copied into `runtime/vX/` on the site.
- Its examples are the `examples/` folder of its worker's package. That
  folder's `examples.json` lists the menu in order. `manifold-cad` ships them
  from 4.1 on. Releases from before that have theirs in
  `bindings/wasm/examples/editor/runtimes/vX/examples/`, copied from the
  release's tag, with an `examples.json` in the order of the tag's editor.

A full release moves its major version's runtime itself: the Bump editor
runtime workflow runs scripts/bump_runtime.sh and opens a PR with the steps
below. It only does this for the newest release of a major that already has a
runtime. If no PR appears, for example after a release from a branch without
that workflow, run Bump editor runtime from the Actions tab on master with
the version.

To move a major version's runtime to a new release X.Y.Z by hand, change its
aliases:

```
cd bindings/wasm/examples/editor
npx npm@11 install --save-exact --ignore-scripts \
  manifold-cad-vX@npm:manifold-cad@X.Y.Z manifold-3d-vX@npm:manifold-3d@X.Y.Z
```

For 3.x, only `manifold-3d-vX@npm:manifold-3d@X.Y.Z`. npm 11 matches CI, so
the lock does not churn. If the new release ships its examples, delete
`runtimes/vX/`. If it does not, as for a 4.0.x patch, copy its examples from
its tag into `runtimes/vX/examples/` and keep their `examples.json` in the
order of the tag's editor. The build fails if the runtime bundles a different
esbuild version than the editor's `esbuild-wasm`, since all runtimes share one
`esbuild.wasm`. It also fails if its menu is empty, has an entry without a name
or a file, names an example twice or lists a missing file.

A new major version adds its aliases and its `runtimes` entry. The picker then
lists it, and the editor opens on its first example for visitors with nothing
saved. The oldest release runtime then says in the console that it will be
retired. Removing its aliases, its `runtimes` entry and its `runtimes/vX/`, if
any, retires a runtime. The editor does not yet handle retired runtimes the
way we want, so that PR also makes a saved script or link for one run on the
newest runtime, with a console line saying it was written for a version no
longer available, keeping its record until the user saves. Retiring v3 does
the same for links made before links named a version. Update
`offline-test.mjs`, which runs scripts on v3 by name. The root deploys in
place, so also delete `runtime/vX/` from `gh-pages` by hand.

## Deploying manually

The Deploy documentation workflow can be run by hand from the Actions tab,
for example to redeploy the site or a release's docs. Run it from master. Its
one input, **ref**, is one of:

- `master`, which deploys the site and `docs/alpha/` as a master commit does.
- a release tag, e.g. `v3.5.5`, which deploys its docs as its release does.
  Only the newest full release of each major version deploys.

The ref's commit needs a passing CI run that uploaded the site build, which
happens on pushes to master and to `v*-release` branches. GitHub keeps that
build for 90 days.
