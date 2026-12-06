1. Go through Github issues to verify bugs have been fixed and closed.
1. Verify [ManifoldCAD.org/alpha](https://manifoldcad.org/alpha/), which is the latest master build (the site root is the newest major version's latest release) - check a few examples, run them, download a GLB and a 3MF.
1. Verify our three.js [example](https://manifoldcad.org/alpha/three) is functional.
1. Verify our model-viewer [example](https://manifoldcad.org/alpha/model-viewer) is functional - select Union and Intersection.
1. Verify [make-manifold](https://manifoldcad.org/alpha/make-manifold) is functional. Try dropping [DragonAttenuation.glb](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/DragonAttenuation/glTF-Binary/DragonAttenuation.glb) in and verify you can select "View Manifold GLB" and that the dragon is still present while the backdrop is removed. Download the GLB.
1. Run the Prepare release workflow from the Actions tab with the new version number. It runs scripts/set_version.py, which sets the version in every file that carries it, and opens a PR.
1. CI on that PR waits for approval, since a workflow opened it. Select "Approve workflows to run" in the PR's merge box. PR CI doesn't build wheels, so also run the build_wheels workflow from the Actions tab on the PR's branch with publish unchecked. Once both pass, merge.
1. Wait for CI on the merge commit to pass. The site deploy uses that run's build and fails without it. If the run was cancelled because another PR merged right after, re-run it.
1. On Github, draft a new release, make a new tag with the version number on the merge commit, add release notes, and publish.
1. Check the Actions and verify that both PyPI and npm publishing actions ran successfully. The npm action publishes `manifold-3d` first, then `manifold-cad`; if it fails part way, re-run it, since versions already on npm are skipped.
1. Verify the npm [manifold-3d](https://www.npmjs.com/package/manifold-3d?activeTab=code) package looks good - unpacked size should be under 1MB, with no dependencies.
1. Verify the npm [manifold-cad](https://www.npmjs.com/package/manifold-cad?activeTab=code) package looks good - unpacked size should be around 2MB, and it should depend on exactly the `manifold-3d` version just released.
1. Verify PyPI [package](https://pypi.org/project/manifold3d/#files) looks good - a bunch of built distributions ranging from ~600kB to ~1.1MB.
1. Publishing an X.Y.0 release from master also opens a PR that moves master to the next X.(Y+1).0-alpha.0. Once the checks above pass, approve its workflows and merge it. If no PR appears, run Prepare release on master with `X.(Y+1).0-alpha.0`.
1. If there's a problem with release deployment, the release workflows can be triggered separately, manually for any branch, under the Actions tab. See [Deploying manually](#deploying-manually) for the site deploy in particular.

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
(for example `build_wheels.yml` picking up a new Python version, or
`deploy.yml` deploying per major version), copy them to the branch before
releasing. `v3.5.2-release` needs this for 3.5.x. Without that, deploy by
hand afterwards, as in [Deploying manually](#deploying-manually).

Then follow the checklist above, with these differences:

- Run Prepare release with "Use workflow from" set to the release branch. The
  PR it opens then targets that branch.
- Tag the merge commit on the release branch.
- The release deploys the site to `vX/`, and to the root only if no newer
  major version has been released. For a release that is not the newest of
  its major version, such as 4.0.5 after 4.1.0, the deploy job fails on
  purpose and leaves the site as it was. npm tags it `latest`, the same as an
  X.Y.0. That is only right while this line is the newest. The workflows
  don't support patching an older line on npm yet: npm 11 refuses to publish
  a lower version as `latest`.

## Adding wheels to a published release

PyPI only accepts new files for a release during its first 14 days. Within
that window, to add files a release is missing, such as wheels for a new Python
version, run the build_wheels workflow from the Actions tab on master with
`tag` set to the release (e.g. `v3.5.4`). It builds that tag's source with
master's workflow. Run it once with publish unchecked to check the build, then
again with publish checked. PyPI only accepts files it doesn't already have, so
existing files are never replaced. After 14 days, make a patch release instead.

## Where the site is published

`manifoldcad.org` is served from the `gh-pages` branch, which holds several
builds side by side:

| Path | Updated | Contents |
| --- | --- | --- |
| `/` (root) | each release that is the newest of the newest major version | the current release, served at manifoldcad.org |
| `alpha/` | every master commit that passes CI | unreleased build, for testing |
| `vX/` | each release that is the newest of major version X | the latest release of that major version |

Each is a complete copy of the site: the ManifoldCAD editor, the examples, the
benchmark dashboard where the source has one, and both the C++ and TypeScript
docs. A release that is the newest of the newest major version publishes
twice, once to its major version's `vX/` directory and once to the root, so
manifoldcad.org always serves the current release directly. While X is the
newest major version, `vX/` holds the same build as the root, and it keeps
that major available once a newer one takes the root. A release of an older
major version only updates its `vX/` directory. A GitHub release marked as a
prerelease is not deployed, since it would replace `vX/` and the root. A
vX.Y.Z release deploys once it is changed to a full release. A release
candidate tag never deploys. Master builds still go to `alpha/`.

Subdirectory deploys erase their target before writing, so each holds exactly
one build. The root deploy cannot, because clearing it would take the
subdirectories with it, so there it overwrites in place instead.

## Deploying manually

The Deploy documentation workflow can be run by hand from the Actions tab for
a quick fix or a docs-only update, without cutting a release. It takes two
inputs:

- **ref** - the branch or tag to build from, e.g. `v3.5.2-release`. Its
  commit needs a passing CI run that uploaded the site build, which happens
  on pushes to master and to `v*-release` branches
- **destination_dir** - the directory on `gh-pages` to publish into, e.g. `v3`,
  or `/` for the site root

The target directory is erased and rebuilt, so the result is exactly what the
chosen ref produces. Nothing outside that directory is affected. The root is
the exception: it is overwritten in place, like a release's root deploy, and
should only get a build of the newest major version.

Keep `ref` and `destination_dir` describing the same version. Publishing
master into `v3/` would leave that directory claiming to be a release it
is not.

Typical uses:

- **Fix a published version.** Commit the fix to its `vX.Y-release`
  branch, wait for CI there, then deploy that branch into its major
  version's directory, and also to `/` if it is the newest major version.
  Useful for correcting documentation without a patch release.
- **Backfill a major version.** Deploy its latest release into its `vX/`
  directory, from a ref that serves from a subdirectory (see below), e.g.
  `v3.5.2-release` into `v3`.
- **Preview a build.** Deploy master or a `v*-release` branch somewhere
  disposable rather than over a directory that matters. Other branches have
  no CI-built site to deploy.

Builds from before the versioned layout existed assume they are served from
the site root and will load the wrong assets from a subdirectory. Deploying
such a tag needs the relative-path fix applied on top first.
