#!/usr/bin/env python3
"""Check which crates each branch can publish, and at what versions.

The four published crates are `manifold-csg`, `manifold-csg-sys`,
`manifold3d` and `manifold3d-sys`. `manifold3d-macros` is deprecated and
must say `publish = false` everywhere (or be gone).

- `main` and `3.5`: none of the four may say `publish = false` and none may
  carry a pre-release suffix, so neither can quietly block a release.
- `3.5` also keeps to the 3.5.x line: the sys pair is 3.5.x and the safe
  pair 0.4.x.
- On every branch, each dependency between the four must match the crate it
  points at. A facade on its canonical crate (sys on sys, safe on safe)
  must be an exact `=<version>` pin, so the two ship in lockstep. The safe
  crate on the sys crate must be `~<version>` (what the 4.x line uses,
  since upstream minors can break the C API) or `=<version>`. A bare
  `<version>` means any later minor, so only the 3.x line may use it.
  Otherwise a publish could ship a pin to a version that does not exist, or
  a facade that drifts from its canonical. A facade's own version must also
  equal its canonical's, and no other edge between the four may exist, in
  any dependency table, target-specific ones included.

The freeze before the upstream cutover makes the four unpublishable on
`main` again. That PR changes this script too. See
docs/plans/upstream-move.md, section 9.

The branch is the PR's base (GITHUB_BASE_REF) or else the pushed branch
(GITHUB_REF_NAME), or the first argument when run by hand. Any other branch
is not checked. See CLAUDE.md, "Publish guard".

    python3 scripts/check-publish-guard.py main
"""

import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATES = [
    "manifold-csg",
    "manifold-csg-sys",
    "manifold3d",
    "manifold3d-sys",
]
DEPRECATED = ["manifold3d-macros"]
SYS = {"manifold-csg-sys", "manifold3d-sys"}
# The 3.5 branch's version lines, by crate kind.
LINE_35 = {"sys": "3.5.", "safe": "0.4."}


def load(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


# Each crate's partner under the other name.
PARTNER = {
    "manifold3d-sys": "manifold-csg-sys",
    "manifold-csg-sys": "manifold3d-sys",
    "manifold3d": "manifold-csg",
    "manifold-csg": "manifold3d",
}


DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")


def dep_tables(manifest):
    """(table name, table) for every dependency table, target-specific too."""
    for t in DEP_TABLES:
        yield t, manifest.get(t, {})
    for cfg, target in manifest.get("target", {}).items():
        for t in DEP_TABLES:
            yield f"target.{cfg}.{t}", target.get(t, {})


def internal_deps(manifest, versions, workspace_deps):
    """[(table, target crate, requirement)] for every entry naming one of the four."""
    deps = []
    for table, entries in dep_tables(manifest):
        for key, spec in entries.items():
            # `dep.workspace = true` takes its package and version from the
            # root's [workspace.dependencies], under the same key.
            if isinstance(spec, dict) and spec.get("workspace") is True:
                spec = workspace_deps.get(key, {})
            # `dep = "1.0"` is a bare requirement, and `alias = { package =
            # "dep", ... }` renames one. Neither may slip past the check.
            if isinstance(spec, str):
                dep, req = key, spec
            else:
                dep, req = spec.get("package", key), spec.get("version")
            if dep in versions:
                deps.append((table, dep, req))
    return deps


def check_edges(manifests, versions, workspace_deps):
    """The three dependencies between the four, in either naming layout.

    The canonical sys crate is the one with `links`. Its partner is the sys
    facade, the safe crate named like it is the canonical safe crate, and
    that one's partner the safe facade. Exactly these edges may exist:
    sys facade -> canonical sys and safe facade -> canonical safe, each an
    exact `=<version>`, and canonical safe -> canonical sys, which must be
    `~<version>` or `=<version>`. `~` keeps it below the next upstream minor,
    which can break the C API, and at or above the declarations it was built
    against. A bare version means `^`, any later minor, so only the 3.x line,
    which predates the bound, may use it.
    """
    with_links = [n for n in SYS if manifests[n]["package"].get("links")]
    if len(with_links) != 1:
        return [f"exactly one sys crate must have `links`, found {with_links}"]
    canon_sys = with_links[0]
    canon_safe = "manifold3d" if canon_sys == "manifold3d-sys" else "manifold-csg"
    expected = {
        PARTNER[canon_sys]: (canon_sys, "exact"),
        PARTNER[canon_safe]: (canon_safe, "exact"),
        canon_safe: (canon_sys, "sys"),
        canon_sys: None,
    }
    problems = []
    for name in CRATES:
        entries = internal_deps(manifests[name], versions, workspace_deps)
        want = expected[name]
        if want is None:
            for _, dep, _ in entries:
                problems.append(f"{name}: must not depend on {dep}")
            continue
        target, kind = want
        if kind == "exact" and versions[name] != versions[target]:
            problems.append(
                f"{name}: version {versions[name]} differs from {target} {versions[target]}, "
                "but a facade ships at its canonical crate's version"
            )
        # The one expected edge, once, in [dependencies]. Anything else, an
        # extra crate, a second entry or another table, is an extra edge.
        matching = []
        for table, dep, req in entries:
            if dep == target and table == "dependencies":
                matching.append(req)
            else:
                problems.append(f"{name}: depends on {dep} in [{table}], expected only {target} in [dependencies]")
        if not matching:
            problems.append(f"{name}: has no dependency on {target}")
            continue
        if len(matching) > 1:
            problems.append(f"{name}: depends on {target} {len(matching)} times, expected once")
        req, version = matching[0], versions[target]
        if kind == "exact":
            ok = req == f"={version}"
        else:
            legacy = version.split(".", 1)[0] == "3"
            ok = req in (f"~{version}", f"={version}") or (legacy and req == version)
        if not ok:
            problems.append(
                f"{name}: depends on {target} {req!r}, which does not match {target} {version}"
            )
    return problems


def blocked(package):
    # publish = [] blocks publishing just like false does.
    return package.get("publish", True) in (False, [])


def main():
    if len(sys.argv) > 1:
        branch = sys.argv[1]
    else:
        branch = os.environ.get("GITHUB_BASE_REF") or os.environ.get("GITHUB_REF_NAME", "")
    if branch not in ("main", "3.5"):
        print(f"publish guard: not checked on branch {branch!r}")
        return 0

    workspace = load(ROOT / "Cargo.toml")["workspace"]
    workspace_version = workspace["package"]["version"]
    problems = []
    manifests = {}
    versions = {}
    for name in CRATES:
        manifest = load(ROOT / "crates" / name / "Cargo.toml")
        version = manifest["package"]["version"]
        if isinstance(version, dict):  # version.workspace = true
            version = workspace_version
        manifests[name] = manifest
        versions[name] = version

    for name in CRATES:
        package = manifests[name]["package"]
        version = versions[name]
        if blocked(package):
            problems.append(f"{name}: `publish = false` must not reach {branch}")
        if "-" in version:
            problems.append(f"{name}: pre-release version {version} must not reach {branch}")
        if branch == "3.5":
            line = LINE_35["sys" if name in SYS else "safe"]
            if not version.startswith(line):
                problems.append(f"{name}: {version} is not on the {line}x line that 3.5 publishes")

    problems += check_edges(manifests, versions, workspace.get("dependencies", {}))

    for name in DEPRECATED:
        path = ROOT / "crates" / name / "Cargo.toml"
        if path.exists() and not blocked(load(path)["package"]):
            problems.append(f"{name}: deprecated, needs `publish = false`")

    for p in problems:
        print(f"::error::{p}")
    if problems:
        print("See CLAUDE.md, 'Publish guard'.")
        return 1
    print(f"publish guard: ok for {branch} ({len(CRATES)} crates)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
