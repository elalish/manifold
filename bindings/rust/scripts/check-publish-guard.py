#!/usr/bin/env python3
"""Check the four Rust crates' publish settings and the pins between them.

The four published crates are `manifold-csg`, `manifold-csg-sys`,
`manifold3d` and `manifold3d-sys`.

- Each of the four must say `publish = false` for now: they cannot be
  published from the manifold tree until the manifold source is bundled.
  When the staging tool lands, this rule flips back to forbidding it.
- None may carry a pre-release suffix, which would block a release.
- Each dependency between the four must match the crate it points at. A
  facade on its canonical crate (sys on sys, safe on safe) must be an exact
  `=<version>` pin, so the two ship in lockstep. The safe crate on the sys
  crate must be `~<version>` or `=<version>`, since upstream minors can break
  the C API and a bare `<version>` means any later minor. Otherwise a
  publish could ship a pin to a version that does not exist, or a facade
  that drifts from its canonical. A facade's own version must also equal its
  canonical's, and no other edge between the four may exist, in any
  dependency table, target-specific ones included.

    python3 scripts/check-publish-guard.py
"""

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
SYS = {"manifold-csg-sys", "manifold3d-sys"}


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
    """The three dependencies between the four.

    manifold3d-sys and manifold3d hold the code, and manifold-csg-sys and
    manifold-csg are their facades. Exactly these edges may exist: each
    facade -> its canonical crate, an exact `=<version>`, and manifold3d ->
    manifold3d-sys, which must be `~<version>` or `=<version>`. `~` keeps it
    below the next upstream minor, which can break the C API, and at or
    above the declarations it was built against. Only manifold3d-sys may
    have `links`.
    """
    canon_sys, canon_safe = "manifold3d-sys", "manifold3d"
    with_links = [n for n in SYS if manifests[n]["package"].get("links")]
    if with_links != [canon_sys]:
        return [f"only {canon_sys} may have `links`, found {with_links}"]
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
            ok = req in (f"~{version}", f"={version}")
        if not ok:
            problems.append(
                f"{name}: depends on {target} {req!r}, which does not match {target} {version}"
            )
    return problems


# What every crate's `publish` must be until the source is bundled. The
# boolean, not `[]`: cargo writes `[]` into a packaged manifest as a line the
# build scripts' packaged-copy check would not match.
PUBLISH = False


def main():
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
        if package.get("publish", True) is not PUBLISH:
            problems.append(f"{name}: must say `publish = false` until the manifold source is bundled "
                            "(see the README, 'Publishing from this tree')")
        if "-" in version:
            problems.append(f"{name}: pre-release version {version} would block its release")

    problems += check_edges(manifests, versions, workspace.get("dependencies", {}))

    for p in problems:
        print(f"::error::{p}")
    if problems:
        print("See scripts/check-publish-guard.py's docstring.")
        return 1
    print(f"publish guard: ok ({len(CRATES)} crates)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
