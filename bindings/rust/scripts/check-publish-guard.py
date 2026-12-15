#!/usr/bin/env python3
"""Check the four Rust crates' versions, the pins between them, and `publish`.

The four crates are `manifold3d-sys` and `manifold3d`, which hold the code,
and `manifold-csg-sys` and `manifold-csg`, which re-export them under their
names before 0.5.0. They ship at manifold's version, which
scripts/set_version.py at the repo root sets.

- Each crate takes its version from the workspace (`version.workspace =
  true`), and the workspace version equals manifold's, as
  bindings/wasm/package.json records it.
- Exactly three dependencies connect them: each facade on its crate, and
  `manifold3d` on `manifold3d-sys`. Each must come from the workspace's
  [workspace.dependencies] (`dep.workspace = true`), the one place
  set_version.py edits, and be an exact `=<version>` pin there, so all four
  resolve to the same release. No other edge may exist, in any dependency
  table, target-specific ones included.
- Only `manifold3d-sys` has `links`.
- Each must say `publish = false` for now: they cannot be published from
  the manifold tree until the manifold source is bundled. When the staging
  tool lands, this rule flips back to forbidding it.

    python3 scripts/check-publish-guard.py
"""

import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_JSON = ROOT.parent / "wasm/package.json"
CRATES = ["manifold3d-sys", "manifold3d", "manifold-csg-sys", "manifold-csg"]
# The one dependency each crate has on another of the four.
EDGES = {
    "manifold3d-sys": None,
    "manifold3d": "manifold3d-sys",
    "manifold-csg-sys": "manifold3d-sys",
    "manifold-csg": "manifold3d",
}
DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")

# What every crate's `publish` must be until the source is bundled. The
# boolean, not `[]`: cargo writes `[]` into a packaged manifest as a line the
# build scripts' packaged-copy check would not match.
PUBLISH = False


def load(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def dep_tables(manifest):
    """(table name, table) for every dependency table, target-specific too."""
    for t in DEP_TABLES:
        yield t, manifest.get(t, {})
    for cfg, target in manifest.get("target", {}).items():
        for t in DEP_TABLES:
            yield f"target.{cfg}.{t}", target.get(t, {})


def internal_deps(manifest, workspace_deps):
    """[(table, crate, requirement, inherited)] for every entry naming one of
    the four. inherited is whether it says `dep.workspace = true`."""
    deps = []
    for table, entries in dep_tables(manifest):
        for key, spec in entries.items():
            # `dep.workspace = true` takes its package and version from the
            # root's [workspace.dependencies], under the same key.
            inherited = isinstance(spec, dict) and spec.get("workspace") is True
            if inherited:
                spec = workspace_deps.get(key, {})
            # `dep = "1.0"` is a bare requirement, and `alias = { package =
            # "dep", ... }` renames one. Neither may slip past the check.
            if isinstance(spec, str):
                dep, req = key, spec
            else:
                dep, req = spec.get("package", key), spec.get("version")
            if dep in EDGES:
                deps.append((table, dep, req, inherited))
    return deps


def main():
    workspace = load(ROOT / "Cargo.toml")["workspace"]
    version = workspace["package"]["version"]
    workspace_deps = workspace.get("dependencies", {})
    problems = []

    manifold = json.loads(PACKAGE_JSON.read_text())["version"]
    if version != manifold:
        problems.append(
            f"workspace version {version} is not manifold's {manifold}. "
            "Set it with scripts/set_version.py at the repo root"
        )

    for name in CRATES:
        manifest = load(ROOT / "crates" / name / "Cargo.toml")
        package = manifest["package"]
        if package.get("version") != {"workspace": True}:
            problems.append(f"{name}: must say `version.workspace = true`")
        if package.get("publish", True) is not PUBLISH:
            problems.append(f"{name}: must say `publish = false` until the manifold source is bundled "
                            "(see the README, 'Publishing from this tree')")
        if bool(package.get("links")) != (name == "manifold3d-sys"):
            problems.append(f"{name}: only manifold3d-sys may have `links`")

        target = EDGES[name]
        matching = []
        for table, dep, req, inherited in internal_deps(manifest, workspace_deps):
            if dep == target and table == "dependencies":
                matching.append(req)
                if not inherited:
                    problems.append(f"{name}: must take {target} from the workspace "
                                    f"(`{target}.workspace = true`)")
            else:
                problems.append(f"{name}: must not depend on {dep} in [{table}]")
        if target is None:
            continue
        if len(matching) != 1:
            problems.append(f"{name}: depends on {target} {len(matching)} times, expected once")
        for req in matching:
            if req != f"={version}":
                problems.append(f"{name}: depends on {target} {req!r}, expected '={version}'")

    for p in problems:
        print(f"::error::{p}")
    if problems:
        print("See scripts/check-publish-guard.py's docstring.")
        return 1
    print(f"publish guard: ok ({len(CRATES)} crates at {version})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
