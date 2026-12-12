#!/usr/bin/env python3
"""Find the sys crate, for the scripts that read its sources.

The name is left over from when this also parsed the manifold and
wasm-cxx-shim pins. The sys crate now builds the manifold tree it sits in,
and the wasm32-unknown-unknown build no longer uses the shim, so there is
no pin left to read.

    python3 scripts/pins.py sys-dir           # the sys crate, from bindings/rust

The sys crate is found by its `links = "manifold"` key rather than by name,
so scripts keep working across a crate rename. Exactly one package under
crates/ may carry it.
"""

import functools
import os
import sys
import tomllib
from pathlib import Path

# The cargo workspace, bindings/rust.
ROOT = Path(__file__).resolve().parent.parent


# Tooling env vars renamed with the crates, old name first. There is no
# fallback: an old name that is still set fails, rather than being ignored
# while the script quietly fetches or checks something else.
RENAMED_ENV = {
    "MANIFOLD_CSG_HEADER": "MANIFOLD3D_HEADER",
    "MANIFOLD_CSG_HEADER_DIR": "MANIFOLD3D_HEADER_DIR",
    "MANIFOLD_CSG_SYS_DIR": "MANIFOLD3D_SYS_DIR",
}


def env(name):
    """os.environ.get(name), but exit if the var's pre-rename name is set."""
    old = [o for o, n in RENAMED_ENV.items() if n == name and o in os.environ]
    if old:
        raise SystemExit(f"{old[0]} is now {name}. Rename it and rerun.")
    return os.environ.get(name)


class PinError(Exception):
    """The tree does not have exactly one readable sys crate."""


def sys_crate():
    """(directory, package name) of the one crate with links = "manifold"."""
    found = []
    for manifest in sorted(ROOT.glob("crates/*/Cargo.toml")):
        try:
            package = tomllib.loads(manifest.read_text("utf-8")).get("package", {})
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
            raise PinError(f"cannot read {manifest.relative_to(ROOT)} ({e})") from e
        if package.get("links") == "manifold":
            found.append((manifest.parent, package.get("name")))
    if len(found) != 1:
        names = ", ".join(str(d.relative_to(ROOT)) for d, _ in found) or "none"
        raise PinError(
            f'expected exactly one crate under crates/ with links = "manifold", '
            f"found {len(found)} ({names})"
        )
    if not isinstance(found[0][1], str):
        raise PinError(f"{found[0][0].relative_to(ROOT)}/Cargo.toml has no package name")
    return found[0]


# Resolved on first use, not on import, so an importer still gets a
# PinError it can report when the tree has no single sys crate. pins.SYS
# stays available as an attribute.
@functools.cache
def sys_dir():
    return sys_crate()[0]


def __getattr__(name):
    if name == "SYS":
        return sys_dir()
    raise AttributeError(f"module 'pins' has no attribute {name!r}")


def main(argv):
    if argv[1:] != ["sys-dir"]:
        print("usage: pins.py sys-dir", file=sys.stderr)
        return 2
    try:
        print(sys_dir().relative_to(ROOT))
    except PinError as e:
        print(f"pins.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
