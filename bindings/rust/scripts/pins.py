#!/usr/bin/env python3
"""Read the pinned versions out of the sys crate's build scripts.

The one parser for these pins outside the build itself (build.rs uses the
consts directly). check-upstream.py, check-api-coverage.py and the
flake-lock workflow all go through here, so they cannot drift apart.
flake.nix cannot call it, since Nix evaluation is pure, so it keeps its own
copy of the MANIFOLD_VERSION rule, and the nix-offline CI lane checks that
the version the flake links equals `pins.py manifold --tag`.

The rule is deliberately strict: exactly one line that is exactly the
declaration, nothing before it and nothing after the semicolon. A loose
match is how a commented-out old pin or a doc example gets read instead of
the real one, silently. A strict one turns any reshaping into an error.

    python3 scripts/pins.py manifold          # MANIFOLD_VERSION, as written
    python3 scripts/pins.py manifold --tag    # X.Y.Z, or fail unless vX.Y.Z
    python3 scripts/pins.py sys-dir           # the sys crate, from the root

The sys crate is found by its `links = "manifold"` key rather than by name,
so scripts keep working across a crate rename. Exactly one package under
crates/ may carry it.
"""

import functools
import os
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TAG = re.compile(r"v([0-9]+\.[0-9]+\.[0-9]+)")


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
    """The declaration is missing, duplicated, or not the expected shape."""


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


# Resolved on first use, not on import, so an importer such as
# check-upstream.py still gets a PinError it can report when the tree has no
# single sys crate. pins.SYS and pins.PINS stay available as attributes for
# callers written against the older module.
@functools.cache
def sys_dir():
    return sys_crate()[0]


def pins():
    sys_path = sys_dir()
    # name -> (file, exact declaration up to the opening quote)
    return {
        "manifold": (sys_path / "build.rs", 'pub(crate) const MANIFOLD_VERSION: &str = "'),
    }


def __getattr__(name):
    if name == "SYS":
        return sys_dir()
    if name == "PINS":
        return pins()
    raise AttributeError(f"module 'pins' has no attribute {name!r}")


NAMES = ("manifold",)


def read(name):
    path, decl = pins()[name]
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise PinError(f"cannot read {path.relative_to(ROOT)} ({e})") from e
    # Split exactly as flake.nix does: on "\n" only, then drop one trailing
    # "\r". str.splitlines() would also split on \f, \x85, U+2028 and more.
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    pat = re.compile(re.escape(decl) + r'([^"]*)";')
    found = [m.group(1) for line in lines if (m := pat.fullmatch(line))]
    if len(found) != 1:
        raise PinError(
            f"expected exactly one line `{decl}...\";` in "
            f"{path.relative_to(ROOT)}, found {len(found)}"
        )
    if not found[0]:
        raise PinError(f"{name} pin in {path.relative_to(ROOT)} is empty")
    return found[0]


def tag(name):
    """The pin as X.Y.Z, for consumers that only follow release tags."""
    value = read(name)
    m = TAG.fullmatch(value)
    if not m:
        raise PinError(f"{name} pin is {value!r}, not a vX.Y.Z release tag")
    return m.group(1)


def main(argv):
    args = argv[1:]
    want_tag = "--tag" in args
    names = [a for a in args if a != "--tag"]
    if names == ["sys-dir"] and not want_tag:
        try:
            print(sys_dir().relative_to(ROOT))
        except PinError as e:
            print(f"pins.py: {e}", file=sys.stderr)
            return 1
        return 0
    if len(names) != 1 or names[0] not in NAMES:
        print(f"usage: pins.py {{{','.join(NAMES)}}} [--tag] | pins.py sys-dir", file=sys.stderr)
        return 2
    try:
        print(tag(names[0]) if want_tag else read(names[0]))
    except PinError as e:
        print(f"pins.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
