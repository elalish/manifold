#!/usr/bin/env python3
"""Set the release version across every file that carries it.

The version lives in several places in several different formats, and keeping
them in sync by hand is how master ended up on 3.5.1 while v3.5.2 was already
tagged. Run this instead:

    python3 scripts/set_version.py 3.6.0
    python3 scripts/set_version.py 3.7.0-alpha.0

A version with an -alpha.N suffix marks an unreleased build. npm, flake.nix and
the Rust crates carry it as written, Python as 3.7.0a0 (PEP 440), and CMake as
the three numbers plus MANIFOLD_VERSION_SUFFIX, which only reaches version.h's
MANIFOLD_VERSION_STRING. Everything that compares versions sees the numbers.

Prints the files it changed.

With --check-tags it changes nothing. It reads tag refs on stdin, as printed by
`git ls-remote --tags origin 'v*'`, and fails if the version in
bindings/wasm/package.json is below the newest vX.Y.Z release among them.
"""

import argparse
import json
import re
import sys
from pathlib import Path

# No leading zeros, as semver requires.
NUMBER = r"(0|[1-9][0-9]*)"
VERSION_PATTERN = re.compile(rf"{NUMBER}\.{NUMBER}\.{NUMBER}(?:-alpha\.{NUMBER})?")
# What a file may hold now, in npm form and in Python form.
SEMVER = r"\d+\.\d+\.\d+(?:-alpha\.\d+)?"
PEP440 = r"\d+\.\d+\.\d+(?:a\d+)?"


def replace_all(path: Path, pattern: re.Pattern, replacement: str) -> bool:
    """Rewrite every match of pattern in path. True if the file changed.

    A file with no match at all is an error: it means the format changed and
    a version would silently go un-bumped. Lockfiles carry the version more
    than once, so every occurrence is replaced rather than just the first.

    newline="" on both ends so line endings survive untouched; without it
    Python rewrites every line of the file and the diff becomes unreadable.
    """
    with open(path, encoding="utf-8", newline="") as f:
        original = f.read()
    updated, count = pattern.subn(replacement, original)
    if count == 0:
        raise SystemExit(
            f"{path}: no match for {pattern.pattern!r}. "
            "The file's format has changed; update this script."
        )
    if updated == original:
        return False
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(updated)
    return True


def set_version(
    root: Path, major: str, minor: str, patch: str, alpha=None
) -> list[Path]:
    dotted = f"{major}.{minor}.{patch}"
    suffix = "" if alpha is None else f"-alpha.{alpha}"
    full = dotted + suffix
    python = full.replace("-alpha.", "a")
    # manifold-cad's exact dependency on manifold-3d. Only an exact version
    # matches, so "file:../.." links in the examples are left alone.
    pin_pattern = re.compile(rf'("manifold-3d":\s*"){SEMVER}(")')
    edits = [
        (
            Path("Doxyfile"),
            re.compile(rf"(?m)^(PROJECT_NUMBER[ \t]*=[ \t]*){SEMVER}(?=[ \t]*\r?$)"),
            rf"\g<1>{full}",
        ),
        (
            Path("bindings/wasm/package.json"),
            re.compile(rf'("version":\s*"){SEMVER}(")'),
            rf"\g<1>{full}\g<2>",
        ),
        # manifold-cad is released together with manifold-3d, so it shares
        # the version and pins exactly the manifold-3d it was released with.
        (
            Path("bindings/wasm/manifold-cad/package.json"),
            re.compile(rf'("version":\s*"){SEMVER}(")'),
            rf"\g<1>{full}\g<2>",
        ),
        (
            Path("bindings/wasm/manifold-cad/package.json"),
            pin_pattern,
            rf"\g<1>{full}\g<2>",
        ),
        (
            Path("pyproject.toml"),
            re.compile(rf'(?m)^(version\s*=\s*"){PEP440}(")'),
            rf"\g<1>{python}\g<2>",
        ),
        (
            Path("flake.nix"),
            re.compile(rf'(manifold-version\s*=\s*"){SEMVER}(")'),
            rf"\g<1>{full}\g<2>",
        ),
        (
            Path("CMakeLists.txt"),
            re.compile(
                r"(set\(MANIFOLD_VERSION_MAJOR )\d+(\)\s*\n"
                r"set\(MANIFOLD_VERSION_MINOR )\d+(\)\s*\n"
                r"set\(MANIFOLD_VERSION_PATCH )\d+(\)\s*\n"
                r'set\(MANIFOLD_VERSION_SUFFIX ")(?:-alpha\.\d+)?("\))'
            ),
            rf"\g<1>{major}\g<2>{minor}\g<3>{patch}\g<4>{suffix}\g<5>",
        ),
        # scripts/test-cmake.sh carries the version twice: once as the
        # find_package() minimum and once as the MANIFOLD_VERSION_NUMBER check.
        # Both track the release so there is only ever one version in play.
        (
            Path("scripts/test-cmake.sh"),
            re.compile(r'(find_package\(manifold ")\d+\.\d+\.\d+(")'),
            rf"\g<1>{dotted}\g<2>",
        ),
        (
            Path("scripts/test-cmake.sh"),
            re.compile(r"(MANIFOLD_VERSION_NUMBER\()\d+,\s*\d+,\s*\d+(\))"),
            rf"\g<1>{major}, {minor}, {patch}\g<2>",
        ),
        (
            Path("scripts/test-pkgconfig.sh"),
            re.compile(r"(MANIFOLD_VERSION_NUMBER\()\d+,\s*\d+,\s*\d+(\))"),
            rf"\g<1>{major}, {minor}, {patch}\g<2>",
        ),
        # The Rust crates share the version too. The workspace sets it for
        # all four, and its [workspace.dependencies] pins it exactly, so the
        # crates always resolve to each other. Cargo.lock records it for
        # each, and CI builds with --locked. Each edit names its table, its
        # dependency or its package, so another `version = ` line in these
        # files is left alone, and a carrier that stops matching fails here.
        (
            Path("bindings/rust/Cargo.toml"),
            # The version key anywhere in [workspace.package], up to the
            # next table header.
            re.compile(
                rf'(?ms)(^\[workspace\.package\]\s*$(?:(?!^\[).)*?^version\s*=\s*")'
                rf'{SEMVER}(")'
            ),
            rf"\g<1>{full}\g<2>",
        ),
    ]
    for crate in ["manifold3d-sys", "manifold3d"]:
        edits.append(
            (
                Path("bindings/rust/Cargo.toml"),
                re.compile(
                    rf'(?m)^({crate}\s*=\s*\{{[^\n]*?\bversion\s*=\s*"=){SEMVER}(")'
                ),
                rf"\g<1>{full}\g<2>",
            )
        )
    for crate in ["manifold3d-sys", "manifold3d", "manifold-csg-sys", "manifold-csg"]:
        edits.append(
            (
                Path("bindings/rust/Cargo.lock"),
                re.compile(rf'(name = "{crate}"\r?\nversion = "){SEMVER}(")'),
                rf"\g<1>{full}\g<2>",
            )
        )

    # The lockfiles embed the version in their manifold-3d entries. Editing
    # them directly rather than running npm install keeps the release commit
    # to just the version change, and keeps the workflow fast. Entries
    # resolved from the registry, such as the editor's released runtimes,
    # keep their own version.
    lock_pattern = re.compile(
        rf'("name":\s*"manifold-3d",\s*\n\s*"version":\s*"){SEMVER}(")'
        r'(?!,\s*\n\s*"resolved")'
    )
    # Globbed non-recursively; "**" would descend into node_modules.
    lockfiles = [Path("bindings/wasm/package-lock.json")] + sorted(
        p.relative_to(root)
        for p in root.glob("bindings/wasm/examples/*/package-lock.json")
    )
    # Lockfiles that link manifold-cad also carry its version and its pin.
    # The key is "manifold-cad" in the workspace lockfile and
    # "../../manifold-cad" in the examples.
    cad_lock_pattern = re.compile(
        r'("(?:\.\./\.\./)?manifold-cad":\s*\{\s*\n\s*"version":\s*")' + SEMVER + r'(")'
    )
    # Only that entry's pin: a released manifold-cad from the registry pins
    # its own manifold-3d.
    lock_pin_pattern = re.compile(
        r'("(?:\.\./\.\./)?manifold-cad":\s*\{[^{}]*"dependencies":\s*\{[^{}]*'
        r'"manifold-3d":\s*")' + SEMVER + r'(")'
    )
    for lockfile in lockfiles:
        edits.append((lockfile, lock_pattern, rf"\g<1>{full}\g<2>"))
        text = (root / lockfile).read_text(encoding="utf-8")
        if '"node_modules/manifold-cad"' in text:
            edits.append((lockfile, cad_lock_pattern, rf"\g<1>{full}\g<2>"))
            edits.append((lockfile, lock_pin_pattern, rf"\g<1>{full}\g<2>"))

    changed = []
    for relative, pattern, replacement in edits:
        path = root / relative
        if not path.exists():
            raise SystemExit(f"{relative}: not found. Has it moved?")
        if replace_all(path, pattern, replacement) and relative not in changed:
            changed.append(relative)
    return changed


def release_key(version: str):
    """Sort key in semver order, where X.Y.Z-alpha.N sorts below X.Y.Z."""
    major, minor, patch, alpha = VERSION_PATTERN.fullmatch(version).groups()
    return (int(major), int(minor), int(patch), alpha is None, int(alpha or 0))


def check_tags(root: Path, lines) -> None:
    version = json.loads(
        (root / "bindings/wasm/package.json").read_text(encoding="utf-8")
    )["version"]
    # Tags that are not vX.Y.Z[-alpha.N] (v2.3.1a, a/v1.0.0, peeled ^{} refs)
    # are skipped.
    tags = [line.split("refs/tags/", 1)[-1].strip() for line in lines]
    releases = [t[1:] for t in tags if re.fullmatch(rf"v{VERSION_PATTERN.pattern}", t)]
    if not releases:
        raise SystemExit("No vX.Y.Z tags on stdin.")
    newest = max(releases, key=release_key)
    if release_key(version) < release_key(newest):
        raise SystemExit(
            f"Version {version} is below the newest release v{newest}. "
            "Set the next version with scripts/set_version.py."
        )
    print(f"Version {version} is not below the newest release v{newest}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "version",
        nargs="?",
        help="version, e.g. 3.6.0, or 3.7.0-alpha.0 for master",
    )
    parser.add_argument(
        "--check-tags",
        action="store_true",
        help="read tag refs on stdin and fail if the version is below the newest",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root (defaults to this script's parent directory)",
    )
    args = parser.parse_args()
    if args.check_tags:
        check_tags(args.root, sys.stdin)
        return 0
    if args.version is None:
        parser.error("a version is required")

    match = VERSION_PATTERN.fullmatch(args.version)
    if not match:
        raise SystemExit(
            f"'{args.version}' is not a MAJOR.MINOR.PATCH[-alpha.N] version. "
            "Strip any leading 'v'."
        )

    changed = set_version(args.root, *match.groups())
    if not changed:
        print(f"Already at {args.version}; nothing to do.")
        return 0

    print(f"Set version to {args.version} in:")
    for path in changed:
        print(f"  {path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
