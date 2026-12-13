#!/usr/bin/env python3
"""Check that the sys crate declares every function in manifoldc.h.

A C function added to bindings/c is otherwise invisible to the Rust build
and tests, which only exercise what is already declared.

Reads bindings/c/include/manifold/manifoldc.h from this checkout. Set
`MANIFOLD3D_HEADER` to check against another copy. Exits non-zero with the
missing names.
"""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # bindings/rust
SYS = ROOT / "crates/manifold3d-sys/src/lib.rs"
HEADER = ROOT.parent.parent / "bindings/c/include/manifold/manifoldc.h"

# Return type, then the name, then the opening paren. Anchored at the start of
# a line so a name inside a parameter list or a nested call does not count.
# The return type is optional because clang-format can put it on the line
# before the name.
HEADER_FN = re.compile(
    r"^(?:[A-Za-z_][\w \t*]*?\b)?(manifold_[a-z0-9_]+)\s*\(", re.M
)
# A declaration at the start of a line, so a name in a comment does not count.
SYS_FN = re.compile(r"^\s*pub (?:unsafe |safe )?fn\s+(manifold_[a-z0-9_]+)", re.M)


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def main():
    header = Path(os.environ.get("MANIFOLD3D_HEADER") or HEADER)
    try:
        in_header = set(HEADER_FN.findall(strip_comments(header.read_text())))
    except OSError as e:
        print(f"FAIL: cannot read {header}: {e}")
        return 1
    if not in_header:
        print(f"FAIL: found no functions in {header}, so the parser is out of date")
        return 1
    declared = set(SYS_FN.findall(SYS.read_text()))
    missing = sorted(in_header - declared)
    if missing:
        print(f"FAIL: {len(missing)} function(s) in {header} are not declared in {SYS.relative_to(ROOT)}:")
        for fn in missing:
            print(f"  {fn}")
        return 1
    print(f"OK: all {len(in_header)} functions in {header} are declared")
    return 0


if __name__ == "__main__":
    sys.exit(main())
