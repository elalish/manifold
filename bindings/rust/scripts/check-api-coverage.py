#!/usr/bin/env python3
"""Verify the sys crate binds the whole C API and API_COVERAGE.md accounts for it.

The coverage table is maintained by hand, so it drifts silently: a function
gets bound, the table is not updated, and the Summary keeps reporting a total
that no longer matches reality. Upstream drifts the other way just as quietly:
a release adds a C function, nothing here notices, and the binding gap sits
there for releases. This checks the three invariants that catch both.

  1. Every function in `manifoldc.h` is declared in the sys crate.
  2. Every `pub fn manifold_*` in the sys crate appears in the document, either
     by name or under one of the `manifold_{alloc,delete,destruct}_*` groups.
  3. The Summary totals equal the per-section row counts, and their sum equals
     the number of declarations.

Invariant 1 is the one with a track record: `manifold_meshgl_backside`,
`manifold_meshgl_has_normals` and their `meshgl64` twins arrived in upstream
v3.5.0 and went unbound until 3.5.105, because checks 2 and 3 only ever look
at what we already bind.

Check 1 reads the header from this checkout, bindings/c/include/manifold/.
Point `MANIFOLD3D_HEADER` at another `manifoldc.h` to check against that one.

Run from anywhere. Exits non-zero with a diff on failure.
"""

import re
import sys
from pathlib import Path

# pins.py sits next to this script. Put its directory on the path
# explicitly, so `python3 -I` (which drops it) still works.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pins  # noqa: E402

# ROOT is the cargo workspace, bindings/rust. The C header is in the same
# manifold checkout, two levels up.
ROOT = Path(__file__).resolve().parent.parent
SYS = pins.SYS / "src/lib.rs"
DOC = ROOT / "API_COVERAGE.md"
HEADER = ROOT.parent.parent / "bindings/c/include/manifold/manifoldc.h"

GROUPED = re.compile(r"^manifold_(alloc|delete|destruct)_")
# Return type, then the name, then the opening paren. Anchored at the start of
# a line so a name mentioned inside a parameter list or a nested call cannot
# masquerade as a declaration.
HEADER_FN = re.compile(r"^[A-Za-z_][\w \t*]*?\b(manifold_[a-z0-9_]+)\s*\(", re.M)


class CheckError(Exception):
    """The check could not run, as opposed to running and finding a gap."""


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def header_text():
    """(where it came from, text) of the header to check against."""
    override = pins.env("MANIFOLD3D_HEADER")
    path = Path(override) if override else HEADER
    try:
        return str(path), path.read_text()
    except OSError as e:
        what = f"MANIFOLD3D_HEADER={override}" if override else str(path)
        raise CheckError(f"cannot read {what}: {e}") from e


def check_header(declared):
    """Return the C functions the sys crate does not declare."""
    where, text = header_text()
    in_header = set(HEADER_FN.findall(strip_comments(text)))
    if not in_header:
        raise CheckError(
            "parsed zero functions out of manifoldc.h; the header layout "
            "changed and this check is no longer looking at the right thing"
        )
    return where, len(in_header), sorted(in_header - declared)


def bucket(status):
    if status.startswith("["):
        return "wrapped"
    if status.startswith("Internal"):
        return "internal"
    return "unused"


def main():
    declared = set(re.findall(r"pub fn (manifold_[a-z0-9_]+)", SYS.read_text()))
    text = DOC.read_text()

    documented = set(re.findall(r"`(manifold_[a-z0-9_]+)`", text))
    missing = sorted(
        fn for fn in declared - documented if not GROUPED.match(fn)
    )

    # Per-section row counts, with the three grouped rows expanded.
    counts = {"wrapped": 0, "internal": 0, "unused": 0}
    section = None
    for line in text.split("\n"):
        heading = re.match(r"^## (.+)$", line)
        if heading:
            section = heading.group(1).strip()
            continue
        if section is None or section == "Summary" or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or not re.match(r"^`manifold_[a-z0-9_]+`$", cells[0]):
            continue
        counts[bucket(cells[1])] += 1
    counts["internal"] += sum(1 for fn in declared if GROUPED.match(fn))

    m = re.search(r"\|\s*\*\*Total\*\*\s*\|\s*\*\*(\d+)\*\*\s*\|\s*\*\*(\d+)\*\*\s*\|\s*\*\*(\d+)\*\*\s*\|", text)
    if not m:
        print("FAIL: could not find the Summary Total row in API_COVERAGE.md")
        return 1
    claimed = {
        "wrapped": int(m.group(1)),
        "internal": int(m.group(2)),
        "unused": int(m.group(3)),
    }

    ok = True
    try:
        where, n_header, unbound = check_header(declared)
    except CheckError as e:
        print(f"FAIL: {e}")
        return 1
    if unbound:
        ok = False
        print(
            f"FAIL: {len(unbound)} function(s) in {where} "
            "are not declared in the sys crate:"
        )
        for fn in unbound:
            print(f"  {fn}")
    if missing:
        ok = False
        print(f"FAIL: {len(missing)} bound function(s) missing from API_COVERAGE.md:")
        for fn in missing:
            print(f"  {fn}")
    if claimed != counts:
        ok = False
        print("FAIL: Summary totals disagree with the tables above them")
        for k in ("wrapped", "internal", "unused"):
            flag = "" if claimed[k] == counts[k] else "   <-- mismatch"
            print(f"  {k:9} table={counts[k]:4}  summary={claimed[k]:4}{flag}")
    total = sum(counts.values())
    if total != len(declared):
        ok = False
        print(f"FAIL: rows total {total} but the sys crate declares {len(declared)}")

    if ok:
        print(
            f"OK: {n_header} functions in {where}, all bound; "
            f"{len(declared)} declarations, all documented; "
            f"summary matches ({counts['wrapped']} wrapped, "
            f"{counts['internal']} internal, {counts['unused']} bound-unused)"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
