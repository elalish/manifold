#!/usr/bin/env python3
"""Stage a copy of the Rust workspace whose manifold3d-sys package carries
the manifold C++ source and oneTBB, then package it.

    python3 scripts/stage-package.py DEST

DEST must not exist yet, so nothing stale from an earlier run can end up in
the package. The tool writes:

- DEST/ws: bindings/rust
- DEST/ws/crates/manifold3d-sys/manifold-src: MANIFOLD_PATHS
- DEST/ws/crates/manifold3d-sys/onetbb-src: TBB_PATHS of oneTBB at the
  GIT_TAG that cmake/manifoldDeps.cmake pins, resolved to a commit
- DEST/manifold3d-sys-<version>.crate, from `cargo package --no-verify`,
  checked for size and for the license files

Tracked files, as they are in the working tree. Needs git, cargo, and the
network for oneTBB and the crates.io index.
"""

import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent

# What manifold's cmake build reads with the options build/build.rs and
# build/wasm.rs pass (MANIFOLD_TEST=OFF, MANIFOLD_PYBIND=OFF), and its
# license. Keep the rest equal to TRACKED in build/source.rs.
MANIFOLD_PATHS = ["CMakeLists.txt", "LICENSE", "cmake", "include", "src",
                  "bindings/CMakeLists.txt", "bindings/c"]
# What oneTBB's cmake build reads as manifold configures it (static, no
# tests), and its license and notices.
TBB_PATHS = ["CMakeLists.txt", "LICENSE.txt", "third-party-programs.txt",
             "cmake", "include", "integration", "src"]
# crates.io's limit on the compressed .crate.
MAX_CRATE_BYTES = 10 * 1024 * 1024
# Keywords the TBB block may use: the two that pick the source, and one
# that only changes how it is fetched.
KNOWN_TBB_KEYS = {"GIT_REPOSITORY", "GIT_TAG", "GIT_PROGRESS"}
# License and notice files the package must carry. Nothing else fails
# without them. A missing build file fails the offline build in CI.
REQUIRED = ["LICENSE", "manifold-src/LICENSE", "onetbb-src/LICENSE.txt",
            "onetbb-src/third-party-programs.txt", "wasm32-uu/LICENSES/LICENSE-musl",
            "wasm32-uu/LICENSES/LICENSE-llvm"]


def git(*args, cwd=REPO, **kw):
    return subprocess.run(["git", *args], cwd=cwd, check=True, **kw)


def copy_listed(cwd, paths, dest):
    """Copy the files git tracks under `paths` in `cwd` (all of it if none)
    from the working tree into dest, following symlinks."""
    out = git("ls-files", "-z", "--cached", "--", *paths,
              cwd=cwd, capture_output=True).stdout.decode()
    for rel in filter(None, out.split("\0")):
        src = cwd / rel
        if not src.exists():  # deleted but still tracked, or a dangling link
            continue
        to = dest / rel
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, to)


def tbb_pin():
    """(repository, tag) from the one FetchContent_Declare of TBB. The
    block may hold only KNOWN_TBB_KEYS, each once, one keyword and one
    plain value per line. Anything else, a PATCH_COMMAND say, would make
    the bundle differ from what an in-tree build fetches, so it fails
    here."""
    deps = (REPO / "cmake/manifoldDeps.cmake").read_text()
    # Every block that might declare TBB: all but those whose first word
    # plainly names another dependency. CMake compares names without case.
    # A line comment is cut to its "#", so a ")" in it cannot end a block.
    deps = re.sub(r"#[^\n]*", "#", deps)
    blocks = [b for b in re.findall(r"FetchContent_Declare\s*\(([^)]*)\)", deps, re.I)
              if not (m := re.match(r"\s*([\w.-]+)\s", b)) or m[1].lower() == "tbb"]
    if len(blocks) != 1:
        raise SystemExit(f"stage-package: expected one FetchContent_Declare of TBB, found {len(blocks)}")
    lines = [line.split() for line in blocks[0].splitlines() if line.strip()]
    keys = [line[0] for line in lines[1:]]
    # Plain words and spaces only: no comments, quotes, variables or list
    # separators, so CMake reads what we read.
    if (not re.fullmatch(r"[\w \t\n./:@+-]+", blocks[0]) or lines[:1] != [["TBB"]]
            or any(len(line) != 2 for line in lines[1:]) or len(set(keys)) != len(keys)
            or not {"GIT_REPOSITORY", "GIT_TAG"} <= set(keys) <= KNOWN_TBB_KEYS):
        raise SystemExit("stage-package: the TBB block must be TBB, then one GIT_REPOSITORY and one "
                         "GIT_TAG line, an optional GIT_PROGRESS line, and nothing else")
    fields = dict(lines[1:])
    return fields["GIT_REPOSITORY"], fields["GIT_TAG"]


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    # Not resolved: a dangling symlink at DEST exists too.
    dest = Path(sys.argv[1]).absolute()
    try:
        dest.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f"stage-package: {dest} exists")

    ws = dest / "ws"
    copy_listed(ROOT, [], ws)
    sys_dir = ws / "crates/manifold3d-sys"
    copy_listed(REPO, MANIFOLD_PATHS, sys_dir / "manifold-src")

    url, tag = tbb_pin()
    clone = dest / "onetbb"
    git("init", "-q", str(clone))
    git("fetch", "-q", "--depth", "1", url, tag, cwd=clone)
    git("checkout", "-q", "FETCH_HEAD", cwd=clone)
    commit = git("rev-parse", "HEAD", cwd=clone, capture_output=True,
                 text=True).stdout.strip()
    copy_listed(clone, TBB_PATHS, sys_dir / "onetbb-src")
    shutil.rmtree(clone)
    print(f"stage-package: oneTBB {tag} is {commit}", flush=True)

    subprocess.run(["cargo", "package", "--locked", "--no-verify", "-p", "manifold3d-sys",
                    "--target-dir", str(dest / "target")], cwd=ws, check=True)
    crate = next((dest / "target/package").glob("manifold3d-sys-*.crate"))
    with tarfile.open(crate) as t:
        names = {n.split("/", 1)[1] for n in t.getnames() if "/" in n}
    missing = [r for r in REQUIRED if r not in names]
    if missing:
        raise SystemExit(f"stage-package: {crate.name} lacks {', '.join(missing)}")
    size = crate.stat().st_size
    if size > MAX_CRATE_BYTES:
        raise SystemExit(f"stage-package: {crate.name} is {size} bytes, over {MAX_CRATE_BYTES}")
    shutil.move(crate, dest / crate.name)
    print(f"stage-package: {dest / crate.name}: {size} bytes, {len(names)} files")


if __name__ == "__main__":
    main()
