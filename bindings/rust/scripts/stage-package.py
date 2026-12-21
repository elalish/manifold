#!/usr/bin/env python3
"""Stage a copy of the Rust workspace whose manifold3d-sys package carries
the manifold C++ source and oneTBB, then package it.

    python3 scripts/stage-package.py DEST

DEST must not exist yet, so nothing stale from an earlier run can end up in
the package. The tool writes:

- DEST/ws: bindings/rust
- DEST/ws/crates/manifold3d-sys/manifold-src: MANIFOLD_PATHS
- DEST/ws/crates/manifold3d-sys/onetbb-src: TBB_PATHS of the oneTBB that
  manifold's cmake fetches when it configures the staged manifold-src
  the way build/build.rs does
- DEST/manifold3d-sys-<version>.crate, from `cargo package --no-verify`,
  checked for size and for the license files

Tracked files, as they are in the working tree. Needs git, cargo, cmake, a
C++ compiler for cmake's configure, and the network for oneTBB and the
crates.io index.
"""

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
# The options of build/build.rs's host configure that decide whether and
# how manifold fetches oneTBB.
CMAKE_ARGS = ["-DMANIFOLD_PAR=ON", "-DMANIFOLD_USE_BUILTIN_TBB=ON", "-DMANIFOLD_TEST=OFF",
              "-DMANIFOLD_PYBIND=OFF", "-DMANIFOLD_CBIND=ON", "-DBUILD_SHARED_LIBS=OFF"]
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


def fetch_tbb(source, build):
    """Configure `source` into `build` and return the oneTBB checkout cmake
    fetched, so the bundle is whatever an in-tree build would fetch."""
    r = subprocess.run(["cmake", "-S", str(source), "-B", str(build), *CMAKE_ARGS],
                       capture_output=True, text=True)
    tbb = build / "_deps/tbb-src"
    if r.returncode != 0 or not (tbb / ".git").exists():
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit(f"stage-package: cmake did not fetch oneTBB into {tbb}")
    return tbb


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

    build = dest / "cmake"
    tbb = fetch_tbb(sys_dir / "manifold-src", build)
    commit = git("rev-parse", "HEAD", cwd=tbb, capture_output=True,
                 text=True).stdout.strip()
    copy_listed(tbb, TBB_PATHS, sys_dir / "onetbb-src")
    shutil.rmtree(build)
    print(f"stage-package: oneTBB is {commit}", flush=True)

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
