#!/usr/bin/env python3
"""Check which manifold source tree manifold3d-sys's build script picks.

Runs the real build script with a fake `cmake` first on PATH. The fake logs
the `-S` it was given, and whether the `-B` dir survived from an earlier
run, then fails, so nothing compiles and a run takes seconds after the
first build-script compile. With FAKE_CMAKE_EXIT=0 it succeeds instead, so
cargo caches the build-script run and a later build shows whether cargo
reran it. Cases:

- a build in this workspace uses this checkout
- a copy of the workspace in another checkout, sharing the target dir and
  so the build script's OUT_DIR, builds its own tree and clears the old
  cmake build dir, and so does switching back
- a build dir that cannot be removed fails the build, and the next build
  tries again
- a new C++ file in the tree reruns the build script, and nothing else does
- a build after a docs.rs build (DOCS_RS set, which skips cmake) reruns
- a checkout without manifold's sentinel files (only a root
  `CMakeLists.txt`, like `bindings/`) fails before cmake runs
- a tree whose version cannot be read warns and reports `unknown`
- a packaged crate without bundled source fails clearly, even nested in a
  manifold checkout, whether it was packaged from git
  (`.cargo_vcs_info.json` present) or not, and with a `manifold-src` that
  is not a manifold tree. With a bundle it builds the bundle.
- a `Cargo.toml.orig` next to a manifest cargo did not write is no package
- with a static MANIFOLD3D_LIB_DIR, replacing one of its archives reruns the
  build script, and an unchanged dir does not
- `cargo package` of each of the four crates fails in its verify build,
  also with MANIFOLD3D_LIB_DIR or DOCS_RS set, and `cargo publish
  --no-verify` of each is refused, since no crate can be published from
  this tree until the manifold source is bundled
- a stray `Cargo.toml.orig` beside the source manifests of the safe crate
  and the facades does not trip their packaged-copy check

Needs cargo (and the crates.io index on a first run), a POSIX shell, and
Python 3.11.4 or later. Uses its own target dir under a temp dir.

    python3 scripts/test-build-source.py
"""

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# The cargo workspace, bindings/rust, and the manifold checkout around it.
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent

FAKE_CMAKE = """#!/bin/sh
S=; B=
while [ $# -gt 0 ]; do
  case "$1" in -S) S=$2; shift;; -B) B=$2; shift;; esac
  shift
done
if [ -n "$B" ]; then
  if [ -e "$B/fake-cmake-marker" ]; then state=kept; else state=fresh; fi
  mkdir -p "$B" && : > "$B/fake-cmake-marker"
  echo "S=$S B=$state" >> "$FAKE_CMAKE_LOG"
fi
exit "${FAKE_CMAKE_EXIT:-1}"
"""

CRATES = ["manifold3d-sys", "manifold-csg-sys", "manifold3d", "manifold-csg"]
NO_PUBLISH = "cannot be packaged or published from the manifold tree yet"
SENTINELS = ["CMakeLists.txt", "src/CMakeLists.txt", "bindings/c/CMakeLists.txt"]
VERSION = "set(MANIFOLD_VERSION_MAJOR 7)\nset(MANIFOLD_VERSION_MINOR 8)\nset(MANIFOLD_VERSION_PATCH 9)\n"


def fake_tree(path, root_cmake=VERSION):
    """Make `path` look like a manifold checkout to the build script."""
    for s in SENTINELS:
        (path / s).parent.mkdir(parents=True, exist_ok=True)
        (path / s).write_text("")
    # Every path the build script tracks, since cargo counts a missing one
    # as changed on every build.
    for d in ("cmake", "include"):
        (path / d).mkdir(exist_ok=True)
    (path / "bindings/CMakeLists.txt").write_text("")
    (path / "CMakeLists.txt").write_text(root_cmake)
    return path


def workspace_copy(checkout):
    """Copy this cargo workspace into `checkout` at bindings/rust."""
    ws = checkout / "bindings/rust"
    shutil.copytree(ROOT, ws, ignore=shutil.ignore_patterns("target", ".git"))
    return ws


class Runner:
    def __init__(self, tmp):
        self.tmp = tmp
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "cmake").write_text(FAKE_CMAKE)
        (bin_dir / "cmake").chmod(0o755)
        self.log = tmp / "cmake.log"
        self.env = dict(os.environ)
        self.env.update(
            PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            CARGO_TARGET_DIR=str(tmp / "target"),
            FAKE_CMAKE_LOG=str(self.log),
            MANIFOLD3D_NO_SCCACHE="1",
        )
        for var in ("MANIFOLD3D_LIB_DIR", "DOCS_RS"):
            self.env.pop(var, None)

    def build(self, cwd, args=(), **env):
        """(cmake log lines, cargo output) of one `cargo build`."""
        self.log.write_text("")
        run_env = dict(self.env)
        for k, v in env.items():
            if v is None:
                run_env.pop(k, None)
            else:
                run_env[k] = v
        r = subprocess.run(["cargo", "build", *args], cwd=cwd, env=run_env,
                           capture_output=True, text=True)
        return self.log.read_text().splitlines(), r.stdout + r.stderr


def main():
    failures = []

    def check(name, ok, out=""):
        print(f"test-build-source: {'ok' if ok else 'FAILED'}: {name}")
        if not ok:
            print(out[-3000:])
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        run = Runner(tmp)
        ws = ["-p", "manifold3d-sys"]

        log, out = run.build(ROOT, ws)
        check("a build in this workspace uses this checkout", log == [f"S={REPO} B=fresh"], out)

        # The copy hashes to the same OUT_DIR, so its build finds this
        # checkout's cmake build dir there.
        other = fake_tree(tmp / "other")
        other_ws = workspace_copy(other)
        log, out = run.build(other_ws, ws)
        check("a copy in another checkout builds it and clears the build dir",
              log == [f"S={other} B=fresh"], out)
        log, out = run.build(ROOT, ws)
        check("switching back clears it again", log == [f"S={REPO} B=fresh"], out)

        # A build dir that cannot be removed. Root can remove anything, so
        # the case needs an ordinary user. The last build failed, so the
        # next one reruns the build script. The marker cannot be removed
        # either, so B=fresh below shows the retry removed the old dir.
        if os.geteuid() != 0:
            build_dirs = [p.parent for p in (tmp / "target").rglob("fake-cmake-marker")]
            for d in build_dirs:
                d.chmod(0o555)
            try:
                log, out = run.build(other_ws, ws)
                check("an unremovable build dir fails the build",
                      log == [] and "cannot remove" in out, out)
            finally:
                for d in build_dirs:
                    d.chmod(0o755)
            log, out = run.build(other_ws, ws)
            check("the next build removes it", log == [f"S={other} B=fresh"], out)
        else:
            print("test-build-source: skipped (running as root): unremovable build dir")

        # cmake succeeds here, so cargo only reruns the build script when
        # something it tracks changed.
        ok = dict(FAKE_CMAKE_EXIT="0")
        log, out = run.build(other_ws, ws, **ok)
        check("a tree builds", [line.split(" B=")[0] for line in log] == [f"S={other}"], out)
        log, out = run.build(other_ws, ws, **ok)
        check("an unchanged tree does not rerun", log == [], out)
        (other / "src/new.cpp").write_text("")
        log, out = run.build(other_ws, ws, **ok)
        check("a new C++ file reruns the build", log == [f"S={other} B=kept"], out)

        # docs.rs skips the native build. That run succeeds, so cargo caches
        # it, and a later build without DOCS_RS must not reuse it.
        log, out = run.build(ROOT, ws, DOCS_RS="1")
        check("a docs.rs build skips cmake", log == [], out)
        log, out = run.build(ROOT, ws)
        check("a build after a docs.rs build reruns",
              [line.split(" B=")[0] for line in log] == [f"S={REPO}"], out)

        # bindings/ has a CMakeLists.txt of its own, so the root file alone
        # must not pass.
        partial = tmp / "partial"
        partial.mkdir()
        (partial / "CMakeLists.txt").write_text(VERSION)
        log, out = run.build(workspace_copy(partial), ws)
        check("a checkout without the sentinel files is rejected before cmake",
              log == [] and "not a manifold source tree" in out
              and "missing src/CMakeLists.txt, bindings/c/CMakeLists.txt" in out, out)

        noversion = fake_tree(tmp / "noversion", "set(MANIFOLD_VERSION_MAJOR 7)\n")
        log, out = run.build(workspace_copy(noversion), ws)
        check("unreadable version warns and reports unknown",
              log == [f"S={noversion} B=fresh"] and "cannot read the manifold version" in out
              and "cargo:source_version=unknown" in out, out)

        # Package the crate and nest it in a manifold checkout.
        r = subprocess.run(["cargo", "package", "-p", "manifold3d-sys", "--allow-dirty", "--no-verify",
                            "--target-dir", str(tmp / "pkg")], cwd=ROOT, env=run.env,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout + r.stderr)
            raise SystemExit("test-build-source: cargo package failed")
        crate = next((tmp / "pkg/package").glob("manifold3d-sys-*.crate"))
        for name, keep_vcs in (("packaged from git", True), ("packaged without git", False)):
            checkout = fake_tree(tmp / name.replace(" ", "-"))
            crates = checkout / "bindings/rust/crates"
            crates.mkdir(parents=True)
            with tarfile.open(crate) as t:
                t.extractall(crates, filter="data")
            sys_dir = crates / "manifold3d-sys"
            next(crates.glob("manifold3d-sys-*")).rename(sys_dir)
            vcs = sys_dir / ".cargo_vcs_info.json"
            if not keep_vcs:
                vcs.unlink(missing_ok=True)
            elif not vcs.exists():
                print("test-build-source: skipped (not packaged from git): " + name)
                continue
            no_source = "this packaged crate carries no manifold source"
            log, out = run.build(sys_dir)
            check(f"{name}, nested in a checkout, fails without bundled source",
                  log == [] and no_source in out, out)
            # Something named manifold-src that is not a manifold tree is no
            # bundle, even on the docs.rs path, which never reaches cmake.
            (sys_dir / "manifold-src").write_text("")
            log, out = run.build(sys_dir, DOCS_RS="1")
            check(f"{name}, a manifold-src that is not a tree counts as no bundle",
                  log == [] and no_source in out, out)
            (sys_dir / "manifold-src").unlink()
            # With a bundle (a fake tree here) it builds the bundle. Both
            # packaged copies share one OUT_DIR, so only S is compared.
            fake_tree(sys_dir / "manifold-src")
            log, out = run.build(sys_dir)
            check(f"{name}, with a bundle, builds it",
                  [line.split(" B=")[0] for line in log] == [f"S={sys_dir / 'manifold-src'}"], out)
            # A Cargo.toml.orig beside a manifest cargo did not write (a
            # merge or patch backup) is a source tree, which builds its
            # checkout.
            shutil.rmtree(sys_dir / "manifold-src")
            manifest = sys_dir / "Cargo.toml"
            manifest.write_text(manifest.read_text().replace("# THIS FILE IS AUTOMATICALLY GENERATED BY CARGO", "#", 1))
            log, out = run.build(sys_dir)
            check(f"{name}, a stray Cargo.toml.orig is not a package",
                  [line.split(" B=")[0] for line in log] == [f"S={checkout}"], out)
            shutil.rmtree(checkout)

        # A static archive is bundled into the sys rlib, so replacing one in
        # place must rerun the build script, or the old code stays linked.
        static_libs = tmp / "static-libs"
        static_libs.mkdir()
        for lib in ("libmanifoldc.a", "libmanifold.a", "libtbb.a"):
            (static_libs / lib).write_bytes(b"!<arch>\n")
            os.utime(static_libs / lib, (946684800, 946684800))
        static = dict(MANIFOLD3D_LIB_DIR=str(static_libs), MANIFOLD3D_LIB_KIND="static")
        def ran(out):
            # Cargo names the binary build-script-build or, in newer
            # target-dir layouts, build_script_build.
            return "build-script-build`" in out or "build_script_build`" in out
        log, out = run.build(ROOT, [*ws, "-v"], **static)
        check("a static prebuilt library builds", log == [] and ran(out), out)
        log, out = run.build(ROOT, [*ws, "-v"], **static)
        check("an unchanged static library does not rerun", not ran(out), out)
        for lib in ("libmanifold.a", "libtbb.a"):
            os.utime(static_libs / lib, None)
            log, out = run.build(ROOT, [*ws, "-v"], **static)
            check(f"a replaced {lib} reruns the build", ran(out), out)

        # No crate can be published from this tree, and an ordinary
        # `cargo package` fails for each. A prebuilt library or DOCS_RS
        # skips the source build, but neither gets past the check. The safe
        # crate and the facades verify against manifold3d-sys and
        # manifold3d, patched below to this tree: a fake prebuilt library
        # keeps that build from compiling manifold.
        libs = tmp / "libs"
        libs.mkdir()
        for lib in ("libmanifoldc.so", "libmanifold.so"):
            (libs / lib).write_text("")
        lib_dir = {"MANIFOLD3D_LIB_DIR": str(libs)}
        # The sys crate's own bundle check stops its verify. The others fail
        # on the publish = false check in their build scripts.
        no_source = "this packaged crate carries no manifold source"
        attempts = [("manifold3d-sys", "", {}, no_source),
                    ("manifold3d-sys", " with DOCS_RS", {"DOCS_RS": "1"}, no_source)]
        attempts += [(c, " with MANIFOLD3D_LIB_DIR", lib_dir, f"{c}: {NO_PUBLISH}" if c != "manifold3d-sys" else no_source)
                     for c in CRATES]
        # A verify resolves the in-tree dependencies from crates.io. Patch
        # them to this tree, so a version not yet published resolves too.
        patch = [arg for c in ("manifold3d-sys", "manifold3d")
                 for arg in ("--config", f'patch.crates-io.{c}.path="{ROOT / "crates" / c}"')]
        for crate, label, extra, expected in attempts:
            r = subprocess.run(["cargo", "package", "-p", crate, "--allow-dirty", *patch,
                                "--target-dir", str(tmp / "pkg-verify")], cwd=ROOT,
                               env=dict(run.env, **extra), capture_output=True, text=True)
            out = r.stdout + r.stderr
            check(f"cargo package -p {crate}{label} fails its verify build",
                  r.returncode != 0 and expected in out, out)
        # Cargo itself refuses to publish, even with no verify build.
        for crate in CRATES:
            r = subprocess.run(["cargo", "publish", "--dry-run", "--no-verify", "-p", crate, "--allow-dirty",
                                "--target-dir", str(tmp / "pkg-verify")], cwd=ROOT,
                               env=run.env, capture_output=True, text=True)
            out = r.stdout + r.stderr
            check(f"cargo publish --no-verify -p {crate} is refused",
                  r.returncode != 0 and "cannot be published" in out, out)

        # A stray Cargo.toml.orig (a merge or patch backup) beside the source
        # manifests of the safe crate and the facades must not make their
        # build scripts treat the source tree as a package. In a copy of the
        # workspace, with a fake prebuilt library so nothing compiles.
        copy = workspace_copy(tmp / "ws-copy")
        for crate in CRATES[1:]:
            (copy / "crates" / crate / "Cargo.toml.orig").write_text("")
        r = subprocess.run(["cargo", "build", *(a for c in CRATES[1:] for a in ("-p", c)),
                            "--target-dir", str(tmp / "ws-copy-target")], cwd=copy,
                           env=dict(run.env, **lib_dir), capture_output=True, text=True)
        out = r.stdout + r.stderr
        check("a stray Cargo.toml.orig in a source tree is not a package",
              r.returncode == 0 and NO_PUBLISH not in out, out)

    if failures:
        raise SystemExit(f"test-build-source: {len(failures)} case(s) failed")
    print("test-build-source: all cases behaved")


if __name__ == "__main__":
    main()
