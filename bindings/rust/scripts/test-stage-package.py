#!/usr/bin/env python3
"""Test stage-package.py on a fake manifold checkout and a fake oneTBB.

The fake checkout is a git repo holding the tracked files of this bindings/rust, small
files under every path the script copies, and decoys outside them. Its
cmake/manifoldDeps.cmake pins a second local repo, the fake oneTBB, at tag
fake-1, whose branch has a later commit. Each case runs the checkout's own
copy of the script on a fresh fixture. The unchanged input must package
first. A failure case must exit 1 with the script's own message.

    python3 scripts/test-stage-package.py

Needs git, cargo, and the crates.io index (cargo package resolves the
lockfile). Nothing else touches the network.
"""

import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
MANIFOLD = ["CMakeLists.txt", "LICENSE", "cmake/x.cmake", "include/manifold/x.h", "src/x.cpp",
            "bindings/CMakeLists.txt", "bindings/c/x.c"]
TBB = ["CMakeLists.txt", "LICENSE.txt", "third-party-programs.txt", "cmake/x.cmake",
       "include/tbb/x.h", "integration/x.in", "src/x.cpp"]
DECOYS = ["test/x.cpp", "docs/x.md", "bindings/python/x.py", "bindings/cxx/x.h"]
TBB_DECOYS = ["test/x.cpp", "doc/x.md"]
SYS = "bindings/rust/crates/manifold3d-sys"
# The script fetches from DEST/onetbb, so this is BASE/onetbb. Relative, so
# every case packages the same bytes.
TBB_URL = "../../onetbb"
BLOCK = f"FetchContent_Declare(\n  TBB\n  GIT_REPOSITORY {TBB_URL}\n  GIT_TAG fake-1\n  GIT_PROGRESS TRUE\n)\n"


def git(cwd, *args):
    subprocess.run([*GIT, *args], cwd=cwd, check=True, capture_output=True)


def commit(repo, tag=None):
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "x")
    if tag:
        git(repo, "tag", "-f", tag)


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def fixture(base):
    tbb = base / "onetbb"
    for rel in TBB + TBB_DECOYS:
        put(tbb / rel, f"tbb {rel}\n")
    git(base, "init", "-q", "onetbb")
    commit(tbb, "fake-1")
    put(tbb / "src/x.cpp", "tbb later\n")
    commit(tbb, "fake-2")

    repo = base / "repo"
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout
    for rel in filter(None, listed.split("\0")):
        to = repo / "bindings/rust" / rel
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, to, follow_symlinks=False)
    for rel in MANIFOLD + DECOYS:
        put(repo / rel, f"manifold {rel}\n")
    put(repo / "cmake/manifoldDeps.cmake", "set(X ON)\n" + BLOCK + "set(Y ON)\n")
    git(base, "init", "-q", "repo")
    commit(repo)


def stage(base, dest):
    r = subprocess.run([sys.executable, base / "repo/bindings/rust/scripts/stage-package.py", dest],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def contents(dest):
    """Name -> bytes of each regular file in the .crate."""
    with tarfile.open(next(dest.glob("manifold3d-sys-*.crate"))) as t:
        return {m.name.split("/", 1)[1]: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}


def case_good(base, dest):
    code, out = stage(base, dest)
    assert code == 0, out
    files = contents(dest)
    want = ({f"manifold-src/{p}" for p in MANIFOLD + ["cmake/manifoldDeps.cmake"]}
            | {f"onetbb-src/{p}" for p in TBB})
    got = {n for n in files if n.startswith(("manifold-src/", "onetbb-src/"))}
    assert got == want, f"bundled files differ: extra {got - want}, missing {want - got}"
    # fake-1's bytes, not the branch head's.
    assert files["onetbb-src/src/x.cpp"] == b"tbb src/x.cpp\n", files["onetbb-src/src/x.cpp"]
    assert files["LICENSE"] == (base / "repo/LICENSE").read_bytes()


def case_working_tree(base, dest):
    repo = base / "repo"
    put(repo / "src/untracked.cpp", "x\n")
    put(repo / SYS / "untracked.rs", "x\n")
    put(repo / "src/x.cpp", "edited\n")
    deps = repo / "cmake/manifoldDeps.cmake"
    deps.write_text(deps.read_text().replace("fake-1", "fake-2"))
    code, out = stage(base, dest)
    assert code == 0, out
    files = contents(dest)
    assert "untracked.rs" not in files and "manifold-src/src/untracked.cpp" not in files
    assert files["manifold-src/src/x.cpp"] == b"edited\n"
    assert files["onetbb-src/src/x.cpp"] == b"tbb later\n"


def fails(message, mutate=None):
    def case(base, dest):
        if mutate:
            mutate(base)
        code, out = stage(base, dest)
        good = code == 1 and "Traceback" not in out and any(
            line.startswith("stage-package:") and message in line for line in out.splitlines())
        assert good, out
    return case


def case_dest_exists(base, dest):
    put(dest / "keep", "x\n")
    fails("exists")(base, dest)
    assert (dest / "keep").read_text() == "x\n" and len(list(dest.iterdir())) == 1
    # A dangling symlink is not followed.
    link = base / "link"
    link.symlink_to(base / "absent")
    fails("exists")(base, link)
    assert not (base / "absent").exists()


def block(new):
    def mutate(base):
        deps = base / "repo/cmake/manifoldDeps.cmake"
        text = deps.read_text()
        assert BLOCK in text
        deps.write_text(text.replace(BLOCK, new.replace("URL", TBB_URL)))
    return mutate


def drop_tbb(rel):
    def mutate(base):
        tbb = base / "onetbb"
        git(tbb, "checkout", "-q", "fake-1")
        (tbb / rel).unlink()
        commit(tbb, "fake-1")
    return mutate


def drop(rel):
    return lambda base: (base / "repo" / rel).unlink()


def size_limit(limit, check):
    def case(base, dest):
        script = base / "repo/bindings/rust/scripts/stage-package.py"
        old = "MAX_CRATE_BYTES = 10 * 1024 * 1024\n"
        assert old in script.read_text()
        script.write_text(script.read_text().replace(old, f"MAX_CRATE_BYTES = {limit}\n"))
        check(base, dest)
    return case


def main():
    ok = "  GIT_REPOSITORY URL\n  GIT_TAG fake-1\n"
    pin = "the TBB block must"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fixture(tmp / "good")
        case_good(tmp / "good", tmp / "good/dest")  # the unchanged input must package
        size = next((tmp / "good/dest").glob("*.crate")).stat().st_size
        cases = [
            ("working tree: untracked out, edits and pin moves in", case_working_tree),
            ("DEST exists", case_dest_exists),
            ("no TBB block", fails("found 0", block(""))),
            ("two TBB blocks", fails("found 2", block(f"FetchContent_Declare(TBB\n{ok})\n" * 2))),
            ("earlier block named by a variable", fails("found 2", block(f"FetchContent_Declare(${{name}}\n{ok})\n"
                                                                          f"FetchContent_Declare(TBB\n{ok})\n"))),
            ("earlier quoted tbb block", fails("found 2", block(f'FetchContent_Declare("tBb"\n{ok})\n'
                                                                 f"FetchContent_Declare(TBB\n{ok})\n"))),
            ("earlier block with a comment before TBB", fails("found 2", block(
                f"FetchContent_Declare(# x)\n  TBB\n{ok})\nFetchContent_Declare(TBB\n{ok})\n"))),
            ("earlier lowercase tbb block", fails("found 2", block(f"fetchcontent_declare(tbb\n{ok})\n"
                                                                    f"FetchContent_Declare(TBB\n{ok})\n"))),
            ("missing GIT_TAG", fails(pin, block("FetchContent_Declare(TBB\n  GIT_REPOSITORY URL\n)\n"))),
            ("missing GIT_REPOSITORY", fails(pin, block("FetchContent_Declare(TBB\n  GIT_TAG fake-1\n)\n"))),
            ("duplicate GIT_TAG", fails(pin, block(f"FetchContent_Declare(TBB\n{ok}  GIT_TAG fake-2\n)\n"))),
            ("PATCH_COMMAND", fails(pin, block(f"FetchContent_Declare(TBB\n{ok}  PATCH_COMMAND x\n)\n"))),
            ("a list in a value", fails(pin, block(f"FetchContent_Declare(TBB\n{ok}  GIT_PROGRESS TRUE;PATCH_COMMAND;x\n)\n"))),
            ("two keywords on one line", fails(pin, block("FetchContent_Declare(TBB\n  GIT_REPOSITORY URL\n  GIT_TAG fake-1 PATCH_COMMAND x\n)\n"))),
            ("a keyword on the TBB line", fails(pin, block(f"FetchContent_Declare(TBB PATCH_COMMAND x\n{ok})\n"))),
            ("a no-break space", fails(pin, block(f"FetchContent_Declare(TBB\n  GIT_REPOSITORY URL\n  GIT_TAG\u00a0fake-1\n)\n"))),
            ("comment hiding a PATCH_COMMAND", fails(pin, block(f"FetchContent_Declare(TBB\n{ok}  GIT_PROGRESS #)\n  PATCH_COMMAND x\n)\n"))),
            ("no sys LICENSE", fails("lacks LICENSE", drop(f"{SYS}/LICENSE"))),
            # The LICENSE links point at the manifold LICENSE, so they go too.
            ("no manifold LICENSE", fails("lacks LICENSE, manifold-src/LICENSE", drop("LICENSE"))),
            ("no oneTBB LICENSE.txt", fails("lacks onetbb-src/LICENSE.txt", drop_tbb("LICENSE.txt"))),
            ("no oneTBB notices", fails("lacks onetbb-src/third-party-programs.txt", drop_tbb("third-party-programs.txt"))),
            ("no musl license", fails("lacks wasm32-uu/LICENSES/LICENSE-musl", drop(f"{SYS}/wasm32-uu/LICENSES/LICENSE-musl"))),
            ("no llvm license", fails("lacks wasm32-uu/LICENSES/LICENSE-llvm", drop(f"{SYS}/wasm32-uu/LICENSES/LICENSE-llvm"))),
            ("one byte over the size limit", size_limit(size - 1, fails("over"))),
            ("exactly at the size limit", size_limit(size, case_good)),
        ]
        failed = 0
        for i, (name, case) in enumerate(cases):
            base = tmp / f"case{i}"
            fixture(base)
            try:
                case(base, base / "dest")
                print(f"test-stage-package: ok: {name}")
            except AssertionError as e:
                print(f"test-stage-package: FAILED: {name}\n{e}")
                failed += 1
            shutil.rmtree(base)
        if failed:
            raise SystemExit(f"test-stage-package: {failed} case(s) failed")
        print(f"test-stage-package: all {len(cases) + 1} cases behaved")


if __name__ == "__main__":
    main()
