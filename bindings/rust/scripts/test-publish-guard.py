#!/usr/bin/env python3
"""Prove check-publish-guard.py catches what it is meant to, by mutation.

Copies the guard, every manifest and bindings/wasm/package.json into a temp
tree, applies one change at a time, and requires the guard's verdict and,
for a failure, a message naming the problem. The unchanged copy must pass
first, so a mutation cannot "fail" because the tree was already broken.

    python3 scripts/test-publish-guard.py
"""

import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The version scripts/set_version.py last set, and another one.
with open(ROOT / "Cargo.toml", "rb") as f:
    V = tomllib.load(f)["workspace"]["package"]["version"]
OTHER = "0.0.1" if V != "0.0.1" else "0.0.2"


def copy_tree(dst):
    rust = dst / "rust"
    (rust / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/check-publish-guard.py", rust / "scripts")
    shutil.copy(ROOT / "Cargo.toml", rust)
    for manifest in ROOT.glob("crates/*/Cargo.toml"):
        (rust / manifest.parent.relative_to(ROOT)).mkdir(parents=True)
        shutil.copy(manifest, rust / manifest.relative_to(ROOT))
    (dst / "wasm").mkdir()
    (dst / "wasm/package.json").write_text(f'{{"version": "{V}"}}\n')


def run(tree):
    r = subprocess.run([sys.executable, tree / "rust/scripts/check-publish-guard.py"],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def edit(path, pattern, repl):
    s = path.read_text()
    t, n = re.subn(pattern, repl, s, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"test-publish-guard: pattern {pattern!r} not found in {path}")
    path.write_text(t)


def crate(name, pattern, repl):
    return lambda t: edit(t / "rust/crates" / name / "Cargo.toml", pattern, repl)


def workspace(pattern, repl):
    return lambda t: edit(t / "rust/Cargo.toml", pattern, repl)


def append(name, text):
    def f(t):
        path = t / "rust/crates" / name / "Cargo.toml"
        path.write_text(path.read_text() + text)
    return f


def dep_line(name, dep, line):
    # Replace name's `dep.workspace = true` line with another form.
    return crate(name, rf"^{re.escape(dep)}\.workspace = true$", line)


def main():
    path_sys = 'path = "../manifold3d-sys"'
    cases = [
        # (name, mutation, expect_fail, expected message)
        ("publish line removed", crate("manifold3d-sys", r"^publish = false\n", ""), True, "must say `publish = false`"),
        ("publish = true", crate("manifold-csg", r"^publish = false$", "publish = true"), True, "must say `publish = false`"),
        ("publish = []", crate("manifold3d", r"^publish = false$", "publish = []"), True, "must say `publish = false`"),
        ("a crate's own version", crate("manifold-csg-sys", r"^version\.workspace = true$", f'version = "{V}"'), True, "version.workspace"),
        ("workspace off manifold's version", workspace(r'^version = "[^"]+"', f'version = "{OTHER}"'), True, "not manifold's"),
        ("pin not exact", workspace(r'(manifold3d-sys = \{.*version = ")=', r"\1"), True, "expected '="),
        ("pin to another version", workspace(r'(manifold3d = \{.*version = "=)[^"]+', rf"\g<1>{OTHER}"), True, "expected '="),
        ("pin written out in the crate", dep_line("manifold-csg-sys", "manifold3d-sys", f'manifold3d-sys = {{ {path_sys}, version = "={V}" }}'), True, "from the workspace"),
        ("bare string pin", dep_line("manifold-csg-sys", "manifold3d-sys", f'manifold3d-sys = "{V}"'), True, "expected '="),
        ("facade with no dependency", dep_line("manifold-csg-sys", "manifold3d-sys", ""), True, "0 times"),
        ("safe crate on the sys facade, via alias", dep_line("manifold3d", "manifold3d-sys", f'manifold3d-sys = {{ package = "manifold-csg-sys", path = "../manifold-csg-sys", version = "={V}" }}'), True, "must not depend on manifold-csg-sys"),
        ("pinned twice, via alias", dep_line("manifold-csg-sys", "manifold3d-sys", f'manifold3d-sys.workspace = true\nalias = {{ package = "manifold3d-sys", {path_sys}, version = "={V}" }}'), True, "2 times"),
        ("sys depends on safe", append("manifold3d-sys", f'\n[dev-dependencies]\nmanifold3d = {{ path = "../manifold3d", version = "={V}" }}\n'), True, "must not depend on manifold3d"),
        ("extra edge in a target table", append("manifold-csg", f"\n[target.'cfg(unix)'.dependencies]\nmanifold3d-sys.workspace = true\n"), True, "must not depend on manifold3d-sys"),
        ("links on a facade", crate("manifold-csg-sys", r"^(version\.workspace = true)$", r'\1\nlinks = "manifold"'), True, "may have `links`"),
        ("links removed from sys", crate("manifold3d-sys", r'^links = "manifold"\n', ""), True, "may have `links`"),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base"
        copy_tree(base)
        code, out = run(base)
        if code != 0:
            print(out)
            raise SystemExit("test-publish-guard: the unmodified tree must pass")

        failed = 0
        for i, (name, mutate, expect_fail, message) in enumerate(cases):
            tree = Path(tmp) / f"case{i}"
            shutil.copytree(base, tree)
            mutate(tree)
            code, out = run(tree)
            if expect_fail:
                # A crash exits non-zero too, and its traceback can quote the
                # expected text, so only a reported problem counts.
                good = code == 1 and "Traceback" not in out and any(
                    line.startswith("::error::") and message in line for line in out.splitlines()
                )
            else:
                good = code == 0
            print(f"test-publish-guard: {'ok' if good else 'FAILED'}: {name}")
            if not good:
                print(out)
                failed += 1
        if failed:
            raise SystemExit(f"test-publish-guard: {failed} case(s) failed")
        print(f"test-publish-guard: all {len(cases)} cases behaved")


if __name__ == "__main__":
    main()
