#!/usr/bin/env python3
"""Prove check-publish-guard.py catches what it is meant to, by mutation.

Copies the guard and every manifest into a temp tree, applies one change at a
time, and requires the guard's verdict and, for a failure, a message naming
the problem. The copy is first normalized to a passing state (`publish =
false` on each crate, plain versions, `=` pins for the facades and `~` for
the safe crate on the sys crate), and that normalized tree
must pass before any mutation, so a mutation cannot "pass" because the
tree was already broken.

    python3 scripts/test-publish-guard.py
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FACADES = {"manifold3d-sys": "manifold-csg-sys", "manifold-csg-sys": "manifold3d-sys",
           "manifold3d": "manifold-csg", "manifold-csg": "manifold3d"}


def copy_tree(dst):
    (dst / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/check-publish-guard.py", dst / "scripts")
    shutil.copy(ROOT / "Cargo.toml", dst)
    for manifest in ROOT.glob("crates/*/Cargo.toml"):
        (dst / manifest.parent.relative_to(ROOT)).mkdir(parents=True)
        shutil.copy(manifest, dst / manifest.relative_to(ROOT))


def run(tree):
    r = subprocess.run([sys.executable, tree / "scripts/check-publish-guard.py"],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def edit(path, pattern, repl):
    s = path.read_text()
    t, n = re.subn(pattern, repl, s, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"test-publish-guard: pattern {pattern!r} not found in {path}")
    path.write_text(t)


def dep_line(tree, crate):
    """The manifest and the version field of crate's dependency on another of the four."""
    path = tree / "crates" / crate / "Cargo.toml"
    for line in path.read_text().splitlines():
        m = re.match(r'(manifold[\w-]*) = \{.*version = "([^"]+)"', line)
        if m:
            return path, m.group(1), m.group(2)
    raise SystemExit(f"test-publish-guard: no internal dependency in {path}")


SYS_V, SAFE_V = "4.0.200", "0.5.9"


def normalize(tree, canon_sys, facade_sys, canon_safe, facade_safe):
    for crate in (canon_sys, facade_sys, canon_safe, facade_safe):
        path = tree / "crates" / crate / "Cargo.toml"
        if not re.search(r"^publish = false$", path.read_text(), flags=re.M):
            edit(path, r"^(name = .*)$", r"\1\npublish = false")
    for crate in (canon_sys, facade_sys):
        edit(tree / "crates" / crate / "Cargo.toml", r'^version = "[^"]+"', f'version = "{SYS_V}"')
    edit(tree / "Cargo.toml", r'^version = "[^"]+"', f'version = "{SAFE_V}"')
    for crate, req in ((facade_sys, f"={SYS_V}"), (canon_safe, f"~{SYS_V}"), (facade_safe, f"={SAFE_V}")):
        path, _, old = dep_line(tree, crate)
        edit(path, re.escape(f'version = "{old}"'), f'version = "{req}"')


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base"
        copy_tree(base)
        canon_sys, canon_safe = "manifold3d-sys", "manifold3d"
        facade_sys, facade_safe = FACADES[canon_sys], FACADES[canon_safe]
        normalize(base, canon_sys, facade_sys, canon_safe, facade_safe)
        code, out = run(base)
        if code != 0:
            print(out)
            raise SystemExit("test-publish-guard: the unmodified tree must pass")

        def set_req(t, crate, new):
            path, _, req = dep_line(t, crate)
            edit(path, re.escape(f'version = "{req}"'), f'version = "{new}"')

        def safe_req(new):
            return lambda t: set_req(t, canon_safe, new)

        def facade_line(new_line):
            # Replace the sys facade's dependency line with another form.
            def f(t):
                path = t / "crates" / facade_sys / "Cargo.toml"
                edit(path, rf"^{re.escape(canon_sys)} = \{{.*$", new_line)
            return f

        def safe_line(new_line):
            # Replace the canonical safe crate's dependency on sys.
            def f(t):
                path = t / "crates" / canon_safe / "Cargo.toml"
                edit(path, rf"^{re.escape(canon_sys)} = \{{.*$", new_line)
            return f

        def sys_on_safe(t):
            path = t / "crates" / canon_sys / "Cargo.toml"
            text = path.read_text()
            if "[dependencies]" not in text:
                text += "\n[dependencies]\n"
            path.write_text(text.replace("[dependencies]\n", f'[dependencies]\n{canon_safe} = "={SAFE_V}"\n', 1))

        def reversed_layout(t):
            # The facades take the code's place, consistently: links moves to
            # manifold-csg-sys and every edge points the other way. Only the
            # fixed layout rule can tell this from the real one.
            crates = t / "crates"
            edit(crates / canon_sys / "Cargo.toml", r'^links = "manifold"\n', "")
            edit(crates / facade_sys / "Cargo.toml", r"^(version = )", r'links = "manifold"\n\1')
            edit(crates / facade_sys / "Cargo.toml", rf"^{re.escape(canon_sys)} = \{{.*$", "")
            sys_path = crates / canon_sys / "Cargo.toml"
            text = sys_path.read_text()
            if "[dependencies]" not in text:
                text += "\n[dependencies]\n"
            sys_path.write_text(text.replace(
                "[dependencies]\n", f'[dependencies]\n{facade_sys} = {{ path = "../{facade_sys}", version = "={SYS_V}" }}\n', 1))
            edit(crates / canon_safe / "Cargo.toml", rf"^{re.escape(canon_sys)} = \{{.*$",
                 f'{facade_safe} = {{ path = "../{facade_safe}", version = "={SAFE_V}" }}')
            edit(crates / facade_safe / "Cargo.toml", rf"^{re.escape(canon_safe)} = \{{.*$",
                 f'{facade_sys} = {{ path = "../{facade_sys}", version = "~{SYS_V}" }}')

        def facade_version(crate, new):
            # Give a facade its own version, keeping its pin on the canonical.
            def f(t):
                edit(t / "crates" / crate / "Cargo.toml", r'^version(\.workspace = true| = "[^"]+")', f'version = "{new}"')
            return f

        def append(crate, text):
            def f(t):
                path = t / "crates" / crate / "Cargo.toml"
                path.write_text(path.read_text() + text)
            return f

        def inherited(crate, key, spec, table="dependencies", replace=False):
            # Declare `key` in [workspace.dependencies] and use it from
            # crate's `table` with `key.workspace = true`.
            def f(t):
                root = t / "Cargo.toml"
                text = root.read_text()
                if "[workspace.dependencies]\n" not in text:
                    text += "\n[workspace.dependencies]\n"
                root.write_text(text.replace("[workspace.dependencies]\n", f"[workspace.dependencies]\n{key} = {spec}\n", 1))
                path = t / "crates" / crate / "Cargo.toml"
                if replace:
                    edit(path, rf"^{re.escape(key)} = \{{.*$", f"{key}.workspace = true")
                else:
                    path.write_text(path.read_text() + f"\n[{table}]\n{key}.workspace = true\n")
            return f

        major, minor = SYS_V.split(".")[:2]
        cases = [
            # (name, mutation, expect_fail, expected message)
            ("publish line removed", lambda t: edit(t / "crates" / canon_sys / "Cargo.toml", r"^publish = false\n", ""), True, "must say `publish = false`"),
            ("publish = true", lambda t: edit(t / "crates" / facade_safe / "Cargo.toml", r"^publish = false$", "publish = true"), True, "must say `publish = false`"),
            ("publish = []", lambda t: edit(t / "crates" / canon_safe / "Cargo.toml", r"^publish = false$", "publish = []"), True, "must say `publish = false`"),
            ("layout reversed onto the facades", reversed_layout, True, "may have `links`"),
            ("links on the facade", lambda t: edit(t / "crates" / facade_sys / "Cargo.toml", r"^(version = )", r'links = "manifold"\n\1'), True, "may have `links`"),
            ("pre-release", lambda t: edit(t / "Cargo.toml", r'^version = "[^"]+"', f'version = "{SAFE_V}-alpha.0"'), True, "pre-release"),
            ("facade without =", lambda t: set_req(t, facade_sys, SYS_V), True, "does not match"),
            ("facade as a bare string", facade_line(f'{canon_sys} = "{SYS_V}"'), True, "does not match"),
            ("facade through an alias", facade_line(f'alias = {{ package = "{canon_sys}", path = "../{canon_sys}", version = "{SYS_V}" }}'), True, "does not match"),
            ("facade with no dependency", facade_line(""), True, "has no dependency"),
            ("safe on the sys facade, via alias", safe_line(f'{canon_sys} = {{ package = "{facade_sys}", path = "../{facade_sys}", version = "={SYS_V}" }}'), True, "expected only"),
            ("sys depends on safe", sys_on_safe, True, "must not depend"),
            ("safe on sys, =version", safe_req(f"={SYS_V}"), False, None),
            ("safe on sys, bare", safe_req(SYS_V), True, "does not match"),
            ("safe on sys, ~minor below it", safe_req(f"~{major}.{minor}"), True, "does not match"),
            ("safe on sys, wrong version", safe_req(f"~{major}.{minor}.1"), True, "does not match"),
            ("sys facade at its own version", facade_version(facade_sys, "4.0.201"), True, "differs from"),
            ("safe facade at its own version", facade_version(facade_safe, "0.5.10"), True, "differs from"),
            ("extra edge in a target table", append(facade_safe, f'\n[target.\'cfg(unix)\'.dependencies]\n{canon_sys} = {{ path = "../{canon_sys}", version = "={SYS_V}" }}\n'), True, "expected only"),
            ("extra edge in dev-dependencies", append(canon_sys, f'\n[dev-dependencies]\n{canon_safe} = {{ path = "../{canon_safe}", version = "={SAFE_V}" }}\n'), True, "must not depend"),
            ("facade pinned twice, via alias", facade_line(f'{canon_sys} = {{ path = "../{canon_sys}", version = "={SYS_V}" }}\nalias = {{ package = "{canon_sys}", path = "../{canon_sys}", version = "={SYS_V}" }}'), True, "2 times"),
            ("facade pin inherited from the workspace", inherited(facade_sys, canon_sys, f'{{ path = "crates/{canon_sys}", version = "={SYS_V}" }}', replace=True), False, None),
            ("wrong facade pin inherited from the workspace", inherited(facade_sys, canon_sys, f'{{ path = "crates/{canon_sys}", version = "{SYS_V}" }}', replace=True), True, "does not match"),
            ("extra edge inherited through an alias", inherited(canon_sys, "rogue", f'{{ package = "{canon_safe}", path = "crates/{canon_safe}", version = "={SAFE_V}" }}', table="dev-dependencies"), True, "must not depend"),
        ]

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
