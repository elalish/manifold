#!/usr/bin/env python3
"""Prove check-wasm-uu-builtins.py catches what it is for, on fake archives.

Builds a fake "ours" archive and fake compiler_builtins archives with clang
and llvm-ar for wasm32, then runs the check against each combination and
requires the exact exit status and the exact symbols named. Needs the same
LLVM as the wasm32-uu build: $WASM_CXX_SHIM_LLVM_BIN_DIR, else PATH.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECK = HERE / "check-wasm-uu-builtins.py"


def tool(name):
    # As build/wasm.rs finds llvm-ar: the LLVM bin dir if it has it, else PATH.
    d = os.environ.get("WASM_CXX_SHIM_LLVM_BIN_DIR")
    return str(Path(d) / name) if d and (Path(d) / name).exists() else name


def archive(tmp, name, source, suffix=".a"):
    c = tmp / f"{name}.c"
    c.write_text(source)
    obj = tmp / f"{name}.o"
    subprocess.run([tool("clang"), "--target=wasm32-unknown-unknown", "-O1", "-w", "-c", str(c),
                    "-o", str(obj)], check=True)
    a = tmp / f"lib{name}{suffix}"
    subprocess.run([tool("llvm-ar"), "rcs", str(a), str(obj)], check=True)
    return a


def weak(*names):
    return "".join(f"__attribute__((weak)) double {n}(double x) {{ return x; }}\n" for n in names)


def main():
    failures = 0
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        # Our C archive, shaped like runtime/libc.c: weak frexp (gated, as a
        # build on a toolchain without it leaves it in) and weak malloc (not
        # gated) over private Rust names, fprintf (not gated), and a
        # reference to nextafter, which counts as needed, never as a copy of
        # ours.
        ours = archive(tmp, "ours", (
            "double __manifold3d_sys_frexp(double);\n"
            "void *__manifold3d_sys_malloc(unsigned long);\n"
            "double nextafter(double, double);\n"
            "__attribute__((weak)) double frexp(double x) { return __manifold3d_sys_frexp(x); }\n"
            "__attribute__((weak)) void *malloc(unsigned long n) { return __manifold3d_sys_malloc(n); }\n"
            "double fprintf(double x) { return nextafter(x, 0); }\n"
        ))
        # Our rlib stand-in, where the private Rust names live. Its
        # references are rustc's business.
        rust = archive(tmp, "ours_rs", (
            "double remquo(double);\n"
            "double __manifold3d_sys_frexp(double x) { return remquo(x); }\n"
            "void *__manifold3d_sys_malloc(unsigned long n) { return 0; }\n"
        ), suffix=".rlib")
        # manifold. scalbn is gated, so ours whether or not this build has
        # it, and never needed from compiler_builtins. manifold's own fmin
        # is not a copy of ours, whatever compiler_builtins has.
        manifold = archive(tmp, "manifold", (
            "double scalbn(double); double fmod(double); double ilogb(double);\n"
            "double fmin(double x) { return x; }\n"
            "double manifold_fn(double x) { return scalbn(x) + fmod(x) + ilogb(x); }\n"
        ))
        gated = ["frexp", "scalbn"]
        cb_old = archive(tmp, "cb_old", weak("memcpy", "fmod"))
        cb_scalbn = archive(tmp, "cb_scalbn", weak("memcpy", "fmod", "fmin", "scalbn"))
        cb_frexp = archive(tmp, "cb_frexp", weak("memcpy", "fmod", "frexp"))
        cb_malloc = archive(tmp, "cb_malloc", weak("memcpy", "fmod", "malloc"))
        cb_fprintf = archive(tmp, "cb_fprintf", weak("memcpy", "fmod", "fprintf"))
        cb_ilogb = archive(tmp, "cb_ilogb", weak("memcpy", "fmod", "ilogb", "nextafter", "remquo"))
        cb_broken = archive(tmp, "cb_broken", weak("fmod"))

        cases = [
            # name, msrv, stable, exit, must mention, must not mention
            ("no overlap", cb_old, cb_old, 0,
             ["defines none of our", "Taken from compiler_builtins: fmod."],
             ["error:", "notice:", "scalbn"]),
            ("gated, stable only", cb_old, cb_scalbn, 0, ["notice: ", "`scalbn`"],
             ["error:", "`frexp`", "`malloc`"]),
            ("gated, at msrv", cb_scalbn, cb_scalbn, 1,
             ["error: ", "`scalbn` at MSRV", "BUILTINS_GATED entry"],
             ["notice:", "`frexp`", "`malloc`", "`fmin`"]),
            # The build defined frexp although stable has it: its #ifndef is missing.
            ("gated, but the build kept it", cb_old, cb_frexp, 1,
             ["error: ", "`frexp`, and our copy", "Gate it"],
             ["notice:", "`scalbn`", "`malloc`"]),
            ("not gated, stable replaced", cb_old, cb_malloc, 1,
             ["error: ", "`malloc`, and our copy", "Remove our malloc and free together"],
             ["notice:", "`frexp`", "`scalbn`"]),
            ("not gated C, stable replaced", cb_old, cb_fprintf, 1,
             ["error: ", "`fprintf`, and our copy in libours.a", "Gate it"],
             ["notice:", "`frexp`", "`malloc`", "`scalbn`"]),
            ("not gated, at msrv", cb_malloc, cb_malloc, 1,
             ["error: ", "`malloc` at MSRV", "Remove our malloc and free together"],
             ["notice:", "BUILTINS_GATED", "`scalbn`"]),
            ("link needs a stable-only builtin", cb_old, cb_ilogb, 1,
             ["error: the link needs `ilogb`", "error: the link needs `nextafter`"],
             ["notice:", "`fmod`", "`remquo`", "`scalbn`"]),
            ("link needs builtins the MSRV has", cb_ilogb, cb_ilogb, 0,
             ["Taken from compiler_builtins: fmod ilogb nextafter."],
             ["error:", "remquo"]),
            ("unreadable builtins", cb_broken, cb_ilogb, 2, ["does not define memcpy"], []),
        ]
        # The gate check, through --libc-c: compiling with the gate macros
        # must leave each gated definition out.
        defs = {"frexp": "double frexp(double x, int *e) { *e = 0; return x; }\n",
                "scalbn": "double scalbn(double x, int n) { return x + n; }\n"}
        def libc(name, frexp_part):
            f = tmp / f"libc_{name}.c"
            f.write_text(frexp_part + "#ifndef MANIFOLD3D_BUILTINS_HAS_scalbn\n" + defs["scalbn"]
                         + "#endif\n")
            return f
        gate_cases = [
            ("every gate holds its definition",
             libc("good", "#ifndef MANIFOLD3D_BUILTINS_HAS_frexp\n" + defs["frexp"] + "#endif\n"),
             0, ["defines none of our"], ["`frexp`", "`scalbn`"]),
            ("a gate only in a comment",
             libc("comment", "/* #ifndef MANIFOLD3D_BUILTINS_HAS_frexp */\n" + defs["frexp"]),
             1, ["still defines `frexp`"], ["`scalbn`"]),
            ("a gate around a prototype only",
             libc("proto", "#ifndef MANIFOLD3D_BUILTINS_HAS_frexp\ndouble frexp(double, int *);\n"
                           "#endif\n" + defs["frexp"]),
             1, ["still defines `frexp`"], ["`scalbn`"]),
            ("a definition compiled out entirely",
             libc("if0", "#if 0\n" + defs["frexp"] + "#endif\n"),
             1, ["does not define it"], ["`scalbn`"]),
        ]
        for name, libc_c, want_exit, want, unwanted in gate_cases:
            cases.append((name, cb_old, cb_old, want_exit, want, unwanted, ["--libc-c", str(libc_c)]))
        for name, msrv, stable, want_exit, want, unwanted, *extra in cases:
            env = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
            proc = subprocess.run(
                [sys.executable, str(CHECK), "--ours", str(ours), str(rust), "--manifold", str(manifold),
                 "--gated", *gated, "--builtins", f"msrv={msrv}", "--builtins", f"stable={stable}",
                 *(extra[0] if extra else [])],
                capture_output=True, text=True, env=env,
            )
            out = proc.stdout + proc.stderr
            bad = []
            if proc.returncode != want_exit:
                bad.append(f"exit {proc.returncode}, want {want_exit}")
            bad += [f"missing {w!r}" for w in want if w not in out]
            bad += [f"unexpected {u!r}" for u in unwanted if u in out]
            print(f"{'FAIL' if bad else 'ok'}: {name}" + (f": {'; '.join(bad)}\n{out}" if bad else ""))
            failures += bool(bad)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
