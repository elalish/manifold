#!/usr/bin/env python3
"""Compare the wasm32-uu link with what Rust's compiler_builtins defines.

On wasm32-unknown-unknown the sys crate supplies the C and C++ runtime pieces
manifold needs and Rust does not: the private exports in src/wasm_uu_rt.rs
and the objects in libmanifold_wasm_rt.a (wasm32-uu/runtime/, including the
weak C names in runtime/libc.c, and libcxx-extras.cpp).
Everything else manifold calls (acos, fmod, ...) comes from compiler_builtins,
which defines a growing part of libm on that target, as weak symbols.

The C names listed in BUILTINS_GATED (build/wasm.rs) are left out of the build
whenever the toolchain's compiler_builtins defines them. Ours and its are both
weak, and which of two weak definitions wins depends on link order. This check
reads, with llvm-nm, the symbols our built objects define,
the symbols our C archives and manifold's leave undefined, and what
compiler_builtins defines for two toolchains: the MSRV (`rust-version` in the
workspace Cargo.toml) and "stable", which is the toolchain rust-toolchain.toml
pins (the plain stable channel if there is no such file).

  error, exit 1  - compiling runtime/libc.c with every
                   MANIFOLD3D_BUILTINS_HAS_<name> macro still defines a
                   gated name, or compiling it without them does not.
                 - compiler_builtins defines one of our symbols at the MSRV,
                   so our copy is never needed: remove it.
                 - the stable build defines one of our symbols that
                   stable's compiler_builtins also defines, so ours
                   may replace it: it is not in BUILTINS_GATED, or its
                   #ifndef is missing. Gate it or remove it.
                 - manifold needs a symbol that only stable's
                   compiler_builtins defines, which is a wasm import on the
                   MSRV: add a gated copy (runtime/libc.c and
                   src/wasm_uu_rt.rs), or raise the MSRV.
  notice, exit 0 only stable defines a gated symbol. The build already uses
                 compiler_builtins' copy there. Ours can go once the MSRV
                 reaches it, and the first error above says so then.
  exit 2         the check could not run.

The symbol lists come from the objects and from BUILTINS_GATED, not from a
hand-kept list. Ours and manifold's come from the built sys crate (cargo is
asked for the paths, so build it for wasm32-unknown-unknown with stable first),
compiler_builtins' from the toolchain's sysroot. Files can be given instead:

    python3 scripts/check-wasm-uu-builtins.py
    python3 scripts/check-wasm-uu-builtins.py --print-msrv
    python3 scripts/check-wasm-uu-builtins.py --ours A.rlib B.a --manifold C.a \\
        --gated frexp scalbn --builtins msrv=X.rlib --builtins stable=Y.rlib

llvm-nm is taken from $LLVM_NM, else $WASM_CXX_SHIM_LLVM_BIN_DIR/llvm-nm if
it exists, else llvm-nm on PATH.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pins  # noqa: E402

TARGET = "wasm32-unknown-unknown"
# A symbol compiler_builtins has defined on this target for as long as the
# target has existed. If it is missing, llvm-nm read nothing useful, and an
# empty list must not pass as "no overlap".
ANCHOR = "memcpy"
# Names that must come from one allocator together, so they are never gated
# one at a time.
ALLOCATOR = {"malloc", "free"}


class CheckError(Exception):
    pass


def msrv():
    manifest = pins.ROOT / "Cargo.toml"
    data = tomllib.loads(manifest.read_text("utf-8"))
    version = data.get("workspace", {}).get("package", {}).get("rust-version")
    if not isinstance(version, str):
        raise CheckError(f"no workspace.package.rust-version in {manifest}")
    return version


def builtins_gated():
    """The names in BUILTINS_GATED in the sys crate's build/wasm.rs."""
    sys_dir, _ = pins.sys_crate()
    path = sys_dir / "build" / "wasm.rs"
    found = re.findall(r"BUILTINS_GATED: &\[&str\] = &\[([^\]]*)\];", path.read_text("utf-8"))
    if len(found) != 1:
        raise CheckError(f"expected one BUILTINS_GATED declaration in {path}, found {len(found)}")
    names = re.findall(r'"([^"]+)"', found[0])
    if not names:
        raise CheckError(f"BUILTINS_GATED in {path} is empty or unreadable")
    return set(names)


def llvm_tool(name):
    """An LLVM tool: the LLVM bin dir build/wasm.rs uses if it has it, else PATH."""
    d = os.environ.get("WASM_CXX_SHIM_LLVM_BIN_DIR")
    if d and (Path(d) / name).exists():
        return str(Path(d) / name)
    if found := shutil.which(name):
        return found
    raise CheckError(f"no {name}: set WASM_CXX_SHIM_LLVM_BIN_DIR")


def defined_names(obj):
    proc = subprocess.run([llvm_nm(), "--defined-only", "--extern-only", "--format=just-symbols",
                           str(obj)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise CheckError(f"llvm-nm failed on {obj}: {proc.stderr.strip()}")
    return set(proc.stdout.split())


def gate_problems(gated, path=None):
    """Compile runtime/libc.c for wasm32 with no MANIFOLD3D_BUILTINS_HAS_*
    macro and with all of them. Each gated name must be defined by the first
    and left out of the second, which is what the build relies on."""
    if path is None:
        sys_dir, _ = pins.sys_crate()
        path = sys_dir / "wasm32-uu" / "runtime" / "libc.c"
    with tempfile.TemporaryDirectory() as t:
        defined = {}
        for label, macros in (("plain", []), ("gated", [f"-DMANIFOLD3D_BUILTINS_HAS_{n}" for n in gated])):
            obj = Path(t) / f"{label}.o"
            proc = subprocess.run([llvm_tool("clang"), "--target=wasm32-unknown-unknown", "-std=c11",
                                   "-nostdlib", "-nostdlibinc", "-w", *macros, "-c", str(path),
                                   "-o", str(obj)], capture_output=True, text=True)
            if proc.returncode != 0:
                raise CheckError(f"clang failed on {path}: {proc.stderr.strip()[-2000:]}")
            defined[label] = defined_names(obj)
    problems = []
    for n in sorted(gated):
        if n not in defined["plain"]:
            problems.append(f"BUILTINS_GATED has `{n}`, but {path} does not define it")
        elif n in defined["gated"]:
            problems.append(f"{path} still defines `{n}` with MANIFOLD3D_BUILTINS_HAS_{n} set: "
                            f"put its definition inside #ifndef MANIFOLD3D_BUILTINS_HAS_{n}")
    return problems


def llvm_nm():
    if nm := os.environ.get("LLVM_NM"):
        return nm
    # The same lookup build/wasm.rs uses for llvm-ar, which ships in the
    # same package: the LLVM bin dir if it has the tool, else PATH.
    d = os.environ.get("WASM_CXX_SHIM_LLVM_BIN_DIR")
    if d and (Path(d) / "llvm-nm").exists():
        return str(Path(d) / "llvm-nm")
    if nm := shutil.which("llvm-nm"):
        return nm
    raise CheckError("no llvm-nm: set LLVM_NM or WASM_CXX_SHIM_LLVM_BIN_DIR")


def symbols(path):
    """({symbol: where}, {undefined symbols}) for the external symbols of `path`."""
    proc = subprocess.run(
        [llvm_nm(), "-A", "--extern-only", str(path)], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise CheckError(f"llvm-nm failed on {path}: {proc.stderr.strip()}")
    name = Path(path).name
    defined, undefined = {}, set()
    for line in proc.stdout.splitlines():
        # "<file>:<member>: [<addr>] <type> <name>", no address if undefined.
        head, _, rest = line.rpartition(": ")
        fields = rest.split()
        if len(fields) == 2 and fields[0] in ("U", "w", "v"):
            undefined.add(fields[1])
        elif len(fields) == 3:
            # An rlib's members are codegen units, whose names say nothing.
            # A C archive's are the source files.
            member = head.rpartition(":")[2] if head.startswith(f"{path}:") else ""
            where = name if name.endswith(".rlib") or not member else f"{name}({member})"
            defined.setdefault(fields[2], where)
    if not defined:
        raise CheckError(f"llvm-nm found no defined symbols in {path}")
    return defined, undefined


def builtins_rlib(toolchain):
    env = dict(os.environ, RUSTUP_AUTO_INSTALL="0")
    proc = subprocess.run(
        ["rustc", f"+{toolchain}", "--print", "sysroot"],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise CheckError(
            f"toolchain {toolchain} is not installed ({proc.stderr.strip()}). "
            f"rustup toolchain install {toolchain} --profile minimal --target {TARGET}"
        )
    lib = Path(proc.stdout.strip()) / "lib/rustlib" / TARGET / "lib"
    found = sorted(lib.glob("libcompiler_builtins-*.rlib"))
    if len(found) != 1:
        raise CheckError(
            f"expected one libcompiler_builtins-*.rlib in {lib}, found {len(found)}. "
            f"rustup target add --toolchain {toolchain} {TARGET}"
        )
    return found[0]


def rustc_version(toolchain):
    env = dict(os.environ, RUSTUP_AUTO_INSTALL="0")
    proc = subprocess.run(
        ["rustc", f"+{toolchain}", "--version"], capture_output=True, text=True, env=env
    )
    return proc.stdout.split()[1] if proc.returncode == 0 else toolchain


def stable_toolchain():
    """The newest toolchain the workspace builds with: rust-toolchain.toml's
    pinned channel, or the stable channel when there is none."""
    path = pins.ROOT / "rust-toolchain.toml"
    if not path.exists():
        return "stable"
    return tomllib.loads(path.read_text("utf-8"))["toolchain"]["channel"]


def built_objects():
    """([sys rlib, libmanifold_wasm_rt.a], [libmanifold.a, libmanifoldc.a]),
    as cargo reports them."""
    sys_dir, name = pins.sys_crate()
    manifest = tomllib.loads((sys_dir / "Cargo.toml").read_text("utf-8"))
    lib_name = manifest.get("lib", {}).get("name", name.replace("-", "_"))
    # With stable, whatever the default toolchain is: the replaced-copy
    # error compares these objects with stable's compiler_builtins, so a
    # build on an older toolchain, which rightly keeps a gated copy, would
    # read as a missing gate.
    proc = subprocess.run(
        ["cargo", f"+{stable_toolchain()}", "build", "--target", TARGET, "-p", name,
         "--locked", "--no-default-features", "--features", "unstable-wasm-uu",
         "--message-format=json"],
        capture_output=True,
        text=True,
        cwd=pins.ROOT,
        env=dict(os.environ, RUSTUP_AUTO_INSTALL="0"),
    )
    if proc.returncode != 0:
        raise CheckError(f"cargo build of {name} for {TARGET} failed:\n{proc.stderr[-2000:]}")
    rlibs, out_dirs, package = [], {}, None
    for line in proc.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("reason") == "compiler-artifact" and msg["target"]["name"] == lib_name \
                and "lib" in msg["target"]["kind"]:
            package = msg["package_id"]
            rlibs += [f for f in msg["filenames"] if f.endswith(".rlib")]
        elif msg.get("reason") == "build-script-executed":
            out_dirs[msg["package_id"]] = msg["out_dir"]
    if package is None or len(rlibs) != 1 or package not in out_dirs:
        raise CheckError(f"cargo did not report one {lib_name} rlib and its build script out_dir")
    out_dir = Path(out_dirs[package])
    found = {}
    for lib in ("libmanifold_wasm_rt.a", "libmanifold.a", "libmanifoldc.a"):
        hits = sorted(out_dir.rglob(lib))
        if len(hits) != 1:
            raise CheckError(f"expected one {lib} under {out_dir}, found {len(hits)}")
        found[lib] = hits[0]
    ours = [Path(rlibs[0]), found["libmanifold_wasm_rt.a"]]
    return ours, [found["libmanifold.a"], found["libmanifoldc.a"]]


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--print-msrv", action="store_true", help="print the MSRV and exit")
    ap.add_argument("--ours", nargs="+", type=Path,
                    help="our objects, instead of asking cargo")
    ap.add_argument("--manifold", nargs="+", type=Path, default=[],
                    help="manifold's archives, with --ours")
    ap.add_argument("--gated", nargs="*",
                    help="the BUILTINS_GATED names, instead of reading build/wasm.rs")
    ap.add_argument("--libc-c", type=Path,
                    help="with --gated, check that compiling this file with the gate macros "
                         "leaves those names out (otherwise skipped)")
    ap.add_argument("--builtins", action="append", default=[], metavar="LABEL=RLIB",
                    help="compiler_builtins for msrv or stable, instead of the toolchain's")
    args = ap.parse_args(argv[1:])
    annotate = os.environ.get("GITHUB_ACTIONS") == "true"

    try:
        floor = msrv()
        if args.print_msrv:
            print(floor)
            return 0
        overrides = dict(b.split("=", 1) for b in args.builtins)
        if set(overrides) - {"msrv", "stable"}:
            raise CheckError(f"--builtins labels are msrv and stable, got {sorted(overrides)}")
        cb, versions = {}, {}
        for label, toolchain in (("msrv", floor), ("stable", stable_toolchain())):
            if label in overrides:
                rlib = Path(overrides[label])
                versions[label] = rlib.name
            else:
                rlib = builtins_rlib(toolchain)
                versions[label] = rustc_version(toolchain)
            cb[label] = set(symbols(rlib)[0])
            if ANCHOR not in cb[label]:
                raise CheckError(f"{rlib} does not define {ANCHOR}, so it was not read correctly")
        gate_issues = []
        if args.gated is not None:
            gated = set(args.gated)
            if args.libc_c is not None:
                gate_issues = gate_problems(gated, args.libc_c)
        else:
            gated = builtins_gated()
            gate_issues = gate_problems(gated)
        ours_files, manifold_files = (args.ours, args.manifold) if args.ours else built_objects()
        ours, everything, wanted = {}, set(), set()
        for path in ours_files + manifold_files:
            defined, undefined = symbols(path)
            everything |= set(defined)
            if path in ours_files:
                for sym, where in defined.items():
                    ours.setdefault(sym, where)
            # Rust's own references are rustc's business, and resolve
            # against whatever toolchain builds them.
            if not path.name.endswith(".rlib"):
                wanted |= undefined
    except CheckError as e:
        print(f"check-wasm-uu-builtins: {e}", file=sys.stderr)
        return 2

    def report(kind, msg):
        print(f"::{kind}::{msg}" if annotate else f"{kind}: {msg}")

    # What the build actually defined, before adding the gated names
    # it may have left out.
    built = set(ours)
    # A gated symbol is ours whether or not this build left it out.
    for sym in gated:
        ours.setdefault(sym, "runtime/libc.c")
    wanted -= everything | gated
    redundant = sorted(s for s in ours if s in cb["msrv"])
    # The objects are built with stable (as in CI), so any of them that
    # stable's compiler_builtins also defines replaces it: an ungated
    # copy, or a gated one whose #ifndef is missing.
    replaced = sorted(s for s in built if s in cb["stable"] and s not in cb["msrv"])
    too_new = sorted(s for s in wanted if s in cb["stable"] and s not in cb["msrv"])
    coming = sorted(s for s in gated - built if s in cb["stable"] and s not in cb["msrv"])
    allocator_fix = ("Do not gate or remove one allocator name alone: a free from "
                     "compiler_builtins must never see a block from our malloc. Remove our malloc "
                     "and free together.")
    for issue in gate_issues:
        report("error", issue)
    for sym in redundant:
        if sym in ALLOCATOR:
            report("error", f"compiler_builtins defines `{sym}` at MSRV {versions['msrv']}, and "
                   f"our copy in {ours[sym]} may replace it. {allocator_fix}")
        elif sym in gated:
            report("error", f"compiler_builtins defines `{sym}` at MSRV {versions['msrv']}, so "
                   f"the build leaves our copy in {ours[sym]} out on every supported toolchain. "
                   f"Remove it and its BUILTINS_GATED entry.")
        else:
            report("error", f"compiler_builtins defines `{sym}` at MSRV {versions['msrv']}, and "
                   f"our copy in {ours[sym]} may replace it. Remove ours.")
    for sym in replaced:
        if sym in ALLOCATOR:
            fix = allocator_fix
        else:
            fix = "Gate it (BUILTINS_GATED and its #ifndef) or remove it."
        report("error", f"stable {versions['stable']} compiler_builtins defines `{sym}`, and our "
               f"copy in {ours[sym]} may replace it. {fix}")
    for sym in too_new:
        report("error", f"the link needs `{sym}`, which stable {versions['stable']} "
               f"compiler_builtins defines but MSRV {versions['msrv']} does not, so it is a "
               f"wasm import on the MSRV. Add a gated copy (runtime/libc.c) or raise the MSRV.")
    for sym in coming:
        report("notice", f"stable {versions['stable']} compiler_builtins defines `{sym}`, MSRV "
               f"{versions['msrv']} does not. Builds on stable already use its copy. Ours in "
               f"{ours[sym]} can go once the MSRV reaches the first release that has it (at "
               f"most {versions['stable']}).")
    if not redundant and not replaced and not coming:
        print(f"compiler_builtins defines none of our wasm32-uu symbols "
              f"(MSRV {versions['msrv']}, stable {versions['stable']}).")
    used = sorted(wanted & cb["msrv"])
    print(f"Taken from compiler_builtins: {' '.join(used) or 'nothing'}.")
    return 1 if gate_issues or redundant or replaced or too_new else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
