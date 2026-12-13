use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

// ── wasm32-unknown-unknown build path ────────────────────────────────────
//
// Bare wasm, with no WASI and no Emscripten. Targets the wasm-bindgen Rust
// web ecosystem, and any consumer that loads a plain .wasm.
//
// That target has no libc, libc++ or libc++abi. This crate fills the gap
// itself:
//   - wasm32-uu/libc-include/  the C headers manifold and libc++ compile
//                              against (trimmed from musl)
//   - wasm32-uu/include/       our __config_site, <mutex> and <memory>
//                              overrides for libc++'s headers
//   - wasm32-uu/runtime/ and   the libc++ ABI glue, the stdio stubs and
//     libcxx-extras.cpp        libc.c (the weak C names), built into
//                              libmanifold_wasm_rt.a below
//   - src/wasm_uu_rt.rs        the private bodies behind libc.c: the
//                              allocator over std::alloc, abort, and the
//                              four libm functions Rust lacks
// Rust's compiler_builtins supplies the rest: memcpy and the other mem
// functions, strlen, and the rest of the libm manifold calls.
//
// manifold itself is the same source tree as the host build, configured with
// wasm32-uu/toolchain.cmake, -fno-exceptions -fno-rtti, MANIFOLD_PAR=OFF
// and MANIFOLD_NO_IOSTREAM=ON.

/// The C names in `wasm32-uu/runtime/libc.c` that Rust's
/// `compiler_builtins` may define too. Each wrapper there is behind
/// `#ifndef MANIFOLD3D_BUILTINS_HAS_<name>`, and the runtime compile
/// defines that macro for each name the target's `compiler_builtins`
/// already has (see [`builtins_symbols`]), so we never define a symbol
/// twice (unless that rlib cannot be read, which warns).
const BUILTINS_GATED: &[&str] = &["frexp", "nextafter", "remquo", "scalbn"];

/// Diagnostic context populated up-front in `build_wasm_unknown_unknown()`,
/// passed to `bail_with_diagnostics()` so cmake/clang failures emit the
/// resolved toolchain paths the user actually needs to debug.
struct BuildContext {
    clangpp: PathBuf,
    libcxx_headers: PathBuf,
    /// Bin dirs the LLVM probe actually checked, in the order they were tried.
    /// Surfaces the discovery ladder without making the user re-derive it.
    llvm_candidates: Vec<PathBuf>,
}

/// Print a diagnostic dump and panic. Called from each cmake/clang
/// failure site in the wasm32-uu path.
///
/// We don't capture cmake's stdout/stderr (they stream live), so this
/// dump comes *after* whatever cmake/make printed. It adds context the
/// user can't see otherwise: what build.rs resolved as the LLVM
/// toolchain, the env vars that influence it, and tails of cmake's own
/// configure-time logs.
fn bail_with_diagnostics(ctx: &BuildContext, stage: &str, build_dir: &Path) -> ! {
    eprintln!("\n=== manifold3d-sys: wasm32-unknown-unknown build failed ({stage}) ===");
    eprintln!("clang++:        {}", ctx.clangpp.display());
    eprintln!("libc++ headers: {}", ctx.libcxx_headers.display());
    eprintln!("build dir:      {}", build_dir.display());
    eprintln!("LLVM candidates probed (in order):");
    for c in &ctx.llvm_candidates {
        eprintln!("  {}", c.display());
    }
    eprintln!("environment:");
    for k in [
        "WASM_CXX_SHIM_LLVM_BIN_DIR",
        "WASM_CXX_SHIM_LIBCXX_HEADERS",
        "CC",
        "CXX",
        "CFLAGS",
        "CXXFLAGS",
        "LDFLAGS",
        "RUSTFLAGS",
    ] {
        let v = env::var(k).unwrap_or_else(|_| "<unset>".into());
        eprintln!("  {k}={v}");
    }
    // cmake's own diagnostic logs — most useful for configure-time
    // failures (try-compile, missing tools). For build-time compile
    // errors the relevant output already streamed live above; these
    // will simply be absent or stale.
    for log in ["CMakeFiles/CMakeError.log", "CMakeFiles/CMakeOutput.log"] {
        let p = build_dir.join(log);
        if let Ok(contents) = std::fs::read_to_string(&p) {
            let lines: Vec<&str> = contents.lines().collect();
            let start = lines.len().saturating_sub(200);
            eprintln!(
                "\n--- {} (last 200 lines) ---\n{}",
                p.display(),
                lines[start..].join("\n")
            );
        }
    }
    eprintln!(
        "\nFor a full bug report, run:\n  \
         bash crates/manifold3d-sys/wasm32-uu/diagnose.sh > bugreport.txt 2>&1\n\
         and attach bugreport.txt to the issue.\n"
    );
    panic!("wasm32-unknown-unknown build failed at stage: {stage}");
}

/// Locate an LLVM install with wasm32 support, returning
/// (clang++ path, libc++ headers dir, candidates probed in order).
///
/// The candidates list is returned alongside the resolved paths so that
/// `bail_with_diagnostics()` can show what the probe ladder considered
/// even on a successful resolve (which still might be wrong — e.g. an
/// LLVM that's too old, or a libc++ that doesn't actually match).
///
/// Order:
///   1. `WASM_CXX_SHIM_LLVM_BIN_DIR` env var (explicit override)
///   2. Common per-platform locations:
///        - macOS: /opt/homebrew/opt/llvm[@N]/bin
///        - Linux Debian-family: /usr/lib/llvm-N/bin
///   3. PATH lookup (Apple's stock clang lacks libc++ headers, so this is
///      a last resort)
///
/// `WASM_CXX_SHIM_LIBCXX_HEADERS` overrides the libc++ header path, for
/// cases where the user wants a non-default libc++. When it is set, the
/// ladder above is skipped and `clang++` (or `clang`) comes from PATH.
fn find_llvm() -> (PathBuf, PathBuf, Vec<PathBuf>) {
    let candidates = candidate_llvm_bin_dirs();

    if let Ok(headers) = env::var("WASM_CXX_SHIM_LIBCXX_HEADERS") {
        let headers = PathBuf::from(headers);
        let clangpp = which("clang++")
            .or_else(|| which("clang"))
            .expect("clang++/clang not found on PATH");
        warn_if_system_libcxx(&headers);
        return (clangpp, headers, candidates);
    }

    for bin_dir in &candidates {
        let clangpp = bin_dir.join("clang++");
        if !clangpp.exists() {
            continue;
        }
        let llvm_root = bin_dir.parent().unwrap();
        // LLVM ships libc++ headers either at <root>/include/c++/v1 or
        // <root>/lib/c++/v1, depending on layout. Try both.
        for rel in ["include/c++/v1", "lib/c++/v1"] {
            let headers = llvm_root.join(rel);
            if headers.join("vector").exists() {
                warn_if_system_libcxx(&headers);
                return (clangpp, headers, candidates);
            }
        }
    }

    panic!(
        "Could not find an LLVM install with libc++ headers and wasm32 support.\n\
         Tried: {candidates:?}\n\
         Install via:\n\
         \x20  - macOS:  brew install llvm  (then add to PATH per brew's instructions)\n\
         \x20  - Debian: apt install clang-20 llvm-20 libc++-20-dev (libc++ 20.1.8 or later,\n\
         \x20    from apt.llvm.org on Ubuntu 24.04, whose own libc++-20 is 20.1.2)\n\
         Or set WASM_CXX_SHIM_LLVM_BIN_DIR to the directory containing clang++\n\
         (and ensure ../include/c++/v1 contains libc++ headers)."
    );
}

/// Warn if `headers` (after symlink resolution) lives under a system
/// include path. On Debian-family distros, `/usr/lib/llvm-N/include/c++/v1`
/// is sometimes a symlink to `/usr/include/c++/v1` — meaning even though
/// we pass a versioned LLVM path to `-isystem`, clang ends up reading the
/// system libc++. That's the failure mode we hit when the system libc++
/// is newer (or older) than what our vendored `__config_site` covers.
///
/// We warn rather than reject because the symlink layout sometimes works
/// fine; only flag it so the user can correlate the warning with a build
/// failure and override via `WASM_CXX_SHIM_LIBCXX_HEADERS`.
fn warn_if_system_libcxx(headers: &Path) {
    let canonical = std::fs::canonicalize(headers).unwrap_or_else(|_| headers.to_path_buf());
    if canonical.starts_with("/usr/include/") || canonical.starts_with("/usr/local/include/") {
        println!(
            "cargo:warning=manifold3d-sys: libc++ headers at {} resolve to a system path \
             ({}). System libc++ may be incompatible with our vendored __config_site; \
             if the build fails with _LIBCPP_* config errors, set \
             WASM_CXX_SHIM_LIBCXX_HEADERS to a non-symlinked LLVM-versioned path.",
            headers.display(),
            canonical.display()
        );
    }
}

fn candidate_llvm_bin_dirs() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(d) = env::var("WASM_CXX_SHIM_LLVM_BIN_DIR") {
        out.push(PathBuf::from(d));
    }
    // Newest first; first match wins. diagnose.sh walks the same list.
    for v in [22, 21, 20, 19, 18] {
        // macOS Homebrew (Apple Silicon and Intel)
        out.push(PathBuf::from(format!("/opt/homebrew/opt/llvm@{v}/bin")));
        out.push(PathBuf::from(format!("/usr/local/opt/llvm@{v}/bin")));
        // Debian-family
        out.push(PathBuf::from(format!("/usr/lib/llvm-{v}/bin")));
    }
    // Unversioned brew paths
    out.push(PathBuf::from("/opt/homebrew/opt/llvm/bin"));
    out.push(PathBuf::from("/usr/local/opt/llvm/bin"));
    // Last-resort PATH lookup. (Nested-if rather than let-chain so we
    // stay compatible with our 1.85 MSRV; let-chains landed in 1.88.)
    #[allow(clippy::collapsible_if)]
    if let Some(p) = which("clang++") {
        if let Some(parent) = p.parent() {
            out.push(parent.to_path_buf());
        }
    }
    out
}

fn which(name: &str) -> Option<PathBuf> {
    let output = Command::new(if cfg!(target_os = "windows") {
        "where"
    } else {
        "which"
    })
    .arg(name)
    .output()
    .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8(output.stdout).ok()?;
    Some(PathBuf::from(path.lines().next()?.trim()))
}

pub fn build_wasm_unknown_unknown() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=wasm32-uu");

    // wasm32-unknown-unknown support is provisional: the build path stubs
    // parts of libc++ (see wasm32-uu/), ships without an
    // exception runtime (implicit STL throws abort), disables OBJ I/O, and
    // depends on a precise LLVM toolchain. Require an explicit feature flag
    // so this is acknowledged at the consumer's Cargo.toml.
    if env::var("CARGO_FEATURE_UNSTABLE_WASM_UU").is_err() {
        panic!(
            "Building manifold3d-sys for wasm32-unknown-unknown requires \
             the `unstable-wasm-uu` cargo feature. Add it to your dependency:\n\
             \n    \
             manifold3d = {{ version = \"...\", features = [\"unstable-wasm-uu\"] }}\n\
             \n\
             See the README's \"Browser without Emscripten\" section for the \
             constraints (no exceptions, no OBJ I/O, requires LLVM 20+)."
        );
    }
    // manifold is built against libc++ without threads here, so its locks
    // are no-ops. That is only sound while no second thread can exist, and the
    // atomics feature (shared memory, Web Workers) would make the Sync impls
    // on Manifold and CrossSection a data race.
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    if features.split(',').any(|f| f == "atomics") {
        panic!(
            "manifold3d-sys does not support wasm32-unknown-unknown with the \
             `atomics` target feature. This build of manifold is single-threaded, \
             and its locks are no-ops."
        );
    }
    println!(
        "cargo:warning=manifold3d-sys: wasm32-unknown-unknown support is \
         provisional. It has no exception runtime, and OBJ I/O is disabled. See README for details."
    );
    // Env vars that influence toolchain selection. Without these,
    // Cargo treats them as untracked and may skip rerunning build.rs
    // when the user changes their LLVM install pointer.
    println!("cargo:rerun-if-env-changed=WASM_CXX_SHIM_LLVM_BIN_DIR");
    println!("cargo:rerun-if-env-changed=WASM_CXX_SHIM_LIBCXX_HEADERS");

    let wasm_dir = crate::source::manifest_dir().join("wasm32-uu");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // ---- Toolchain sanity check ----------------------------------------
    //
    // Resolve LLVM up front (instead of probing for stock `clang`, which on
    // macOS is Apple's clang and lacks libc++ headers in the layout we
    // need). find_llvm() panics with a focused install hint if the lookup
    // fails, so the user sees the right error before any cmake work
    // starts.
    if Command::new("cmake").arg("--version").output().is_err() {
        panic!(
            "Building for wasm32-unknown-unknown requires cmake on PATH. \
             Install via `brew install cmake` or your distro's package manager."
        );
    }
    let (clangpp, libcxx_headers, llvm_candidates) = find_llvm();

    // Diagnostic context for cmake/clang failures. Populated before any
    // cmake invocation so bail_with_diagnostics can report what build.rs
    // actually resolved (vs. what cmake might have re-discovered).
    let ctx = BuildContext {
        clangpp: clangpp.clone(),
        libcxx_headers: libcxx_headers.clone(),
        llvm_candidates,
    };

    // Warn loudly if the user has the `parallel` feature on for this
    // target (it's a no-op — wasm32-unknown-unknown has no threads — but
    // a silent downgrade is worse than a noisy one). Mirrors the
    // emscripten path's behavior.
    if env::var("CARGO_FEATURE_PARALLEL").is_ok() {
        println!(
            "cargo:warning=manifold3d-sys: 'parallel' feature is not supported on \
             wasm32-unknown-unknown; building without TBB. Disable default-features \
             or the 'parallel' feature to silence this warning."
        );
    }

    // ---- Stage 1: locate manifold ---------------------------------------
    //
    // The same source tree the host build picks (build/source.rs). Cargo
    // gives each target its own OUT_DIR, so the two never share a cmake
    // cache.
    let manifold_src = crate::source::locate();
    crate::source::track(&manifold_src);
    crate::source::emit_version(&manifold_src);
    let manifold_build = out_dir.join("manifold-build-wasm32-uu");
    crate::source::clear_stale_build(&out_dir, &manifold_src, &manifold_build);

    // ---- Stage 2: configure + build manifold ----------------------------
    //
    // The include chain, highest priority first:
    //   wasm32-uu/include      our __config_site, <mutex> and <memory>
    //                          overrides, which must shadow libc++'s
    //   <llvm>/include/c++/v1  libc++'s headers
    //   wasm32-uu/libc-include the C headers (trimmed from musl)
    // -nostdlibinc drops the host's system include dirs but keeps clang's
    // resource dir, for <stddef.h> and friends.
    let inc = wasm_dir.join("include");
    let libc_inc = wasm_dir.join("libc-include");
    // Paths go to cmake as include directories, and to clang as separate
    // arguments, never inside a flags string, so a path with a space in it
    // stays one argument.
    let c_flags = ["-nostdlib", "-nostdlibinc"];
    let cxx_flags = [
        "-fno-exceptions",
        "-fno-rtti",
        "-nostdlib",
        "-nostdinc++",
        "-nostdlibinc",
    ];
    let c_includes = [&libc_inc];
    let cxx_includes = [&inc, &libcxx_headers, &libc_inc];
    let clang = sibling_tool(&clangpp, "clang");
    let llvm_ar = sibling_tool(&clangpp, "llvm-ar");
    let llvm_ranlib = sibling_tool(&clangpp, "llvm-ranlib");

    let status = Command::new("cmake")
        .args([
            "-S",
            manifold_src.to_str().unwrap(),
            "-B",
            manifold_build.to_str().unwrap(),
            &format!(
                "-DCMAKE_TOOLCHAIN_FILE={}",
                wasm_dir.join("toolchain.cmake").display()
            ),
            &format!("-DCMAKE_C_COMPILER={}", clang.display()),
            &format!("-DCMAKE_CXX_COMPILER={}", clangpp.display()),
            &format!("-DCMAKE_AR={}", llvm_ar.display()),
            &format!("-DCMAKE_RANLIB={}", llvm_ranlib.display()),
            &format!("-DCMAKE_C_FLAGS={}", c_flags.join(" ")),
            &format!("-DCMAKE_CXX_FLAGS={}", cxx_flags.join(" ")),
            &format!(
                "-DCMAKE_C_STANDARD_INCLUDE_DIRECTORIES={}",
                cmake_list(&c_includes)
            ),
            &format!(
                "-DCMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES={}",
                cmake_list(&cxx_includes)
            ),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DMANIFOLD_CBIND=ON",
            "-DMANIFOLD_TEST=OFF",
            "-DMANIFOLD_PYBIND=OFF",
            "-DMANIFOLD_JSBIND=OFF",
            "-DMANIFOLD_PAR=OFF",
            "-DMANIFOLD_DEBUG=OFF",
            "-DMANIFOLD_NO_IOSTREAM=ON",
        ])
        .args(crate::cmake_launcher_args())
        .status()
        .expect("failed to run cmake configure for manifold (wasm32-uu)");
    if !status.success() {
        bail_with_diagnostics(&ctx, "manifold cmake configure", &manifold_build);
    }

    let status = Command::new("cmake")
        .args([
            "--build",
            manifold_build.to_str().unwrap(),
            "--config",
            "Release",
            "--target",
            "manifoldc",
        ])
        .args(super::cmake_parallel_args())
        .status()
        .expect("failed to run cmake build for manifold (wasm32-uu)");
    if !status.success() {
        bail_with_diagnostics(&ctx, "manifold cmake build", &manifold_build);
    }

    // ---- Stage 3: the C/C++ runtime -------------------------------------
    //
    // runtime/ holds the libc++ ABI glue (operator new/delete, __cxa_*,
    // __next_prime, __libcpp_verbose_abort) and the stdio stubs, and
    // libcxx-extras.cpp the libc++ source-file pieces (shared_ptr
    // internals, pmr), and runtime/libc.c the weak C names over the
    // allocator, abort and libm functions in src/wasm_uu_rt.rs. Everything
    // else comes from Rust's compiler_builtins.
    let llvm_nm = sibling_tool(&clangpp, "llvm-nm");
    let builtins = builtins_or_warn(&llvm_nm);
    let has_builtin: Vec<String> = BUILTINS_GATED
        .iter()
        .filter(|n| builtins.as_ref().is_some_and(|b| b.contains(**n)))
        .map(|n| format!("-DMANIFOLD3D_BUILTINS_HAS_{n}"))
        .collect();
    let rt_dir = out_dir.join("wasm32-uu-rt");
    let _ = std::fs::remove_dir_all(&rt_dir);
    std::fs::create_dir_all(&rt_dir).unwrap();
    let mut sources: Vec<PathBuf> = std::fs::read_dir(wasm_dir.join("runtime"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "c" || e == "cpp"))
        .collect();
    sources.push(wasm_dir.join("libcxx-extras.cpp"));
    sources.sort();
    let mut objects = Vec::new();
    for src in &sources {
        let is_c = src.extension().is_some_and(|e| e == "c");
        let obj = rt_dir.join(format!("{}.o", src.file_name().unwrap().to_string_lossy()));
        let mut cmd = Command::new(if is_c { &clang } else { &clangpp });
        cmd.args(["--target=wasm32-unknown-unknown", "-Os"]);
        let (std, flags, includes): (_, &[&str], &[&PathBuf]) = if is_c {
            ("-std=c11", &c_flags, &c_includes)
        } else {
            ("-std=c++17", &cxx_flags, &cxx_includes)
        };
        cmd.arg(std).args(flags).args(&has_builtin);
        for dir in includes {
            cmd.arg("-isystem").arg(dir);
        }
        let status = cmd
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap_or_else(|e| panic!("failed to run clang on {}: {e}", src.display()));
        if !status.success() {
            bail_with_diagnostics(&ctx, "runtime compile", &rt_dir);
        }
        objects.push(obj);
    }
    let rt_a = out_dir.join("libmanifold_wasm_rt.a");
    let _ = std::fs::remove_file(&rt_a);
    let status = Command::new(&llvm_ar)
        .arg("rcs")
        .arg(&rt_a)
        .args(&objects)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", llvm_ar.display()));
    if !status.success() {
        bail_with_diagnostics(&ctx, "runtime llvm-ar", &out_dir);
    }

    if let Some(builtins) = &builtins {
        warn_on_builtins_overlap(&llvm_nm, &rt_a, builtins);
    }

    // ---- Stage 4: emit cargo metadata -----------------------------------
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    for libname in ["manifoldc", "manifold"] {
        let dir = crate::find_lib_recursive(&manifold_build, libname).unwrap_or_else(|| {
            panic!(
                "could not find lib{libname}.a under {}",
                manifold_build.display()
            )
        });
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    println!("cargo:rustc-link-lib=static=manifoldc");
    println!("cargo:rustc-link-lib=static=manifold");
    println!("cargo:rustc-link-lib=static=manifold_wasm_rt");
}

/// The symbols the target's `compiler_builtins` defines, or `None` (after
/// a cargo warning) if they cannot be listed.
///
/// On this target `compiler_builtins` defines much of libm as weak
/// symbols, and each release adds more. Our C wrappers are weak too, and
/// which of two weak definitions wins depends on link order, so we must
/// not define a name it has. The runtime compile leaves out the wrapper
/// for each name in [`BUILTINS_GATED`] found here.
///
/// The sysroot is the one `$RUSTC` reports with the target's rustflags,
/// so a `--sysroot` there counts. If the rlib or `llvm-nm` cannot be found
/// (for example under `-Zbuild-std`, where the sysroot holds no
/// `compiler_builtins` for the target), keep all our definitions and warn.
fn builtins_or_warn(llvm_nm: &Path) -> Option<std::collections::HashSet<String>> {
    println!("cargo:rerun-if-env-changed=RUSTC");
    match builtins_symbols(llvm_nm) {
        Ok(syms) => Some(syms),
        Err(e) => {
            println!(
                "cargo:warning=manifold3d-sys: could not list the symbols Rust's \
                 compiler_builtins defines ({e}). Keeping our own {BUILTINS_GATED:?}, \
                 which may replace copies compiler_builtins has."
            );
            None
        }
    }
}

/// Warn if the runtime archive defines anything `compiler_builtins` also
/// defines. The gated names are already left out, and nothing else there
/// is expected to overlap.
fn warn_on_builtins_overlap(
    llvm_nm: &Path,
    rt_a: &Path,
    builtins: &std::collections::HashSet<String>,
) {
    match defined_symbols(llvm_nm, rt_a) {
        Ok(ours) => {
            let mut both: Vec<_> = ours.intersection(builtins).collect();
            both.sort();
            if !both.is_empty() {
                println!(
                    "cargo:warning=manifold3d-sys: {} defines {both:?}, which Rust's \
                     compiler_builtins also defines. Which copy the link keeps can \
                     depend on link order. Please report this as a manifold3d-sys bug.",
                    rt_a.display()
                );
            }
        }
        Err(e) => println!("cargo:warning=manifold3d-sys: {e}"),
    }
}

/// The external symbols the target's `compiler_builtins` rlib defines.
fn builtins_symbols(llvm_nm: &Path) -> Result<std::collections::HashSet<String>, String> {
    let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let target = env::var("TARGET").map_err(|e| format!("TARGET: {e}"))?;
    // The target's rustflags go along, so a `--sysroot` in RUSTFLAGS (or
    // in cargo config) picks the sysroot the link will really use.
    let rustflags = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    // `--target` too, so a target-only flag (`-Ctarget-cpu=mvp`) is not
    // read against the host.
    let out = Command::new(&rustc)
        .args(["--target", &target])
        .args(rustflags.split('\x1f').filter(|f| !f.is_empty()))
        .args(["--print", "sysroot"])
        .output()
        .map_err(|e| format!("running {rustc} --print sysroot: {e}"))?;
    if !out.status.success() {
        return Err(format!("{rustc} --print sysroot failed"));
    }
    let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let lib_dir = Path::new(&sysroot)
        .join("lib/rustlib")
        .join(&target)
        .join("lib");
    let rlibs: Vec<PathBuf> = std::fs::read_dir(&lib_dir)
        .map_err(|e| format!("reading {}: {e}", lib_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("libcompiler_builtins-") && n.ends_with(".rlib"))
        })
        .collect();
    let [rlib] = rlibs.as_slice() else {
        return Err(format!(
            "expected one libcompiler_builtins-*.rlib in {}, found {}",
            lib_dir.display(),
            rlibs.len()
        ));
    };
    println!("cargo:rerun-if-changed={}", rlib.display());
    let syms = defined_symbols(llvm_nm, rlib)?;
    // Every compiler_builtins defines memcpy on this target. Without it,
    // llvm-nm read nothing useful, and an empty list must not pass.
    if !syms.contains("memcpy") {
        return Err(format!("{} lists no memcpy", rlib.display()));
    }
    Ok(syms)
}

/// The external symbols an archive defines, from `llvm-nm`.
fn defined_symbols(
    llvm_nm: &Path,
    archive: &Path,
) -> Result<std::collections::HashSet<String>, String> {
    let out = Command::new(llvm_nm)
        .args(["--defined-only", "--extern-only", "--format=just-symbols"])
        .arg(archive)
        .output()
        .map_err(|e| format!("running {}: {e}", llvm_nm.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{} failed on {}",
            llvm_nm.display(),
            archive.display()
        ));
    }
    // Archive member headers ("name.o:") and blank lines are not symbols.
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.ends_with(':'))
        .map(String::from)
        .collect())
}

/// Join paths into a cmake list (`;`-separated), escaping each `;` in a
/// path as `\;` so cmake does not split it. Backslashes stay as they are:
/// cmake keeps them in list items, and Windows paths use them.
fn cmake_list(paths: &[&PathBuf]) -> String {
    paths
        .iter()
        .map(|p| p.display().to_string().replace(';', "\\;"))
        .collect::<Vec<_>>()
        .join(";")
}

/// A tool from the same LLVM bin dir as `clangpp`, falling back to PATH.
fn sibling_tool(clangpp: &Path, name: &str) -> PathBuf {
    clangpp
        .parent()
        .map(|d| d.join(name))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(name))
}
