#[path = "build/build.rs"]
mod build;
#[path = "build/source.rs"]
mod source;
#[path = "build/wasm.rs"]
mod wasm;

use std::env;
use std::path::{Path, PathBuf};

/// `--parallel <N>` for `cmake --build`: `CMAKE_BUILD_PARALLEL_LEVEL` if set,
/// to throttle only the C++ build, otherwise cargo's `NUM_JOBS`.
///
/// A bare `--parallel` lets the native tool pick, and for Make that is `-j`
/// with no limit. It ignores cargo's `-j`, `CARGO_BUILD_JOBS`,
/// `CMAKE_BUILD_PARALLEL_LEVEL` and cargo's jobserver, and compiles every
/// ready manifold source at once, which is several GB of compilers on a small
/// machine. Cargo sets `NUM_JOBS` for every build script, so the fallback to
/// the machine's parallelism should never be needed. No rerun-if-env-changed:
/// the job count does not change the output, so it should not force a rebuild.
fn cmake_parallel_args() -> [String; 2] {
    let positive = |s: &String| s.parse::<u32>().is_ok_and(|n| n > 0);
    let jobs = env::var("CMAKE_BUILD_PARALLEL_LEVEL")
        .ok()
        .filter(positive)
        .or_else(|| env::var("NUM_JOBS").ok().filter(positive))
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .to_string()
        });
    ["--parallel".to_string(), jobs]
}

/// Recursively search for a static library under `dir`.
///
/// Searches for `lib{name}.a` (Unix) and `{name}.lib` (MSVC).
fn find_lib_recursive(dir: &Path, name: &str) -> Option<PathBuf> {
    let unix_target = format!("lib{name}.a");
    let msvc_target = format!("{name}.lib");
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_lib_recursive(&path, name) {
                return Some(found);
            }
        } else if path
            .file_name()
            .is_some_and(|f| f == unix_target.as_str() || f == msvc_target.as_str())
        {
            return path.parent().map(Path::to_path_buf);
        }
    }
    None
}

fn main() {
    // Before every other path, docs.rs included, so a package without its
    // manifold source fails its verify build (unless `--no-verify` or a
    // cargo `links` override skips this script).
    source::require_bundle();

    // docs.rs builds without the C++ toolchain we need, and the FFI
    // declarations are just extern signatures, so skip the C build
    // entirely and let rustdoc generate docs from the Rust source alone.
    // Tracked, so a later build without it does not reuse this empty run.
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var("DOCS_RS").is_ok() {
        return;
    }

    // Read target info from cargo (build-script-host cfg! is wrong for cross-compiling).
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let target_vendor = env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    // wasm32-unknown-unknown — bare wasm without WASI or Emscripten. Browser
    // target for wasm-bindgen consumers. Has its own dedicated build path
    // (build/wasm.rs) that supplies the C/C++ runtime the target lacks.
    let is_wasm_unknown_unknown =
        target_arch == "wasm32" && target_os == "unknown" && target_env.is_empty();

    if is_wasm_unknown_unknown {
        wasm::build_wasm_unknown_unknown();
        return;
    }

    // Prevent unnecessary build script re-execution. Emitting any
    // rerun-if-* directive opts out of cargo's default "rerun on package
    // change".
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifold_src = source::locate();
    source::track(&manifold_src);
    let build_dir = out_dir.join("build");
    let system_tbb = build::system_tbb();
    let configured_from = format!(
        "{}\nsystem TBB: {}",
        manifold_src.display(),
        system_tbb.is_some()
    );
    source::clear_stale_build(&out_dir, &configured_from, &build_dir);
    build::build(
        &manifold_src,
        &build_dir,
        &target_env,
        &target_vendor,
        system_tbb.as_ref(),
    )
}
