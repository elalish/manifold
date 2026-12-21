//! cmake-configure and build the manifold source tree (found by
//! `super::source`) for host targets.
//!
//! Picks up `parallel` (TBB) and standard manifold options. Emits the
//! `cargo:rustc-link-lib=static` directives at the end, with library
//! paths discovered via [`super::find_lib_recursive`] so we don't have to
//! hardcode cmake's internal layout. A system TBB is linked as pkg-config
//! says instead.
//!
//! Does NOT cover the wasm32-unknown-unknown path; that lives in
//! `super::wasm`.

use std::{env, path::Path, process::Command};

use super::{cmake_parallel_args, find_lib_recursive};

/// The oldest oneTBB that `MANIFOLD3D_SYSTEM_TBB` accepts.
const MIN_SYSTEM_TBB: &str = "2021.3";

/// With `parallel` and `MANIFOLD3D_SYSTEM_TBB` set (not empty or `0`), find
/// a system oneTBB with pkg-config and return what it found. The probe
/// prints the cargo lines that link its libtbb, shared unless the install
/// has only a static one.
/// Otherwise `None`, and the build uses the bundled oneTBB. An env var
/// rather than a feature, since features unify across the dependency graph.
pub fn system_tbb() -> Option<pkg_config::Library> {
    // Without `parallel` nothing links TBB.
    env::var_os("CARGO_FEATURE_PARALLEL")?;
    println!("cargo:rerun-if-env-changed=MANIFOLD3D_SYSTEM_TBB");
    if !env::var_os("MANIFOLD3D_SYSTEM_TBB").is_some_and(|v| !v.is_empty() && v != "0") {
        return None;
    }
    let tbb = pkg_config::Config::new()
        .atleast_version(MIN_SYSTEM_TBB)
        .statik(false)
        .probe("tbb")
        .unwrap_or_else(|e| {
            panic!(
                "manifold3d-sys: MANIFOLD3D_SYSTEM_TBB is set, but pkg-config found no \
                 oneTBB {MIN_SYSTEM_TBB} or later. Install oneTBB's development files, \
                 point PKG_CONFIG_PATH at its tbb.pc, or unset MANIFOLD3D_SYSTEM_TBB to \
                 build the bundled oneTBB.\n{e}"
            )
        });
    Some(tbb)
}

pub fn build(
    manifold_src: &Path,
    build_dir: &Path,
    target_env: &str,
    target_vendor: &str,
    system_tbb: Option<&pkg_config::Library>,
) {
    // Configure with cmake.
    let parallel = env::var("CARGO_FEATURE_PARALLEL").is_ok();

    let mut cmake_args = vec![
        "-S".to_string(),
        manifold_src.to_str().unwrap().to_string(),
        "-B".to_string(),
        build_dir.to_str().unwrap().to_string(),
        "-DCMAKE_BUILD_TYPE=Release".to_string(),
        "-DMANIFOLD_TEST=OFF".to_string(),
        "-DMANIFOLD_PYBIND=OFF".to_string(),
        "-DMANIFOLD_CBIND=ON".to_string(),
        "-DBUILD_SHARED_LIBS=OFF".to_string(),
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON".to_string(),
    ];

    if parallel {
        cmake_args.push("-DMANIFOLD_PAR=ON".to_string());
        if let Some(tbb) = system_tbb {
            // Skip TBB's CMake package and hand cmake/manifoldDeps.cmake
            // the probe's result as if its own pkg-config lookup found it,
            // so manifold compiles against the headers of the libtbb that
            // cargo links. Nothing in this static build links the imported
            // target it makes, but CMake wants a location for it, so the
            // library's name stands in for its path.
            let include_dirs: Vec<String> = tbb
                .include_paths
                .iter()
                .map(|p| p.display().to_string())
                .collect();
            let name = tbb.libs.first().map_or("tbb", String::as_str);
            cmake_args.push("-DMANIFOLD_USE_BUILTIN_TBB=OFF".to_string());
            cmake_args.push("-DCMAKE_DISABLE_FIND_PACKAGE_TBB=ON".to_string());
            cmake_args.push("-DTBB_FOUND=ON".to_string());
            cmake_args.push(format!("-DTBB_INCLUDE_DIRS={}", include_dirs.join(";")));
            cmake_args.push(format!("-DTBB_LINK_LIBRARIES={name}"));
        } else {
            cmake_args.push("-DMANIFOLD_USE_BUILTIN_TBB=ON".to_string());
            // A packaged crate builds the oneTBB it bundles, so
            // FetchContent does not clone it.
            if super::source::packaged() {
                let tbb = super::source::manifest_dir().join("onetbb-src");
                cmake_args.push(format!("-DFETCHCONTENT_SOURCE_DIR_TBB={}", tbb.display()));
            }
        }
    } else {
        cmake_args.push("-DMANIFOLD_PAR=OFF".to_string());
    }

    let cmake_output = Command::new("cmake")
        .args(&cmake_args)
        .output()
        .expect("failed to run cmake configure");
    if !cmake_output.status.success() {
        print_output(&cmake_output);
        panic!("cmake configure failed");
    }

    // Build both manifold and manifoldc.
    let build_output = Command::new("cmake")
        .args([
            "--build",
            build_dir.to_str().unwrap(),
            "--config",
            "Release",
        ])
        .args(cmake_parallel_args())
        .output()
        .expect("failed to run cmake build");
    if !build_output.status.success() {
        print_output(&build_output);
        panic!("cmake build failed");
    }

    // Find where libraries were placed and add search paths.
    //
    // On Unix, cmake puts libraries directly in the build subdirectories.
    // On MSVC, cmake's multi-config generator puts them in Release/ subdirs.
    // We use find_lib_recursive to handle both layouts reliably.
    let required_libs = ["manifoldc", "manifold"];
    for lib_name in &required_libs {
        let lib_dir = find_lib_recursive(build_dir, lib_name)
            .unwrap_or_else(|| panic!("could not find {lib_name} under {}", build_dir.display()));
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
    }

    // Link order matters: manifoldc depends on manifold, which depends on TBB.
    println!("cargo:rustc-link-lib=static=manifoldc");
    println!("cargo:rustc-link-lib=static=manifold");

    // TBB (builtin, for parallel CSG operations — only when "parallel" feature is enabled).
    // On different platforms, the TBB static library has different names:
    // Unix: libtbb.a, MSVC: tbb.lib or tbb12.lib or tbb12_static.lib
    if parallel && system_tbb.is_none() {
        let tbb_names = ["tbb", "tbb12", "tbb12_static"];
        let (name, tbb_dir) = tbb_names
            .iter()
            .find_map(|name| find_lib_recursive(build_dir, name).map(|dir| (name, dir)))
            .unwrap_or_else(|| {
                panic!(
                    "could not find the builtin TBB ({}) under {}",
                    tbb_names.join(", "),
                    build_dir.display()
                )
            });
        println!("cargo:rustc-link-search=native={}", tbb_dir.display());
        println!("cargo:rustc-link-lib=static={name}");
    }

    // C++ standard library. Read target via env, not cfg! — cfg! evaluates at
    // build-script-host compile time, which silently lies under cross-compile.
    //
    // - MSVC links the C++ runtime automatically — no explicit link needed.
    // - Apple SDKs (macOS, iOS, tvOS, watchOS, visionOS, all target vendor
    //   `apple`) only ship libc++. There is no libstdc++ to link, so `stdc++`
    //   fails at link time.
    if target_env != "msvc" {
        if target_vendor == "apple" {
            println!("cargo:rustc-link-lib=c++");
        } else {
            println!("cargo:rustc-link-lib=stdc++");
        }
    }
}

/// Both streams of a failed cmake run. Ninja, Make and MSBuild print the
/// failing compiler command and its errors on stdout.
fn print_output(output: &std::process::Output) {
    eprintln!("{}", String::from_utf8_lossy(&output.stdout));
    eprintln!("{}", String::from_utf8_lossy(&output.stderr));
}
