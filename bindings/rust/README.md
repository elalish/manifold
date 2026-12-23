# manifold3d (Rust)

[![crates.io](https://img.shields.io/crates/v/manifold3d.svg)](https://crates.io/crates/manifold3d)
[![docs.rs](https://docs.rs/manifold3d/badge.svg)](https://docs.rs/manifold3d)

Safe Rust bindings to the [manifold3d](https://github.com/elalish/manifold)
geometry kernel for constructive solid geometry (CSG).

manifold3d is a fast, robust C++ library for boolean operations on 3D triangle
meshes. These bindings make its capabilities accessible from Rust with minimal
overhead and without requiring users to manage C pointers or memory. See the
[upstream documentation](https://elalish.github.io/manifold/docs/html/) for
details on the underlying algorithms and behavior.

## Contents

- [What's included](#whats-included)
- [Design choices](#design-choices)
- [Quick start](#quick-start)
- [Crates](#crates)
- [Build requirements](#build-requirements)
  - [System oneTBB](#system-onetbb)
  - [Browser / WebAssembly (`wasm32-unknown-unknown`)](#browser--webassembly-wasm32-unknown-unknown)
- [Feature flags](#feature-flags)
- [Documentation](#documentation)
- [License](#license)

## What's included

**`manifold3d-sys`** provides raw FFI bindings to the manifold3d C API. If
you need direct C-level control, it's there.

**`manifold3d`** wraps the most commonly needed operations in safe Rust:

- **3D solids** ([`Manifold`](https://github.com/elalish/manifold/blob/master/bindings/rust/crates/manifold3d/src/manifold.rs)) - primitives
  (cube, sphere, cylinder, tetrahedron), boolean operations (union, difference,
  intersection), transforms, convex hull, decomposition, Minkowski sum/difference,
  mesh refinement, smoothing, SDF level sets, warp deformation, and OBJ I/O
- **2D regions** ([`CrossSection`](https://github.com/elalish/manifold/blob/master/bindings/rust/crates/manifold3d/src/cross_section.rs)) -
  primitives (square, circle, polygons), boolean operations,
  geometric offset, convex hull, transforms, warp, and simplification
- **Mesh data** ([`MeshGL64`](https://github.com/elalish/manifold/blob/master/bindings/rust/crates/manifold3d/src/mesh.rs) /
  [`MeshGL`](https://github.com/elalish/manifold/blob/master/bindings/rust/crates/manifold3d/src/mesh.rs)) - f64 and f32 mesh types for
  getting data in and out
- **Triangulation** ([`triangulate_polygons`](https://github.com/elalish/manifold/blob/master/bindings/rust/crates/manifold3d/src/triangulation.rs))
  - triangulation of 2D polygons
- **2D-to-3D** - extrude (with optional twist and scale) and revolve cross-sections
  into solids; slice solids back to cross-sections

## Design choices

- **f64 by default.** Mesh I/O uses `MeshGL64` so you don't lose precision
  through f32 round-trips. f32 paths (`from_mesh_f32`, `to_mesh_f32`, `MeshGL`)
  are available when you need them. Built shapes (`cube`, `sphere`,
  `extrude`, ...) and `MeshGL` input start at a relative precision of
  `f32::EPSILON`, though. Their epsilon is that times the largest absolute
  coordinate, and it decides what later booleans treat as coplanar or
  degenerate.
  Call `.with_precision(Manifold::MIN_RELATIVE_PRECISION)` on an input for
  double precision.
- **`Send` + `Sync`.** All types can be moved across threads and shared for
  concurrent reads.
- **Automatic memory management.** All C handles are freed via `Drop`. No manual
  cleanup needed.
- **Operator overloads.** `&a + &b` (union), `&a - &b` (difference), `&a ^ &b`
  (intersection) work on both `Manifold` and `CrossSection`.
- **Callback-based APIs wrapped safely.** `warp`, `set_properties` and
  `from_sdf` accept closures, and they and OBJ export run their callbacks
  under `catch_unwind` to prevent panics from unwinding through C stack
  frames.
- **C API parity.** Parameter order and names follow the C API so users
  transitioning from C/C++ find things where they expect.

## Quick start

```rust
use manifold3d::{Manifold, CrossSection, JoinType};

// 3D: drill a cylindrical hole through a cube
let cube = Manifold::cube(20.0, 20.0, 20.0, true);
let hole = Manifold::cylinder(30.0, 5.0, 5.0, 32, true);
let result = &cube - &hole;
assert!(result.volume() < cube.volume());

// 2D -> 3D: offset a rectangle and extrude it
let section = CrossSection::square(10.0, 10.0, true);
let expanded = section.offset(2.0, JoinType::Round, 2.0, 16);
let solid = expanded.extrude(20.0);
```

See the [`examples/`](https://github.com/elalish/manifold/tree/master/bindings/rust/crates/manifold3d/examples) directory for more
complete, runnable examples.

## Crates

| Crate | Description |
|-------|-------------|
| [`manifold3d`](https://github.com/elalish/manifold/tree/master/bindings/rust/crates/manifold3d) | Safe Rust wrapper (start here) |
| [`manifold3d-sys`](https://github.com/elalish/manifold/tree/master/bindings/rust/crates/manifold3d-sys) | Raw FFI bindings to the full C API |
| [`manifold-csg`](https://github.com/elalish/manifold/tree/master/bindings/rust/crates/manifold-csg) / [`manifold-csg-sys`](https://github.com/elalish/manifold/tree/master/bindings/rust/crates/manifold-csg-sys) | The same two crates under their names before 0.5.0. Each re-exports its `manifold3d` counterpart at the same version. |

All four crates carry manifold's version, like the npm and Python packages: `manifold3d` 4.1.0 wraps manifold 4.1.0. Releases for manifold 4.0.x come from zmerlynn/manifold-csg, with their own numbers (`manifold3d` 0.5.x, `manifold3d-sys` 4.0.x), so the first release from here is 4.1.0.

## Build requirements

- Rust 1.85+, or 1.89+ with the `nalgebra` feature (nalgebra 0.35 needs it)
- cmake, a C++ compiler
- The sys crate compiles manifold from the source tree it lives in: this
  checkout, when you build here or depend on it by git or path, and the
  copy of it bundled in the crates.io package otherwise. Subsequent builds
  use the cached build. In a checkout, with the default `parallel`
  feature, manifold's cmake downloads oneTBB with git on the first build.
  The crates.io package carries manifold and oneTBB, so its native build
  fetches nothing.

```sh
cd bindings/rust
cargo build           # builds the workspace
cargo test --features nalgebra   # runs the test suite
```

Releases for manifold 4.0.x (`manifold3d` 0.5.x), from zmerlynn/manifold-csg,
are tested there on Linux, macOS, Windows, `wasm32-unknown-unknown` and
`wasm32-unknown-emscripten`, which these crates no longer support. In this tree, CI covers Linux and
`wasm32-unknown-unknown` (see below).

### System oneTBB

With `parallel`, the sys crate builds oneTBB from source and links it
statically. Set `MANIFOLD3D_SYSTEM_TBB=1` to link an installed oneTBB
2021.3 or later instead, as a shared library unless the install has only
a static one. This is the crate's equivalent of manifold's
`MANIFOLD_USE_BUILTIN_TBB=OFF`, which the Python sdist also offers. The
build finds oneTBB with pkg-config (`tbb.pc`, see `PKG_CONFIG_PATH`), and
fails if there is none instead of falling back to the bundled copy. A
oneTBB outside the loader's default path needs an rpath or the loader's
search path (`LD_LIBRARY_PATH` on Linux) at run time. It is an
environment variable, not a feature, because features unify across the
dependency graph. Without `parallel`, and on `wasm32-unknown-unknown`, it
has no effect.

### Browser / WebAssembly (`wasm32-unknown-unknown`)

`manifold3d` builds for the bare-wasm target, the one `wasm-bindgen`
consumers (Bevy, Leptos, Yew, etc.) target. The C++
runtime gap (`wasm32-unknown-unknown` ships no libc, no libc++, no
libc++abi) is filled by `manifold3d-sys` itself: the C headers and a small
C++ runtime under `crates/manifold3d-sys/wasm32-uu/`, and the C allocator
and a few math functions in Rust. Rust's own `compiler_builtins` already
provides `memcpy` and friends and most of libm on this target. Manifold
itself comes from the same source tree as the host build.

**This target is provisional.** The build stubs parts of libc++ (see
`crates/manifold3d-sys/wasm32-uu/`), ships without an exception runtime
(implicit STL throws abort), and disables OBJ I/O. To acknowledge these constraints,
the `unstable-wasm-uu` cargo feature is required for any build targeting
`wasm32-unknown-unknown`. Without it, `build.rs` aborts with an instructive
error.

```toml
manifold3d = { version = "...", default-features = false, features = ["unstable-wasm-uu"] }
```

Requirements:

- A wasm-capable LLVM 20+ install:
  - macOS: `brew install llvm`
  - Debian: `apt install clang-20 llvm-20 libc++-20-dev`, with libc++ 20.1.8 or
    later. Ubuntu 24.04's own libc++-20 is 20.1.2, which does not build, so take
    LLVM 20 from [apt.llvm.org](https://apt.llvm.org/) there.
  - Other Linux with LLVM 20+ and libc++ in `/usr`: set
    `MANIFOLD3D_LLVM_BIN_DIR=/usr/bin`.
- Rust target: `rustup target add wasm32-unknown-unknown`
- If LLVM is in a non-standard location, set
  `MANIFOLD3D_LLVM_BIN_DIR=/path/to/llvm/bin` in your environment, as an
  absolute path. The build does not search PATH, and takes `clang`,
  `llvm-ar` and `llvm-ranlib` from the same directory as `clang++`. If
  that directory has no `clang++`, the build fails rather than looking
  elsewhere.

```sh
cargo build --target wasm32-unknown-unknown -p manifold3d \
    --no-default-features --features unstable-wasm-uu
```

A runnable smoke example exercises a real CSG operation under Node:

```sh
cargo build --example wasm32_uu_smoke --target wasm32-unknown-unknown \
    -p manifold3d --no-default-features --features unstable-wasm-uu
node crates/manifold3d/wasm32-uu-runner/run.mjs \
    target/wasm32-unknown-unknown/debug/examples/wasm32_uu_smoke.wasm
# wasm32-uu-smoke: smoke_run() = 36 (triangle count, > 0) ok
```

The integration tests run under Node too. The workspace `.cargo/config.toml`
sets `crates/manifold3d/wasm32-uu-runner/test-runner.mjs` as the runner:

```sh
cargo test --target wasm32-unknown-unknown -p manifold3d \
    --no-default-features --features unstable-wasm-uu --tests
```

std has no stdout on this target, so libtest prints nothing and takes no
arguments (no test-name filter). The runner reports success, or the first
failing test's trap stack, which names the test, and stops there. Tests that need
threads or unwinding are ignored on this target.

For an interactive end-to-end demo see the **[boolean playground](https://zmerlynn.github.io/manifold-csg/)**,
a browser app that wires `manifold3d` into [three.js](https://threejs.org/) through
this target. Its source is in zmerlynn/manifold-csg for now.

Notes:

- First build is slow (cross-compiles manifold). Subsequent builds use
  the cached artifacts. It needs no network and no git.
- manifold allocates through Rust's allocator: `manifold3d-sys` defines
  `malloc`, `free` and friends over `std::alloc`, so a
  `#[global_allocator]` you set covers manifold too. They are weak
  symbols, so if your program defines its own `malloc` and `free`, yours
  win with no link error and manifold's direct `malloc` and `free` calls
  use them. Replace the two together. manifold's C++ `new` and `delete`
  keep using Rust's allocator.
- The C++ runtime pieces the crate adds for libc++ are strong symbols,
  unlike the C names and `new`/`delete`: the `__cxa_*` functions,
  `std::__next_prime`, `std::__libcpp_verbose_abort`, `std::nothrow`,
  and the `shared_ptr` pieces in `wasm32-uu/libcxx-extras.cpp`. Another
  C++ library in the same wasm that brings its own copies gets
  duplicate-symbol errors.
- libc++ runs in its "fast" hardening mode, so an out-of-bounds access
  through a libc++ container or view (for example `std::vector`'s
  `operator[]`) traps instead of reading past the end. manifold's own
  `Vec` is not checked.
- The `parallel` feature is unavailable on this target (no threads in
  default `wasm32-unknown-unknown`). manifold is built with
  `MANIFOLD_NO_THREADS=ON`, so its locks are no-ops, and the build
  fails when the toolchain reports the `atomics` target feature
  (nightly). Stable does not report it, but its prebuilt std cannot
  link shared memory either.
- OBJ I/O is unavailable on this target (`Manifold::from_obj`/`to_obj` and
  `MeshGL64::from_obj`/`to_obj` are `#[cfg]`-elided). Manifold's iostream-
  based OBJ paths depend on libc++ machinery the freestanding wasm build
  excludes; use the binary `MeshGL64` API to round-trip mesh data instead.
- Exceptions abort. Compiled with `-fno-exceptions`; implicit STL throws
  (`bad_alloc`, etc.) become unrecoverable wasm traps.
- The target has no libc, libc++ or libc++abi. Rust's `compiler_builtins`
  already defines `memcpy`, `strlen` and most of libm there. The sys crate
  supplies the rest from `crates/manifold3d-sys/wasm32-uu/`: C headers
  trimmed from musl (`libc-include/`), the libc++ ABI glue and stdio stubs
  (`runtime/`), and the libc++ source-file pieces manifold uses
  (`libcxx-extras.cpp`). The allocator, `abort` and four libm functions
  are in Rust, in `src/wasm_uu_rt.rs`, behind weak C wrappers in
  `runtime/libc.c`.
- manifold is built from the same tree as the host, with `MANIFOLD_PAR=OFF`,
  `MANIFOLD_NO_IOSTREAM=ON` and `MANIFOLD_NO_THREADS=ON`, against libc++
  configured without threads (`wasm32-uu/include/__config_site`).
- If the build fails, run `bash crates/manifold3d-sys/wasm32-uu/diagnose.sh > bugreport.txt 2>&1`, check the output for anything private, and attach it to your issue - it captures the LLVM search, env vars, and cached build state.

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `parallel` | yes | Enables TBB-based parallelism for boolean operations. See [System oneTBB](#system-onetbb) to link an installed oneTBB. |
| `nalgebra` | no | Adds convenience methods that accept `nalgebra::Matrix3`, `Vector3`, `Point3` |
| `unstable-wasm-uu` | no | **Required** when targeting `wasm32-unknown-unknown`. Acknowledges that target's provisional status (stubbed libc++, no exceptions, no OBJ I/O). Has no effect on other targets. |

## Documentation

- **[docs.rs](https://docs.rs/manifold3d)** - generated API docs
- **[examples/](https://github.com/elalish/manifold/tree/master/bindings/rust/crates/manifold3d/examples)** - runnable code examples
- **[Upstream docs](https://elalish.github.io/manifold/docs/html/)** - manifold3d
  C++ API documentation (helpful for understanding parameter semantics)
- **Migration guides** - one per breaking-change version pair, each structured for AI-assisted migration:
  - [from 0.0.6](https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_FROM_0.0.6.md) - original `manifold3d` crate line (pre-transfer to this project).
  - [0.1.8 -> 0.2.0](https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_0.1.8_TO_0.2.0.md) - `ExecutionContext` attachment API reshape.
  - [0.2.0 -> 0.3.0](https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_0.2.0_TO_0.3.0.md) - more idiomatic `Result` status/mesh APIs and upstream-aligned defaults.
  - [0.3.4 -> 0.4.0](https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_0.3.4_TO_0.4.0.md) - optional `nalgebra` dependency moves to 0.35; no API change.
  - [0.4.2 -> 0.5.0](https://github.com/zmerlynn/manifold-csg/blob/main/MIGRATION_0.4.2_TO_0.5.0.md) - upstream manifold 4.0: removed smoothing and tolerance APIs, `as_original(id)`, fill-rule and `compose` changes, per-call `CircularQuality`, normals in channels 3-5.

  These guides live in zmerlynn/manifold-csg, where the crates came from. A condensed [CHANGELOG.md](https://github.com/elalish/manifold/blob/master/bindings/rust/crates/manifold3d/CHANGELOG.md) ships inside the crate and flags behavioral (non-compile-breaking) changes.

## Working on the bindings

`bindings/rust/` is a cargo workspace of its own. `rust-toolchain.toml` pins the Rust version and `Cargo.lock` the dependencies, so a new Rust or crate release cannot change a build here until a Dependabot PR moves them. The MSRV, 1.85, is checked separately. `.github/workflows/rust.yml` at the repo root runs the checks below on every PR that touches `bindings/rust`.

```sh
cd bindings/rust
cargo fmt --all --check
cargo clippy --all-targets --features nalgebra -- -D warnings
cargo test --features nalgebra
python3 scripts/check-api-coverage.py   # every C function is declared
python3 scripts/check-publish-guard.py && python3 scripts/test-publish-guard.py
python3 scripts/test-build-source.py    # source selection, rerun tracking
```

The wasm32-unknown-unknown checks (the MSRV build, the zero-imports check, the tests under Node) are in the workflow's wasm job. A C function added to `bindings/c` needs a declaration in `crates/manifold3d-sys/src/lib.rs`, or `check-api-coverage.py` fails. That check compares names only. Nothing checks that the parameter, struct and enum types in `lib.rs` match the header, so a change to one in `manifoldc.h` has to be copied by hand.

### Publishing from this tree

`.github/workflows/rust-publish.yml` publishes the four crates to crates.io when a release is published, after a maintainer approves the `crates-io` environment. It publishes `manifold3d-sys`, then `manifold-csg-sys`, then `manifold3d`, then `manifold-csg`, all at manifold's version. It refuses a pre-release version, and a tag that is not a full release or does not match the crates' version. A dispatch with `publish` checked needs `tag` set to such a release. A crate whose version is already on crates.io is skipped, so if a publish fails part way, re-run the failed run, and it publishes the rest. cargo waits for each crate to reach the index before publishing the crates that pin it, and fails if that wait times out. Re-run then too, after a minute.

The skip trusts that whatever already holds a version came from this workflow. So zmerlynn/manifold-csg, where the crates came from, must not publish any version from 4.1.0 on.

The published `manifold3d-sys` carries the manifold and oneTBB sources, so its native build fetches nothing. `scripts/stage-package.py DEST` stages the workspace that the workflow publishes from:

```sh
python3 scripts/stage-package.py /tmp/stage   # DEST must not exist
cd /tmp/stage/ws
cargo publish --workspace --locked --dry-run
```

`stage-package.py` copies the tracked files of `bindings/rust` into `DEST/ws`, as they are in the working tree, adds manifold's build files under `crates/manifold3d-sys/manifold-src/` and, under `onetbb-src/`, the oneTBB that manifold's CMake fetches when it configures that copy, and writes `DEST/manifold3d-sys-<version>.crate`. It needs cmake, a C++ compiler for the configure, and the network, for oneTBB and the crates.io index. Put `DEST` outside any git checkout, or in a gitignored directory, and stage on Linux or macOS, where the `LICENSE` symlinks check out as links. The dry run packages all four crates and builds each package, the safe crate and the facades against the packages before them. The workflow's package job does the same, and so does a dispatch of the workflow without `publish`, or a PR that changes it. The Rust (package) CI job builds the safe crate's tests against the staged `.crate` with the network cut.

In this checkout, a plain `cargo package -p manifold3d-sys` fails its verify build, since that package carries no manifold source. `--no-verify` still writes one, so only publish through the workflow.

The crates' version is set with the rest of manifold's, by `scripts/set_version.py` at the repo root, so on master it is a pre-release such as `4.1.0-alpha.0`. `check-publish-guard.py` checks that all four inherit it, that it matches `bindings/wasm/package.json`, that they pin each other with `=` through `[workspace.dependencies]`, and that none sets `publish`.

One-time setup, by an owner of the repo and of the crates:

- A `crates-io` environment in the repo settings, with required reviewers. Leave its deployment branches and tags unrestricted: a release runs on its tag, and a dispatch on the branch or tag it is run from.
- On crates.io, for each of the four crates, a trusted publisher: owner `elalish`, repository `manifold`, workflow `rust-publish.yml`, environment `crates-io`.

## License

Licensed under the [Apache License, Version 2.0](https://github.com/elalish/manifold/blob/master/LICENSE), matching
upstream manifold, from 0.5.0 for the safe crates (`manifold3d`,
`manifold-csg`) and 4.0.0 for the sys crates (`manifold3d-sys`,
`manifold-csg-sys`). Earlier releases of all four (0.4.x and before, 3.5.x
and before) stay available under Apache-2.0 OR MIT.

`manifold3d-sys` also ships third-party files for its
`wasm32-unknown-unknown` build, under their own licenses: C headers
trimmed from musl (MIT) and files adapted from libc++ (Apache-2.0 WITH
LLVM-exception). The texts and a map of which file has which license are
in `crates/manifold3d-sys/wasm32-uu/LICENSES/`.

A package made by `scripts/stage-package.py` also carries the manifold
source, with its `LICENSE`, in `manifold-src/`, and oneTBB (Apache-2.0),
with its `LICENSE.txt` and `third-party-programs.txt`, in `onetbb-src/`.
Some of those files are, or include code, under MIT, Zlib or
BSD-3-Clause. So the sys crate's license field is
`Apache-2.0 AND MIT AND Zlib AND BSD-3-Clause AND Apache-2.0 WITH
LLVM-exception`.
