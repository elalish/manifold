# libc-include

The C headers manifold and libc++'s headers compile against on
wasm32-unknown-unknown. They started as wasm-cxx-shim's `libc/include` and
`libm/include` (most trimmed from musl, MIT, see `../LICENSES/LICENSE-musl`)
and have been trimmed to what this crate needs. Some include guards keep the
shim's name.

Declaring a function here does not provide it. On this target the
definitions come from Rust's compiler_builtins, `src/wasm_uu_rt.rs` and
`../runtime/`.
