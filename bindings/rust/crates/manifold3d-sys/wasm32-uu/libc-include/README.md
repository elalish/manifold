# libc-include

The C headers manifold and libc++'s headers compile against on
wasm32-unknown-unknown. They are copied from wasm-cxx-shim's `libc/include`
and `libm/include` as of zmerlynn/wasm-cxx-shim#23 (most trimmed from musl,
MIT, see `../LICENSES/LICENSE-musl`). Their comments still describe the
shim's layout.

Declaring a function here does not provide it. On this target the
definitions come from Rust's compiler_builtins, `src/wasm_uu_rt.rs` and
`../runtime/`.
