# manifold-csg-sys

Raw FFI bindings to the [manifold3d](https://github.com/elalish/manifold) C API.

This crate is a **facade** that re-exports [`manifold3d-sys`](https://crates.io/crates/manifold3d-sys),
which holds the code since 4.0. Both crates expose the same FFI surface, so use
whichever name you prefer.

Emscripten users who read `DEP_MANIFOLD_LINK_ARGS` in their build script need
a direct `manifold3d-sys` dependency. Cargo passes `links` metadata only to
direct dependents, and this facade has no `links` key.

## See also

- [`manifold3d`](https://crates.io/crates/manifold3d): safe Rust wrapper (start here)
- [`manifold3d-sys`](https://crates.io/crates/manifold3d-sys): same crate, different name

## License

Apache-2.0
