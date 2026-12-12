# manifold-csg

Safe Rust bindings to the [manifold3d](https://github.com/elalish/manifold)
geometry kernel for constructive solid geometry (CSG).

This crate is a **facade** that re-exports [`manifold3d`](https://crates.io/crates/manifold3d),
which holds the code since 0.5.0. Both crates expose the same API, so use
whichever name you prefer.

## Quick start

```rust
use manifold_csg::Manifold;

let cube = Manifold::cube(20.0, 20.0, 20.0, true);
let hole = Manifold::cylinder(30.0, 5.0, 5.0, 32, false);
let result = &cube - &hole;
```

## See also

- [Full documentation](https://docs.rs/manifold3d)
- [`manifold3d`](https://crates.io/crates/manifold3d): same crate, different name
- [API coverage](https://github.com/zmerlynn/manifold-csg/blob/main/API_COVERAGE.md)

## License

Apache-2.0
