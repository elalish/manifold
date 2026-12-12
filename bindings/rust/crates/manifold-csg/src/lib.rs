//! Safe Rust bindings to [manifold3d](https://github.com/elalish/manifold),
//! a geometry kernel for constructive solid geometry (CSG).
//!
//! This crate is a thin re-export of [`manifold3d`](https://crates.io/crates/manifold3d),
//! which holds the code since 0.5.0. The two crates provide the same API under
//! different names, so use whichever one you prefer.

pub use manifold3d::*;
