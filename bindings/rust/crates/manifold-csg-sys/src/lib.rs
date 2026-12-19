//! Raw FFI bindings to the manifold3d C API.
//!
//! This crate is a thin re-export of [`manifold3d-sys`](https://crates.io/crates/manifold3d-sys),
//! which holds the code since 4.0. The two crates provide the same FFI surface
//! under different names, so use whichever one you prefer.

pub use manifold3d_sys::*;
