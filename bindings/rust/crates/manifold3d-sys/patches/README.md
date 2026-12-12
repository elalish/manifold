# Carry-patches

`*.patch` files here are applied to the cloned manifold source with
`git apply` before it is built (see `build/patch.rs`). There are none
right now.

Keep this directory even when it holds no patches: the build script
watches it with `rerun-if-changed`, and cargo treats a missing path as
always changed, which would rerun the C++ build on every build.
