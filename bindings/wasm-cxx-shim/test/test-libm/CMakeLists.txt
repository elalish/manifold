# test/test-libm - libm functions only the tests call.
#
# manifold's tests call pow (manifoldc_test.cpp) and tanh (sdf_test.cpp),
# which manifold's library code does not. They are inexact, so their
# last bit can differ between libm implementations, and the shipped
# libm leaves them out. This static library builds them from the same
# wasi-libc musl snapshot as libm/, with the same flags, for
# manifold-tests and libm-check only. It is not installed or used by
# wasm_cxx_shim_add_manifold().
#
# musl/ holds pow and tanh, the functions they call (expm1) and their
# helpers (the __math_* error paths and the exp and pow data tables).

add_library(
  wasm-cxx-shim-test-libm
  STATIC
  musl/__math_invalid.c
  musl/__math_oflow.c
  musl/__math_uflow.c
  musl/__math_xflow.c
  musl/exp_data.c
  musl/expm1.c
  musl/pow.c
  musl/pow_data.c
  musl/tanh.c
)
wasm_cxx_shim_libm_setup(wasm-cxx-shim-test-libm)
