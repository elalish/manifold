# CMake toolchain for building manifold for wasm32-unknown-unknown.
#
# build.rs finds the LLVM tools and passes them in as CMAKE_C_COMPILER,
# CMAKE_CXX_COMPILER, CMAKE_AR and CMAKE_RANLIB, along with the compile
# flags (the -isystem chain and -fno-exceptions -fno-rtti), so this file
# only describes the target.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR wasm32)
set(CMAKE_C_COMPILER_TARGET wasm32-unknown-unknown)
set(CMAKE_CXX_COMPILER_TARGET wasm32-unknown-unknown)
# There is no libc to link a test program against, so CMake's compiler
# checks build a static library instead.
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
