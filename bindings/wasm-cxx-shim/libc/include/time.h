/* libc/include/time.h — minimal <time.h> for wasm-cxx-shim.
 *
 * Declares only time_t, which libc++'s <chrono> uses in
 * system_clock::to_time_t. No clock, tm or timespec, and no functions:
 * wasm32-unknown-unknown has no clock syscalls, so consumer code that
 * calls time()/clock_gettime() fails to compile or link against this
 * shim, which is the correct outcome.
 */
#ifndef _WASM_CXX_SHIM_TIME_H
#define _WASM_CXX_SHIM_TIME_H

#ifdef __cplusplus
extern "C" {
#endif

typedef long time_t;

#ifdef __cplusplus
}
#endif

#endif
