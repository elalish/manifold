/* wasm-cxx-shim minimal <features.h> for wasm32.
 *
 * SHARED HEADER: this exact content is duplicated in both
 *   libc/include/features.h
 *   libm/include/features.h
 * — must stay byte-for-byte identical. Component-independence: each
 * component's includes stand alone (libc and libm don't reach into
 * each other), but whichever copy is found first on the consumer's
 * include path wins, so any drift would silently affect link order.
 * fetch-libm-sources.sh does NOT pull features.h from upstream;
 * it's hand-rolled in both places.
 *
 * Adapted from musl's public features.h:
 *   https://github.com/ifduyue/musl/blob/5122f9f3c99fee366167c5de98b31546312921ab/include/features.h
 * License: MIT for the musl-derived part (see LICENSES/LICENSE-musl).
 * Pure macro plumbing — sets the source-feature flags musl-style
 * headers gate on, and defines `__restrict` / `__inline` portably.
 *
 * Intentionally a SUBSET. We don't claim _POSIX_C_SOURCE etc.;
 * consumers that need POSIX are using the wrong shim.
 */
#ifndef _WASM_CXX_SHIM_FEATURES_H
#define _WASM_CXX_SHIM_FEATURES_H

#if defined(_ALL_SOURCE) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1
#endif

#if defined(_DEFAULT_SOURCE) && !defined(_BSD_SOURCE)
#define _BSD_SOURCE 1
#endif

#if !defined(_POSIX_SOURCE) && !defined(_POSIX_C_SOURCE) \
 && !defined(_XOPEN_SOURCE) && !defined(_GNU_SOURCE) \
 && !defined(_BSD_SOURCE) && !defined(__STRICT_ANSI__)
#define _BSD_SOURCE 1
#define _XOPEN_SOURCE 700
#endif

#if __STDC_VERSION__ >= 199901L
#define __restrict restrict
#elif !defined(__GNUC__)
#define __restrict
#endif

#if __STDC_VERSION__ >= 199901L || defined(__cplusplus)
#define __inline inline
#elif !defined(__GNUC__)
#define __inline
#endif

#if __STDC_VERSION__ >= 201112L
#elif defined(__GNUC__)
#define _Noreturn __attribute__((__noreturn__))
#else
#define _Noreturn
#endif

#endif
