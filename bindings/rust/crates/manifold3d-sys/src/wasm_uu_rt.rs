//! The C library pieces manifold needs on `wasm32-unknown-unknown` that
//! Rust's standard library does not already provide.
//!
//! That target has no libc. Rust's `compiler_builtins` already defines
//! `memcpy`, `memmove`, `memset`, `memcmp`, `strlen` and most of libm
//! (`fmod`, `fmin`, `fmax`, `ldexp`, `round`, the trig functions and
//! more), as weak symbols, because std's own float methods call them.
//! What it lacks, and manifold links, is:
//!
//! - the allocator: `malloc` and `free`, plus an aligned allocation for
//!   aligned `operator new`. These go through [`std::alloc`], so manifold shares
//!   the Rust program's heap (and its `#[global_allocator]`, if any)
//!   instead of running a second one beside it.
//! - `abort`, which traps.
//! - `frexp`, `scalbn`, `nextafter` and `remquo`, from the `libm` crate.
//!   All four return exact results, so these do not depend on which libm
//!   supplies them. The one exception is the quotient `remquo` writes,
//!   where C fixes only the sign and the low three bits. manifold reads
//!   only its low two bits.
//!
//! This module defines them under private names (`__manifold3d_sys_*`).
//! The C names are weak C wrappers in `wasm32-uu/runtime/libc.c`, so a
//! consumer's own strong `malloc` (or any of the others) wins.
//!
//! The C++ runtime glue (`operator new`, `__cxa_atexit`, ...) and the
//! variadic `fprintf` stubs are C and C++, under `wasm32-uu/runtime/`.
//!
//! The allocator logic also compiles on the host under `cfg(test)`, where
//! it is tested under its own names. Only the wasm build exports any
//! names.

#![cfg(any(test, all(target_arch = "wasm32", target_os = "unknown")))]

use std::alloc::{self, Layout};
use std::ffi::c_void;
use std::ptr;

/// The alignment `malloc` guarantees, `alignof(max_align_t)` on wasm32.
const MIN_ALIGN: usize = 16;

/// Bytes of bookkeeping stored just before each pointer handed out:
/// the total size of the underlying Rust allocation and the offset of
/// the user pointer within it (which is also its alignment).
const HEADER: usize = 2 * size_of::<usize>();

const _: () = assert!(HEADER <= MIN_ALIGN);

/// Allocate `size` bytes aligned to `align`, a power of two. The
/// allocation starts `offset = max(align, MIN_ALIGN)` bytes before the
/// returned pointer, which leaves room for the header and keeps the
/// pointer aligned. Returns null on overflow or when the allocator fails.
fn allocate(size: usize, align: usize) -> *mut c_void {
    debug_assert!(align.is_power_of_two());
    let offset = align.max(MIN_ALIGN);
    let Some(total) = size.checked_add(offset) else {
        return ptr::null_mut();
    };
    let Ok(layout) = Layout::from_size_align(total, offset) else {
        return ptr::null_mut();
    };
    // SAFETY: `layout` has a non-zero size, since `offset >= MIN_ALIGN`.
    let base = unsafe { alloc::alloc(layout) };
    if base.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `base` is a fresh allocation of `layout`.
    unsafe { finish(base, layout) }
}

/// Write the header for an allocation of `layout` at `base` and return
/// the user pointer, `layout.align()` bytes in.
///
/// # Safety
///
/// `base` must be a live allocation of `layout`, with
/// `layout.align() >= MIN_ALIGN` and `layout.size() >= layout.align()`.
unsafe fn finish(base: *mut u8, layout: Layout) -> *mut c_void {
    let offset = layout.align();
    // SAFETY: `offset <= layout.size()`, so the result is within the
    // allocation or one past its end.
    let user = unsafe { base.add(offset) };
    // SAFETY: `HEADER <= MIN_ALIGN <= offset`, so the header lies inside
    // the allocation, and it is aligned for `usize` because `user` is
    // aligned to at least `MIN_ALIGN`.
    let header = unsafe { header_of(user) };
    // SAFETY: see above, `header` is in bounds, aligned and writable.
    unsafe { header.write([layout.size(), offset]) };
    user.cast()
}

/// The header of the block whose user pointer is `user`: the
/// `[usize; 2]` just before it. [`finish`] and [`allocation_of`] both go
/// through here, so they cannot disagree about where it is. On a 64-bit
/// host `HEADER == MIN_ALIGN`, so the host tests could not catch that.
///
/// # Safety
///
/// `user` must be at least `HEADER` bytes into its allocation.
unsafe fn header_of(user: *mut u8) -> *mut [usize; 2] {
    // SAFETY: per the contract.
    unsafe { user.sub(HEADER) }.cast()
}

/// Read back the header [`finish`] wrote: `(base, layout)` of the
/// underlying Rust allocation.
///
/// # Safety
///
/// `p` must be a non-null pointer returned by this allocator and not yet
/// freed.
unsafe fn allocation_of(p: *mut c_void) -> (*mut u8, Layout) {
    let user = p.cast::<u8>();
    // SAFETY: per the contract, `finish` wrote the header just before `p`.
    let header = unsafe { header_of(user) };
    // SAFETY: as above, `header` is in bounds, aligned and initialized.
    let [total, offset] = unsafe { header.read() };
    // SAFETY: `finish` put `user` `offset` bytes into the allocation.
    let base = unsafe { user.sub(offset) };
    // SAFETY: `allocate` built this layout from the same two values.
    let layout = unsafe { Layout::from_size_align_unchecked(total, offset) };
    (base, layout)
}

fn c_malloc(size: usize) -> *mut c_void {
    allocate(size, MIN_ALIGN)
}

fn c_aligned_alloc(align: usize, size: usize) -> *mut c_void {
    if !align.is_power_of_two() {
        return ptr::null_mut();
    }
    allocate(size, align)
}

/// # Safety
///
/// `p` must be null or a live pointer from this allocator.
unsafe fn c_free(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    // SAFETY: the caller passes a live pointer from this allocator.
    let (base, layout) = unsafe { allocation_of(p) };
    // SAFETY: `base` and `layout` describe that allocation exactly.
    unsafe { alloc::dealloc(base, layout) };
}

/// The Rust half of the C runtime, under names private to this crate.
/// `wasm32-uu/runtime/libc.c` defines the C names (`malloc`, `free`,
/// `abort`, `frexp`, `scalbn`, `nextafter`, `remquo`) as
/// weak symbols that call these, so a strong definition elsewhere in the
/// link wins with no duplicate-symbol error. Stable Rust cannot emit weak
/// symbols, which is why the C names live in C. The C++ `operator new` and
/// `delete` in `runtime/operator_new_delete.cpp` call these names directly,
/// so they stay paired whatever `malloc` and `free` resolve to.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod exports {
    use std::ffi::{c_int, c_void};

    #[unsafe(no_mangle)]
    pub extern "C" fn __manifold3d_sys_malloc(size: usize) -> *mut c_void {
        super::c_malloc(size)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn __manifold3d_sys_aligned_alloc(align: usize, size: usize) -> *mut c_void {
        super::c_aligned_alloc(align, size)
    }

    /// # Safety
    ///
    /// `p` must be null or a live pointer from this allocator.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn __manifold3d_sys_free(p: *mut c_void) {
        // SAFETY: same contract.
        unsafe { super::c_free(p) }
    }

    /// C's `abort`, which manifold calls on a failed internal check. On
    /// this target it traps.
    #[unsafe(no_mangle)]
    pub extern "C" fn __manifold3d_sys_abort() -> ! {
        std::process::abort()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn __manifold3d_sys_nextafter(x: f64, y: f64) -> f64 {
        libm::nextafter(x, y)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn __manifold3d_sys_scalbn(x: f64, n: c_int) -> f64 {
        libm::scalbn(x, n)
    }

    /// # Safety
    ///
    /// `exp` must be valid for a write of one `int`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn __manifold3d_sys_frexp(x: f64, exp: *mut c_int) -> f64 {
        let (m, e) = libm::frexp(x);
        // SAFETY: the caller passes a writable `int`.
        unsafe { exp.write(e) };
        m
    }

    /// # Safety
    ///
    /// `quo` must be valid for a write of one `int`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn __manifold3d_sys_remquo(x: f64, y: f64, quo: *mut c_int) -> f64 {
        let (r, q) = libm::remquo(x, y);
        // SAFETY: the caller passes a writable `int`.
        unsafe { quo.write(q) };
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, System};
    use std::cell::Cell;

    /// The test binary's allocator: `System` plus the checks it does not
    /// make. The host's `System` ignores the layout passed to `dealloc`,
    /// so without this a free with the wrong size or alignment, which a
    /// stricter `#[global_allocator]` would turn into heap corruption,
    /// passes silently. Each block records its layout just before it, and
    /// the counters are per thread, so tests running in parallel do not
    /// see each other's blocks.
    struct Checked;

    thread_local! {
        /// Blocks allocated and not yet freed.
        static LIVE: Cell<isize> = const { Cell::new(0) };
        /// `dealloc` calls whose layout differs from the allocation's.
        static MISMATCHES: Cell<usize> = const { Cell::new(0) };
        /// Make the next allocation fail.
        static FAIL_NEXT: Cell<bool> = const { Cell::new(false) };
    }

    /// Room for the recorded `[size, align]` in front of each block.
    fn prefix(layout: Layout) -> usize {
        layout.align().max(2 * size_of::<usize>())
    }

    // SAFETY: blocks come from `System` with a layout derived only from
    // the caller's, the user pointer is aligned to the caller's alignment
    // and has `layout.size()` bytes behind it, and `dealloc` frees with
    // the layout `alloc` used, read back from the block itself.
    unsafe impl GlobalAlloc for Checked {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if FAIL_NEXT.replace(false) {
                return ptr::null_mut();
            }
            let pre = prefix(layout);
            let Ok(inner) = Layout::from_size_align(pre + layout.size(), pre) else {
                return ptr::null_mut();
            };
            // SAFETY: `inner` has a non-zero size, at least `pre`.
            let base = unsafe { System.alloc(inner) };
            if base.is_null() {
                return base;
            }
            // SAFETY: `pre <= inner.size()`.
            let user = unsafe { base.add(pre) };
            // SAFETY: `pre >= 2 * size_of::<usize>()` and `user` is
            // aligned to `pre`, so this is in bounds and aligned.
            let rec = unsafe { user.cast::<[usize; 2]>().sub(1) };
            // SAFETY: as above.
            unsafe { rec.write([layout.size(), layout.align()]) };
            LIVE.set(LIVE.get() + 1);
            user
        }

        unsafe fn dealloc(&self, user: *mut u8, layout: Layout) {
            // SAFETY: `user` came from `alloc`, which recorded the layout.
            let rec = unsafe { user.cast::<[usize; 2]>().sub(1) };
            // SAFETY: as above.
            let [size, align] = unsafe { rec.read() };
            if [size, align] != [layout.size(), layout.align()] {
                MISMATCHES.set(MISMATCHES.get() + 1);
            }
            let pre = prefix(Layout::from_size_align(size, align).unwrap());
            // SAFETY: `alloc` returned `base + pre`.
            let base = unsafe { user.sub(pre) };
            // SAFETY: `alloc` passed this layout to `System`.
            let inner = unsafe { Layout::from_size_align_unchecked(pre + size, pre) };
            // SAFETY: `base` is live and was allocated with `inner`.
            unsafe { System.dealloc(base, inner) };
            LIVE.set(LIVE.get() - 1);
        }
    }

    #[global_allocator]
    static ALLOCATOR: Checked = Checked;

    /// Run `f`, then fail if it leaked a block or freed one with a layout
    /// other than the one it was allocated with.
    fn checked(f: impl FnOnce()) {
        let (live, bad) = (LIVE.get(), MISMATCHES.get());
        f();
        assert_eq!(MISMATCHES.get() - bad, 0, "dealloc with the wrong layout");
        assert_eq!(LIVE.get() - live, 0, "blocks leaked");
    }

    fn aligned(p: *mut c_void, align: usize) -> bool {
        (p as usize) % align == 0
    }

    /// Fill `n` bytes at `p` with a pattern derived from `seed`.
    fn fill(p: *mut c_void, n: usize, seed: u8) {
        // SAFETY: callers pass a block of at least `n` bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(p.cast::<u8>(), n) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8);
        }
    }

    fn check(p: *mut c_void, n: usize, seed: u8) -> bool {
        // SAFETY: callers pass a block of at least `n` initialized bytes.
        let bytes = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n) };
        bytes
            .iter()
            .enumerate()
            .all(|(i, &b)| b == seed.wrapping_add(i as u8))
    }

    #[test]
    fn malloc_is_aligned_and_usable() {
        checked(|| {
            for size in [0, 1, 7, 16, 17, 1000, 1 << 20] {
                let p = c_malloc(size);
                assert!(!p.is_null(), "malloc({size})");
                assert!(aligned(p, MIN_ALIGN), "malloc({size}) = {p:p}");
                fill(p, size, 3);
                assert!(check(p, size, 3));
                // SAFETY: `p` came from `c_malloc`.
                unsafe { c_free(p) };
            }
        });
    }

    #[test]
    fn malloc_zero_gives_distinct_pointers() {
        checked(|| {
            let a = c_malloc(0);
            let b = c_malloc(0);
            assert!(!a.is_null() && !b.is_null());
            assert_ne!(a, b);
            // SAFETY: both came from `c_malloc`.
            unsafe { c_free(a) };
            // SAFETY: as above.
            unsafe { c_free(b) };
        });
    }

    #[test]
    fn free_null_is_a_no_op() {
        checked(|| {
            // SAFETY: null is allowed.
            unsafe { c_free(ptr::null_mut()) };
        });
    }

    #[test]
    fn aligned_alloc_honors_alignment() {
        checked(|| {
            for align in [1, 2, 8, 16, 32, 64, 4096, 1 << 16] {
                let p = c_aligned_alloc(align, 100);
                assert!(!p.is_null(), "aligned_alloc({align})");
                assert!(aligned(p, align.max(MIN_ALIGN)), "align {align}: {p:p}");
                fill(p, 100, 9);
                // SAFETY: `p` came from `c_aligned_alloc`.
                unsafe { c_free(p) };
            }
        });
    }

    #[test]
    fn aligned_alloc_rejects_bad_alignment() {
        checked(|| {
            for align in [0, 3, 24, 100] {
                assert!(c_aligned_alloc(align, 64).is_null(), "align {align}");
            }
        });
    }

    #[test]
    fn huge_requests_return_null() {
        checked(|| {
            assert!(c_malloc(usize::MAX).is_null());
            assert!(c_malloc(usize::MAX - MIN_ALIGN + 1).is_null());
            assert!(c_malloc(isize::MAX as usize).is_null());
            assert!(c_aligned_alloc(4096, usize::MAX - 100).is_null());
        });
    }

    #[test]
    fn allocator_failure_returns_null() {
        checked(|| {
            FAIL_NEXT.set(true);
            assert!(c_malloc(16).is_null());
            FAIL_NEXT.set(true);
            assert!(c_aligned_alloc(64, 16).is_null());
        });
    }

    /// runtime/next_prime.cpp, which libc++'s unordered containers call to
    /// size their bucket arrays. Only this target links it.
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    #[test]
    fn next_prime_finds_primes_up_to_the_largest_size_t_prime() {
        unsafe extern "C" {
            #[link_name = "_ZNSt3__112__next_primeEm"]
            safe fn next_prime(n: usize) -> usize;
        }
        for (n, prime) in [(0, 2), (2, 2), (3, 3), (8, 11), (9, 11), (24, 29)] {
            assert_eq!(next_prime(n), prime, "next_prime({n})");
        }
        // The largest prime below 2^32. Its trial divisors pass 65536,
        // where a 32-bit i * i wraps.
        assert_eq!(next_prime(4_294_967_290), 4_294_967_291);
        assert_eq!(next_prime(4_294_967_291), 4_294_967_291);
    }
}
