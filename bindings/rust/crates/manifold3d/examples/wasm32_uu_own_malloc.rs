//! A wasm32-unknown-unknown program that brings its own `malloc` and
//! `free`.
//!
//! manifold3d-sys defines the C allocator names and C++ `operator new`
//! and `delete` as weak symbols, so a program's own strong definitions
//! win, with no duplicate-symbol error. This example defines `malloc`,
//! `free`, `operator new(size_t)`, its nothrow form and
//! `operator delete(void*)` (a replaced `new` needs every form that can
//! hand a block to that `delete`), counts the calls, and exports
//! `smoke_run`, which does a boolean and returns the triangle count, or
//! -1 to -4 if manifold never called one of `malloc`, `free`, `new` and
//! `delete`. manifold's sized deletes must reach this `operator delete`, as
//! the standard says, or the run traps. Run it like the smoke example:
//!
//! ```sh
//! cargo build --example wasm32_uu_own_malloc \
//!     --target wasm32-unknown-unknown -p manifold3d \
//!     --no-default-features --features unstable-wasm-uu
//! node crates/manifold3d/wasm32-uu-runner/run.mjs \
//!     target/wasm32-unknown-unknown/debug/examples/wasm32_uu_own_malloc.wasm
//! ```
//!
//! On other targets it is a stub `main`, since defining `malloc` there
//! would replace the system's.

#![cfg_attr(all(target_arch = "wasm32", target_os = "unknown"), no_main)]

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod wasm32_uu {
    use std::alloc::{self, Layout};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use manifold3d::Manifold;

    static MALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
    static FREE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static NEW_CALLS: AtomicUsize = AtomicUsize::new(0);
    static DELETE_CALLS: AtomicUsize = AtomicUsize::new(0);

    /// Room in front of each block for its size, keeping the 16-byte
    /// alignment `malloc` promises.
    const HEADER: usize = 16;

    /// The one allocator behind all four replacements, uncounted, so each
    /// counter below moves only when manifold calls that function.
    fn alloc_block(size: usize) -> *mut c_void {
        let Some(total) = size.checked_add(HEADER) else {
            return std::ptr::null_mut();
        };
        let Ok(layout) = Layout::from_size_align(total, HEADER) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `layout` has a non-zero size, at least `HEADER`.
        let base = unsafe { alloc::alloc(layout) };
        if base.is_null() {
            return base.cast();
        }
        // SAFETY: `base` is aligned to 16 and has at least `HEADER` bytes.
        unsafe { base.cast::<usize>().write(total) };
        // SAFETY: `HEADER <= total`, so this stays in the block.
        unsafe { base.add(HEADER) }.cast()
    }

    /// # Safety
    ///
    /// `p` must be null or a live pointer from `alloc_block`.
    unsafe fn free_block(p: *mut c_void) {
        if p.is_null() {
            return;
        }
        // SAFETY: `alloc_block` returned `base + HEADER`.
        let base = unsafe { p.cast::<u8>().sub(HEADER) };
        // SAFETY: `alloc_block` wrote the total size at `base`.
        let total = unsafe { base.cast::<usize>().read() };
        // SAFETY: `alloc_block` built this layout from the same two values.
        let layout = unsafe { Layout::from_size_align_unchecked(total, HEADER) };
        // SAFETY: `alloc_block` allocated `base` with `layout`.
        unsafe { alloc::dealloc(base, layout) };
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn malloc(size: usize) -> *mut c_void {
        MALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        alloc_block(size)
    }

    /// # Safety
    ///
    /// `p` must be null or a live pointer from this `malloc`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn free(p: *mut c_void) {
        if !p.is_null() {
            FREE_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: same contract.
        unsafe { free_block(p) }
    }

    /// C++ `operator new(size_t)`.
    #[unsafe(export_name = "_Znwm")]
    pub extern "C" fn operator_new(size: usize) -> *mut c_void {
        NEW_CALLS.fetch_add(1, Ordering::Relaxed);
        let p = alloc_block(size);
        if p.is_null() {
            std::process::abort();
        }
        p
    }

    /// C++ `operator new(size_t, const std::nothrow_t&)`. Its blocks go
    /// to `operator delete(void*)` too, so it must come from the same
    /// allocator.
    #[unsafe(export_name = "_ZnwmRKSt9nothrow_t")]
    pub extern "C" fn operator_new_nothrow(size: usize, _tag: *const c_void) -> *mut c_void {
        NEW_CALLS.fetch_add(1, Ordering::Relaxed);
        alloc_block(size)
    }

    /// C++ `operator delete(void*)`. The sized form is not replaced: the
    /// default must forward here.
    ///
    /// # Safety
    ///
    /// `p` must be null or a live pointer from `operator_new`.
    #[unsafe(export_name = "_ZdlPv")]
    pub unsafe extern "C" fn operator_delete(p: *mut c_void) {
        if !p.is_null() {
            DELETE_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: same contract.
        unsafe { free_block(p) }
    }

    fn calls() -> [usize; 4] {
        [&MALLOC_CALLS, &FREE_CALLS, &NEW_CALLS, &DELETE_CALLS].map(|c| c.load(Ordering::Relaxed))
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn smoke_run() -> i32 {
        let before = calls();
        let tris = {
            let cube1 = Manifold::cube(1.0, 1.0, 1.0, true);
            let cube2 = cube1.translate(0.5, 0.5, 0.5);
            let merged = &cube1 + &cube2;
            merged.num_tri().min(i32::MAX as usize) as i32
        };
        // Every counter must have moved: manifold called this malloc,
        // free, operator new and operator delete.
        let after = calls();
        if let Some(i) = (0..4).find(|&i| after[i] == before[i]) {
            return -1 - i as i32;
        }
        tris
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn main() {
    eprintln!(
        "wasm32_uu_own_malloc only does something on wasm32-unknown-unknown.\n\
         See the comment at the top of the file."
    );
}
