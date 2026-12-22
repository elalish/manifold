//! Common types and error definitions.

use std::sync::Mutex;

use manifold3d_sys::ManifoldOpType;

/// Errors from manifold3d operations.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum CsgError {
    /// An error status from manifold3d. The message is upstream's text for
    /// the code, the same in every binding. Match the code, not the text.
    #[error("manifold3d status {0:?}: {msg}", msg = status_message(*.0))]
    ManifoldStatus(manifold3d_sys::ManifoldError),

    #[error("invalid input: {0}")]
    InvalidInput(String),
}

impl CsgError {
    pub(crate) fn from_status(status: manifold3d_sys::ManifoldError) -> Result<(), Self> {
        if status.is_ok() {
            Ok(())
        } else {
            Err(Self::ManifoldStatus(status))
        }
    }
}

/// Boolean operation type for generic manifold and cross-section booleans.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpType {
    /// Union/addition.
    Add,
    /// Difference/subtraction.
    Subtract,
    /// Intersection.
    Intersect,
}

impl OpType {
    pub(crate) const fn to_ffi(self) -> ManifoldOpType {
        match self {
            Self::Add => ManifoldOpType::Add,
            Self::Subtract => ManifoldOpType::Subtract,
            Self::Intersect => ManifoldOpType::Intersect,
        }
    }
}

/// Upstream's English description of `status`.
fn status_message(status: manifold3d_sys::ManifoldError) -> String {
    // SAFETY: manifold_error_string takes any value and returns a pointer to
    // a static, NUL-terminated string.
    let ptr = unsafe { manifold3d_sys::manifold_error_string(status) };
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: ptr is non-null and points to a static NUL-terminated string.
    let msg = unsafe { std::ffi::CStr::from_ptr(ptr) };
    msg.to_string_lossy().into_owned()
}

pub(crate) type PanicPayload = Box<dyn std::any::Any + Send + 'static>;

/// State for a batch warp callback, which upstream calls at most once.
pub(crate) struct BatchContext<F> {
    pub(crate) f: Option<F>,
    pub(crate) panic: Option<PanicPayload>,
}

/// Trampoline for `manifold_warp_batch` (`N = 3`) and
/// `manifold_cross_section_warp_batch` (`N = 2`). It hands the closure the
/// interleaved coordinates as a slice of `N`-element points.
pub(crate) unsafe extern "C" fn batch_trampoline<F, const N: usize>(
    data: *mut f64,
    count: usize,
    ctx: *mut std::ffi::c_void,
) where
    F: FnOnce(&mut [[f64; N]]),
{
    // SAFETY: ctx was created from a &mut BatchContext<F> by the caller,
    // which keeps it alive and unaliased for the duration of the FFI call
    // that invokes this trampoline.
    let ctx = unsafe { &mut *(ctx as *mut BatchContext<F>) };
    let Some(f) = ctx.f.take() else { return };
    let points: &mut [[f64; N]] = if count == 0 || data.is_null() {
        &mut []
    } else {
        // SAFETY: upstream passes `count` points of `N` interleaved doubles,
        // valid and exclusively ours for the duration of this call.
        // `[f64; N]` has the same layout and alignment as `N` doubles.
        unsafe { std::slice::from_raw_parts_mut(data.cast::<[f64; N]>(), count) }
    };
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(points))) {
        ctx.panic = Some(payload);
    }
}

pub(crate) fn store_panic(slot: &Mutex<Option<PanicPayload>>, payload: PanicPayload) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(payload);
    }
}

pub(crate) fn take_stored_panic(slot: &Mutex<Option<PanicPayload>>) -> Option<PanicPayload> {
    slot.lock().unwrap_or_else(|e| e.into_inner()).take()
}
