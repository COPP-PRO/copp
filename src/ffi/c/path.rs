//! C ABI wrappers for path construction and evaluation.

use crate::ffi::c::core::borrow::{AtomicBorrow, ReadBorrowGuard};
use crate::ffi::c::core::status::{
    current_last_error_message_lossy, panic_to_status, set_last_error_message,
};
use crate::ffi::c::core::types::{check_distinct_outs, check_distinct_pair, checked_out_ptr};
use crate::ffi::c::{
    CoppMatrixF64, CoppMatrixViewF64, CoppSliceF64, CoppSliceUsize, CoppStatus, CoppVecF64,
    CoppVecUsize,
};
use crate::path::{
    Jet3, OutOfRangeMode, Parametrization, Path, PathEvaluator2nd, PathEvaluator3rd,
    SmoothingConfig, SmoothingReport, SmoothingTolerance, SplineConfig,
};
use nalgebra::DMatrix;
use std::{
    cell::{RefCell, UnsafeCell},
    ffi::c_void,
    ops::Deref,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
    sync::{Arc, Mutex, TryLockError},
};

thread_local! {
    static CALLBACK_FAILURE: RefCell<Option<(CoppStatus, String)>> = const { RefCell::new(None) };
}

/// Record the status of a failed C callback, so that the call that ran it
/// reports this status instead of the generic error it caused.
pub(crate) fn record_callback_failure(status: CoppStatus) -> String {
    let detail = current_last_error_message_lossy()
        .filter(|message| !message.is_empty())
        .unwrap_or_else(|| status.message().to_string_lossy().into_owned());
    let _ = CALLBACK_FAILURE.try_with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            *slot = Some((status, detail.clone()));
        }
    });
    detail
}

fn take_callback_failure() -> Option<(CoppStatus, String)> {
    CALLBACK_FAILURE
        .try_with(|slot| slot.try_borrow_mut().ok().and_then(|mut s| s.take()))
        .ok()
        .flatten()
}

fn restore_callback_failure(previous: Option<(CoppStatus, String)>) {
    let _ = CALLBACK_FAILURE.try_with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            *slot = previous;
        }
    });
}

/// Run `run`, which may call C callbacks, and map its error.
///
/// When a callback failed during `run`, the error is reported with the status
/// and message of that callback; otherwise `map_error` converts it.
pub(crate) fn with_callback_scope<T, E>(
    run: impl FnOnce() -> Result<T, E>,
    map_error: impl FnOnce(E) -> CoppStatus,
) -> Result<T, CoppStatus> {
    let previous = take_callback_failure();
    let outcome = run();
    let callback_failure = take_callback_failure();
    restore_callback_failure(previous);
    match outcome {
        Ok(value) => Ok(value),
        Err(error) => {
            if let Some((status, detail)) = callback_failure {
                set_last_error_message(status, detail);
                Err(status)
            } else {
                Err(map_error(error))
            }
        }
    }
}

fn resize_scratch_buffer<T: Clone>(
    vec: &mut Vec<T>,
    new_len: usize,
    fill: T,
) -> Result<(), crate::diag::PathError> {
    if new_len > vec.len() {
        vec.try_reserve(new_len - vec.len())
            .map_err(|_| crate::diag::PathError::EvaluatorError {
                message: format!("failed to allocate path callback scratch buffer of length {new_len}"),
            })?;
    }
    vec.resize(new_len, fill);
    Ok(())
}

/// Opaque C handle for a library-owned `Path`.
///
/// Create with `copp_path_from_line_segment`, `copp_path_from_polyline_legs`,
/// `copp_path_from_waypoints_interpolating`,
/// `copp_path_from_waypoints_fitting`, `copp_path_from_parametric`,
/// `copp_path_from_evaluator_2nd`, or `copp_path_from_evaluator_3rd` and
/// release exactly once with `copp_path_free`. C callers must not inspect or
/// allocate this type directly.
///
/// A path instance created by `copp_robot_track_path` shares the path, so the
/// handle can be freed while such instances are still in use.
pub struct CoppPath;

// The path is shared with the path instances that track it, so freeing the
// handle never invalidates an instance.
struct CoppPathInner {
    borrows: AtomicBorrow,
    path: UnsafeCell<Arc<Path>>,
}

impl CoppPathInner {
    #[inline]
    fn new(path: Path) -> Self {
        Self {
            borrows: AtomicBorrow::new(),
            path: UnsafeCell::new(Arc::new(path)),
        }
    }
}

pub(crate) struct CoppPathReadGuard<'a> {
    path: *const Arc<Path>,
    _guard: ReadBorrowGuard<'a>,
}

impl CoppPathReadGuard<'_> {
    /// Share the path, for a path instance that tracks it.
    pub(crate) fn shared(&self) -> Arc<Path> {
        // SAFETY: Same borrow as `deref`.
        Arc::clone(unsafe { &*self.path })
    }
}

impl Deref for CoppPathReadGuard<'_> {
    type Target = Path;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        // SAFETY: `_guard` holds a shared borrow token on `AtomicBorrow`, so
        // no exclusive borrow or deallocation can occur while `self` is alive.
        unsafe { &*self.path }
    }
}

/// C-compatible third-order automatic-differentiation scalar.
///
/// `v` stores the scalar value, while `d1`, `d2`, and `d3` store derivatives
/// with respect to the path parameter `s`. Parametric path callbacks receive a
/// seeded value (`d1 = 1`) and should return one `CoppJet3` per path dimension.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CoppJet3 {
    /// Function value.
    pub v: f64,
    /// First derivative with respect to `s`.
    pub d1: f64,
    /// Second derivative with respect to `s`.
    pub d2: f64,
    /// Third derivative with respect to `s`.
    pub d3: f64,
}

impl From<Jet3> for CoppJet3 {
    #[inline(always)]
    fn from(value: Jet3) -> Self {
        Self {
            v: value.v,
            d1: value.d1,
            d2: value.d2,
            d3: value.d3,
        }
    }
}

impl From<CoppJet3> for Jet3 {
    #[inline(always)]
    fn from(value: CoppJet3) -> Self {
        Self {
            v: value.v,
            d1: value.d1,
            d2: value.d2,
            d3: value.d3,
        }
    }
}

/// C callback for evaluating a scalar-parametric path with automatic derivatives.
///
/// The callback receives one seeded [`CoppJet3`] path parameter and must write
/// `dim` [`CoppJet3`] values into `q`. COPP extracts each returned value and
/// its first three derivatives to serve the existing path evaluation and robot
/// sampling APIs.
pub type CoppPathParametricFn = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        dim: usize,
        s: CoppJet3,
        q: *mut CoppJet3,
    ) -> CoppStatus,
>;

/// C callback for evaluating `q`, `dq`, and `ddq`.
///
/// The callback receives `n` path samples in `s` and must write column-major
/// `dim x n` matrices into `q`, `dq`, and `ddq`.
pub type CoppPathEvaluate2ndFn = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        dim: usize,
        n: usize,
        s: *const f64,
        q: *mut f64,
        dq: *mut f64,
        ddq: *mut f64,
    ) -> CoppStatus,
>;

/// C callback for evaluating `q`, `dq`, `ddq`, and `dddq`.
///
/// The callback receives `n` path samples in `s` and must write column-major
/// `dim x n` matrices into `q`, `dq`, `ddq`, and `dddq`.
pub type CoppPathEvaluate3rdFn = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        dim: usize,
        n: usize,
        s: *const f64,
        q: *mut f64,
        dq: *mut f64,
        ddq: *mut f64,
        dddq: *mut f64,
    ) -> CoppStatus,
>;

#[derive(Default)]
struct CallbackScratch {
    dq: Vec<f64>,
    ddq: Vec<f64>,
    dddq: Vec<f64>,
    q_jet: Vec<CoppJet3>,
}

struct CoppParametricPathEvaluator {
    dim: usize,
    evaluate: unsafe extern "C" fn(
        user_data: *mut c_void,
        dim: usize,
        s: CoppJet3,
        q: *mut CoppJet3,
    ) -> CoppStatus,
    user_data: *mut c_void,
    scratch: Mutex<CallbackScratch>,
}

// SAFETY: Calls into the C callback are serialized by `scratch`. The callback
// and `user_data` must remain valid until the path is released (its handle and
// every path instance that tracks it); any concurrent access to the
// pointed-to user data outside COPP is the caller's responsibility.
unsafe impl Send for CoppParametricPathEvaluator {}
// SAFETY: Same reasoning as `Send`; shared evaluator references serialize
// callback calls before touching the opaque C user data.
unsafe impl Sync for CoppParametricPathEvaluator {}

impl CoppParametricPathEvaluator {
    #[inline(always)]
    fn check_output_len(
        &self,
        s: &[f64],
        buffers: &[&[f64]],
    ) -> Result<(), crate::diag::PathError> {
        let Some(expected) = self.dim.checked_mul(s.len()) else {
            return Err(crate::diag::PathError::DimensionMismatch);
        };
        if buffers.iter().any(|buffer| buffer.len() != expected) {
            return Err(crate::diag::PathError::DimensionMismatch);
        }
        Ok(())
    }

    #[inline(always)]
    fn try_scratch(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, CallbackScratch>, crate::diag::PathError> {
        match self.scratch.try_lock() {
            Ok(guard) => Ok(guard),
            Err(TryLockError::WouldBlock) => Err(crate::diag::PathError::EvaluatorError {
                message: "reentrant or concurrent path callback invocation".to_string(),
            }),
            Err(TryLockError::Poisoned(_)) => Err(crate::diag::PathError::EvaluatorError {
                message: "path callback scratch state is poisoned".to_string(),
            }),
        }
    }

    fn evaluate_common(
        &self,
        s: &[f64],
        q: &mut [f64],
        mut dq: Option<&mut [f64]>,
        mut ddq: Option<&mut [f64]>,
        mut dddq: Option<&mut [f64]>,
    ) -> Result<(), crate::diag::PathError> {
        {
            let mut buffers: [&[f64]; 4] = [&*q, &[], &[], &[]];
            let mut count = 1usize;
            if let Some(buffer) = dq.as_deref() {
                buffers[count] = buffer;
                count += 1;
            }
            if let Some(buffer) = ddq.as_deref() {
                buffers[count] = buffer;
                count += 1;
            }
            if let Some(buffer) = dddq.as_deref() {
                buffers[count] = buffer;
                count += 1;
            }
            self.check_output_len(s, &buffers[..count])?;
        }

        let mut scratch = self.try_scratch()?;
        resize_scratch_buffer(&mut scratch.q_jet, self.dim, CoppJet3::default())?;

        for (col, &s_value) in s.iter().enumerate() {
            scratch.q_jet.fill(CoppJet3 {
                v: f64::NAN,
                d1: f64::NAN,
                d2: f64::NAN,
                d3: f64::NAN,
            });
            let seed = CoppJet3::from(Jet3::seed(s_value));
            let status = {
                // SAFETY: The C ABI contract requires the callback to remain valid
                // until `copp_path_free` and to write exactly `dim` `CoppJet3`
                // values into `q`.
                unsafe {
                    (self.evaluate)(self.user_data, self.dim, seed, scratch.q_jet.as_mut_ptr())
                }
            };
            CoppCallbackPathEvaluator2nd::callback_status(status)?;

            for (row, &jet) in scratch.q_jet.iter().enumerate().take(self.dim) {
                if !jet.v.is_finite()
                    || (dq.is_some() && !jet.d1.is_finite())
                    || (ddq.is_some() && !jet.d2.is_finite())
                    || (dddq.is_some() && !jet.d3.is_finite())
                {
                    return Err(crate::diag::PathError::EvaluatorError {
                        message: "parametric path callback returned non-finite coordinates or derivatives".to_owned(),
                    });
                }
                let idx = row + col * self.dim;
                q[idx] = jet.v;
                if let Some(buffer) = dq.as_deref_mut() {
                    buffer[idx] = jet.d1;
                }
                if let Some(buffer) = ddq.as_deref_mut() {
                    buffer[idx] = jet.d2;
                }
                if let Some(buffer) = dddq.as_deref_mut() {
                    buffer[idx] = jet.d3;
                }
            }
        }

        Ok(())
    }
}

impl PathEvaluator2nd for CoppParametricPathEvaluator {
    #[inline(always)]
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate_q(&self, s: &[f64], q: &mut [f64]) -> Result<(), crate::diag::PathError> {
        self.evaluate_common(s, q, None, None, None)
    }

    fn evaluate_up_to_2nd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
    ) -> Result<(), crate::diag::PathError> {
        self.evaluate_common(s, q, Some(dq), Some(ddq), None)
    }
}

impl PathEvaluator3rd for CoppParametricPathEvaluator {
    fn evaluate_up_to_3rd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
        dddq: &mut [f64],
    ) -> Result<(), crate::diag::PathError> {
        self.evaluate_common(s, q, Some(dq), Some(ddq), Some(dddq))
    }
}

struct CoppCallbackPathEvaluator2nd {
    dim: usize,
    evaluate_2nd: unsafe extern "C" fn(
        user_data: *mut c_void,
        dim: usize,
        n: usize,
        s: *const f64,
        q: *mut f64,
        dq: *mut f64,
        ddq: *mut f64,
    ) -> CoppStatus,
    user_data: *mut c_void,
    scratch: Mutex<CallbackScratch>,
}

// SAFETY: Calls into the C callback are serialized by `scratch`. The C ABI
// contract requires the callback and `user_data` to remain valid until the
// path is released (its handle and every path instance that tracks it);
// concurrent use of the pointed-to user data outside COPP is still the
// caller's responsibility.
unsafe impl Send for CoppCallbackPathEvaluator2nd {}
// SAFETY: Same reasoning as `Send`; shared references serialize callback calls
// before touching the opaque C user data.
unsafe impl Sync for CoppCallbackPathEvaluator2nd {}

impl CoppCallbackPathEvaluator2nd {
    #[inline(always)]
    fn check_output_len(
        &self,
        s: &[f64],
        buffers: &[&[f64]],
    ) -> Result<(), crate::diag::PathError> {
        let expected = self
            .dim
            .checked_mul(s.len())
            .ok_or(crate::diag::PathError::DimensionMismatch)?;
        if buffers.iter().any(|buffer| buffer.len() != expected) {
            return Err(crate::diag::PathError::DimensionMismatch);
        }
        Ok(())
    }

    #[inline(always)]
    fn try_scratch(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, CallbackScratch>, crate::diag::PathError> {
        match self.scratch.try_lock() {
            Ok(guard) => Ok(guard),
            Err(TryLockError::WouldBlock) => Err(crate::diag::PathError::EvaluatorError {
                message: "reentrant or concurrent path callback invocation".to_string(),
            }),
            Err(TryLockError::Poisoned(_)) => Err(crate::diag::PathError::EvaluatorError {
                message: "path callback scratch state is poisoned".to_string(),
            }),
        }
    }

    #[inline(always)]
    fn callback_status(status: CoppStatus) -> Result<(), crate::diag::PathError> {
        if status == CoppStatus::Ok {
            Ok(())
        } else {
            let detail = record_callback_failure(status);
            Err(crate::diag::PathError::EvaluatorError { message: detail })
        }
    }
}

impl PathEvaluator2nd for CoppCallbackPathEvaluator2nd {
    #[inline(always)]
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate_q(&self, s: &[f64], q: &mut [f64]) -> Result<(), crate::diag::PathError> {
        self.check_output_len(s, &[q])?;
        let mut scratch = self.try_scratch()?;
        resize_scratch_buffer(&mut scratch.dq, q.len(), f64::NAN)?;
        resize_scratch_buffer(&mut scratch.ddq, q.len(), f64::NAN)?;
        q.fill(f64::NAN);
        scratch.dq.fill(f64::NAN);
        scratch.ddq.fill(f64::NAN);
        let status = {
            // SAFETY: The C ABI contract requires the callback to remain valid
            // until `copp_path_free` and to write exactly the provided buffers.
            unsafe {
                (self.evaluate_2nd)(
                    self.user_data,
                    self.dim,
                    s.len(),
                    s.as_ptr(),
                    q.as_mut_ptr(),
                    scratch.dq.as_mut_ptr(),
                    scratch.ddq.as_mut_ptr(),
                )
            }
        };
        Self::callback_status(status)?;
        if q.iter().any(|v| !v.is_finite()) {
            return Err(crate::diag::PathError::EvaluatorError {
                message: "path callback returned non-finite coordinates".to_owned(),
            });
        }
        Ok(())
    }

    fn evaluate_up_to_2nd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
    ) -> Result<(), crate::diag::PathError> {
        self.check_output_len(s, &[q, dq, ddq])?;
        let _scratch = self.try_scratch()?;
        q.fill(f64::NAN);
        dq.fill(f64::NAN);
        ddq.fill(f64::NAN);
        let status = {
            // SAFETY: The C ABI contract requires the callback to remain valid
            // until `copp_path_free` and to write exactly the provided buffers.
            unsafe {
                (self.evaluate_2nd)(
                    self.user_data,
                    self.dim,
                    s.len(),
                    s.as_ptr(),
                    q.as_mut_ptr(),
                    dq.as_mut_ptr(),
                    ddq.as_mut_ptr(),
                )
            }
        };
        Self::callback_status(status)?;
        if [q, dq, ddq].iter().any(|buf| buf.iter().any(|v| !v.is_finite())) {
            return Err(crate::diag::PathError::EvaluatorError {
                message: "path callback returned non-finite coordinates or derivatives".to_owned(),
            });
        }
        Ok(())
    }
}

struct CoppCallbackPathEvaluator3rd {
    dim: usize,
    evaluate_2nd: CoppPathEvaluate2ndFn,
    evaluate_3rd: unsafe extern "C" fn(
        user_data: *mut c_void,
        dim: usize,
        n: usize,
        s: *const f64,
        q: *mut f64,
        dq: *mut f64,
        ddq: *mut f64,
        dddq: *mut f64,
    ) -> CoppStatus,
    user_data: *mut c_void,
    scratch: Mutex<CallbackScratch>,
}

// SAFETY: Callback calls are serialized by `scratch`, with the same C ABI
// validity requirements as `CoppCallbackPathEvaluator2nd`.
unsafe impl Send for CoppCallbackPathEvaluator3rd {}
// SAFETY: Same reasoning as `Send`.
unsafe impl Sync for CoppCallbackPathEvaluator3rd {}

impl CoppCallbackPathEvaluator3rd {
    #[inline(always)]
    fn check_output_len(
        &self,
        s: &[f64],
        buffers: &[&[f64]],
    ) -> Result<(), crate::diag::PathError> {
        let expected = self
            .dim
            .checked_mul(s.len())
            .ok_or(crate::diag::PathError::DimensionMismatch)?;
        if buffers.iter().any(|buffer| buffer.len() != expected) {
            return Err(crate::diag::PathError::DimensionMismatch);
        }
        Ok(())
    }

    #[inline(always)]
    fn try_scratch(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, CallbackScratch>, crate::diag::PathError> {
        match self.scratch.try_lock() {
            Ok(guard) => Ok(guard),
            Err(TryLockError::WouldBlock) => Err(crate::diag::PathError::EvaluatorError {
                message: "reentrant or concurrent path callback invocation".to_string(),
            }),
            Err(TryLockError::Poisoned(_)) => Err(crate::diag::PathError::EvaluatorError {
                message: "path callback scratch state is poisoned".to_string(),
            }),
        }
    }
}

impl PathEvaluator2nd for CoppCallbackPathEvaluator3rd {
    #[inline(always)]
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate_q(&self, s: &[f64], q: &mut [f64]) -> Result<(), crate::diag::PathError> {
        self.check_output_len(s, &[q])?;
        let mut scratch = self.try_scratch()?;
        resize_scratch_buffer(&mut scratch.dq, q.len(), f64::NAN)?;
        resize_scratch_buffer(&mut scratch.ddq, q.len(), f64::NAN)?;
        q.fill(f64::NAN);
        scratch.dq.fill(f64::NAN);
        scratch.ddq.fill(f64::NAN);
        let status = if let Some(evaluate_2nd) = self.evaluate_2nd {
            // SAFETY: The C ABI contract requires the callback to remain valid
            // until `copp_path_free` and to write exactly the provided buffers.
            unsafe {
                evaluate_2nd(
                    self.user_data,
                    self.dim,
                    s.len(),
                    s.as_ptr(),
                    q.as_mut_ptr(),
                    scratch.dq.as_mut_ptr(),
                    scratch.ddq.as_mut_ptr(),
                )
            }
        } else {
            resize_scratch_buffer(&mut scratch.dddq, q.len(), f64::NAN)?;
            scratch.dddq.fill(f64::NAN);
            // SAFETY: Same callback contract as above; derivative buffers are
            // temporary because the caller only requested position.
            unsafe {
                (self.evaluate_3rd)(
                    self.user_data,
                    self.dim,
                    s.len(),
                    s.as_ptr(),
                    q.as_mut_ptr(),
                    scratch.dq.as_mut_ptr(),
                    scratch.ddq.as_mut_ptr(),
                    scratch.dddq.as_mut_ptr(),
                )
            }
        };
        CoppCallbackPathEvaluator2nd::callback_status(status)?;
        if q.iter().any(|v| !v.is_finite()) {
            return Err(crate::diag::PathError::EvaluatorError {
                message: "path callback returned non-finite coordinates".to_owned(),
            });
        }
        Ok(())
    }

    fn evaluate_up_to_2nd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
    ) -> Result<(), crate::diag::PathError> {
        self.check_output_len(s, &[q, dq, ddq])?;
        let mut scratch = self.try_scratch()?;
        q.fill(f64::NAN);
        dq.fill(f64::NAN);
        ddq.fill(f64::NAN);
        let status = if let Some(evaluate_2nd) = self.evaluate_2nd {
            // SAFETY: The C ABI contract requires the callback to remain valid
            // until `copp_path_free` and to write exactly the provided buffers.
            unsafe {
                evaluate_2nd(
                    self.user_data,
                    self.dim,
                    s.len(),
                    s.as_ptr(),
                    q.as_mut_ptr(),
                    dq.as_mut_ptr(),
                    ddq.as_mut_ptr(),
                )
            }
        } else {
            resize_scratch_buffer(&mut scratch.dddq, q.len(), f64::NAN)?;
            scratch.dddq.fill(f64::NAN);
            // SAFETY: Same callback contract as above; `dddq` is a temporary
            // buffer because the caller only requested derivatives up to 2nd.
            unsafe {
                (self.evaluate_3rd)(
                    self.user_data,
                    self.dim,
                    s.len(),
                    s.as_ptr(),
                    q.as_mut_ptr(),
                    dq.as_mut_ptr(),
                    ddq.as_mut_ptr(),
                    scratch.dddq.as_mut_ptr(),
                )
            }
        };
        CoppCallbackPathEvaluator2nd::callback_status(status)?;
        if [q, dq, ddq].iter().any(|buf| buf.iter().any(|v| !v.is_finite())) {
            return Err(crate::diag::PathError::EvaluatorError {
                message: "path callback returned non-finite coordinates or derivatives".to_owned(),
            });
        }
        Ok(())
    }
}

impl PathEvaluator3rd for CoppCallbackPathEvaluator3rd {
    fn evaluate_up_to_3rd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
        dddq: &mut [f64],
    ) -> Result<(), crate::diag::PathError> {
        self.check_output_len(s, &[q, dq, ddq, dddq])?;
        let _scratch = self.try_scratch()?;
        q.fill(f64::NAN);
        dq.fill(f64::NAN);
        ddq.fill(f64::NAN);
        dddq.fill(f64::NAN);
        let status = {
            // SAFETY: The C ABI contract requires the callback to remain valid
            // until `copp_path_free` and to write exactly the provided buffers.
            unsafe {
                (self.evaluate_3rd)(
                    self.user_data,
                    self.dim,
                    s.len(),
                    s.as_ptr(),
                    q.as_mut_ptr(),
                    dq.as_mut_ptr(),
                    ddq.as_mut_ptr(),
                    dddq.as_mut_ptr(),
                )
            }
        };
        CoppCallbackPathEvaluator2nd::callback_status(status)?;
        if [q, dq, ddq, dddq]
            .iter()
            .any(|buf| buf.iter().any(|v| !v.is_finite()))
        {
            return Err(crate::diag::PathError::EvaluatorError {
                message: "path callback returned non-finite coordinates or derivatives".to_owned(),
            });
        }
        Ok(())
    }
}

/// C ABI path out-of-range behavior.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoppPathOutOfRangeMode(pub i32);

#[allow(non_upper_case_globals)]
impl CoppPathOutOfRangeMode {
    /// Return an error when a query parameter is outside `[s_min, s_max]`.
    pub const Error: Self = Self(0);
    /// Clamp query parameters into `[s_min, s_max]`.
    pub const Clamp: Self = Self(1);
}

impl TryFrom<CoppPathOutOfRangeMode> for OutOfRangeMode {
    type Error = CoppStatus;

    fn try_from(mode: CoppPathOutOfRangeMode) -> Result<Self, CoppStatus> {
        match mode {
            CoppPathOutOfRangeMode::Error => Ok(Self::Error),
            CoppPathOutOfRangeMode::Clamp => Ok(Self::Clamp),
            other => {
                set_last_error_message(
                    CoppStatus::InvalidArgument,
                    format!(
                        "out_of_range_mode = {} is not a valid CoppPathOutOfRangeMode value",
                        other.0
                    ),
                );
                Err(CoppStatus::InvalidArgument)
            }
        }
    }
}

impl From<OutOfRangeMode> for CoppPathOutOfRangeMode {
    fn from(mode: OutOfRangeMode) -> Self {
        match mode {
            OutOfRangeMode::Error => Self::Error,
            OutOfRangeMode::Clamp => Self::Clamp,
        }
    }
}

/// C ABI waypoint-spline parametrization.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoppPathParametrization(pub i32);

#[allow(non_upper_case_globals)]
impl CoppPathParametrization {
    /// Uniform parameter spacing between waypoints.
    pub const Uniform: Self = Self(0);
}

impl TryFrom<CoppPathParametrization> for Parametrization {
    type Error = CoppStatus;

    fn try_from(parametrization: CoppPathParametrization) -> Result<Self, Self::Error> {
        match parametrization {
            CoppPathParametrization::Uniform => Ok(Self::Uniform),
            other => {
                set_last_error_message(
                    CoppStatus::InvalidArgument,
                    format!(
                        "parametrization = {} is not a valid CoppPathParametrization value",
                        other.0
                    ),
                );
                Err(CoppStatus::InvalidArgument)
            }
        }
    }
}

/// Options for waypoint spline path construction.
///
/// `start_state` and `end_state` are optional matrix views of shape `dim x m`
/// with `m = (order - 1) / 2`. They set the derivatives of the path at `s_min`
/// and `s_max`. Column `r` (0-based) stores the `(r + 1)`-th derivative with
/// respect to `s`, multiplied by `h^(r+1) / (r+1)!`, where
/// `h = (s_max - s_min) / (n_points - 1)` is the parameter step between
/// adjacent waypoints. For order 5, column 0 is `h * dq/ds` and column 1 is
/// `h^2 / 2 * d^2q/ds^2`.
///
/// Use an empty matrix view (`data = NULL`, `rows = cols = 0`), such as
/// `COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(NULL, 0, 0)` from C, for zero boundary
/// derivatives.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoppPathOptions {
    /// Spline order. Must be odd and at least 3. Common values are 3, 5, and 7.
    pub order: usize,
    /// Lower bound of the path parameter range.
    pub s_min: f64,
    /// Upper bound of the path parameter range.
    pub s_max: f64,
    /// Behavior for out-of-range path evaluation.
    pub out_of_range_mode: CoppPathOutOfRangeMode,
    /// Waypoint parametrization mode.
    pub parametrization: CoppPathParametrization,
    /// Scaled boundary derivatives at `s_min`, or empty for zero boundary
    /// derivatives. See `CoppPathOptions` for the scaling.
    pub start_state: CoppMatrixViewF64,
    /// Scaled boundary derivatives at `s_max`, or empty for zero boundary
    /// derivatives. See `CoppPathOptions` for the scaling.
    pub end_state: CoppMatrixViewF64,
}

impl CoppPathOptions {
    fn default_for_range(s_min: f64, s_max: f64) -> Self {
        Self {
            order: 5,
            s_min,
            s_max,
            out_of_range_mode: CoppPathOutOfRangeMode::Error,
            parametrization: CoppPathParametrization::Uniform,
            start_state: CoppMatrixViewF64::empty(),
            end_state: CoppMatrixViewF64::empty(),
        }
    }

    unsafe fn to_spline_config(self) -> Result<SplineConfig, CoppStatus> {
        Ok(SplineConfig {
            order: self.order,
            parametrization: self.parametrization.try_into()?,
            s_min: self.s_min,
            s_max: self.s_max,
            out_of_range_mode: self.out_of_range_mode.try_into()?,
            // SAFETY: The C ABI contract requires non-empty matrix views to
            // point to valid `double` arrays for their declared layouts.
            start_state: unsafe { optional_matrix(self.start_state)? },
            end_state: unsafe { optional_matrix(self.end_state)? },
        })
    }
}

/// Options for tolerance-bounded waypoint fitting.
///
/// Use `copp_smoothing_default_options` first, then override only the fields
/// you need. Empty borrowed slices (`data = NULL`, `len = 0`) select the
/// documented defaults. Borrowed slices are read only during
/// `copp_path_from_waypoints_fitting`; the returned path does not keep them.
///
/// This options type is currently unstable: its fields and layout may change
/// as additional waypoint path-construction algorithms are introduced.
///
/// # Example
/// The example below fits translational rows `0..=2` to `1e-3` input units and
/// rotary rows `3..=4` to `1e-2` input units. Tolerance entries follow `axes`
/// order.
///
/// ```c
/// size_t axes[] = {0, 1, 2, 3, 4};
/// double tolerances[] = {1e-3, 1e-3, 1e-3, 1e-2, 1e-2};
/// struct CoppSmoothingOptions options;
/// check(copp_smoothing_default_options(&options));
/// options.axes = (struct CoppSliceUsize){axes, 5};
/// options.tolerance_per_axis = (struct CoppSliceF64){tolerances, 5};
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoppSmoothingOptions {
    /// Absolute tolerance broadcast to every selected axis when
    /// `tolerance_per_axis` is empty.
    ///
    /// The value is expressed in each selected row's input units and must be
    /// finite and strictly positive. The default is `0.001`.
    pub tolerance: f64,
    /// Optional per-axis absolute tolerances.
    ///
    /// When non-empty, this replaces `tolerance`. Its length must equal the
    /// number of selected axes, and entry `i` applies to input row `axes[i]`:
    /// the order follows `axes`, not the row index. When `axes` is empty, the
    /// order is the natural row order `0..rows`. Every entry must be finite and
    /// strictly positive, in the corresponding row's input units.
    pub tolerance_per_axis: CoppSliceF64,
    /// Optional 0-based input rows allowed to deviate from their reference
    /// polylines.
    ///
    /// Empty selects every row. A non-empty list must contain distinct,
    /// in-range row indices; its order also defines the order of
    /// `tolerance_per_axis` and of the report's `axes` and `max_errors`.
    /// Unselected rows keep quintic `C4` interpolation through all waypoint
    /// columns, with zero first and second parameter derivatives at both ends.
    pub axes: CoppSliceUsize,
    /// Optional common path parameter assigned to each waypoint column.
    ///
    /// Empty assigns the columns uniformly on `[0, 1]`. A non-empty list must
    /// contain one finite, strictly increasing entry per column; its first and
    /// last entries become the path parameter range. Relative spacing affects
    /// the fitted geometry, not only the returned parameter range.
    pub parameters: CoppSliceF64,
    /// Maximum number of adaptive knot-refinement passes.
    ///
    /// The default is 20. Reaching this limit before the whole-interval audit
    /// passes returns `COPP_STATUS_PATH_SMOOTHING`.
    pub max_refinements: usize,
    /// Maximum number of polynomial spans used by the selected axes.
    ///
    /// The default is 20000. Spans of the separate unselected-axis
    /// interpolant do not consume this budget.
    pub max_segments: usize,
    /// Behavior for out-of-range evaluation of the returned path.
    ///
    /// The default is `COPP_PATH_OUT_OF_RANGE_MODE_ERROR`. Clamping affects
    /// later queries, not fitting or auditing.
    pub out_of_range_mode: CoppPathOutOfRangeMode,
}

impl CoppSmoothingOptions {
    fn default_options() -> Self {
        let defaults = SmoothingConfig::default();
        let tolerance = match defaults.tolerance {
            SmoothingTolerance::Uniform(tolerance) => tolerance,
            SmoothingTolerance::PerAxis(_) => {
                unreachable!("default smoothing tolerance is uniform")
            }
        };
        Self {
            tolerance,
            tolerance_per_axis: CoppSliceF64 {
                data: ptr::null(),
                len: 0,
            },
            axes: CoppSliceUsize {
                data: ptr::null(),
                len: 0,
            },
            parameters: CoppSliceF64 {
                data: ptr::null(),
                len: 0,
            },
            max_refinements: defaults.max_refinements,
            max_segments: defaults.max_segments,
            out_of_range_mode: defaults.out_of_range_mode.into(),
        }
    }

    /// Convert these C options into an owned smoothing configuration.
    ///
    /// # Safety
    /// Non-empty slices must point to valid contiguous arrays for this call.
    unsafe fn to_smoothing_config(self) -> Result<SmoothingConfig, CoppStatus> {
        // SAFETY: The C ABI contract requires non-empty slices to point to
        // valid contiguous arrays for the duration of this call.
        let tolerance_per_axis = unsafe { self.tolerance_per_axis.as_slice()? };
        // SAFETY: Same input-slice contract as above.
        let axes = unsafe { self.axes.as_slice()? };
        // SAFETY: Same input-slice contract as above.
        let parameters = unsafe { self.parameters.as_slice()? };

        fn clone_fallible<T: Copy>(slice: &[T]) -> Result<Vec<T>, CoppStatus> {
            let mut out = Vec::new();
            out.try_reserve_exact(slice.len())
                .map_err(|_| CoppStatus::AllocationFailed)?;
            out.extend_from_slice(slice);
            Ok(out)
        }

        Ok(SmoothingConfig {
            tolerance: if tolerance_per_axis.is_empty() {
                SmoothingTolerance::Uniform(self.tolerance)
            } else {
                SmoothingTolerance::PerAxis(clone_fallible(tolerance_per_axis)?)
            },
            axes: (!axes.is_empty()).then(|| clone_fallible(axes)).transpose()?,
            parameters: (!parameters.is_empty())
                .then(|| clone_fallible(parameters))
                .transpose()?,
            max_refinements: self.max_refinements,
            max_segments: self.max_segments,
            out_of_range_mode: self.out_of_range_mode.try_into()?,
        })
    }
}

/// Diagnostics recorded while constructing a tolerance-fitted waypoint path.
///
/// Obtain this report with `copp_path_smoothing_report`. `axes`, `segments`,
/// and `interpolated_segments` describe the final representation, while
/// `refinements`, `fitting_rows`, and `checked_intervals` are cumulative work
/// counters. None of these values is an optimality or run-time guarantee.
/// Both vectors are library-owned and must be released together with
/// `copp_smoothing_report_free`.
///
/// This report type is currently unstable: its fields and layout may change as
/// additional waypoint path-construction algorithms are introduced.
#[repr(C)]
#[derive(Debug)]
pub struct CoppSmoothingReport {
    /// Selected 0-based input-row indices, in tolerance/report order.
    pub axes: CoppVecUsize,
    /// Number of final polynomial spans shared by the selected axes.
    pub segments: usize,
    /// Number of spans in the separate unselected-axis interpolant.
    ///
    /// This is zero when every row is selected and is not included in
    /// `segments` or the `max_segments` budget.
    pub interpolated_segments: usize,
    /// Number of completed local knot-refinement passes.
    pub refinements: usize,
    /// Number of discrete or quadrature fitting rows assembled, counting rows
    /// assembled again during local refits.
    pub fitting_rows: usize,
    /// Number of reference-polyline intervals visited by numerical audits,
    /// including revisits and the final full audit.
    pub checked_intervals: usize,
    /// Final whole-domain absolute-error bound for each selected axis.
    ///
    /// Values are in input units and follow `axes` order. They are
    /// Bernstein-derived numerical bounds computed with ordinary
    /// floating-point arithmetic, not sampled maxima or formal certificates.
    pub max_errors: CoppVecF64,
}

impl CoppSmoothingReport {
    const fn empty() -> Self {
        Self {
            axes: CoppVecUsize::empty(),
            segments: 0,
            interpolated_segments: 0,
            refinements: 0,
            fitting_rows: 0,
            checked_intervals: 0,
            max_errors: CoppVecF64::empty(),
        }
    }

    fn from_report(report: &SmoothingReport) -> Self {
        Self {
            axes: CoppVecUsize::from_vec(report.axes.clone()),
            segments: report.segments,
            interpolated_segments: report.interpolated_segments,
            refinements: report.refinements,
            fitting_rows: report.fitting_rows,
            checked_intervals: report.checked_intervals,
            max_errors: CoppVecF64::from_vec(report.max_errors.clone()),
        }
    }

    fn free(self) {
        self.axes.free();
        self.max_errors.free();
    }
}

impl CoppPath {
    /// Borrow the wrapped path with shared access.
    pub(crate) unsafe fn path<'a>(path: *const Self) -> Result<CoppPathReadGuard<'a>, CoppStatus> {
        if path.is_null() {
            return Err(CoppStatus::NullPointer);
        }
        let inner_ptr = path.cast::<CoppPathInner>();
        if !inner_ptr.is_aligned() {
            set_last_error_message(CoppStatus::InvalidArgument, "`path` pointer is not aligned");
            return Err(CoppStatus::InvalidArgument);
        }

        // SAFETY: Non-null, aligned `CoppPath` handles returned by this module are
        // pointers to `CoppPathInner` cast to the public opaque handle type.
        let inner = unsafe { &*inner_ptr };
        let guard = inner.borrows.try_read("CoppPath")?;
        Ok(CoppPathReadGuard {
            path: inner.path.get().cast_const(),
            _guard: guard,
        })
    }
}

/// Write default waypoint spline options for the parameter range
/// `[s_min, s_max]` into `out_options`.
///
/// `s_min` and `s_max` are stored as given; the path constructors that take
/// the options check the range. The other defaults are quintic order 5,
/// uniform parametrization, zero boundary derivatives, and out-of-range errors.
///
/// # Safety
/// `out_options` must be valid for one `CoppPathOptions` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_default_options(
    s_min: f64,
    s_max: f64,
    out_options: *mut CoppPathOptions,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let out_options = match checked_out_ptr(out_options) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };

    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `out_options` was validated via `checked_out_ptr` above.
        unsafe {
            out_options.as_ptr().write(CoppPathOptions::default_for_range(s_min, s_max));
        }
        CoppStatus::Ok
    })) {
        Ok(status) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Build an exact straight path from `start` to `end` over `[s_min, s_max]`.
/// Use distinct finite points of the same positive dimension and a finite,
/// increasing parameter interval. Release the result with `copp_path_free`.
///
/// # Safety
/// The slices must be readable during the call. `out_path` must point to a
/// writable pointer separate from the inputs. It receives null on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_from_line_segment(
    start: CoppSliceF64,
    end: CoppSliceF64,
    s_min: f64,
    s_max: f64,
    out_of_range_mode: CoppPathOutOfRangeMode,
    out_path: *mut *mut CoppPath,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    match catch_unwind(AssertUnwindSafe(|| {
        let out = checked_out_ptr(out_path)?;
        // SAFETY: Checked above. The caller supplies a separate writable slot.
        unsafe { out.as_ptr().write(ptr::null_mut()) };
        check_line_storage(start.len, 1)?;
        // SAFETY: The caller keeps both input arrays readable throughout the call.
        let (start, end) = unsafe { (start.as_slice()?, end.as_slice()?) };
        let path = Path::from_line_segment(start, end, s_min, s_max, out_of_range_mode.try_into()?)
            .map_err(|error| CoppStatus::from(&error))?;
        let path = Box::new(CoppPathInner::new(path));
        // SAFETY: The same slot now takes ownership of the handle.
        unsafe { out.as_ptr().write(Box::into_raw(path).cast()) };
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

// Bound the combined storage for all legs before the path constructor allocates
// its list and the coordinate vectors for each leg.
fn check_line_storage(dim: usize, count: usize) -> Result<(), CoppStatus> {
    let bytes = dim
        .checked_mul(3 * size_of::<f64>())
        .and_then(|n| n.checked_add(size_of::<Path>() + size_of::<CoppPathInner>()))
        .and_then(|n| n.checked_mul(count));
    crate::diag::check_alloc_bytes(bytes).map_err(|reason| {
        set_last_error_message(CoppStatus::AllocationFailed, reason);
        CoppStatus::AllocationFailed
    })
}

/// Build one exact straight path per pair of consecutive columns of `waypoints`.
/// Each path uses its own interval of cumulative arc length, starting at zero
/// for the first leg. Sharp corners and reversals are preserved. Consecutive
/// points must differ. Release each returned handle with `copp_path_free`.
///
/// # Safety
/// The matrix must be readable for the call. `out_paths` must point to
/// `num_paths` writable slots separate from the matrix. Pass exactly
/// `waypoints.cols - 1` slots. On failure no slots are changed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_from_polyline_legs(
    waypoints: CoppMatrixViewF64,
    out_paths: *mut *mut CoppPath,
    num_paths: usize,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    match catch_unwind(AssertUnwindSafe(|| {
        if num_paths == 0 || waypoints.cols.checked_sub(1) != Some(num_paths) {
            set_last_error_message(
                CoppStatus::InvalidArgument,
                "expected one output slot per polyline leg and at least two points",
            );
            return Err(CoppStatus::InvalidArgument);
        }
        let out = checked_out_ptr(out_paths)?;
        check_line_storage(waypoints.rows, num_paths)?;
        // SAFETY: The caller keeps the described matrix readable for this call.
        let points = unsafe { waypoints.as_input_matrix()? };
        let legs = Path::from_polyline_legs_view(points.as_view())
            .map_err(|error| CoppStatus::from(&error))?;
        // Keep ownership until every handle is ready, including on unwind.
        let mut handles = crate::diag::try_reserve_vec(num_paths).map_err(|reason| {
            set_last_error_message(CoppStatus::AllocationFailed, reason);
            CoppStatus::AllocationFailed
        })?;
        for leg in legs {
            handles.push(Box::new(CoppPathInner::new(leg)));
        }
        for (i, handle) in handles.into_iter().enumerate() {
            // SAFETY: Each adjacent pair owns exactly one checked output slot.
            unsafe { out.as_ptr().add(i).write(Box::into_raw(handle).cast()) };
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Build an interpolating waypoint spline path.
///
/// `waypoints` must be a matrix view of shape `dim x n_points`, where each
/// column is one waypoint. The spline interpolates every waypoint column.
/// Consecutive columns must differ. `options.start_state` and
/// `options.end_state` may be empty to use zero boundary derivatives.
///
/// Column-major input with `leading_dim >= rows` avoids a temporary layout
/// copy while building the spline coefficients. Row-major input is accepted
/// and copied once into column-major temporary storage. Spline construction
/// still allocates library-owned polynomial coefficients for the returned path.
///
/// On success, `*out_path` receives a non-null handle that must be released
/// with `copp_path_free`.
///
/// # API stability
/// The waypoint path constructors are currently unstable: their names,
/// signatures, and option types may change as additional waypoint
/// path-construction algorithms are introduced. `copp_path_from_waypoints` is
/// an equivalent alias of this function.
///
/// # Example
/// The example below builds a two-dimensional spline path from column-major
/// waypoint coordinates.
///
/// ```c
/// enum { DIM = 2, NUM_WAYPOINTS = 4 };
/// double waypoints[DIM * NUM_WAYPOINTS] = {
///     0.0, 0.0,
///     0.3, 0.2,
///     0.7, 0.8,
///     1.0, 1.0,
/// };
///
/// struct CoppPathOptions options;
/// struct CoppPath *path = NULL;
/// check(copp_path_default_options(0.0, 1.0, &options));
/// check(copp_path_from_waypoints_interpolating(
///     COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(waypoints, DIM, NUM_WAYPOINTS),
///     options,
///     &path));
///
/// copp_path_free(path);
/// ```
///
/// # Safety
/// Non-empty matrix views in `waypoints` and `options` must point to valid
/// `double` arrays for their declared layouts for the duration of this call.
/// `out_path` must be valid for one `CoppPath*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_from_waypoints_interpolating(
    waypoints: CoppMatrixViewF64,
    options: CoppPathOptions,
    out_path: *mut *mut CoppPath,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let out_path = match checked_out_ptr(out_path) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };

    // SAFETY: `out_path` was validated via `checked_out_ptr` above.
    unsafe {
        out_path.as_ptr().write(ptr::null_mut());
    }

    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires non-empty matrix views to point
        // to valid `double` arrays for the declared layout.
        let waypoints = unsafe { waypoints.as_input_matrix()? };

        // SAFETY: The C ABI contract requires non-empty matrix views inside
        // `options` to be valid for the duration of this call.
        let cfg = unsafe { options.to_spline_config()? };
        let path = Path::from_waypoints_interpolating_view(waypoints.as_view(), cfg)
            .map_err(|error| CoppStatus::from(&error))?;
        let path = Box::new(CoppPathInner::new(path));

        // SAFETY: Same checked output location as above.
        unsafe {
            out_path.as_ptr().write(Box::into_raw(path).cast::<CoppPath>());
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Build an interpolating waypoint spline path.
///
/// This is an equivalent alias of `copp_path_from_waypoints_interpolating`
/// with identical arguments, behavior, and status codes. Both names remain
/// supported and share the unstable status of the waypoint path constructors.
///
/// # Safety
/// Same requirements as `copp_path_from_waypoints_interpolating`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_from_waypoints(
    waypoints: CoppMatrixViewF64,
    options: CoppPathOptions,
    out_path: *mut *mut CoppPath,
) -> CoppStatus {
    // SAFETY: This alias forwards the caller's C ABI contract unchanged.
    unsafe { copp_path_from_waypoints_interpolating(waypoints, options, out_path) }
}

/// Write default tolerance-bounded fitting options into `out_options`.
///
/// Defaults fit every row with absolute tolerance `0.001`, assign waypoint
/// parameters uniformly on `[0, 1]`, allow 20 refinement passes and 20000
/// selected-axis spans, and reject out-of-range queries. All borrowed slices
/// are empty.
///
/// # Safety
/// `out_options` must be valid for one `CoppSmoothingOptions` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_smoothing_default_options(
    out_options: *mut CoppSmoothingOptions,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let out_options = match checked_out_ptr(out_options) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };

    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `out_options` was validated via `checked_out_ptr` above.
        unsafe {
            out_options.as_ptr().write(CoppSmoothingOptions::default_options());
        }
        CoppStatus::Ok
    })) {
        Ok(status) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Build a tolerance-bounded waypoint-fitting path.
///
/// `waypoints` must be a finite matrix view of shape `dim x n_points` with
/// `dim > 0` and `n_points >= 2`, where each column is one waypoint. Each
/// column receives a common path parameter (`options.parameters`, or uniform
/// on `[0, 1]` when empty), and adjacent columns are joined linearly into a
/// reference polyline. The selected axes (`options.axes`, or every row when
/// empty) are approximated by one adaptive nonuniform quintic B-spline with
/// `C4` continuity whose same-parameter absolute deviation from the reference
/// polyline stays within each axis tolerance. The error is audited over every
/// complete reference interval, not only at the waypoints.
///
/// Unlike `copp_path_from_waypoints_interpolating`, the fitted path does not
/// pass through interior waypoints: selected axes may deviate within their
/// tolerances, while the first and last waypoints are retained. Unselected
/// rows keep quintic `C4` interpolation through every column. Derivatives
/// returned by path evaluation are with respect to the path parameter `s`,
/// not time. Use `copp_path_smoothing_report` to inspect the selected axes,
/// the final per-axis error bounds, and the refinement work.
///
/// Column-major input with `leading_dim >= rows` is read without a temporary
/// layout copy. Row-major input is accepted and copied once into column-major
/// temporary storage. The returned path owns its fitted representation and
/// does not borrow `waypoints` or the slices in `options` after the call.
///
/// On success, `*out_path` receives a non-null handle that must be released
/// with `copp_path_free`.
///
/// # API stability
/// The waypoint path constructors and `CoppSmoothingOptions` /
/// `CoppSmoothingReport` are currently unstable: their names, signatures, and
/// option types may change as additional waypoint path-construction
/// algorithms are introduced.
///
/// # Errors
/// Returns `COPP_STATUS_PATH_INVALID_DIMENSION`,
/// `COPP_STATUS_PATH_NOT_ENOUGH_WAYPOINTS`,
/// `COPP_STATUS_PATH_NON_FINITE_WAYPOINT`, or
/// `COPP_STATUS_PATH_DUPLICATE_WAYPOINT` when the waypoint matrix has zero
/// rows, fewer than two columns, non-finite values, or consecutive identical
/// columns. Returns `COPP_STATUS_PATH_SMOOTHING` when axes, tolerances,
/// parameters, or budgets violate their contracts, when refinement exhausts
/// `options.max_refinements` or the parameter resolution, when the banded fit
/// encounters an unusable numerical system, or when the final whole-interval
/// audit fails. An unchecked or relaxed approximation is never returned.
///
/// # Example
/// The example below fits a two-dimensional waypoint path within `1e-3` input
/// units and reads the final error bound of each axis.
///
/// ```c
/// enum { DIM = 2, NUM_WAYPOINTS = 5 };
/// double waypoints[DIM * NUM_WAYPOINTS] = {
///     0.0, 0.0,
///     0.25, 0.4,
///     0.5, 0.5,
///     0.75, 0.4,
///     1.0, 0.0,
/// };
///
/// struct CoppSmoothingOptions options;
/// struct CoppPath *path = NULL;
/// check(copp_smoothing_default_options(&options));
/// options.tolerance = 1e-3;
/// check(copp_path_from_waypoints_fitting(
///     COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(waypoints, DIM, NUM_WAYPOINTS),
///     options,
///     &path));
///
/// bool has_report = false;
/// struct CoppSmoothingReport report = {0};
/// check(copp_path_smoothing_report(path, &has_report, &report));
/// for (size_t i = 0; i < report.axes.len; ++i) {
///     printf("axis %zu: %.3e\n", report.axes.data[i], report.max_errors.data[i]);
/// }
/// copp_smoothing_report_free(report);
/// copp_path_free(path);
/// ```
///
/// # Safety
/// Non-empty matrix views and slices in `waypoints` and `options` must point
/// to valid arrays for their declared layouts for the duration of this call.
/// `out_path` must be valid for one `CoppPath*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_from_waypoints_fitting(
    waypoints: CoppMatrixViewF64,
    options: CoppSmoothingOptions,
    out_path: *mut *mut CoppPath,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let out_path = match checked_out_ptr(out_path) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };

    // SAFETY: `out_path` was validated via `checked_out_ptr` above.
    unsafe {
        out_path.as_ptr().write(ptr::null_mut());
    }

    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires non-empty matrix views to point
        // to valid `double` arrays for the declared layout.
        let waypoints = unsafe { waypoints.as_input_matrix()? };

        // SAFETY: The C ABI contract requires non-empty slices inside
        // `options` to be valid for the duration of this call.
        let cfg = unsafe { options.to_smoothing_config()? };
        let path = Path::from_waypoints_fitting_view(waypoints.as_view(), cfg)
            .map_err(|error| CoppStatus::from(&error))?;
        let path = Box::new(CoppPathInner::new(path));

        // SAFETY: Same checked output location as above.
        unsafe {
            out_path.as_ptr().write(Box::into_raw(path).cast::<CoppPath>());
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Return the construction report of a tolerance-fitted waypoint path.
///
/// For a path built by `copp_path_from_waypoints_fitting`, `*out_has_report`
/// receives `true` and `*out_report` receives a library-owned report that must
/// be released with `copp_smoothing_report_free`. For any other path,
/// `*out_has_report` receives `false` and `*out_report` receives an empty
/// report with null vectors and zero counters; releasing it is allowed.
///
/// # Safety
/// `path` must be a non-null handle created by this module.
/// `out_has_report` must be valid for one `bool` write and `out_report` for
/// one `CoppSmoothingReport` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_smoothing_report(
    path: *const CoppPath,
    out_has_report: *mut bool,
    out_report: *mut CoppSmoothingReport,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let out_has_report = match checked_out_ptr(out_has_report) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };
    let out_report = match checked_out_ptr(out_report) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };
    if let Err(status) = check_distinct_pair(out_has_report, out_report) {
        return status;
    }
    // SAFETY: Output pointers were validated above.
    unsafe {
        out_has_report.as_ptr().write(false);
        out_report.as_ptr().write(CoppSmoothingReport::empty());
    }

    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires `path` to be a live handle
        // created by this module for the duration of this call.
        let path = unsafe { CoppPath::path(path)? };
        if let Some(report) = path.smoothing_report() {
            let report = CoppSmoothingReport::from_report(report);
            // SAFETY: Same checked output locations as above.
            unsafe {
                out_report.as_ptr().write(report);
                out_has_report.as_ptr().write(true);
            }
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Release memory owned by a `CoppSmoothingReport`.
///
/// Passing a zero-initialized report is allowed and has no effect. Passing an
/// already-freed report is invalid.
///
/// # Safety
/// `report` must either be zero-initialized or have been returned by
/// `copp_path_smoothing_report`. Passing arbitrary pointers or modified
/// capacity fields is invalid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_smoothing_report_free(report: CoppSmoothingReport) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        report.free();
    }));
}

/// Build a path from a scalar-parametric C callback.
///
/// COPP calls `evaluate` once per path sample with a seeded [`CoppJet3`] value
/// for `s`. The callback writes `dim` output entries describing only `q(s)`;
/// the returned `CoppJet3` derivative fields provide `dq`, `ddq`, and `dddq`.
/// Use the inline helpers in `copp/path.h` such as `copp_add`, `copp_mul`, and
/// `copp_sin` to write formulas without hand-differentiating them.
///
/// The resulting path supports position, second-order, and third-order
/// evaluation and can be tracked by `copp_robot_track_path`.
///
/// The callback pointer and `user_data` are borrowed by the created path. A
/// path instance that tracks the path shares it, so both must remain valid
/// until `copp_path_free` is called and every such instance is released.
/// Calls into the callback are serialized per path.
///
/// On success, `*out_path` receives a non-null handle that must be released
/// with `copp_path_free`.
///
/// # Example
/// The example below builds a one-dimensional `q(s) = sin(2*pi*s)` path.
///
/// ```c
/// static enum CoppStatus eval_path_parametric(
///     void *user_data,
///     size_t dim,
///     struct CoppJet3 s,
///     struct CoppJet3 *q)
/// {
///     (void)user_data;
///     if (dim != 1 || q == NULL) {
///         return COPP_STATUS_INVALID_ARGUMENT;
///     }
///     q[0] = copp_sin(copp_mul_f64(s, 6.28318530717958647692));
///     return COPP_STATUS_OK;
/// }
///
/// struct CoppPath *path = NULL;
/// check(copp_path_from_parametric(1, 0.0, 1.0, eval_path_parametric, NULL, &path));
/// ```
///
/// # Safety
/// `evaluate` must be non-null and valid until the path and every path
/// instance that tracks it are released. `user_data` must remain valid for
/// all callback calls. `out_path` must be
/// valid for one `CoppPath*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_from_parametric(
    dim: usize,
    s_min: f64,
    s_max: f64,
    evaluate: CoppPathParametricFn,
    user_data: *mut c_void,
    out_path: *mut *mut CoppPath,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let out_path = match checked_out_ptr(out_path) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };

    // SAFETY: `out_path` was validated via `checked_out_ptr` above.
    unsafe {
        out_path.as_ptr().write(ptr::null_mut());
    }

    match catch_unwind(AssertUnwindSafe(|| {
        let evaluate = evaluate.ok_or(CoppStatus::NullPointer)?;
        let evaluator = CoppParametricPathEvaluator {
            dim,
            evaluate,
            user_data,
            scratch: Mutex::new(CallbackScratch::default()),
        };
        let path = Path::from_evaluator_3rd(evaluator, s_min, s_max)
            .map_err(|error| CoppStatus::from(&error))?;
        let path = Box::new(CoppPathInner::new(path));

        // SAFETY: Same checked output location as above.
        unsafe {
            out_path.as_ptr().write(Box::into_raw(path).cast::<CoppPath>());
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Build a path from a C callback that provides derivatives up to 2nd order.
///
/// The callback operates on a batch of `n` path samples and must write
/// column-major `dim x n` output matrices (`data[row + col * dim]`) for `q`,
/// `dq`, and `ddq`. The resulting path can be evaluated or tracked up to 2nd
/// order. Third-order evaluation returns
/// `COPP_STATUS_PATH_UNSUPPORTED_DERIVATIVE_ORDER`, and a path instance that
/// tracks the path rejects jerk limits.
///
/// The callback pointer and `user_data` are borrowed by the created path. A
/// path instance that tracks the path shares it, so both must remain valid
/// until `copp_path_free` is called and every such instance is released.
/// Calls into the callback are serialized per path.
///
/// On success, `*out_path` receives a non-null handle that must be released
/// with `copp_path_free`.
///
/// # Example
/// The example below wraps a one-dimensional external evaluator that provides
/// `q`, `dq`, and `ddq`.
///
/// ```c
/// static enum CoppStatus eval_path_2nd(
///     void *user_data,
///     size_t dim,
///     size_t n,
///     const double *s,
///     double *q,
///     double *dq,
///     double *ddq)
/// {
///     for (size_t j = 0; j < n; ++j) {
///         q[0 + j * dim] = s[j];
///         dq[0 + j * dim] = 1.0;
///         ddq[0 + j * dim] = 0.0;
///     }
///     return COPP_STATUS_OK;
/// }
///
/// struct CoppPath *path = NULL;
/// check(copp_path_from_evaluator_2nd(1, 0.0, 1.0, eval_path_2nd, NULL, &path));
/// ```
///
/// # Safety
/// `evaluate_2nd` must be non-null and valid until the path and every path
/// instance that tracks it are released. `user_data` must remain valid for
/// all callback calls. `out_path` must be
/// valid for one `CoppPath*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_from_evaluator_2nd(
    dim: usize,
    s_min: f64,
    s_max: f64,
    evaluate_2nd: CoppPathEvaluate2ndFn,
    user_data: *mut c_void,
    out_path: *mut *mut CoppPath,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let out_path = match checked_out_ptr(out_path) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };

    // SAFETY: `out_path` was validated via `checked_out_ptr` above.
    unsafe {
        out_path.as_ptr().write(ptr::null_mut());
    }

    match catch_unwind(AssertUnwindSafe(|| {
        let evaluate_2nd = evaluate_2nd.ok_or(CoppStatus::NullPointer)?;
        let evaluator = CoppCallbackPathEvaluator2nd {
            dim,
            evaluate_2nd,
            user_data,
            scratch: Mutex::new(CallbackScratch::default()),
        };
        let path = Path::from_evaluator_2nd(evaluator, s_min, s_max)
            .map_err(|error| CoppStatus::from(&error))?;
        let path = Box::new(CoppPathInner::new(path));

        // SAFETY: Same checked output location as above.
        unsafe {
            out_path.as_ptr().write(Box::into_raw(path).cast::<CoppPath>());
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Build a path from C callbacks that provide derivatives up to 3rd order.
///
/// `evaluate_3rd` is required. `evaluate_2nd` may be null; when it is null,
/// second-order evaluation calls `evaluate_3rd` internally and discards `dddq`.
/// Both callbacks operate on a batch of `n` path samples and must write
/// column-major `dim x n` output matrices (`data[row + col * dim]`).
///
/// The callback pointers and `user_data` are borrowed by the created path. A
/// path instance that tracks the path shares it, so they must remain valid
/// until `copp_path_free` is called and every such instance is released.
/// Calls into the callbacks are serialized per path.
///
/// On success, `*out_path` receives a non-null handle that must be released
/// with `copp_path_free`.
///
/// # Example
/// The example below wraps a one-dimensional external evaluator that also
/// provides third derivatives.
///
/// ```c
/// static enum CoppStatus eval_path_3rd(
///     void *user_data,
///     size_t dim,
///     size_t n,
///     const double *s,
///     double *q,
///     double *dq,
///     double *ddq,
///     double *dddq)
/// {
///     for (size_t j = 0; j < n; ++j) {
///         q[0 + j * dim] = s[j] * s[j];
///         dq[0 + j * dim] = 2.0 * s[j];
///         ddq[0 + j * dim] = 2.0;
///         dddq[0 + j * dim] = 0.0;
///     }
///     return COPP_STATUS_OK;
/// }
///
/// struct CoppPath *path = NULL;
/// check(copp_path_from_evaluator_3rd(1, 0.0, 1.0, NULL, eval_path_3rd, NULL, &path));
/// ```
///
/// # Safety
/// `evaluate_3rd` must be non-null and valid until the path and every path
/// instance that tracks it are released. `evaluate_2nd`, when non-null, must
/// follow the same lifetime rule.
/// `user_data` must remain valid for all callback calls. `out_path` must be
/// valid for one `CoppPath*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_from_evaluator_3rd(
    dim: usize,
    s_min: f64,
    s_max: f64,
    evaluate_2nd: CoppPathEvaluate2ndFn,
    evaluate_3rd: CoppPathEvaluate3rdFn,
    user_data: *mut c_void,
    out_path: *mut *mut CoppPath,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let out_path = match checked_out_ptr(out_path) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };

    // SAFETY: `out_path` was validated via `checked_out_ptr` above.
    unsafe {
        out_path.as_ptr().write(ptr::null_mut());
    }

    match catch_unwind(AssertUnwindSafe(|| {
        let evaluate_3rd = evaluate_3rd.ok_or(CoppStatus::NullPointer)?;
        let evaluator = CoppCallbackPathEvaluator3rd {
            dim,
            evaluate_2nd,
            evaluate_3rd,
            user_data,
            scratch: Mutex::new(CallbackScratch::default()),
        };
        let path = Path::from_evaluator_3rd(evaluator, s_min, s_max)
            .map_err(|error| CoppStatus::from(&error))?;
        let path = Box::new(CoppPathInner::new(path));

        // SAFETY: Same checked output location as above.
        unsafe {
            out_path.as_ptr().write(Box::into_raw(path).cast::<CoppPath>());
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}


/// Return the path dimension.
///
/// # Safety
/// `path` must be a non-null handle created by this module.
/// `out_dim` must be valid for one `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_dim(path: *const CoppPath, out_dim: *mut usize) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    match catch_unwind(AssertUnwindSafe(|| {
        let out_dim = checked_out_ptr(out_dim)?;
        if path.is_null() {
            return Err(CoppStatus::NullPointer);
        }
        // SAFETY: `path` was checked for null above; the C ABI contract
        // requires it to be a live handle created by this module.
        let path = unsafe { CoppPath::path(path)? };
        // SAFETY: `out_dim` was validated via `checked_out_ptr` above.
        unsafe {
            out_dim.as_ptr().write(path.dim());
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Return the valid path parameter range.
///
/// # Safety
/// `path` must be a non-null handle created by this module.
/// `out_s_min` and `out_s_max` must be valid for one `double` write each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_s_range(
    path: *const CoppPath,
    out_s_min: *mut f64,
    out_s_max: *mut f64,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    if path.is_null() {
        return CoppStatus::NullPointer.into_ffi_status();
    }
    let out_s_min = match checked_out_ptr(out_s_min) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };
    let out_s_max = match checked_out_ptr(out_s_max) {
        Ok(ptr) => ptr,
        Err(status) => return status,
    };
    if let Err(status) = check_distinct_outs(&[out_s_min, out_s_max]) {
        return status;
    }

    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `path` was checked for null above; the C ABI contract
        // requires it to be a live handle created by this module.
        let path = unsafe { CoppPath::path(path)? };
        let (s_min, s_max) = path.s_range();
        // SAFETY: output pointers were validated via `checked_out_ptr` above.
        unsafe {
            out_s_min.as_ptr().write(s_min);
            out_s_max.as_ptr().write(s_max);
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Evaluate only the path positions `q` at the path parameters `s`.
///
/// The output matrix `out_q` has dimension `(dim, s.len)` in column-major
/// order and must be freed with [`copp_matrix_f64_free`] after use.
///
/// # Safety
/// `path` must be a non-null handle created by this module.
/// `s.data` must be valid for `s.len` reads when non-empty. `out_q` must be
/// valid for one `CoppMatrixF64` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_evaluate_q(
    path: *const CoppPath,
    s: CoppSliceF64,
    out_q: *mut CoppMatrixF64,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    match catch_unwind(AssertUnwindSafe(|| {
        let out_q = CoppMatrixF64::out_ptr(out_q)?;
        // SAFETY: `CoppMatrixF64::out_ptr` returned a valid non-null output location.
        unsafe {
            CoppMatrixF64::write_empty_to(out_q);
        }
        // SAFETY: The C ABI contract requires `path` to be a live handle
        // created by this module for the duration of this call.
        let path = unsafe { CoppPath::path(path)? };
        // SAFETY: The C ABI contract requires non-empty input slices to point
        // to valid contiguous `double` arrays for the duration of this call.
        let s = unsafe { s.as_slice()? };
        let out = with_callback_scope(|| path.evaluate_q(s), |error| CoppStatus::from(&error))?;

        // SAFETY: Output location was checked and initialized above.
        unsafe {
            CoppMatrixF64::write_matrix_to(out_q, out.q)?;
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Evaluate `q`, `dq`, and `ddq` at the supplied path parameters.
///
/// Output matrices are column-major with shape `dim x s.len` and must be
/// released with `copp_matrix_f64_free`.
///
/// # Example
/// The example below evaluates second-order path derivatives and reads one
/// column-major output entry.
///
/// ```c
/// double s_eval[] = {0.0, 0.5, 1.0};
/// struct CoppMatrixF64 q = {0};
/// struct CoppMatrixF64 dq = {0};
/// struct CoppMatrixF64 ddq = {0};
///
/// check(copp_path_evaluate_up_to_2nd(
///     path,
///     (struct CoppSliceF64){s_eval, 3},
///     &q,
///     &dq,
///     &ddq));
///
/// double q_axis0_at_sample1 = q.data[0 + 1 * q.rows];
/// copp_matrix_f64_free(ddq);
/// copp_matrix_f64_free(dq);
/// copp_matrix_f64_free(q);
/// ```
///
/// # Safety
/// `path` must be a non-null handle created by this module.
/// `s.data` must be valid for `s.len` reads when non-empty. Output pointers
/// must be valid for one `CoppMatrixF64` write each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_evaluate_up_to_2nd(
    path: *const CoppPath,
    s: CoppSliceF64,
    out_q: *mut CoppMatrixF64,
    out_dq: *mut CoppMatrixF64,
    out_ddq: *mut CoppMatrixF64,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let outs = match checked_matrix_outs(&[out_q, out_dq, out_ddq]) {
        Ok(outs) => outs,
        Err(status) => return status,
    };
    for out in outs.iter().copied() {
        // SAFETY: `checked_matrix_outs` returned non-null output locations.
        unsafe {
            CoppMatrixF64::write_empty_to(out);
        }
    }

    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires `path` to be a live handle
        // created by this module for the duration of this call.
        let path = unsafe { CoppPath::path(path)? };
        // SAFETY: The C ABI contract requires non-empty input slices to point
        // to valid contiguous `double` arrays for the duration of this call.
        let s = unsafe { s.as_slice()? };
        let out = with_callback_scope(
            || path.evaluate_up_to_2nd(s),
            |error| CoppStatus::from(&error),
        )?;
        let dq = out.dq.ok_or(CoppStatus::PathDimensionMismatch)?;
        let ddq = out.ddq.ok_or(CoppStatus::PathDimensionMismatch)?;
        let q_mat = CoppMatrixF64::from_matrix(out.q)?;
        let dq_mat = match CoppMatrixF64::from_matrix(dq) {
            Ok(m) => m,
            Err(status) => {
                q_mat.free();
                return Err(status);
            }
        };
        let ddq_mat = match CoppMatrixF64::from_matrix(ddq) {
            Ok(m) => m,
            Err(status) => {
                q_mat.free();
                dq_mat.free();
                return Err(status);
            }
        };

        // SAFETY: All output locations were checked and initialized above, and all matrices built cleanly.
        unsafe {
            outs[0].as_ptr().write(q_mat);
            outs[1].as_ptr().write(dq_mat);
            outs[2].as_ptr().write(ddq_mat);
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Evaluate `q`, `dq`, `ddq`, and `dddq` at the supplied path parameters.
///
/// Output matrices are column-major with shape `dim x s.len` and must be
/// released with `copp_matrix_f64_free`.
///
/// # Example
/// The example below evaluates a third-order path and releases all returned
/// matrices.
///
/// ```c
/// struct CoppMatrixF64 q = {0}, dq = {0}, ddq = {0}, dddq = {0};
/// check(copp_path_evaluate_up_to_3rd(path, s_slice, &q, &dq, &ddq, &dddq));
/// copp_matrix_f64_free(dddq);
/// copp_matrix_f64_free(ddq);
/// copp_matrix_f64_free(dq);
/// copp_matrix_f64_free(q);
/// ```
///
/// # Safety
/// `path` must be a non-null handle created by this module.
/// `s.data` must be valid for `s.len` reads when non-empty. Output pointers
/// must be valid for one `CoppMatrixF64` write each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_evaluate_up_to_3rd(
    path: *const CoppPath,
    s: CoppSliceF64,
    out_q: *mut CoppMatrixF64,
    out_dq: *mut CoppMatrixF64,
    out_ddq: *mut CoppMatrixF64,
    out_dddq: *mut CoppMatrixF64,
) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let outs = match checked_matrix_outs(&[out_q, out_dq, out_ddq, out_dddq]) {
        Ok(outs) => outs,
        Err(status) => return status,
    };
    for out in outs.iter().copied() {
        // SAFETY: `checked_matrix_outs` returned non-null output locations.
        unsafe {
            CoppMatrixF64::write_empty_to(out);
        }
    }

    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires `path` to be a live handle
        // created by this module for the duration of this call.
        let path = unsafe { CoppPath::path(path)? };
        // SAFETY: The C ABI contract requires non-empty input slices to point
        // to valid contiguous `double` arrays for the duration of this call.
        let s = unsafe { s.as_slice()? };
        let out = with_callback_scope(
            || path.evaluate_up_to_3rd(s),
            |error| CoppStatus::from(&error),
        )?;
        let dq = out.dq.ok_or(CoppStatus::PathDimensionMismatch)?;
        let ddq = out.ddq.ok_or(CoppStatus::PathDimensionMismatch)?;
        let dddq = out.dddq.ok_or(CoppStatus::PathDimensionMismatch)?;
        let q_mat = CoppMatrixF64::from_matrix(out.q)?;
        let dq_mat = match CoppMatrixF64::from_matrix(dq) {
            Ok(m) => m,
            Err(status) => {
                q_mat.free();
                return Err(status);
            }
        };
        let ddq_mat = match CoppMatrixF64::from_matrix(ddq) {
            Ok(m) => m,
            Err(status) => {
                q_mat.free();
                dq_mat.free();
                return Err(status);
            }
        };
        let dddq_mat = match CoppMatrixF64::from_matrix(dddq) {
            Ok(m) => m,
            Err(status) => {
                q_mat.free();
                dq_mat.free();
                ddq_mat.free();
                return Err(status);
            }
        };

        // SAFETY: All output locations were checked and initialized above, and all matrices built cleanly.
        unsafe {
            outs[0].as_ptr().write(q_mat);
            outs[1].as_ptr().write(dq_mat);
            outs[2].as_ptr().write(ddq_mat);
            outs[3].as_ptr().write(dddq_mat);
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

fn checked_matrix_outs(
    outs: &[*mut CoppMatrixF64],
) -> Result<Vec<std::ptr::NonNull<CoppMatrixF64>>, CoppStatus> {
    let checked = outs
        .iter()
        .map(|&out| CoppMatrixF64::out_ptr(out))
        .collect::<Result<Vec<_>, _>>()?;
    check_distinct_outs(&checked)?;
    Ok(checked)
}

unsafe fn optional_matrix(view: CoppMatrixViewF64) -> Result<Option<DMatrix<f64>>, CoppStatus> {
    if view.rows == 0 && view.cols == 0 {
        return Ok(None);
    }

    // SAFETY: The C ABI contract requires non-empty matrix views to point to
    // valid `double` arrays for the declared layout.
    Ok(Some(unsafe { view.to_dmatrix()? }))
}

/// Release a path handle created by this module.
///
/// Passing null is allowed and has no effect. Path instances that track the
/// path keep it alive until they are released.
///
/// # Safety
/// `path` must either be null or a live path handle that has not already been
/// freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_free(path: *mut CoppPath) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() || !path.cast::<CoppPathInner>().is_aligned() {
            return;
        }

        // SAFETY: The C ABI contract requires `path` to come from `Box::into_raw`
        // in this module and to be freed at most once. Refuse mid-callback or
        // concurrent deallocation when a borrow is active to prevent UAF.
        let inner = unsafe { &*(path.cast::<CoppPathInner>()) };
        if !inner.borrows.try_claim_for_free() {
            set_last_error_message(
                CoppStatus::InvalidArgument,
                "cannot free CoppPath handle while it is actively borrowed",
            );
            return;
        }

        unsafe {
            drop(Box::from_raw(path.cast::<CoppPathInner>()));
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::path::PathEvaluator2nd;
    use std::{ffi::c_void, mem::MaybeUninit, slice};

    /// Column-major two-axis polyline with a corner at `s = 0.5`.
    const FITTING_WAYPOINTS: [f64; 10] = [0.0, 0.0, 0.25, 0.4, 0.5, 0.5, 0.75, 0.4, 1.0, 0.0];

    fn fitting_waypoints_view() -> CoppMatrixViewF64 {
        CoppMatrixViewF64 {
            data: FITTING_WAYPOINTS.as_ptr(),
            rows: 2,
            cols: FITTING_WAYPOINTS.len() / 2,
            layout: crate::ffi::c::CoppMatrixLayout::ColumnMajor,
            leading_dim: 2,
        }
    }

    fn fit(options: CoppSmoothingOptions) -> (CoppStatus, *mut CoppPath) {
        let mut path = ptr::null_mut();
        let status = unsafe {
            copp_path_from_waypoints_fitting(fitting_waypoints_view(), options, &mut path)
        };
        (status, path)
    }

    fn smoothing_report(path: *const CoppPath) -> (bool, CoppSmoothingReport) {
        let mut has_report = true;
        let mut report = CoppSmoothingReport::empty();
        let status = unsafe { copp_path_smoothing_report(path, &mut has_report, &mut report) };
        assert_eq!(status, CoppStatus::Ok);
        (has_report, report)
    }

    #[test]
    fn smoothing_default_options_match_rust_defaults() {
        let mut out = MaybeUninit::<CoppSmoothingOptions>::uninit();
        let status = unsafe { copp_smoothing_default_options(out.as_mut_ptr()) };
        assert_eq!(status, CoppStatus::Ok);
        let options = unsafe { out.assume_init() };

        let defaults = SmoothingConfig::default();
        let SmoothingTolerance::Uniform(tolerance) = defaults.tolerance else {
            panic!("expected a uniform default tolerance");
        };
        assert_eq!(options.tolerance, tolerance);
        assert_eq!(options.tolerance_per_axis.len, 0);
        assert_eq!(options.axes.len, 0);
        assert_eq!(options.parameters.len, 0);
        assert_eq!(options.max_refinements, defaults.max_refinements);
        assert_eq!(options.max_segments, defaults.max_segments);
        assert_eq!(options.out_of_range_mode, CoppPathOutOfRangeMode::Error);
    }

    #[test]
    fn smoothing_options_map_empty_and_explicit_slices() {
        let mut options = CoppSmoothingOptions::default_options();
        options.tolerance = 2.0e-3;
        let cfg = unsafe { options.to_smoothing_config() }.unwrap();
        assert!(matches!(cfg.tolerance, SmoothingTolerance::Uniform(value) if value == 2.0e-3));
        assert!(cfg.axes.is_none());
        assert!(cfg.parameters.is_none());

        let tolerances = [1.0e-3, 1.0e-2];
        let axes = [1_usize, 0];
        let parameters = [2.0, 3.0, 4.0];
        options.tolerance_per_axis = CoppSliceF64 {
            data: tolerances.as_ptr(),
            len: tolerances.len(),
        };
        options.axes = CoppSliceUsize {
            data: axes.as_ptr(),
            len: axes.len(),
        };
        options.parameters = CoppSliceF64 {
            data: parameters.as_ptr(),
            len: parameters.len(),
        };
        options.max_refinements = 3;
        options.max_segments = 7;
        options.out_of_range_mode = CoppPathOutOfRangeMode::Clamp;

        let cfg = unsafe { options.to_smoothing_config() }.unwrap();
        let SmoothingTolerance::PerAxis(per_axis) = cfg.tolerance else {
            panic!("expected per-axis tolerances");
        };
        assert_eq!(per_axis, tolerances);
        assert_eq!(cfg.axes.as_deref(), Some(&axes[..]));
        assert_eq!(cfg.parameters.as_deref(), Some(&parameters[..]));
        assert_eq!(cfg.max_refinements, 3);
        assert_eq!(cfg.max_segments, 7);
        assert!(matches!(cfg.out_of_range_mode, OutOfRangeMode::Clamp));
    }

    #[test]
    fn fitted_path_has_report_and_interpolated_path_has_none() {
        let mut options = CoppSmoothingOptions::default_options();
        options.tolerance = 1.0e-3;
        let (status, fitted) = fit(options);
        assert_eq!(status, CoppStatus::Ok);

        let (has_report, report) = smoothing_report(fitted);
        assert!(has_report);
        let axes = unsafe { slice::from_raw_parts(report.axes.data, report.axes.len) };
        let max_errors =
            unsafe { slice::from_raw_parts(report.max_errors.data, report.max_errors.len) };
        assert_eq!(axes, [0, 1]);
        assert_eq!(max_errors.len(), 2);
        assert!(max_errors.iter().all(|&error| error <= 1.0e-3));
        assert!(report.segments > 0);
        assert_eq!(report.interpolated_segments, 0);
        unsafe { copp_smoothing_report_free(report) };

        let mut interpolated = ptr::null_mut();
        let status = unsafe {
            copp_path_from_waypoints_interpolating(
                fitting_waypoints_view(),
                CoppPathOptions::default_for_range(0.0, 1.0),
                &mut interpolated,
            )
        };
        assert_eq!(status, CoppStatus::Ok);
        let (has_report, report) = smoothing_report(interpolated);
        assert!(!has_report);
        assert!(report.axes.data.is_null() && report.axes.len == 0);
        assert!(report.max_errors.data.is_null() && report.max_errors.len == 0);
        unsafe { copp_smoothing_report_free(report) };

        unsafe {
            copp_path_free(interpolated);
            copp_path_free(fitted);
        }
    }

    #[test]
    fn fitting_failures_map_to_path_smoothing() {
        let mut options = CoppSmoothingOptions::default_options();
        let axes = [2_usize];
        options.axes = CoppSliceUsize {
            data: axes.as_ptr(),
            len: axes.len(),
        };
        let (status, path) = fit(options);
        assert_eq!(status, CoppStatus::PathSmoothing);
        assert!(path.is_null());

        let mut options = CoppSmoothingOptions::default_options();
        options.max_segments = 0;
        let (status, path) = fit(options);
        assert_eq!(status, CoppStatus::PathSmoothing);
        assert!(path.is_null());

        let options = CoppSmoothingOptions::default_options();
        let status = unsafe {
            copp_path_from_waypoints_fitting(fitting_waypoints_view(), options, ptr::null_mut())
        };
        assert_eq!(status, CoppStatus::NullPointer);
    }

    #[derive(Default)]
    struct CallbackState {
        calls_2nd: usize,
        calls_3rd: usize,
    }

    unsafe extern "C" fn eval_2nd(
        user_data: *mut c_void,
        dim: usize,
        n: usize,
        s: *const f64,
        q: *mut f64,
        dq: *mut f64,
        ddq: *mut f64,
    ) -> CoppStatus {
        let state = unsafe { &mut *(user_data as *mut CallbackState) };
        state.calls_2nd += 1;
        let s = unsafe { slice::from_raw_parts(s, n) };
        let len = dim * n;
        let q = unsafe { slice::from_raw_parts_mut(q, len) };
        let dq = unsafe { slice::from_raw_parts_mut(dq, len) };
        let ddq = unsafe { slice::from_raw_parts_mut(ddq, len) };

        for (col, &s) in s.iter().enumerate().take(n) {
            for row in 0..dim {
                let idx = row + col * dim;
                let value = s + row as f64;
                q[idx] = value;
                dq[idx] = 10.0 + value;
                ddq[idx] = 20.0 + value;
            }
        }
        CoppStatus::Ok
    }

    unsafe extern "C" fn eval_3rd(
        user_data: *mut c_void,
        dim: usize,
        n: usize,
        s: *const f64,
        q: *mut f64,
        dq: *mut f64,
        ddq: *mut f64,
        dddq: *mut f64,
    ) -> CoppStatus {
        let state = unsafe { &mut *(user_data as *mut CallbackState) };
        state.calls_3rd += 1;
        let s = unsafe { slice::from_raw_parts(s, n) };
        let len = dim * n;
        let q = unsafe { slice::from_raw_parts_mut(q, len) };
        let dq = unsafe { slice::from_raw_parts_mut(dq, len) };
        let ddq = unsafe { slice::from_raw_parts_mut(ddq, len) };
        let dddq = unsafe { slice::from_raw_parts_mut(dddq, len) };

        for (col, &s) in s.iter().enumerate().take(n) {
            for row in 0..dim {
                let idx = row + col * dim;
                let value = s + row as f64;
                q[idx] = 100.0 + value;
                dq[idx] = 110.0 + value;
                ddq[idx] = 120.0 + value;
                dddq[idx] = 130.0 + value;
            }
        }
        CoppStatus::Ok
    }

    #[test]
    fn callback_2nd_evaluate_q_reuses_scratch_buffers() {
        let mut state = CallbackState::default();
        let evaluator = CoppCallbackPathEvaluator2nd {
            dim: 2,
            evaluate_2nd: eval_2nd,
            user_data: (&mut state as *mut CallbackState).cast::<c_void>(),
            scratch: Mutex::new(CallbackScratch::default()),
        };

        let s = [0.25, 0.5, 0.75];
        let mut q = vec![0.0; 2 * s.len()];
        evaluator.evaluate_q(&s, &mut q).unwrap();

        assert_eq!(state.calls_2nd, 1);
        assert_eq!(q, [0.25, 1.25, 0.5, 1.5, 0.75, 1.75]);
        let first_capacity = {
            let scratch = evaluator.scratch.lock().unwrap();
            assert_eq!(scratch.dq.len(), q.len());
            assert_eq!(scratch.ddq.len(), q.len());
            scratch.dq.capacity()
        };

        let s = [1.0];
        let mut q = vec![0.0; 2 * s.len()];
        evaluator.evaluate_q(&s, &mut q).unwrap();

        assert_eq!(state.calls_2nd, 2);
        assert_eq!(q, [1.0, 2.0]);
        let scratch = evaluator.scratch.lock().unwrap();
        assert_eq!(scratch.dq.len(), q.len());
        assert_eq!(scratch.ddq.len(), q.len());
        assert!(scratch.dq.capacity() >= first_capacity);
    }

    #[test]
    fn callback_3rd_without_2nd_uses_scratch_for_up_to_2nd_fallback() {
        let mut state = CallbackState::default();
        let evaluator = CoppCallbackPathEvaluator3rd {
            dim: 2,
            evaluate_2nd: None,
            evaluate_3rd: eval_3rd,
            user_data: (&mut state as *mut CallbackState).cast::<c_void>(),
            scratch: Mutex::new(CallbackScratch::default()),
        };
        let s = [0.25, 0.5];
        let len = 2 * s.len();
        let mut q = vec![0.0; len];
        let mut dq = vec![0.0; len];
        let mut ddq = vec![0.0; len];

        evaluator
            .evaluate_up_to_2nd(&s, &mut q, &mut dq, &mut ddq)
            .unwrap();

        assert_eq!(state.calls_2nd, 0);
        assert_eq!(state.calls_3rd, 1);
        assert_eq!(q, [100.25, 101.25, 100.5, 101.5]);
        assert_eq!(dq, [110.25, 111.25, 110.5, 111.5]);
        assert_eq!(ddq, [120.25, 121.25, 120.5, 121.5]);
        let scratch = evaluator.scratch.lock().unwrap();
        assert_eq!(scratch.dddq.len(), len);
    }

    #[test]
    fn callback_3rd_with_2nd_prefers_2nd_for_up_to_2nd() {
        let mut state = CallbackState::default();
        let evaluator = CoppCallbackPathEvaluator3rd {
            dim: 2,
            evaluate_2nd: Some(eval_2nd),
            evaluate_3rd: eval_3rd,
            user_data: (&mut state as *mut CallbackState).cast::<c_void>(),
            scratch: Mutex::new(CallbackScratch::default()),
        };
        let s = [0.25, 0.5];
        let len = 2 * s.len();
        let mut q = vec![0.0; len];
        let mut dq = vec![0.0; len];
        let mut ddq = vec![0.0; len];

        evaluator
            .evaluate_up_to_2nd(&s, &mut q, &mut dq, &mut ddq)
            .unwrap();

        assert_eq!(state.calls_2nd, 1);
        assert_eq!(state.calls_3rd, 0);
        assert_eq!(q, [0.25, 1.25, 0.5, 1.5]);
        assert_eq!(dq, [10.25, 11.25, 10.5, 11.5]);
        assert_eq!(ddq, [20.25, 21.25, 20.5, 21.5]);
        let scratch = evaluator.scratch.lock().unwrap();
        assert_eq!(scratch.dddq.len(), 0);
    }

    #[test]
    fn reentrant_path_callback_returns_error_without_deadlock_or_uaf() {
        struct ReentrantPathCtx {
            path: *mut CoppPath,
            inner_eval_status: CoppStatus,
            attempted_free: bool,
        }

        unsafe extern "C" fn reentrant_eval_2nd(
            user_data: *mut c_void,
            dim: usize,
            n: usize,
            s: *const f64,
            q: *mut f64,
            dq: *mut f64,
            ddq: *mut f64,
        ) -> CoppStatus {
            let ctx = unsafe { &mut *user_data.cast::<ReentrantPathCtx>() };
            let probe = [0.5];
            let mut rq = CoppMatrixF64::empty();
            let mut rdq = CoppMatrixF64::empty();
            let mut rddq = CoppMatrixF64::empty();
            ctx.inner_eval_status = unsafe {
                copp_path_evaluate_up_to_2nd(
                    ctx.path,
                    CoppSliceF64 {
                        data: probe.as_ptr(),
                        len: probe.len(),
                    },
                    &mut rq,
                    &mut rdq,
                    &mut rddq,
                )
            };
            unsafe { copp_path_free(ctx.path) };
            ctx.attempted_free = true;

            for j in 0..n {
                let sj = unsafe { *s.add(j) };
                for row in 0..dim {
                    let idx = row + j * dim;
                    unsafe {
                        *q.add(idx) = sj;
                        *dq.add(idx) = 1.0;
                        *ddq.add(idx) = 0.0;
                    }
                }
            }
            CoppStatus::Ok
        }

        let mut ctx = ReentrantPathCtx {
            path: ptr::null_mut(),
            inner_eval_status: CoppStatus::Ok,
            attempted_free: false,
        };
        assert_eq!(
            unsafe {
                copp_path_from_evaluator_2nd(
                    1,
                    0.0,
                    1.0,
                    Some(reentrant_eval_2nd),
                    (&mut ctx as *mut ReentrantPathCtx).cast::<c_void>(),
                    &mut ctx.path,
                )
            },
            CoppStatus::Ok
        );

        let samples = [0.0, 1.0];
        let mut out_q = CoppMatrixF64::empty();
        let mut out_dq = CoppMatrixF64::empty();
        let mut out_ddq = CoppMatrixF64::empty();
        assert_eq!(
            unsafe {
                copp_path_evaluate_up_to_2nd(
                    ctx.path,
                    CoppSliceF64 {
                        data: samples.as_ptr(),
                        len: samples.len(),
                    },
                    &mut out_q,
                    &mut out_dq,
                    &mut out_ddq,
                )
            },
            CoppStatus::Ok
        );
        assert!(ctx.attempted_free);
        assert_eq!(ctx.inner_eval_status, CoppStatus::SolverOther);

        unsafe {
            crate::ffi::c::core::types::copp_matrix_f64_free(out_q);
            crate::ffi::c::core::types::copp_matrix_f64_free(out_dq);
            crate::ffi::c::core::types::copp_matrix_f64_free(out_ddq);
        }

        // Mid-callback free was refused; handle remains usable and frees cleanly now.
        let mut dim = 0usize;
        assert_eq!(unsafe { copp_path_dim(ctx.path, &mut dim) }, CoppStatus::Ok);
        assert_eq!(dim, 1);
        unsafe { copp_path_free(ctx.path) };
    }

    #[test]
    fn c_path_evaluate_q_matches_evaluate_2nd_and_rejects_null_out() {
        let mut path: *mut CoppPath = ptr::null_mut();
        assert_eq!(
            unsafe {
                copp_path_from_waypoints(
                    fitting_waypoints_view(),
                    CoppPathOptions::default_for_range(0.0, 1.0),
                    &mut path,
                )
            },
            CoppStatus::Ok
        );

        let samples = [0.0, 0.25, 0.5, 1.0];
        assert_eq!(
            unsafe {
                copp_path_evaluate_q(
                    path,
                    CoppSliceF64 {
                        data: samples.as_ptr(),
                        len: samples.len(),
                    },
                    ptr::null_mut(),
                )
            },
            CoppStatus::NullPointer
        );

        let mut out_q = CoppMatrixF64::empty();
        assert_eq!(
            unsafe {
                copp_path_evaluate_q(
                    path,
                    CoppSliceF64 {
                        data: samples.as_ptr(),
                        len: samples.len(),
                    },
                    &mut out_q,
                )
            },
            CoppStatus::Ok
        );
        let mut out_q2 = CoppMatrixF64::empty();
        let mut out_dq = CoppMatrixF64::empty();
        let mut out_ddq = CoppMatrixF64::empty();
        assert_eq!(
            unsafe {
                copp_path_evaluate_up_to_2nd(
                    path,
                    CoppSliceF64 {
                        data: samples.as_ptr(),
                        len: samples.len(),
                    },
                    &mut out_q2,
                    &mut out_dq,
                    &mut out_ddq,
                )
            },
            CoppStatus::Ok
        );
        assert_eq!(out_q.rows, out_q2.rows);
        assert_eq!(out_q.cols, out_q2.cols);
        let n_elems = out_q.rows * out_q.cols;
        let q1 = unsafe { slice::from_raw_parts(out_q.data, n_elems) };
        let q2 = unsafe { slice::from_raw_parts(out_q2.data, n_elems) };
        assert_eq!(q1, q2);

        unsafe {
            crate::ffi::c::core::types::copp_matrix_f64_free(out_q);
            crate::ffi::c::core::types::copp_matrix_f64_free(out_q2);
            crate::ffi::c::core::types::copp_matrix_f64_free(out_dq);
            crate::ffi::c::core::types::copp_matrix_f64_free(out_ddq);
            copp_path_free(path);
        }
    }
}
