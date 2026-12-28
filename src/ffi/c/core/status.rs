//! Status-code mapping for the C ABI.

use crate::diag::{ConstraintError, CoppError, PathError};
use std::{
    any::Any,
    cell::RefCell,
    ffi::{CStr, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
};

const LAST_ERROR_MAX_BYTES: usize = 64 * 1024;
const INLINE_LAST_ERROR_CAP: usize = 512;
const EMPTY_C_STR: &CStr = c"";
const REPLACEMENT_UTF8: &[u8; 3] = "\u{FFFD}".as_bytes().first_chunk::<3>().unwrap();

#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
enum LastErrorMessage {
    Static(&'static CStr),
    Inline {
        buf: [u8; INLINE_LAST_ERROR_CAP],
        len: usize,
    },
    Owned(Vec<u8>),
}

impl LastErrorMessage {
    const fn empty() -> Self {
        Self::Static(EMPTY_C_STR)
    }

    fn as_bytes_without_nul(&self) -> &[u8] {
        match self {
            Self::Static(cstr) => cstr.to_bytes(),
            Self::Inline { buf, len } => &buf[..*len],
            Self::Owned(bytes) => bytes.strip_suffix(&[0]).unwrap_or(bytes),
        }
    }

    fn as_ptr(&self) -> *const c_char {
        match self {
            Self::Static(cstr) => cstr.as_ptr(),
            Self::Inline { buf, .. } => buf.as_ptr().cast::<c_char>(),
            Self::Owned(bytes) => bytes.as_ptr().cast::<c_char>(),
        }
    }
}

#[derive(Clone, Debug)]
struct LastError {
    code: CoppStatus,
    message: LastErrorMessage,
}

impl LastError {
    const fn empty() -> Self {
        Self {
            code: CoppStatus::Ok,
            message: LastErrorMessage::empty(),
        }
    }
}

thread_local! {
    static LAST_ERROR: RefCell<LastError> = const { RefCell::new(LastError::empty()) };
}

fn truncate_utf8_to_cap(message: &mut String) {
    if message.len() <= LAST_ERROR_MAX_BYTES {
        return;
    }

    let mut end = LAST_ERROR_MAX_BYTES;
    while end > 0 && !message.is_char_boundary(end) {
        end -= 1;
    }
    message.truncate(end);
}

/// Encode lossy UTF-8 (replacing interior `\0` with U+FFFD) into a stack-inline buffer
/// without any heap allocation. Returns `(inline_msg, fits_completely)`.
fn encode_inline_message(bytes: &[u8]) -> (LastErrorMessage, bool) {
    let mut buf = [0_u8; INLINE_LAST_ERROR_CAP];
    let max_payload = INLINE_LAST_ERROR_CAP - 1;
    let mut len = 0_usize;
    let mut fit_all = true;

    'outer: for chunk in bytes.utf8_chunks() {
        for ch in chunk.valid().chars() {
            if ch == '\0' {
                if len + REPLACEMENT_UTF8.len() > max_payload {
                    fit_all = false;
                    break 'outer;
                }
                buf[len..len + REPLACEMENT_UTF8.len()].copy_from_slice(REPLACEMENT_UTF8);
                len += REPLACEMENT_UTF8.len();
            } else {
                let mut ch_buf = [0_u8; 4];
                let encoded = ch.encode_utf8(&mut ch_buf).as_bytes();
                if len + encoded.len() > max_payload {
                    fit_all = false;
                    break 'outer;
                }
                buf[len..len + encoded.len()].copy_from_slice(encoded);
                len += encoded.len();
            }
        }
        if !chunk.invalid().is_empty() {
            if len + REPLACEMENT_UTF8.len() > max_payload {
                fit_all = false;
                break 'outer;
            }
            buf[len..len + REPLACEMENT_UTF8.len()].copy_from_slice(REPLACEMENT_UTF8);
            len += REPLACEMENT_UTF8.len();
        }
    }
    buf[len] = 0;
    (LastErrorMessage::Inline { buf, len }, fit_all)
}

fn try_normalize_owned_message(bytes: &[u8]) -> Option<LastErrorMessage> {
    let bytes = &bytes[..bytes.len().min(LAST_ERROR_MAX_BYTES)];
    let mut message = String::new();
    message.try_reserve(bytes.len().saturating_add(4)).ok()?;
    for chunk in bytes.utf8_chunks() {
        for ch in chunk.valid().chars() {
            let emitted = if ch == '\0' { '\u{FFFD}' } else { ch };
            let need = emitted.len_utf8();
            if message.len() + need > LAST_ERROR_MAX_BYTES {
                break;
            }
            if message.capacity() - message.len() < need {
                message.try_reserve(need).ok()?;
            }
            message.push(emitted);
        }
        if !chunk.invalid().is_empty() {
            if message.len() + REPLACEMENT_UTF8.len() > LAST_ERROR_MAX_BYTES {
                break;
            }
            if message.capacity() - message.len() < REPLACEMENT_UTF8.len() {
                message.try_reserve(REPLACEMENT_UTF8.len()).ok()?;
            }
            message.push('\u{FFFD}');
        }
    }
    truncate_utf8_to_cap(&mut message);
    let mut out = message.into_bytes();
    out.try_reserve_exact(1).ok()?;
    out.push(0);
    Some(LastErrorMessage::Owned(out))
}

fn normalize_message(bytes: &[u8]) -> LastErrorMessage {
    let (inline, fits) = encode_inline_message(bytes);
    if fits {
        return inline;
    }
    try_normalize_owned_message(bytes).unwrap_or(inline)
}

pub(crate) fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|last_error| {
        if let Ok(mut slot) = last_error.try_borrow_mut() {
            *slot = LastError::empty();
        }
    });
}

pub(crate) fn set_last_error_bytes(status: CoppStatus, message: &[u8]) {
    let status = if status == CoppStatus::Ok {
        CoppStatus::SolverOther
    } else {
        status
    };
    let message = normalize_message(message);
    let _ = LAST_ERROR.try_with(|last_error| {
        if let Ok(mut slot) = last_error.try_borrow_mut() {
            *slot = LastError {
                code: status,
                message,
            };
        }
    });
}

pub(crate) fn set_last_error_message(status: CoppStatus, message: impl AsRef<str>) {
    set_last_error_bytes(status, message.as_ref().as_bytes());
}

pub(crate) fn panic_to_status(payload: Box<dyn Any + Send>) -> CoppStatus {
    match payload.downcast::<CoppStatus>() {
        Ok(status) => {
            let status = if *status == CoppStatus::Ok {
                CoppStatus::Panic
            } else {
                *status
            };
            set_last_error_bytes(status, status.message().to_bytes());
            status
        }
        Err(payload) => match payload.downcast::<String>() {
            Ok(message) => {
                set_last_error_message(CoppStatus::Panic, *message);
                CoppStatus::Panic
            }
            Err(payload) => match payload.downcast::<&'static str>() {
                Ok(message) => {
                    set_last_error_message(CoppStatus::Panic, *message);
                    CoppStatus::Panic
                }
                Err(_) => {
                    set_last_error_bytes(CoppStatus::Panic, CoppStatus::Panic.message().to_bytes());
                    CoppStatus::Panic
                }
            },
        },
    }
}

fn ensure_last_error(status: CoppStatus) {
    if status == CoppStatus::Ok {
        clear_last_error();
        return;
    }

    let _ = LAST_ERROR.try_with(|last_error| {
        if let Ok(mut slot) = last_error.try_borrow_mut()
            && slot.code == CoppStatus::Ok
        {
            let msg = status.message();
            let message = if msg.to_bytes().is_empty() {
                LastErrorMessage::empty()
            } else {
                LastErrorMessage::Static(msg)
            };
            *slot = LastError {
                code: status,
                message,
            };
        }
    });
}

pub(crate) fn current_last_error_message_lossy() -> Option<String> {
    LAST_ERROR
        .try_with(|last_error| {
            let last_error = last_error.try_borrow().ok()?;
            if last_error.code == CoppStatus::Ok {
                return None;
            }
            let bytes = last_error.message.as_bytes_without_nul();
            Some(String::from_utf8_lossy(bytes).into_owned())
        })
        .ok()
        .flatten()
}

/// C ABI status code returned by COPP FFI functions.
///
/// The numeric ranges are grouped by subsystem so future bindings can preserve
/// source compatibility while still reporting precise failure classes.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoppStatus(pub i32);

#[allow(non_upper_case_globals)]
impl CoppStatus {
    /// Operation completed successfully.
    pub const Ok: Self = Self(0);

    /// A required pointer argument was null.
    pub const NullPointer: Self = Self(1);
    /// A slice length or vector length was invalid.
    pub const InvalidLength: Self = Self(2);
    /// A matrix/vector shape was invalid.
    pub const InvalidShape: Self = Self(3);
    /// An unsupported enum value or option was provided through the C ABI.
    pub const InvalidArgument: Self = Self(4);
    /// COPP caught an internal panic at the C ABI boundary.
    pub const Panic: Self = Self(5);
    /// A memory allocation failed or an output buffer could not be created.
    pub const AllocationFailed: Self = Self(6);

    /// Filesystem or OS I/O failure.
    pub const IoError: Self = Self(100);

    /// Constraint input `s` is not strictly increasing.
    pub const ConstraintNonIncreasingS: Self = Self(200);
    /// Constraint input dimensions do not match the expected shape.
    pub const ConstraintNoMatchDimensions: Self = Self(201);
    /// Constraint input ordering does not match the expected contract.
    pub const ConstraintNoMatchOrder: Self = Self(202);
    /// Signed upper/lower bounds do not satisfy strict feasibility rules.
    pub const ConstraintInvalidSignedBounds: Self = Self(203);
    /// Requested station interval is outside the stored constraint range.
    pub const ConstraintOutOfSBounds: Self = Self(204);
    /// Profile `a` violates positivity requirements.
    pub const ConstraintNonPositiveA: Self = Self(205);
    /// Linearization floor is not strictly positive.
    pub const ConstraintNonPositiveLinearizationFloor: Self = Self(206);
    /// Required path derivative data is missing.
    pub const ConstraintNoGivenQInfo: Self = Self(207);
    /// Linearized jerk constraints are unavailable for the requested station.
    pub const ConstraintLinearJerkNotAvailable: Self = Self(208);
    /// Required dynamic-model data is unavailable.
    pub const ConstraintNoDynamic: Self = Self(209);
    /// Reference profile is infeasible under current constraints.
    pub const ConstraintInfeasibleReference: Self = Self(210);
    /// Requested constraint interval is empty.
    pub const ConstraintEmptyInterval: Self = Self(211);

    /// Path dimension is invalid.
    pub const PathInvalidDimension: Self = Self(300);
    /// Path parameter range is invalid.
    pub const PathInvalidRange: Self = Self(301);
    /// Spline order is invalid.
    pub const PathInvalidOrder: Self = Self(302);
    /// Path matrix/tensor dimensions are incompatible.
    pub const PathDimensionMismatch: Self = Self(303);
    /// Not enough waypoints were supplied to build a path.
    pub const PathNotEnoughWaypoints: Self = Self(304);
    /// Query parameter is outside the configured path range.
    pub const PathOutOfRangeS: Self = Self(305);
    /// Requested spline boundary condition is unsupported.
    pub const PathUnsupportedBoundary: Self = Self(306);
    /// Internal spline/path linear system is singular.
    pub const PathSingularSystem: Self = Self(307);
    /// Requested path derivative order is not supported by this path.
    pub const PathUnsupportedDerivativeOrder: Self = Self(308);
    /// Tolerance-bounded waypoint fitting failed.
    pub const PathSmoothing: Self = Self(309);
    /// Adjacent waypoints coincide identically in path construction.
    pub const PathDuplicateWaypoint: Self = Self(310);
    /// Path construction encountered a NaN or infinite coordinate.
    pub const PathNonFiniteWaypoint: Self = Self(311);

    /// Solver reported infeasibility.
    pub const SolverInfeasible: Self = Self(400);
    /// Solver reported unboundedness.
    pub const SolverUnbounded: Self = Self(401);
    /// Solver rejected the input model or data.
    pub const SolverInvalidInput: Self = Self(402);
    /// Solver rejected the provided options.
    pub const SolverInvalidOptions: Self = Self(403);
    /// Clarabel returned an internal solver error.
    pub const ClarabelSolverError: Self = Self(404);
    /// Clarabel terminated with a non-success status.
    pub const ClarabelSolverStatus: Self = Self(405);
    /// Backend-specific or uncategorized solver/runtime error.
    pub const SolverOther: Self = Self(499);

    /// User-provided robot inverse dynamics failed.
    pub const RobotDynamicsError: Self = Self(500);
}

impl CoppStatus {
    /// Short static status message suitable for C callers.
    #[inline]
    pub fn message(self) -> &'static CStr {
        match self {
            Self::Ok => c"ok",
            Self::NullPointer => c"null pointer",
            Self::InvalidLength => c"invalid length",
            Self::InvalidShape => c"invalid shape",
            Self::InvalidArgument => c"invalid argument",
            Self::Panic => c"panic across C ABI boundary",
            Self::AllocationFailed => c"allocation failed",
            Self::IoError => c"I/O error",
            Self::ConstraintNonIncreasingS => c"constraint error: non-increasing s",
            Self::ConstraintNoMatchDimensions => c"constraint error: dimensions do not match",
            Self::ConstraintNoMatchOrder => c"constraint error: order does not match",
            Self::ConstraintInvalidSignedBounds => c"constraint error: invalid signed bounds",
            Self::ConstraintOutOfSBounds => c"constraint error: station interval out of bounds",
            Self::ConstraintNonPositiveA => c"constraint error: non-positive a",
            Self::ConstraintNonPositiveLinearizationFloor => {
                c"constraint error: non-positive linearization floor"
            }
            Self::ConstraintNoGivenQInfo => c"constraint error: missing path derivative data",
            Self::ConstraintLinearJerkNotAvailable => {
                c"constraint error: linearized jerk unavailable"
            }
            Self::ConstraintNoDynamic => c"constraint error: dynamic model unavailable",
            Self::ConstraintInfeasibleReference => c"constraint error: infeasible reference",
            Self::ConstraintEmptyInterval => c"constraint error: empty interval",
            Self::PathInvalidDimension => c"path error: invalid dimension",
            Self::PathInvalidRange => c"path error: invalid range",
            Self::PathInvalidOrder => c"path error: invalid spline order",
            Self::PathDimensionMismatch => c"path error: dimension mismatch",
            Self::PathNotEnoughWaypoints => c"path error: not enough waypoints",
            Self::PathOutOfRangeS => c"path error: s out of range",
            Self::PathUnsupportedBoundary => c"path error: unsupported boundary",
            Self::PathSingularSystem => c"path error: singular system",
            Self::PathUnsupportedDerivativeOrder => c"path error: unsupported derivative order",
            Self::PathSmoothing => c"path error: smoothing failed",
            Self::PathDuplicateWaypoint => c"path error: consecutive duplicate waypoints",
            Self::PathNonFiniteWaypoint => c"path error: non-finite waypoint",
            Self::SolverInfeasible => c"solver error: infeasible",
            Self::SolverUnbounded => c"solver error: unbounded",
            Self::SolverInvalidInput => c"solver error: invalid input",
            Self::SolverInvalidOptions => c"solver error: invalid options",
            Self::ClarabelSolverError => c"solver error: Clarabel internal error",
            Self::ClarabelSolverStatus => c"solver error: Clarabel status failure",
            Self::SolverOther => c"solver error: other",
            Self::RobotDynamicsError => c"robot dynamics error",
            _ => c"unknown status",
        }
    }

    /// Raw pointer to the short static status message.
    #[inline]
    pub fn message_ptr(self) -> *const c_char {
        self.message().as_ptr()
    }

    /// Complete a C ABI call by updating the thread-local last-error slot.
    #[inline]
    pub(crate) fn into_ffi_status(self) -> Self {
        ensure_last_error(self);
        self
    }
}

impl From<&CoppError> for CoppStatus {
    fn from(error: &CoppError) -> Self {
        let status = match error {
            CoppError::IoError(_) => Self::IoError,
            CoppError::ConstraintError(error) => Self::from(error),
            CoppError::PathError(error) => Self::from(error),
            CoppError::RobotDynamicsError(_) => Self::RobotDynamicsError,
            CoppError::Infeasible(_, _) => Self::SolverInfeasible,
            CoppError::Unbounded(_, _) => Self::SolverUnbounded,
            CoppError::InvalidInput(_, _) => Self::SolverInvalidInput,
            CoppError::InvalidOptions(_, _) => Self::SolverInvalidOptions,
            CoppError::ClarabelSolverError(_, _) => Self::ClarabelSolverError,
            CoppError::ClarabelSolverStatus(_, _) => Self::ClarabelSolverStatus,
            CoppError::Other(_, _) => Self::SolverOther,
        };
        set_last_error_message(status, error.to_string());
        status
    }
}

impl From<&ConstraintError> for CoppStatus {
    fn from(error: &ConstraintError) -> Self {
        let status = match error {
            ConstraintError::NonIncreasingS { .. } => Self::ConstraintNonIncreasingS,
            ConstraintError::NoMatchDimensions => Self::ConstraintNoMatchDimensions,
            ConstraintError::NoMatchOrder => Self::ConstraintNoMatchOrder,
            ConstraintError::InvalidSignedBounds { .. } => Self::ConstraintInvalidSignedBounds,
            ConstraintError::OutOfSBounds { .. } => Self::ConstraintOutOfSBounds,
            ConstraintError::NonPositiveA => Self::ConstraintNonPositiveA,
            ConstraintError::NonPositiveLinearizationFloor => {
                Self::ConstraintNonPositiveLinearizationFloor
            }
            ConstraintError::NoGivenQInfo => Self::ConstraintNoGivenQInfo,
            ConstraintError::LinearJerkNotAvailable { .. } => {
                Self::ConstraintLinearJerkNotAvailable
            }
            ConstraintError::NoDynamic => Self::ConstraintNoDynamic,
            ConstraintError::InfeasibleReference => Self::ConstraintInfeasibleReference,
            ConstraintError::EmptyInterval { .. } => Self::ConstraintEmptyInterval,
            ConstraintError::NonFiniteValue { .. } => Self::InvalidArgument,
            ConstraintError::AllocationFailed { .. } => Self::AllocationFailed,
        };
        set_last_error_message(status, error.to_string());
        status
    }
}

impl From<&PathError> for CoppStatus {
    fn from(error: &PathError) -> Self {
        let status = match error {
            PathError::InvalidDimension { .. } => Self::PathInvalidDimension,
            PathError::InvalidRange { .. } => Self::PathInvalidRange,
            PathError::InvalidOrder { .. } => Self::PathInvalidOrder,
            PathError::DimensionMismatch => Self::PathDimensionMismatch,
            PathError::UnsupportedDerivativeOrder { .. } => Self::PathUnsupportedDerivativeOrder,
            PathError::NotEnoughWaypoints { .. } => Self::PathNotEnoughWaypoints,
            PathError::OutOfRangeS { .. } => Self::PathOutOfRangeS,
            PathError::UnsupportedBoundary { .. } => Self::PathUnsupportedBoundary,
            PathError::SingularSystem => Self::PathSingularSystem,
            PathError::EvaluatorError { .. } => Self::SolverOther,
            PathError::Smoothing { .. } => Self::PathSmoothing,
            PathError::DuplicateWaypoint { .. } => Self::PathDuplicateWaypoint,
            PathError::NonFiniteWaypoint { .. } => Self::PathNonFiniteWaypoint,
        };
        set_last_error_message(status, error.to_string());
        status
    }
}

/// Return the status code associated with the current thread's last error.
///
/// Most functions that return `CoppStatus` reset this code to `COPP_STATUS_OK`
/// on success. Reading the error, successfully copying its message, and
/// successfully releasing resources with `copp_*_free` preserve the code.
/// Call `copp_clear_last_error()` to reset it explicitly.
#[unsafe(no_mangle)]
pub extern "C" fn copp_last_error_code() -> CoppStatus {
    catch_unwind(|| {
        LAST_ERROR
            .try_with(|last_error| {
                last_error
                    .try_borrow()
                    .map(|slot| slot.code)
                    .unwrap_or(CoppStatus::Panic)
            })
            .unwrap_or(CoppStatus::Ok)
    })
    .unwrap_or(CoppStatus::Panic)
}

/// Return the current thread's last detailed error message as UTF-8.
///
/// The returned pointer is owned by COPP and remains valid until the next COPP
/// C ABI call on the same thread updates or clears the last-error slot.
/// When no error is stored, this returns an empty string.
#[unsafe(no_mangle)]
pub extern "C" fn copp_last_error_message() -> *const c_char {
    catch_unwind(|| {
        LAST_ERROR
            .try_with(|last_error| {
                last_error
                    .try_borrow()
                    .map(|slot| slot.message.as_ptr().cast::<c_char>())
                    .unwrap_or_else(|_| EMPTY_C_STR.as_ptr())
            })
            .unwrap_or_else(|_| EMPTY_C_STR.as_ptr())
    })
    .unwrap_or_else(|_| EMPTY_C_STR.as_ptr())
}

/// Return the length in bytes of the current thread's last UTF-8 error message.
///
/// The terminating null byte is not included in the returned length.
#[unsafe(no_mangle)]
pub extern "C" fn copp_last_error_message_len() -> usize {
    catch_unwind(|| {
        LAST_ERROR
            .try_with(|last_error| {
                last_error
                    .try_borrow()
                    .map(|slot| slot.message.as_bytes_without_nul().len())
                    .unwrap_or(0)
            })
            .unwrap_or(0)
    })
    .unwrap_or(0)
}

/// Copy the current thread's last UTF-8 error message into a caller buffer.
///
/// `out_len`, when non-null, receives the full message length in bytes,
/// excluding the terminating null byte, even when `capacity` is too small.
/// If `buffer` is non-null and `capacity > 0`, COPP always writes a
/// null-terminated, possibly truncated UTF-8 prefix.
///
/// # Example
/// This example passes a null path instance to trigger an error. It prints
/// the status and thread-local detail, copies the detail into caller-owned
/// storage and returns 1.
/// Inline snippets elsewhere in this reference use `check(...)` as shorthand
/// for this kind of status handling.
///
/// ```c
/// #include <stdio.h>
/// #include <stdlib.h>
/// #include <copp/copp.h>
///
/// static int check(enum CoppStatus status)
/// {
///     if (status == COPP_STATUS_OK) {
///         return 0;
///     }
///
///     fprintf(stderr, "status: %s\n", copp_status_message(status));
///     fprintf(stderr, "detail: %s\n", copp_last_error_message());
///
///     size_t message_len = 0;
///     copp_last_error_message_copy(NULL, 0, &message_len);
///     char *message = malloc(message_len + 1);
///     if (message != NULL) {
///         if (copp_last_error_message_copy(message, message_len + 1, NULL) == COPP_STATUS_OK) {
///             fprintf(stderr, "owned detail: %s\n", message);
///         }
///         free(message);
///     }
///     return 1;
/// }
///
/// int main(void)
/// {
///     size_t len = 0;
///     return check(copp_path_instance_len(NULL, &len));
/// }
/// ```
///
/// # Safety
/// `buffer` must be valid for `capacity` writable bytes when `capacity > 0`.
/// `out_len`, when non-null, must be valid for one `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_last_error_message_copy(
    buffer: *mut c_char,
    capacity: usize,
    out_len: *mut usize,
) -> CoppStatus {
    catch_unwind(AssertUnwindSafe(|| {
        let out_len_ptr = if out_len.is_null() {
            None
        } else {
            match crate::ffi::c::core::types::checked_out_ptr(out_len) {
                Ok(ptr) => Some(ptr),
                Err(status) => return status,
            }
        };
        LAST_ERROR
            .try_with(|last_error| {
                let Ok(last_error) = last_error.try_borrow() else {
                    return CoppStatus::Panic;
                };
                let message = last_error.message.as_bytes_without_nul();

                if let Some(out_len_ptr) = out_len_ptr {
                    // SAFETY: `out_len_ptr` was validated via `checked_out_ptr` above.
                    unsafe {
                        out_len_ptr.as_ptr().write(message.len());
                    }
                }

                if capacity == 0 {
                    return CoppStatus::Ok;
                }
                if buffer.is_null() {
                    drop(last_error);
                    let err = CoppStatus::NullPointer;
                    set_last_error_bytes(err, err.message().to_bytes());
                    return err;
                }

                let mut copy_len = message.len().min(capacity - 1);
                while copy_len > 0 && std::str::from_utf8(&message[..copy_len]).is_err() {
                    copy_len -= 1;
                }

                // SAFETY: `buffer` was checked for null and the C ABI contract
                // requires it to be valid for `capacity` writable bytes.
                unsafe {
                    ptr_copy_nonoverlapping(message.as_ptr(), buffer.cast::<u8>(), copy_len);
                    buffer.cast::<u8>().add(copy_len).write(0);
                }
                CoppStatus::Ok
            })
            .unwrap_or(CoppStatus::Panic)
    }))
    .unwrap_or_else(|payload| panic_to_status(payload).into_ffi_status())
}

/// Clear the current thread's last detailed error message.
#[unsafe(no_mangle)]
pub extern "C" fn copp_clear_last_error() {
    let _ = catch_unwind(clear_last_error);
}

/// Set the current thread's last detailed error message from a C string.
///
/// The message is interpreted as UTF-8 with lossy replacement for invalid byte
/// sequences. Interior null bytes cannot appear in this C-string variant; use
/// `copp_set_last_error_message_n` when the message length is known.
///
/// # Example
/// The example below sets callback-specific detail before returning a non-OK
/// status to COPP.
///
/// ```c
/// static enum CoppStatus my_inverse_dynamics(
///     void *user_data,
///     size_t dim,
///     const double *q,
///     const double *dq,
///     const double *ddq,
///     double *tau)
/// {
///     if (dim > 0 && (q == NULL || dq == NULL || ddq == NULL || tau == NULL)) {
///         copp_set_last_error_message(
///             COPP_STATUS_ROBOT_DYNAMICS_ERROR,
///             "inverse dynamics callback received a null vector");
///         return COPP_STATUS_ROBOT_DYNAMICS_ERROR;
///     }
///
///     for (size_t i = 0; i < dim; ++i) {
///         tau[i] = ddq[i];
///     }
///     return COPP_STATUS_OK;
/// }
/// ```
///
/// # Safety
/// `message` must point to a null-terminated byte string when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_set_last_error_message(
    status: CoppStatus,
    message: *const c_char,
) -> CoppStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if message.is_null() {
            let err = CoppStatus::NullPointer;
            set_last_error_bytes(err, err.message().to_bytes());
            return err;
        }
        // SAFETY: The C ABI contract requires `message` to be a valid
        // null-terminated byte string.
        let bytes = unsafe { CStr::from_ptr(message).to_bytes() };
        set_last_error_bytes(status, bytes);
        CoppStatus::Ok
    }))
    .unwrap_or_else(|payload| panic_to_status(payload).into_ffi_status())
}

/// Set the current thread's last detailed error message from a byte slice.
///
/// The message is interpreted as UTF-8 with lossy replacement for invalid byte
/// sequences, interior null bytes are replaced, and the stored message is
/// capped at 64 KiB.
///
/// # Safety
/// `message` must be valid for `len` reads when `len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_set_last_error_message_n(
    status: CoppStatus,
    message: *const c_char,
    len: usize,
) -> CoppStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if len > 0 && message.is_null() {
            let err = CoppStatus::NullPointer;
            set_last_error_bytes(err, err.message().to_bytes());
            return err;
        }
        if len > isize::MAX as usize {
            let err = CoppStatus::InvalidLength;
            set_last_error_bytes(err, err.message().to_bytes());
            return err;
        }
        let capped_len = len.min(LAST_ERROR_MAX_BYTES);
        let bytes = if capped_len == 0 {
            &[]
        } else {
            // SAFETY: `capped_len <= LAST_ERROR_MAX_BYTES <= isize::MAX`, and the
            // C ABI contract requires `message` to be valid for `len` readable bytes.
            unsafe { slice::from_raw_parts(message.cast::<u8>(), capped_len) }
        };
        set_last_error_bytes(status, bytes);
        CoppStatus::Ok
    }))
    .unwrap_or_else(|payload| panic_to_status(payload).into_ffi_status())
}

unsafe fn ptr_copy_nonoverlapping(src: *const u8, dst: *mut u8, len: usize) {
    // SAFETY: This helper only forwards the caller's checked pointer/length
    // contract to the standard library primitive.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_path_error_maps_to_path_smoothing() {
        clear_last_error();
        let error = PathError::Smoothing {
            message: "segment budget exhausted".into(),
        };

        let status = CoppStatus::from(&error);

        assert_eq!(status, CoppStatus::PathSmoothing);
        assert_eq!(status.0, 309);
        assert_eq!(status.message(), c"path error: smoothing failed");
        assert_eq!(copp_last_error_code(), CoppStatus::PathSmoothing);
        assert_eq!(current_last_error_message_lossy(), Some(error.to_string()));
        clear_last_error();
    }

    #[test]
    fn setter_error_paths_overwrite_prior_last_error() {
        clear_last_error();
        set_last_error_message(CoppStatus::InvalidArgument, "prior error");
        let short = b"ok";
        let status_n =
            unsafe { copp_set_last_error_message_n(CoppStatus::Ok, short.as_ptr().cast(), usize::MAX) };
        assert_eq!(status_n, CoppStatus::InvalidLength);
        assert_eq!(copp_last_error_code(), CoppStatus::InvalidLength);

        set_last_error_message(CoppStatus::InvalidArgument, "prior error");
        let status_null = unsafe { copp_set_last_error_message(CoppStatus::Ok, std::ptr::null()) };
        assert_eq!(status_null, CoppStatus::NullPointer);
        assert_eq!(copp_last_error_code(), CoppStatus::NullPointer);
        clear_last_error();
    }

    #[test]
    fn short_and_static_last_errors_stay_inline_without_heap_allocation() {
        clear_last_error();
        ensure_last_error(CoppStatus::AllocationFailed);
        assert!(LAST_ERROR.with(|slot| matches!(
            slot.borrow().message,
            LastErrorMessage::Static(_)
        )));
        set_last_error_bytes(
            CoppStatus::AllocationFailed,
            b"MATLAB callback exhausted memory\0!",
        );
        assert!(LAST_ERROR.with(|slot| matches!(
            slot.borrow().message,
            LastErrorMessage::Inline { .. }
        )));
        assert_eq!(
            current_last_error_message_lossy().as_deref(),
            Some("MATLAB callback exhausted memory\u{FFFD}!")
        );
        clear_last_error();
    }
}
