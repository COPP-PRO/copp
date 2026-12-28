use clarabel::solver::{SolverError as ClarabelSolverError, SolverStatus as ClarabelSolverStatus};
use thiserror::Error;

/// The error type for COPP.
#[derive(Error)]
pub enum CoppError {
    /// Some error occurred in filesystem I/O operations, such as opening/creating log files.
    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),
    /// Some error occurred in the Constraint struct, such as invalid input or computation failure.
    #[error("Some error occurred in the Constraint struct: {0}")]
    ConstraintError(#[from] ConstraintError),
    /// Some error occurred in the Path struct, such as invalid input or computation failure.
    #[error("Some error occurred in the Path struct: {0}")]
    PathError(#[from] PathError),
    /// Some error occurred while evaluating user-provided robot inverse dynamics.
    #[error("Robot dynamics error: {0}")]
    RobotDynamicsError(#[from] RobotDynamicsError),
    /// The specified optimization problem is reported infeasible by the backend solver.
    #[error("{0} reported an infeasibility: {1}")]
    Infeasible(String, String),
    /// The specified optimization problem is reported unbounded by the backend solver.
    #[error("{0} reported an unboundedness: {1}")]
    Unbounded(String, String),
    /// The solver/backend rejects the given model or data as invalid input.
    #[error("{0} reported an invalid input: {1}")]
    InvalidInput(String, String),
    /// The solver/backend rejects the provided configuration options.
    #[error("{0} reported an invalid options: {1}")]
    InvalidOptions(String, String),
    /// The Clarabel solver returned a concrete internal solver error.
    #[error("{0} reported an error in Clarabel solver: {1}")]
    ClarabelSolverError(String, #[source] ClarabelSolverError),
    /// The Clarabel solver terminated with a non-success status.
    #[error("{0} reported a failure in Clarabel solver with status {1}")]
    ClarabelSolverStatus(String, ClarabelSolverStatus),
    /// A backend-specific or uncategorized runtime error is reported.
    #[error("{0} reported an error: {1}")]
    Other(String, String),
}

/// Error type for user-provided robot inverse-dynamics evaluation.
///
/// This type intentionally stores a free-form message so robot integrations can
/// report errors from external dynamics libraries without fitting them into a
/// fixed COPP-specific taxonomy.
#[derive(Error, Debug, Clone, PartialEq, Eq)]
#[error("{message}")]
pub struct RobotDynamicsError {
    message: String,
}

impl RobotDynamicsError {
    /// Construct a robot dynamics error from a display-ready message.
    #[inline]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Borrow the underlying error message.
    #[inline]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Consume the error and return its message.
    #[inline]
    pub fn into_message(self) -> String {
        self.message
    }
}

impl From<String> for RobotDynamicsError {
    #[inline]
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

impl From<&str> for RobotDynamicsError {
    #[inline]
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

/// Error type for constraint storage/query operations.
///
/// # Usage recommendation
/// For public-facing application code, prefer using [`CoppError`](crate::diag::CoppError)
/// as the unified error type.
///
/// [`ConstraintError`](crate::diag::ConstraintError) is automatically converted into [`CoppError`](crate::diag::CoppError) via
/// `From<ConstraintError> for CoppError`, so `?` can be used directly when
/// your function returns `Result<_, CoppError>`.
#[derive(Error, Debug)]
pub enum ConstraintError {
    /// Input station sequence is not strictly increasing.
    #[error("`s` must be strictly increasing; first violation at local index {index}.")]
    NonIncreasingS {
        /// Local index of the first non-increasing station.
        index: usize,
    },

    /// Input matrix/vector dimensions are incompatible with expected shape.
    #[error("Input dimensions do not match the expected shape.")]
    NoMatchDimensions,

    /// Input ordering contract is violated.
    #[error("Input order does not satisfy the expected contract.")]
    NoMatchOrder,

    /// Signed upper/lower bounds violate strict feasibility contract.
    #[error("`{bound_name}` needs upper values > 0 and lower values < 0, and no value may be NaN.")]
    InvalidSignedBounds {
        /// Name of the bound array that violated the signed-bound contract.
        bound_name: &'static str,
    },

    /// Requested station interval is outside currently stored constraints range.
    #[error("Requested station interval is out of bounds: idx_s={idx_s}, len={len}.")]
    OutOfSBounds {
        /// Requested starting station index.
        idx_s: usize,
        /// Number of stations currently stored.
        len: usize,
    },

    /// `a` violates positivity / non-negativity preconditions.
    #[error(
        "Input `a` violates positivity requirements (must be nonnegative, and strictly positive where required)."
    )]
    NonPositiveA,

    /// Linearization floor must be strictly positive.
    #[error("Linearization floor must be strictly positive.")]
    NonPositiveLinearizationFloor,

    /// Required path-derivative data is missing in the requested interval.
    #[error(
        "Required derivative data (`q`, `dq`, `ddq`, `dddq`) is not fully available in the requested interval."
    )]
    NoGivenQInfo,

    /// Linearized jerk constraints are unavailable at the requested station.
    #[error(
        "Linearized jerk constraints are unavailable at idx_s={idx_s}; valid range is [{}, {}).",
        valid_range.0,
        valid_range.1
    )]
    LinearJerkNotAvailable {
        /// Requested station index.
        idx_s: usize,
        /// Half-open station range for which linearized jerk data is available.
        valid_range: (usize, usize),
    },

    /// Dynamic-model data has not been provided.
    #[error("Required dynamic-model information is not available.")]
    NoDynamic,

    /// Reference profile is infeasible under current constraints.
    #[error("Reference profile is infeasible under current constraints.")]
    InfeasibleReference,

    /// Requested interval is empty.
    #[error("Requested interval is empty: {start} <= idx_s < {end}.")]
    EmptyInterval {
        /// Start index of the requested interval.
        start: usize,
        /// End index of the requested interval.
        end: usize,
    },

    /// A constraint input matrix or bound contains a disallowed non-finite value (`NaN` or infinity).
    #[error("Non-finite value in `{name}` at row {row}, column {col}: {value}.")]
    NonFiniteValue {
        /// Name of the offending constraint input matrix.
        name: &'static str,
        /// Zero-based row index of the offending value.
        row: usize,
        /// Zero-based column (station) index of the offending value.
        col: usize,
        /// The offending non-finite value.
        value: f64,
    },

    /// Failed to allocate or safely size internal constraint storage.
    #[error("Failed to allocate constraint storage: {message}")]
    AllocationFailed {
        /// Human-readable allocation failure detail.
        message: String,
    },
}

/// Error type for path construction and path evaluation APIs.
///
/// This error is returned by path-related modules such as [`Path`](crate::path::Path),
/// strict spline interpolation, and tolerance-bounded waypoint fitting when
/// input data, parameter ranges, construction budgets, or numerical systems are
/// invalid.
#[derive(Error, Debug)]
pub enum PathError {
    /// Tolerance-bounded waypoint fitting could not produce an audited path.
    ///
    /// This covers an invalid smoothing configuration, exhausted knot or
    /// refinement budgets, numerical factorization failures, parameter
    /// resolution loss, and failure of the final physical-unit interval audit.
    /// The variant means construction returned no unchecked fallback curve.
    ///
    /// The contained text is intended for human diagnostics and may become more
    /// specific over time; programmatic handling should match this enum variant
    /// rather than depend on the exact message.
    #[error("path smoothing failed: {message}")]
    Smoothing {
        /// Human-readable construction-stage diagnostic.
        message: String,
    },
    /// Path dimension is invalid (typically zero).
    #[error("invalid dimension: {dim}")]
    InvalidDimension {
        /// Requested path dimension.
        dim: usize,
    },
    /// Path parameter range is invalid (must satisfy finite `s_min < s_max`).
    #[error("invalid s range: [{s_min}, {s_max}]")]
    InvalidRange {
        /// Lower endpoint of the invalid parameter range.
        s_min: f64,
        /// Upper endpoint of the invalid parameter range.
        s_max: f64,
    },
    /// Spline order is invalid (must be an odd integer in `[3, MAX_SPLINE_ORDER]`).
    #[error(
        "invalid spline order: {order}, expected an odd integer in [3, {max}]",
        max = crate::path::MAX_SPLINE_ORDER
    )]
    InvalidOrder {
        /// Requested spline order.
        order: usize,
    },
    /// Matrix/tensor shapes are incompatible for the requested operation.
    #[error("dimension mismatch")]
    DimensionMismatch,
    /// The path representation cannot provide the requested derivative order.
    #[error("unsupported derivative order: requested {requested}, available {available}")]
    UnsupportedDerivativeOrder {
        /// Requested derivative order.
        requested: usize,
        /// Highest derivative order available from the path representation.
        available: usize,
    },
    /// A user-provided path evaluator returned or threw an error.
    #[error("path evaluator error: {message}")]
    EvaluatorError {
        /// Display-ready evaluator error message.
        message: String,
    },
    /// Waypoint sequence is too short to build a valid path.
    #[error("not enough waypoints: {n}, expected >= 2")]
    NotEnoughWaypoints {
        /// Number of supplied waypoints.
        n: usize,
    },
    /// Query parameter `s` is outside the configured valid interval.
    #[error("s out of range [{s_min}, {s_max}] at index {index}: {value}")]
    OutOfRangeS {
        /// Lower endpoint of the valid parameter range.
        s_min: f64,
        /// Upper endpoint of the valid parameter range.
        s_max: f64,
        /// Index of the out-of-range query value.
        index: usize,
        /// Out-of-range query value.
        value: f64,
    },
    /// Boundary conditions are not supported for the requested spline order.
    #[error("unsupported boundary for order={order}")]
    UnsupportedBoundary {
        /// Requested spline order.
        order: usize,
    },
    /// Internal linear system is singular and cannot be solved robustly.
    #[error("singular linear system")]
    SingularSystem,
    /// Two consecutive waypoints are identical, creating a zero-length segment.
    #[error("waypoints {index} and {} (counted from 0) are identical: remove the duplicate or split the trajectory there with an explicit stop/dwell", index.saturating_add(1))]
    DuplicateWaypoint {
        /// Zero-based column index of the first waypoint in the duplicate pair.
        index: usize,
    },
    /// A waypoint coordinate is NaN or infinite.
    #[error("waypoint {col}, axis {row} (counted from 0) is not finite: {value}")]
    NonFiniteWaypoint {
        /// Zero-based row (axis) index.
        row: usize,
        /// Zero-based column (waypoint) index.
        col: usize,
        /// The offending non-finite value.
        value: f64,
    },
}

/// Force the debug format of ToppError to be the same as the display format, which is more concise and user-friendly.
impl std::fmt::Debug for CoppError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self}")
    }
}

/// Largest memory request, in bytes, that the allocation checks accept (2 GiB).
///
/// Sizes that follow from user input (stations, samples, constraint rows) are
/// checked against this limit before memory is allocated, so a mistyped size
/// returns an error instead of aborting the host process (Python / MATLAB / C++).
/// The limit applies to each check, which covers one buffer or a group of buffers
/// allocated together. It does not bound the total memory of a solve.
///
/// 2 GiB is an empirical value: it is far above ordinary problems and does not
/// depend on the memory of the machine. To change the limit, change only this
/// constant.
pub(crate) const MAX_ALLOC_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Check a memory request of `bytes` bytes against [`MAX_ALLOC_BYTES`]. Pass
/// `None` when computing the size overflowed.
///
/// The error is a message that states the requested size and the limit. Callers
/// wrap it in their own error type.
#[inline]
pub(crate) fn check_alloc_bytes(bytes: Option<usize>) -> Result<(), String> {
    const GIB: f64 = (1024 * 1024 * 1024) as f64;
    let limit_gib = MAX_ALLOC_BYTES as f64 / GIB;
    match bytes {
        Some(bytes) if bytes <= MAX_ALLOC_BYTES => Ok(()),
        Some(bytes) => Err(format!(
            "requested {bytes} bytes ({:.2} GiB) of memory, above the limit of {MAX_ALLOC_BYTES} bytes ({limit_gib:.2} GiB)",
            bytes as f64 / GIB
        )),
        None => Err(format!(
            "requested memory size overflows and is above the limit of {MAX_ALLOC_BYTES} bytes ({limit_gib:.2} GiB)"
        )),
    }
}

/// Return an empty `Vec<T>` with room for `len` elements. A request above
/// [`MAX_ALLOC_BYTES`] or a lack of memory returns a message instead of aborting
/// the process. Callers wrap the message in their own error type.
#[inline]
pub(crate) fn try_reserve_vec<T>(len: usize) -> Result<Vec<T>, String> {
    let elem_size = std::mem::size_of::<T>();
    check_alloc_bytes(len.checked_mul(elem_size))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| {
        format!(
            "not enough memory for the requested {} bytes",
            len * elem_size
        )
    })?;
    Ok(buf)
}

/// Check whether a given s_interval is valid.
#[inline(always)]
pub(crate) fn check_s_interval_valid(
    function_name: &str,
    idx_s_start: usize,
    idx_s_final: usize,
) -> Result<(), CoppError> {
    if idx_s_start
        .checked_add(2)
        .is_none_or(|min_final| idx_s_final < min_final)
    {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!(
                "The final index {idx_s_final} must be at least two positions after the start index {idx_s_start} in Topp2Problem."
            ),
        ))
    } else {
        Ok(())
    }
}

/// Require finite, nonnegative tolerances with at least one value at or above `f64::EPSILON`.
#[inline(always)]
pub(crate) fn check_abs_rel_tol(
    function_name: &str,
    abs_tol_name: &str,
    abs_tol: f64,
    rel_tol_name: &str,
    rel_tol: f64,
) -> Result<(), CoppError> {
    check_options_not_nan_infinite(function_name, abs_tol_name, abs_tol)?;
    check_options_not_nan_infinite(function_name, rel_tol_name, rel_tol)?;
    if abs_tol >= 0.0 && rel_tol >= 0.0 && (abs_tol >= f64::EPSILON || rel_tol >= f64::EPSILON) {
        Ok(())
    } else {
        Err(CoppError::InvalidOptions(
            function_name.into(),
            format!(
                "{abs_tol_name} = {abs_tol} and {rel_tol_name} = {rel_tol} must both be nonnegative, and at least one must be >= {:e}.",
                f64::EPSILON
            ),
        ))
    }
}

#[inline(always)]
pub(crate) fn check_options_not_nan_infinite(
    function_name: &str,
    var_name: &str,
    var_value: f64,
) -> Result<(), CoppError> {
    if var_value.is_nan() {
        Err(CoppError::InvalidOptions(
            function_name.into(),
            format!("{var_name} = {var_value} must not be NaN"),
        ))
    } else if var_value.is_infinite() {
        Err(CoppError::InvalidOptions(
            function_name.into(),
            format!("{var_name} = {var_value} must not be infinite"),
        ))
    } else {
        Ok(())
    }
}

/// Check that a scalar input value is neither NaN nor infinite.
///
/// This is the input-data counterpart of [`check_not_nan_infinite`], which is
/// reserved for option validation and therefore returns [`InvalidOptions`](CoppError::InvalidOptions).
#[inline(always)]
pub(crate) fn check_input_not_nan_infinite(
    function_name: &str,
    var_name: &str,
    var_value: f64,
) -> Result<(), CoppError> {
    if var_value.is_nan() {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!("{var_name} = {var_value} must not be NaN"),
        ))
    } else if var_value.is_infinite() {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!("{var_name} = {var_value} must not be infinite"),
        ))
    } else {
        Ok(())
    }
}

/// Check that every value in an input slice is neither NaN nor infinite.
///
/// The reported variable name includes the first offending local index, which
/// keeps interpolation and solver diagnostics precise without duplicating this
/// scan logic in each module.
#[inline(always)]
pub(crate) fn check_input_slice_not_nan_infinite(
    function_name: &str,
    slice_name: &str,
    values: &[f64],
) -> Result<(), CoppError> {
    if let Some((index, value)) = values.iter().enumerate().find(|(_, value)| value.is_nan()) {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!("`{slice_name}[{index}]` = {value} must not be NaN"),
        ))
    } else if let Some((index, value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| value.is_infinite())
    {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!("`{slice_name}[{index}]` = {value} must not be infinite"),
        ))
    } else {
        Ok(())
    }
}

/// Check that an input slice is strictly increasing.
///
/// This check assumes finiteness has already been verified when NaN-specific
/// diagnostics are needed; otherwise comparisons involving NaN simply fail the
/// ordering contract at the first affected pair.
#[inline(always)]
pub(crate) fn check_input_strictly_increasing(
    function_name: &str,
    slice_name: &str,
    values: &[f64],
) -> Result<(), CoppError> {
    if let Some(index) = values.windows(2).position(|pair| pair[0] >= pair[1]) {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!(
                "`{slice_name}` must be strictly increasing; first violation at local index {index}."
            ),
        ))
    } else {
        Ok(())
    }
}

/// Check that an input scalar is nonnegative.
///
/// This helper first rejects NaN and infinity so downstream numerical code can
/// safely use ordinary comparisons and square roots.
#[inline(always)]
pub(crate) fn check_input_non_negative(
    function_name: &str,
    var_name: &str,
    var_value: f64,
) -> Result<(), CoppError> {
    check_input_not_nan_infinite(function_name, var_name, var_value)?;
    if var_value < 0.0 {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!("{var_name} = {var_value} must be nonnegative"),
        ))
    } else {
        Ok(())
    }
}

/// Check that every value in an input slice is nonnegative.
///
/// The function reports the first offending entry and is intended for data
/// profiles such as sampled `a(s)` that must be valid before interpolation.
#[inline(always)]
pub(crate) fn check_input_slice_non_negative(
    function_name: &str,
    slice_name: &str,
    values: &[f64],
) -> Result<(), CoppError> {
    check_input_slice_not_nan_infinite(function_name, slice_name, values)?;
    if let Some((index, value)) = values.iter().enumerate().find(|(_, value)| **value < 0.0) {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!("`{slice_name}[{index}]` = {value} must be nonnegative"),
        ))
    } else {
        Ok(())
    }
}

/// Check that an input length is at least the required minimum.
///
/// Callers pass display-ready length names such as `` `s.len()` `` so error
/// messages can mirror the notation used in each API contract.
#[inline(always)]
pub(crate) fn check_input_len_at_least(
    function_name: &str,
    len_name: &str,
    len: usize,
    min_len: usize,
) -> Result<(), CoppError> {
    if len < min_len {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!("{len_name} = {len} must be at least {min_len}"),
        ))
    } else {
        Ok(())
    }
}

/// Check that two input lengths are equal.
///
/// This is used for shape contracts where both the actual and reference lengths
/// are useful to report to the caller.
#[inline(always)]
pub(crate) fn check_input_len_equal(
    function_name: &str,
    lhs_name: &str,
    lhs_len: usize,
    rhs_name: &str,
    rhs_len: usize,
) -> Result<(), CoppError> {
    if lhs_len == rhs_len {
        Ok(())
    } else {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!("{lhs_name} = {lhs_len} must equal {rhs_name} = {rhs_len}"),
        ))
    }
}

/// Check that an input slice is not empty.
///
/// This helper is for APIs where an empty user-provided sample grid is
/// ambiguous and should be rejected before interpolation starts.
#[inline(always)]
pub(crate) fn check_input_not_empty(
    function_name: &str,
    slice_name: &str,
    len: usize,
) -> Result<(), CoppError> {
    if len == 0 {
        Err(CoppError::InvalidInput(
            function_name.into(),
            format!("{slice_name} must not be empty"),
        ))
    } else {
        Ok(())
    }
}

/// Check the non-negativity.
#[inline(always)]
pub(crate) fn check_non_negative(
    function_name: &str,
    var_name: &str,
    var_value: f64,
) -> Result<(), CoppError> {
    check_options_not_nan_infinite(function_name, var_name, var_value)?;
    if var_value < 0.0 {
        Err(CoppError::InvalidOptions(
            function_name.into(),
            format!("{var_name} = {var_value} must be strictly non-negative"),
        ))
    } else {
        Ok(())
    }
}

/// Require a finite value at or above `f64::EPSILON`.
#[inline(always)]
pub(crate) fn check_strictly_positive(
    function_name: &str,
    var_name: &str,
    var_value: f64,
) -> Result<(), CoppError> {
    check_options_not_nan_infinite(function_name, var_name, var_value)?;
    if var_value < f64::EPSILON {
        Err(CoppError::InvalidOptions(
            function_name.into(),
            format!("{var_name} = {var_value} must be >= {:e}", f64::EPSILON),
        ))
    } else {
        Ok(())
    }
}

#[inline(always)]
/// Validate the two third-order boundary states `(a, b)`.
///
/// Exact zero selects the root-order branch; it is deliberately not a
/// floating-point closeness test. A strictly positive
/// `a = dot(s)^2`, however small, is a nonzero-parameter-speed state whose adjacent
/// interval is validated separately.
///
/// For an exact zero at the initial station, the one-sided expansion
/// `a(s_start + x) = 2 b_start x + O(x^2)` requires `b_start >= 0`.
/// At the terminal station,
/// `a(s_final - x) = -2 b_final x + O(x^2)` requires `b_final <= 0`.
/// A zero `b` is a stationary endpoint; a strict compatible sign is a
/// finite-time simple zero.
pub(crate) fn check_boundary_state_copp3_valid(
    a_boundary: (f64, f64),
    b_boundary: (f64, f64),
) -> Result<(), CoppError> {
    for (name, value) in [
        ("initial a", a_boundary.0),
        ("terminal a", a_boundary.1),
        ("initial b", b_boundary.0),
        ("terminal b", b_boundary.1),
    ] {
        check_input_not_nan_infinite("copp3", name, value)?;
    }
    if a_boundary.0 < 0.0 {
        return Err(CoppError::InvalidInput(
            "copp3_socp".into(),
            format!("The initial a = {} must be non-negative.", a_boundary.0),
        ));
    }
    if a_boundary.1 < 0.0 {
        return Err(CoppError::InvalidInput(
            "copp3_socp".into(),
            format!("The terminal a = {} must be non-negative.", a_boundary.1),
        ));
    }
    // These are exact root-order branches, not floating-point closeness tests.
    // A strictly positive `a = dot(s)^2`, however small, may have nonzero
    // `b = ddot(s)` while the adjacent continuous interval remains positive.
    // Its interval certificate is responsible for deciding that geometry.
    // Treating every `a < EPSILON` as zero rejects valid scale-dependent
    // boundary states, such as the exact final state of an earlier solve.
    if a_boundary.0 == 0.0 && b_boundary.0 < 0.0 {
        return Err(CoppError::InvalidInput(
            "copp3_socp".into(),
            format!(
                "The initial a = {} is zero, so the initial b = {} must be non-negative.",
                a_boundary.0, b_boundary.0
            ),
        ));
    }
    if a_boundary.1 == 0.0 && b_boundary.1 > 0.0 {
        return Err(CoppError::InvalidInput(
            "copp3_socp".into(),
            format!(
                "The terminal a = {} is zero, so the terminal b = {} must be non-positive.",
                a_boundary.1, b_boundary.1
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_ALLOC_BYTES, check_abs_rel_tol, check_alloc_bytes, check_strictly_positive,
        try_reserve_vec,
    };

    #[test]
    fn option_epsilon_lower_bound_is_inclusive() {
        let single = |x| check_strictly_positive("options", "x", x);
        let pair = |a, b| check_abs_rel_tol("options", "abs", a, "rel", b);
        let eps = f64::EPSILON;
        let below = eps.next_down();
        for x in [eps, eps.next_up()] {
            assert!(single(x).is_ok());
            assert!(pair(x, 0.0).is_ok());
            assert!(pair(0.0, x).is_ok());
            assert!(pair(x, x).is_ok());
        }
        for x in [below, eps / 2.0, 0.0, -eps, f64::NAN, f64::INFINITY] {
            assert!(single(x).is_err());
            assert!(pair(x, x).is_err());
        }
        for x in [-eps, f64::NAN, f64::INFINITY] {
            assert!(pair(x, eps).is_err());
            assert!(pair(eps, x).is_err());
        }
    }

    #[test]
    fn allocation_errors_state_the_requested_size_and_the_limit() {
        assert!(check_alloc_bytes(Some(0)).is_ok());
        assert!(check_alloc_bytes(Some(MAX_ALLOC_BYTES)).is_ok());

        let limit = format!("limit of {MAX_ALLOC_BYTES} bytes");
        let above = MAX_ALLOC_BYTES + 1;
        let message = check_alloc_bytes(Some(above)).unwrap_err();
        assert!(message.contains(&format!("requested {above} bytes")));
        assert!(message.contains(&limit));

        let message = check_alloc_bytes(None).unwrap_err();
        assert!(message.contains("overflows"));
        assert!(message.contains(&limit));

        assert!(try_reserve_vec::<f64>(16).unwrap().capacity() >= 16);
        assert!(try_reserve_vec::<f64>(MAX_ALLOC_BYTES / 8 + 1).is_err());
        assert!(try_reserve_vec::<f64>(usize::MAX).is_err());
    }
}
