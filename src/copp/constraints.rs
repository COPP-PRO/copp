//! Low-level constraint interface: a station-indexed constraint container shared by
//! all TOPP/COPP solvers.
//!
//! # Method identity
//! This module provides the low-level constraint interface: a circular-buffer based
//! constraint container shared by:
//! - **TOPP2 / COPP2** (first-order + second-order constraints),
//! - **TOPP3 / COPP3** (plus nonlinear / linearized third-order constraints).
//!
//! # Data model
//! | Mathematical definition | Discrete state at station $s_k$ | Code symbol at `s[k]` |
//! |---|---|---|
//! | $a(s) = \dot{s}^2$ | $a_k = \dot{s}_k^2$ | `a[k]` |
//! | $b(s) = \ddot{s} = \frac{1}{2}\frac{\mathrm{d}a}{\mathrm{d}s}$ | $b_k = \ddot{s}_k$ | `b[k]` |
//! | $c(s) = \frac{\dddot{s}}{\dot{s}} = \frac{\mathrm{d}b}{\mathrm{d}s}$ | $c_k = \frac{\dddot{s}_k}{\dot{s}_k}$ | `c[k]` |
//!
//! # Constraint families
//! - first-order rows: $a(s) \le a\_{\text{max}}(s)$;
//! - second-order rows: $f\_a(s) a(s) + f\_b(s) b(s) \le f\_{\text{max}}(s)$;
//! - third-order rows: $\sqrt{a(s)}(g\_a(s) a(s) + g\_b(s) b(s) + g\_c(s) c(s) + g\_d(s)) \le g\_{\text{max}}(s)$;
//! - linearized third-order rows: $h\_a(s) a(s) + h\_b(s) b(s) + h\_c(s) c(s) \le h\_{\text{max}}(s)$.
//!
//! For most users, prefer [`LimitSet`](crate::robot::LimitSet) as the entry point: it expresses
//! these rows through limits with physical meaning, for example the velocity, acceleration, and
//! jerk limits of [`KinematicLimits`](crate::robot::KinematicLimits) and the joint torque
//! limits of [`TorqueLimits`](crate::robot::TorqueLimits).
//! [`PathInstance::generate_constraints`](crate::robot::PathInstance::generate_constraints)
//! turns them into rows on the stations of a path, and [`Constraints::add_limits`] adds such
//! rows to existing constraints.
//! Direct manipulation of [`Constraints`](crate::constraints::Constraints) is recommended for
//! advanced users who need maximum flexibility and custom low-level constraint composition.
//!
//! # API layering
//! - Public safe getters `get_*` (e.g. [`get_s`](Constraints::get_s), [`get_acc_constraints`](Constraints::get_acc_constraints), [`get_jerk_constraints`](Constraints::get_jerk_constraints))
//!   return `Result<_, `[`ConstraintError`](crate::diag::ConstraintError)`>` with explicit bounds contract.
//! - Internal fast getters `*_unchecked` are `pub(crate)` and require caller-side precondition guarantees.
//!
//! # Contract summary
//! - Public APIs validate station range before indexing.
//! - Internal unchecked APIs are for hot paths and guarded by debug assertions.
//! - The container never stores solver state. Linearized third-order rows are
//!   computed and owned by the problem built with
//!   [`build_with_linearization(Topp3)`](crate::solver::topp3_socp::Topp3ProblemBuilder::build_with_linearization) or
//!   [`build_with_linearization(Copp3)`](crate::solver::copp3_socp::Copp3ProblemBuilder::build_with_linearization).
//! - For robust solver behavior, keep zero-state `a=b=c=0` strictly feasible at every station.
//!   In practice this means every active scalar RHS must stay strictly positive:
//!   `amax > 0`, `acc_max > 0`, and `jerk_max > 0` (after sign normalization).

use crate::copp::copp2::stable::basic::a_to_b_topp2;
use crate::diag::{
    ConstraintError, CoppError, MAX_ALLOC_BYTES, check_alloc_bytes, try_reserve_vec,
};
use crate::math::float::FloatMulAdd;
use itertools::{Itertools, izip};
use nalgebra::{Const, DMatrix, DMatrixView, Dyn, Matrix, RowDVector, ViewStorage};
use std::cmp::{max, min};
use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Included, Unbounded};

/// Small numerical threshold used by feasibility and bound computations.
///
/// The value is intentionally conservative and only serves as a tolerance
/// around near-zero comparisons (for example, branch decisions on inequality
/// coefficients). It is **not** a global optimization tolerance.
#[cfg(test)]
const EPSILON_NUMERIC: f64 = 1E-10;

/// Default tolerance of the path-regularity check run by the problem builders,
/// see [`PathInstance::check_path_regularity`](crate::robot::PathInstance::check_path_regularity).
/// It admits the rest boundary layer of coarse spline grids and flags paths
/// turning by more than about one radian per station.
pub const DEFAULT_PATH_REGULARITY_TOL: f64 = 0.2;

/// Validate that allocating `num_matrices` dense `nrows x ncols` buffers of
/// `elem_size`-byte elements stays within
/// [`MAX_ALLOC_BYTES`](crate::diag::MAX_ALLOC_BYTES) without integer overflow.
/// Returns `nrows * ncols` on success.
#[inline]
pub(crate) fn check_matrix_family_budget(
    num_matrices: usize,
    nrows: usize,
    ncols: usize,
    elem_size: usize,
    caller: &'static str,
) -> Result<usize, CoppError> {
    let total_bytes = nrows
        .checked_mul(ncols)
        .and_then(|elems| elems.checked_mul(elem_size))
        .and_then(|per_mat| per_mat.checked_mul(num_matrices));
    check_alloc_bytes(total_bytes)
        .map_err(|reason| CoppError::InvalidInput(caller.into(), reason))?;
    // The check above rejects an overflow of this product.
    Ok(nrows * ncols)
}

/// Fallibly allocate a `Vec<T>` of length `len` initialized to `elem`, bounded
/// by [`MAX_ALLOC_BYTES`](crate::diag::MAX_ALLOC_BYTES) and using
/// `Vec::try_reserve_exact` so out-of-memory requests return
/// [`CoppError::InvalidInput`] instead of aborting the process.
#[inline]
pub(crate) fn try_alloc_vec_elem<T: Clone>(
    len: usize,
    elem: T,
    caller: &'static str,
) -> Result<Vec<T>, CoppError> {
    let mut buf =
        try_reserve_vec(len).map_err(|reason| CoppError::InvalidInput(caller.into(), reason))?;
    buf.resize(len, elem);
    Ok(buf)
}

/// Fallibly allocate an `nrows x ncols` [`DMatrix<T>`] filled with `elem`.
#[inline]
pub(crate) fn try_alloc_dmatrix_elem<T: Clone + nalgebra::Scalar>(
    nrows: usize,
    ncols: usize,
    elem: T,
    caller: &'static str,
) -> Result<DMatrix<T>, CoppError> {
    let len = check_matrix_family_budget(1, nrows, ncols, std::mem::size_of::<T>(), caller)?;
    let buf = try_alloc_vec_elem(len, elem, caller)?;
    Ok(DMatrix::from_vec(nrows, ncols, buf))
}

/// Fallibly allocate a zero-initialized `nrows x ncols` [`DMatrix<f64>`].
#[inline]
pub(crate) fn try_alloc_dmatrix_zeros(
    nrows: usize,
    ncols: usize,
    caller: &'static str,
) -> Result<DMatrix<f64>, CoppError> {
    try_alloc_dmatrix_elem(nrows, ncols, 0.0, caller)
}

/// Low-level constraint interface: the constraint storage and query object used by
/// TOPP/COPP solvers.
///
/// # Mathematical symbols (with code mapping)
/// For each path station $s_k$:
/// - $a_k = \dot{s}_k^2$ (squared parameter speed), mapped to code symbol `a[k]`.
/// - $b_k = \ddot{s}_k = \frac{1}{2}\frac{\mathrm{d}a}{\mathrm{d}s}(s_k)$ (path acceleration), mapped to `b[k]`.
/// - $c_k = \frac{\dddot{s}_k}{\dot{s}_k} = \frac{\mathrm{d}b}{\mathrm{d}s}(s_k)$ (normalized jerk term), mapped to `c[k]`.
///
/// # Constraint families
/// - First-order: `0 <= a[k] <= amax[k]`
/// - Second-order: `acc_a[k]*a[k] + acc_b[k]*b[k] <= acc_max[k]`
/// - Third-order (nonlinear):
///   `sqrt(a[k])*(jerk_a[k]*a[k] + jerk_b[k]*b[k] + jerk_c[k]*c[k] + jerk_d[k]) <= jerk_max[k]`
/// - Third-order (linearized, computed and owned by TOPP3/COPP3 problems):
///   `jerk_a_linear[k]*a[k] + jerk_b[k]*b[k] + jerk_c[k]*c[k] <= jerk_max_linear[k]`
///
/// # Storage model
/// All station-wise arrays are stored as circular column-major matrices. Logical
/// station index range is `[idx_s, idx_s + len)`, and logical column `i` maps to
/// physical column `(head_col + i) % capacity_col`.
///
/// # API contract
/// - `get_*` methods are safe public accessors and return
///   `Result<_, `[`ConstraintError`](crate::diag::ConstraintError)`>`.
/// - `*_unchecked` methods are internal fast-path helpers. Callers must satisfy
///   preconditions; debug builds assert them.
///
/// # Example
/// The example below constructs low-level constraints directly, without going
/// through [`Robot`](crate::robot::Robot).
///
/// ```rust
/// # fn main() -> Result<(), copp::diag::CoppError> {
/// use copp::constraints::Constraints;
/// use nalgebra::DMatrix;
///
/// let mut constraints = Constraints::with_capacity(8)?;
///
/// let s = [0.0, 0.5, 1.0];
/// constraints.with_s(s.as_slice())?;
///
/// let amax = [1.0, 0.8, 1.0];
/// constraints.with_constraint_1order(amax.as_slice(), 0)?;
///
/// let acc_a = DMatrix::from_row_slice(2, 3, &[
///     0.0, 0.0, 0.0,
///     0.0, 0.0, 0.0,
/// ]);
/// let acc_b = DMatrix::from_row_slice(2, 3, &[
///     1.0, 1.0, 1.0,
///     -1.0, -1.0, -1.0,
/// ]);
/// let acc_max = DMatrix::from_row_slice(2, 3, &[
///     2.0, 2.0, 2.0,
///     2.0, 2.0, 2.0,
/// ]);
///
/// constraints.with_constraint_2order(
///     &acc_a.as_view(),
///     &acc_b.as_view(),
///     &acc_max.as_view(),
///     0,
///     false,
/// )?;
///
/// assert_eq!(constraints.len(), 3);
/// assert_eq!(constraints.get_s(1)?, 0.5);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Constraints {
    /// Allocated circular-buffer capacity in **columns**.
    pub(crate) capacity_col: usize,
    /// Path station grid values (`1 x capacity_col`).
    s: DMatrix<f64>,
    /// First-order upper bound `amax` (`1 x capacity_col`).
    amax: DMatrix<f64>,
    /// Second-order coefficient `acc_a`.
    acc_a: DMatrix<f64>,
    /// Second-order coefficient `acc_b`.
    acc_b: DMatrix<f64>,
    /// Second-order right-hand side bound.
    acc_max: DMatrix<f64>,
    /// Nonlinear third-order coefficient for `a`.
    jerk_a: DMatrix<f64>,
    /// Nonlinear third-order coefficient for `b`.
    jerk_b: DMatrix<f64>,
    /// Nonlinear third-order coefficient for `c`.
    jerk_c: DMatrix<f64>,
    /// Nonlinear third-order constant term.
    jerk_d: DMatrix<f64>,
    /// Nonlinear third-order right-hand side bound.
    jerk_max: DMatrix<f64>,
    /// Piecewise-constant valid row counts for second-order constraints.
    valid_rows_acc: ValidRows,
    /// Piecewise-constant valid row counts for third-order constraints.
    valid_rows_jerk: ValidRows,
    /// Physical column in circular buffer that corresponds to logical offset `0`.
    head_col: usize,
    /// Number of valid logical columns currently stored.
    len: usize,
    /// Global station id of the first logical column ([`head_col`](Self::head_col)).
    idx_s: usize,
}

/// Piecewise-constant row-validity map.
///
/// - Key (`usize`): right boundary `idx_s_right` (exclusive upper station id).
/// - Value: `(idx_s_left, n_rows)` meaning stations in
///   `[idx_s_left, idx_s_right)` have exactly `n_rows` valid rows.
///
/// The map is maintained as a contiguous partition without overlaps.
type ValidRows = BTreeMap<usize, (usize, usize)>;

/// Borrowed 2D matrix view type accepted by constraint-ingestion APIs.
///
/// Internally this is a dynamic nalgebra matrix view with column stride support,
/// allowing callers to pass slices, vectors, matrix columns, or full views
/// without allocation.
pub type InputMatrix<'a> = Matrix<f64, Dyn, Dyn, ViewStorage<'a, f64, Dyn, Dyn, Const<1>, Dyn>>;

/// Conversion helper trait for 1D-like first-order inputs.
///
/// This trait normalizes different containers into a `1 x N` [`InputMatrix`](crate::constraints::InputMatrix) view.
/// It is used by APIs such as [`with_s()`](Constraints::with_s) and [`with_constraint_1order()`](Constraints::with_constraint_1order).
pub trait AsInputMatrix1D {
    /// Borrow input data as a `1 x N` matrix view.
    fn as_input_matrix(&self) -> InputMatrix<'_>;
}

impl AsInputMatrix1D for [f64] {
    fn as_input_matrix(&self) -> InputMatrix<'_> {
        DMatrixView::from_slice(self, 1, self.len())
    }
}

impl AsInputMatrix1D for Vec<f64> {
    fn as_input_matrix(&self) -> InputMatrix<'_> {
        DMatrixView::from_slice(self, 1, self.len())
    }
}

impl AsInputMatrix1D for InputMatrix<'_> {
    fn as_input_matrix(&self) -> InputMatrix<'_> {
        *self
    }
}

/// Linearization point of one third-order row at one station.
///
/// See [`Constraints::linearize_constraint_3order_adaptive`] for the derivation.
/// `None` asks the caller to keep the uniform anchor: a non-finite [`jerk_max`](Constraints::jerk_max) is
/// dropped downstream anyway, and a non-finite `amax` would let the anchor run to
/// infinity, which collapses the row to `value <= -jerk_d`.
#[inline]
fn adaptive_anchor_3order(
    row: (f64, f64, f64, f64, f64),
    state: (f64, f64, f64),
    amax: f64,
) -> Option<f64> {
    let (jerk_a, jerk_b, jerk_c, jerk_d, jerk_max) = row;
    let (a_lin, b_lin, c_lin) = state;
    if !jerk_max.is_finite() || !amax.is_finite() {
        return None;
    }
    let value = jerk_c.madd(c_lin, jerk_b.madd(b_lin, jerk_a * a_lin)) + jerk_d;
    if value <= 0.0 {
        // Slack at the reference state whatever `a` is, and it stays slack for
        // every anchor at or above `a_lin`.  Anchoring high is what removes the
        // `a <= 3 * a_lin` cap this row would otherwise contribute.
        return Some(amax);
    }
    // `a_active` is the `a` at which the row becomes active with `(b, c)` frozen,
    // so `a_lin <= a_active` is exactly "the reference state satisfies the
    // nonlinear row".  Anchors keeping that property form an interval spanned by
    // the two, and the geometric mean sits inside it.
    let a_active_sqrt = jerk_max / value;
    let a_active = a_active_sqrt * a_active_sqrt;
    if a_lin <= 0.0 {
        // The geometric mean degenerates to zero; `a_active` stays admissible
        // because the reference state then satisfies the row for every anchor up
        // to `2.25 * a_active`.
        return Some(a_active.min(amax));
    }
    Some((a_lin.sqrt() * a_active_sqrt).min(amax))
}

impl Default for Constraints {
    fn default() -> Self {
        Self::new()
    }
}

impl Constraints {
    /// Default number of constraint stations preallocated for a new container.
    pub const DEFAULT_CAPACITY: usize = 1000;

    /// Construct a new container with default column capacity.
    ///
    /// # Notes
    /// Equivalent to [`with_capacity(DEFAULT_CAPACITY)`](Self::with_capacity),
    /// except that it panics if this small allocation runs out of memory.
    pub fn new() -> Self {
        Self::with_capacity(Self::DEFAULT_CAPACITY)
            .expect("not enough memory for the default constraint storage")
    }

    /// Construct a new container with explicit column capacity.
    ///
    /// # Parameters
    /// - `capacity_col`: initial number of allocated columns (stations). The
    ///   container grows as needed when stations are added.
    ///
    /// # Initialization policy
    /// - Bound matrices are initialized to neutral values (`infinity` where applicable).
    /// - Valid-row maps start empty and are progressively populated by [`with_s()`](Self::with_s).
    /// - Rows are allocated when constraints are added, so the container does not
    ///   need the number of joints.
    ///
    /// # Errors
    /// Returns an error when the memory for `capacity_col` columns exceeds the
    /// allocation limit, which the error states, or cannot be reserved.
    pub fn with_capacity(capacity_col: usize) -> Result<Self, CoppError> {
        const CALLER: &str = "Constraints::with_capacity";
        // Rows allocated up front: `s` and `amax`.  Constraint rows grow on demand.
        check_matrix_family_budget(1, 2, capacity_col, std::mem::size_of::<f64>(), CALLER)?;
        Ok(Constraints {
            capacity_col,
            s: try_alloc_dmatrix_zeros(1, capacity_col, CALLER)?,
            amax: try_alloc_dmatrix_elem(1, capacity_col, f64::INFINITY, CALLER)?,
            acc_a: try_alloc_dmatrix_zeros(0, capacity_col, CALLER)?,
            acc_b: try_alloc_dmatrix_zeros(0, capacity_col, CALLER)?,
            acc_max: try_alloc_dmatrix_elem(0, capacity_col, f64::INFINITY, CALLER)?,
            jerk_a: try_alloc_dmatrix_zeros(0, capacity_col, CALLER)?,
            jerk_b: try_alloc_dmatrix_zeros(0, capacity_col, CALLER)?,
            jerk_c: try_alloc_dmatrix_zeros(0, capacity_col, CALLER)?,
            jerk_d: try_alloc_dmatrix_zeros(0, capacity_col, CALLER)?,
            jerk_max: try_alloc_dmatrix_elem(0, capacity_col, f64::INFINITY, CALLER)?,
            valid_rows_acc: BTreeMap::new(),
            valid_rows_jerk: BTreeMap::new(),
            head_col: 0,
            len: 0,
            idx_s: 0,
        })
    }

    /// Calculate the physical column index for a logical circular-buffer offset.
    /// Private invariant: `head_col < capacity_col` and `col <= capacity_col`.
    /// Empty public operations return before indexing; nonempty append grows first.
    #[inline(always)]
    fn idx(&self, col: usize) -> usize {
        debug_assert!(self.head_col < self.capacity_col && col <= self.capacity_col);
        let tail = self.capacity_col - self.head_col;
        if col >= tail {
            col - tail
        } else {
            self.head_col + col
        }
    }

    /// Current number of logical stations stored in the buffer.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Allocated circular-buffer capacity in columns.
    #[cfg(any(test, feature = "cpp"))]
    #[inline(always)]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity_col
    }

    /// Whether no logical stations are currently stored.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get the column index in the circular buffer for a given `idx_s` in the original path.
    ///
    /// # Preconditions
    /// Caller must guarantee `idx_s` is within `[self.idx_s, self.idx_s + self.len)`.
    #[inline(always)]
    pub(crate) fn col_at_idx_s_unchecked(&self, idx_s: usize) -> usize {
        debug_assert!(
            self.check_s_in_bounds(idx_s, 1).is_ok(),
            "col_at_idx_s_unchecked called with out-of-bounds idx_s={idx_s}"
        );
        self.idx(idx_s - self.idx_s)
    }

    /// Get the path s value at index `idx_s` without bounds checking.
    ///
    /// # Preconditions
    /// Caller must guarantee `idx_s` is within `[self.idx_s, self.idx_s + self.len)`.
    #[inline(always)]
    pub(crate) fn s_unchecked(&self, idx_s: usize) -> f64 {
        debug_assert!(
            self.check_s_in_bounds(idx_s, 1).is_ok(),
            "s_unchecked called with out-of-bounds idx_s={idx_s}"
        );
        self.s[(0, self.col_at_idx_s_unchecked(idx_s))]
    }

    /// Get station value `s[idx_s]` with bounds validation.
    ///
    /// # Errors
    /// Returns [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if `idx_s` is outside
    /// `[idx_s_start(), idx_s_end())`.
    #[inline(always)]
    pub fn get_s(&self, idx_s: usize) -> Result<f64, ConstraintError> {
        self.check_s_in_bounds(idx_s, 1)?;
        Ok(self.s_unchecked(idx_s))
    }

    /// Number of rows currently allocated for first-order constraints, normally `1`.
    #[inline(always)]
    pub fn amax_rows(&self) -> usize {
        self.amax.nrows()
    }

    /// Number of rows currently allocated for second-order constraints.
    #[inline(always)]
    pub fn acc_rows(&self) -> usize {
        self.acc_a.nrows()
    }

    /// Number of rows currently allocated for third-order constraints.
    #[inline(always)]
    pub fn jerk_rows(&self) -> usize {
        self.jerk_a.nrows()
    }

    /// Export station values in half-open interval `[idx_s_from, idx_s_to)`.
    ///
    /// # Parameters
    /// - `idx_s_from`: global start station id (inclusive).
    /// - `idx_s_to`: global end station id (exclusive).
    ///
    /// # Returns
    /// A contiguous vector of station values with length `idx_s_to - idx_s_from`.
    ///
    /// # Errors
    /// - [`ConstraintError::EmptyInterval`](crate::diag::ConstraintError::EmptyInterval) when `idx_s_from >= idx_s_to`.
    /// - [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if the interval is outside stored data.
    pub fn s_vec(&self, idx_s_from: usize, idx_s_to: usize) -> Result<Vec<f64>, ConstraintError> {
        if idx_s_from >= idx_s_to {
            return Err(ConstraintError::EmptyInterval {
                start: idx_s_from,
                end: idx_s_to,
            });
        }
        self.check_s_in_bounds(idx_s_from, idx_s_to - idx_s_from)?;
        let s_raw_slice = self.s.as_slice();
        let start_idx = self.idx(idx_s_from - self.idx_s);
        let ncols_mat = self.s.ncols();
        let ncols_data = idx_s_to - idx_s_from;
        let mut result = Vec::new();
        result
            .try_reserve_exact(ncols_data)
            .map_err(|_| ConstraintError::AllocationFailed {
                message: format!("failed to allocate s_vec of length {ncols_data}"),
            })?;
        result.resize(ncols_data, 0.0);
        let func = |start_idx_: usize, ncols_: usize, offset: usize| {
            result[offset..(offset + ncols_)]
                .copy_from_slice(&s_raw_slice[start_idx_..(start_idx_ + ncols_)]);
        };
        Self::circular_process(ncols_mat, start_idx, ncols_data, func);
        Ok(result)
    }

    /// Export first-order upper bounds in `[idx_s_from, idx_s_to)`.
    ///
    /// Semantics and error behavior are identical to [`s_vec()`](Self::s_vec).
    pub fn amax_vec(
        &self,
        idx_s_from: usize,
        idx_s_to: usize,
    ) -> Result<Vec<f64>, ConstraintError> {
        if idx_s_from >= idx_s_to {
            return Err(ConstraintError::EmptyInterval {
                start: idx_s_from,
                end: idx_s_to,
            });
        }
        self.check_s_in_bounds(idx_s_from, idx_s_to - idx_s_from)?;
        let amax_raw_slice = self.amax.as_slice();
        let start_idx = self.idx(idx_s_from - self.idx_s);
        let ncols_mat = self.amax.ncols();
        let ncols_data = idx_s_to - idx_s_from;
        let mut result = Vec::new();
        result
            .try_reserve_exact(ncols_data)
            .map_err(|_| ConstraintError::AllocationFailed {
                message: format!("failed to allocate amax_vec of length {ncols_data}"),
            })?;
        result.resize(ncols_data, 0.0);
        let func = |start_idx_: usize, ncols_: usize, offset: usize| {
            result[offset..(offset + ncols_)]
                .copy_from_slice(&amax_raw_slice[start_idx_..(start_idx_ + ncols_)]);
        };
        Self::circular_process(ncols_mat, start_idx, ncols_data, func);
        Ok(result)
    }

    /// Get the amax value at index `idx_s` without bounds checking.
    ///
    /// # Preconditions
    /// Caller must guarantee `idx_s` is within `[self.idx_s, self.idx_s + self.len)`.
    #[inline(always)]
    pub(crate) fn amax_unchecked(&self, idx_s: usize) -> f64 {
        debug_assert!(
            self.check_s_in_bounds(idx_s, 1).is_ok(),
            "amax_unchecked called with out-of-bounds idx_s={idx_s}"
        );
        self.amax[(0, self.idx(idx_s - self.idx_s))]
    }

    // First-order bound at `idx_s`, read from `amax_override = (idx_s_start, values)`
    // where the working copy covers the station and from the stored rows elsewhere.
    #[inline(always)]
    pub(crate) fn amax_with_override_unchecked(
        &self,
        amax_override: Option<(usize, &[f64])>,
        idx_s: usize,
    ) -> f64 {
        if let Some((idx_s_start, values)) = amax_override
            && let Some(&value) = idx_s.checked_sub(idx_s_start).and_then(|k| values.get(k))
        {
            return value;
        }
        self.amax_unchecked(idx_s)
    }

    /// Get first-order upper bound `amax[idx_s]` with bounds validation.
    ///
    /// # Errors
    /// Returns [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if `idx_s` is invalid.
    #[inline(always)]
    pub fn get_amax(&self, idx_s: usize) -> Result<f64, ConstraintError> {
        self.check_s_in_bounds(idx_s, 1)?;
        Ok(self.amax_unchecked(idx_s))
    }

    /// Global start station id (inclusive) of current logical window.
    #[inline(always)]
    pub fn idx_s_start(&self) -> usize {
        self.idx_s
    }

    /// Global end station id (exclusive) of current logical window.
    #[inline(always)]
    pub fn idx_s_end(&self) -> usize {
        self.idx_s + self.len
    }

    /// Count rows using the first exclusive right boundary after `idx_s`.
    /// A single entry needs only that right-boundary comparison. Deliberately
    /// do not inspect the stored left endpoint: the general lookup does not.
    #[inline]
    fn valid_row_count_at(valid_rows: &ValidRows, idx_s: usize) -> usize {
        if valid_rows.len() == 1 {
            match valid_rows.first_key_value() {
                Some((&right, &(_, rows))) if idx_s < right => rows,
                _ => 0,
            }
        } else {
            let (_, &(_, rows)) = valid_rows
                .range((Excluded(idx_s), Unbounded))
                .next()
                .unwrap_or((&0, &(0, 0)));
            rows
        }
    }

    /// Get the second-order constraints at index `idx_s` without bounds checking.
    ///
    /// # Preconditions
    /// Caller must guarantee `idx_s` is within `[self.idx_s, self.idx_s + self.len)`.
    pub(crate) fn acc_constraints_unchecked(
        &self,
        idx_s: usize,
    ) -> (InputMatrix<'_>, InputMatrix<'_>, InputMatrix<'_>) {
        debug_assert!(
            self.check_s_in_bounds(idx_s, 1).is_ok(),
            "acc_constraints_unchecked called with out-of-bounds idx_s={idx_s}"
        );
        // Find the valid_rows for idx_s
        let valid_rows = Self::valid_row_count_at(&self.valid_rows_acc, idx_s);
        // Return the constraints
        let idx = self.idx(idx_s - self.idx_s);
        (
            self.acc_a.view((0, idx), (valid_rows, 1)),
            self.acc_b.view((0, idx), (valid_rows, 1)),
            self.acc_max.view((0, idx), (valid_rows, 1)),
        )
    }

    /// Get second-order row views at station `idx_s`.
    ///
    /// # Returns
    /// `(acc_a_col, acc_b_col, acc_max_col)` where each matrix is a `valid_rows x 1`
    /// view into internal storage.
    ///
    /// # Errors
    /// Returns [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if `idx_s` is invalid.
    pub fn get_acc_constraints(
        &self,
        idx_s: usize,
    ) -> Result<(InputMatrix<'_>, InputMatrix<'_>, InputMatrix<'_>), ConstraintError> {
        self.check_s_in_bounds(idx_s, 1)?;
        Ok(self.acc_constraints_unchecked(idx_s))
    }

    /// Get the third-order constraints at index `idx_s` without bounds checking.
    ///
    /// # Preconditions
    /// Caller must guarantee `idx_s` is within `[self.idx_s, self.idx_s + self.len)`.
    pub(crate) fn jerk_constraints_unchecked(
        &self,
        idx_s: usize,
    ) -> (
        InputMatrix<'_>,
        InputMatrix<'_>,
        InputMatrix<'_>,
        InputMatrix<'_>,
        InputMatrix<'_>,
    ) {
        debug_assert!(
            self.check_s_in_bounds(idx_s, 1).is_ok(),
            "jerk_constraints_unchecked called with out-of-bounds idx_s={idx_s}"
        );
        // Find the valid_rows for idx_s
        let valid_rows = Self::valid_row_count_at(&self.valid_rows_jerk, idx_s);
        // Return the constraints
        let idx = self.idx(idx_s - self.idx_s);
        (
            self.jerk_a.view((0, idx), (valid_rows, 1)),
            self.jerk_b.view((0, idx), (valid_rows, 1)),
            self.jerk_c.view((0, idx), (valid_rows, 1)),
            self.jerk_d.view((0, idx), (valid_rows, 1)),
            self.jerk_max.view((0, idx), (valid_rows, 1)),
        )
    }

    /// Get nonlinear third-order row views at station `idx_s`.
    ///
    /// # Returns
    /// `(jerk_a, jerk_b, jerk_c, jerk_d, jerk_max)`, each a `valid_rows x 1` view.
    ///
    /// # Errors
    /// Returns [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if `idx_s` is invalid.
    pub fn get_jerk_constraints(
        &self,
        idx_s: usize,
    ) -> Result<
        (
            InputMatrix<'_>,
            InputMatrix<'_>,
            InputMatrix<'_>,
            InputMatrix<'_>,
            InputMatrix<'_>,
        ),
        ConstraintError,
    > {
        self.check_s_in_bounds(idx_s, 1)?;
        Ok(self.jerk_constraints_unchecked(idx_s))
    }

    /// Fallibly allocate a `nrows x ncols` `DMatrix<f64>` filled with `default_val`,
    /// mapping capacity overflow or OOM into `ConstraintError::AllocationFailed`.
    fn try_alloc_constraint_matrix(
        nrows: usize,
        ncols: usize,
        default_val: f64,
        caller: &'static str,
    ) -> Result<DMatrix<f64>, ConstraintError> {
        try_alloc_dmatrix_elem(nrows, ncols, default_val, caller).map_err(|err| {
            ConstraintError::AllocationFailed {
                message: err.to_string(),
            }
        })
    }

    fn prepare_grown_matrix(
        mat: &DMatrix<f64>,
        new_nrows: usize,
        default_val: f64,
        caller: &'static str,
    ) -> Result<Option<DMatrix<f64>>, ConstraintError> {
        if new_nrows <= mat.nrows() {
            return Ok(None);
        }
        let mut grown =
            Self::try_alloc_constraint_matrix(new_nrows, mat.ncols(), default_val, caller)?;
        if mat.nrows() > 0 && mat.ncols() > 0 {
            grown
                .view_mut((0, 0), (mat.nrows(), mat.ncols()))
                .copy_from(mat);
        }
        Ok(Some(grown))
    }

    fn max_rows_after_add(
        valid_rows: &ValidRows,
        idx_from: usize,
        idx_to: usize,
        add_rows: usize,
    ) -> Result<usize, ConstraintError> {
        let mut max_existing = 0_usize;
        for (&idx_right, &(idx_left, n_rows)) in valid_rows.range((Excluded(idx_from), Unbounded)) {
            if idx_left >= idx_to {
                break;
            }
            if idx_right > idx_from {
                max_existing = max_existing.max(n_rows);
            }
        }
        max_existing
            .checked_add(add_rows)
            .ok_or_else(|| ConstraintError::AllocationFailed {
                message: "Constraints row count overflow".into(),
            })
    }

    fn total_matrix_rows(&self, caller: &'static str) -> Result<usize, ConstraintError> {
        [
            self.s.nrows(),
            self.amax.nrows(),
            self.acc_a.nrows(),
            self.acc_b.nrows(),
            self.acc_max.nrows(),
            self.jerk_a.nrows(),
            self.jerk_b.nrows(),
            self.jerk_c.nrows(),
            self.jerk_d.nrows(),
            self.jerk_max.nrows(),
        ]
        .into_iter()
        .try_fold(0_usize, |acc, r| acc.checked_add(r))
        .ok_or_else(|| ConstraintError::AllocationFailed {
            message: format!("{caller} row count overflow"),
        })
    }

    // Check the memory of all matrices together before they grow by `extra_rows`
    // rows in total.
    fn check_row_growth_budget(
        &self,
        extra_rows: usize,
        caller: &'static str,
    ) -> Result<(), ConstraintError> {
        if extra_rows == 0 {
            return Ok(());
        }
        let new_total_rows = self
            .total_matrix_rows(caller)?
            .checked_add(extra_rows)
            .ok_or_else(|| ConstraintError::AllocationFailed {
                message: format!("{caller} row count overflow"),
            })?;
        check_matrix_family_budget(
            1,
            new_total_rows,
            self.capacity_col,
            std::mem::size_of::<f64>(),
            caller,
        )
        .map(|_| ())
        .map_err(|err| ConstraintError::AllocationFailed {
            message: err.to_string(),
        })
    }

    /// Expand all internal circular buffers to at least `new_capacity` columns.
    /// On failure, no buffer is changed.
    ///
    /// - Does nothing if `new_capacity <= capacity_col`.
    /// - Otherwise grows to at least `new_capacity`, doubling (+1) when the
    ///   workspace budget allows, re-aligns ring contents to logical index `0`,
    ///   and resets `head_col = 0`.
    pub(crate) fn try_expand_capacity(
        &mut self,
        new_capacity: usize,
    ) -> Result<(), ConstraintError> {
        if new_capacity <= self.capacity_col {
            return Ok(());
        }
        let grown = self
            .capacity_col
            .checked_mul(2)
            .and_then(|c| c.checked_add(1))
            .ok_or_else(|| ConstraintError::AllocationFailed {
                message: "Constraints::with_s column capacity overflow".into(),
            })?;
        let id_from = self.head_col;
        let len_copy = min(self.len, self.capacity_col - self.head_col);
        let len_self = self.len;

        let total_rows = self.total_matrix_rows("Constraints::with_s")?;
        // Spare capacity is optional. Keep the full budget check on the
        // requested length even when doubling the workspace would exceed it.
        let max_cols = MAX_ALLOC_BYTES / std::mem::size_of::<f64>() / total_rows;
        let new_capacity = max(new_capacity, grown.min(max_cols));
        check_matrix_family_budget(
            1,
            total_rows,
            new_capacity,
            std::mem::size_of::<f64>(),
            "Constraints::with_s",
        )
        .map_err(|err| ConstraintError::AllocationFailed {
            message: err.to_string(),
        })?;

        let alloc_and_copy =
            |mat: &DMatrix<f64>, default_val: f64| -> Result<DMatrix<f64>, ConstraintError> {
                let mut new_mat = Self::try_alloc_constraint_matrix(
                    mat.nrows(),
                    new_capacity,
                    default_val,
                    "Constraints::with_s",
                )?;
                if len_copy > 0 {
                    new_mat
                        .columns_mut(0, len_copy)
                        .copy_from(&mat.columns(id_from, len_copy));
                }
                if len_copy < len_self {
                    new_mat
                        .columns_mut(len_copy, len_self - len_copy)
                        .copy_from(&mat.columns(0, len_self - len_copy));
                }
                Ok(new_mat)
            };

        let new_s = alloc_and_copy(&self.s, 0.0)?;
        let new_amax = alloc_and_copy(&self.amax, f64::INFINITY)?;
        let new_acc_a = alloc_and_copy(&self.acc_a, 0.0)?;
        let new_acc_b = alloc_and_copy(&self.acc_b, 0.0)?;
        let new_acc_max = alloc_and_copy(&self.acc_max, f64::INFINITY)?;
        let new_jerk_a = alloc_and_copy(&self.jerk_a, 0.0)?;
        let new_jerk_b = alloc_and_copy(&self.jerk_b, 0.0)?;
        let new_jerk_c = alloc_and_copy(&self.jerk_c, 0.0)?;
        let new_jerk_d = alloc_and_copy(&self.jerk_d, 0.0)?;
        let new_jerk_max = alloc_and_copy(&self.jerk_max, f64::INFINITY)?;

        self.s = new_s;
        self.amax = new_amax;
        self.acc_a = new_acc_a;
        self.acc_b = new_acc_b;
        self.acc_max = new_acc_max;
        self.jerk_a = new_jerk_a;
        self.jerk_b = new_jerk_b;
        self.jerk_c = new_jerk_c;
        self.jerk_d = new_jerk_d;
        self.jerk_max = new_jerk_max;

        self.capacity_col = new_capacity;
        self.head_col = 0;
        Ok(())
    }

    /// Append strictly increasing station samples to the logical tail.
    ///
    /// # Parameters
    /// - `s_new`: a `1 x N` station segment; accepted via [`AsInputMatrix1D`](crate::constraints::AsInputMatrix1D).
    ///
    /// The new stations have no constraint rows yet. [`Constraints::add_limits`]
    /// adds stations together with the rows of their limits.
    ///
    /// # Behavior
    /// - Rejects non-increasing input.
    /// - Rejects overlap with existing tail station (`s_new[0]` must be greater
    ///   than current last station when the buffer is non-empty).
    /// - Uses reserved columns first, growing only when the append will not fit.
    /// - Appends zero-valid-row segments into all validity maps so downstream
    ///   `with_constraint_*` calls can progressively fill data.
    ///
    /// # Errors
    /// Returns [`ConstraintError::NonIncreasingS`](crate::diag::ConstraintError::NonIncreasingS) on monotonicity violations.
    ///
    /// # Returns
    /// Returns `&mut Self` for chaining on success.
    pub fn with_s<T: AsInputMatrix1D + ?Sized>(
        &mut self,
        s_new: &T,
    ) -> Result<&mut Self, ConstraintError> {
        let s_new = s_new.as_input_matrix();
        if s_new.nrows() != 1 {
            return Err(ConstraintError::NoMatchDimensions);
        }
        if s_new.ncols() == 0 {
            return Ok(self);
        }
        if let Some(index) = s_new.iter().position(|val| !val.is_finite()) {
            return Err(ConstraintError::NonIncreasingS { index });
        }
        // Check if s_new[0] > self.s[last]
        if self.len > 0 && s_new[0] <= self.s[self.idx(self.len - 1)] {
            return Err(ConstraintError::NonIncreasingS { index: 0 });
        }
        // Check if s_new is strictly increasing
        let check_s_new_increasing = s_new
            .iter()
            .zip(s_new.iter().skip(1))
            .enumerate()
            .find(|(_, (prev, curr))| prev >= curr);
        if let Some((index, _)) = check_s_new_increasing {
            return Err(ConstraintError::NonIncreasingS { index });
        }
        // try_expand_capacity already accounts for geometric growth.
        let needed = self
            .len
            .checked_add(s_new.ncols())
            .ok_or_else(|| ConstraintError::AllocationFailed {
                message: "Constraints::with_s station capacity overflow".into(),
            })?;
        self.try_expand_capacity(needed)?;
        // Add new s values
        let start_idx = self.idx(self.len);
        Self::try_copy_from_matrix_to_cirmatrix(&mut self.s, &s_new, start_idx)?;
        // Update valid_rows
        let base_idx_s = self.idx_s + self.len;
        Self::push_back_valid_rows(&mut self.valid_rows_acc, base_idx_s, s_new.ncols(), 0);
        Self::push_back_valid_rows(&mut self.valid_rows_jerk, base_idx_s, s_new.ncols(), 0);

        self.len += s_new.ncols();

        Ok(self)
    }

    /// Copy a dense matrix block into a circular matrix starting at `start_idx`.
    ///
    /// # Parameters
    /// - `mat`: destination circular matrix.
    /// - `data`: source matrix view (`rows x cols`).
    /// - `start_idx`: destination physical start column in `mat`.
    ///
    /// # Notes
    /// - Automatically grows destination row count fallibly if needed.
    /// - Handles wrap-around by splitting into at most two contiguous writes.
    fn try_copy_from_matrix_to_cirmatrix(
        mat: &mut DMatrix<f64>,
        data: &InputMatrix,
        start_idx: usize,
    ) -> Result<(), ConstraintError> {
        if data.ncols() == 0 {
            return Ok(());
        }
        if let Some(grown) = Self::prepare_grown_matrix(
            mat,
            data.nrows(),
            0.0,
            "Constraints::try_copy_from_matrix_to_cirmatrix",
        )? {
            *mat = grown;
        }
        let ncols_mat = mat.ncols();
        let func = |start_idx: usize, ncols: usize, offset: usize| {
            mat.view_mut((0, start_idx), (data.nrows(), ncols))
                .copy_from(&data.columns(offset, ncols));
        };
        Self::circular_process(ncols_mat, start_idx, data.ncols(), func);
        Ok(())
    }

    /// Execute a callback over a circular column interval as up to two segments.
    ///
    /// # Parameters
    /// - `ncols_mat`: total columns in circular matrix.
    /// - `start_idx`: physical start column.
    /// - `ncols_data`: logical number of columns to process.
    /// - `func`: callback invoked as `(segment_start, segment_len, source_offset)`.
    ///
    /// # Contract
    /// - Exactly one callback if no wrap occurs.
    /// - Exactly two callbacks if wrap occurs.
    /// - `source_offset` is suitable for indexing source arrays/views.
    #[inline(always)]
    pub(crate) fn circular_process<F>(
        ncols_mat: usize,
        start_idx: usize,
        ncols_data: usize,
        mut func: F,
    ) where
        F: FnMut(usize, usize, usize),
    {
        if ncols_mat - start_idx >= ncols_data {
            // The range is within the current matrix
            func(start_idx, ncols_data, 0);
        } else {
            // The range is out of the current matrix
            let len_first = ncols_mat - start_idx;
            func(start_idx, len_first, 0);
            let len_second = ncols_data - len_first;
            func(0, len_second, len_first);
        }
    }

    /// Append per-column row blocks into an existing circular matrix region.
    ///
    /// # Intended usage
    /// This helper is used by [`with_constraint_2order()`](Self::with_constraint_2order) / [`with_constraint_3order()`](Self::with_constraint_3order)
    /// after [`update_valid_rows()`](Self::update_valid_rows) has already increased row counts for the target
    /// station interval. The matrix must already have the rows, so nothing is allocated here.
    ///
    /// # Parameters
    /// - `mat`: destination circular matrix containing stacked rows.
    /// - `valid_rows`: updated row-partition map for the destination interval.
    /// - `data`: newly added row block to be appended in each covered station.
    /// - `start_idx`: physical destination column for `start_idx_s`.
    /// - `start_idx_s`: global station id corresponding to `start_idx`.
    /// - `is_negative`: if `true`, copied block is sign-flipped after insertion.
    ///
    /// # Layout rule
    /// Newly inserted rows are written at the bottom of each station column, i.e.
    /// row range `[num_valid_rows - data.nrows(), num_valid_rows)`.
    fn concat_from_matrix_to_cirmatrix(
        mat: &mut DMatrix<f64>,
        valid_rows: &ValidRows,
        data: &InputMatrix,
        start_idx: usize,
        start_idx_s: usize,
        is_negative: bool,
    ) {
        if data.ncols() == 0 || data.nrows() == 0 {
            return;
        }
        let ncols_mat = mat.ncols();
        for (&idx_s_right, &(idx_s_left, num_valid_rows)) in
            valid_rows.range((Excluded(start_idx_s), Included(start_idx_s + data.ncols())))
        {
            let idx_left = idx_s_left - start_idx_s;
            let idx_right = idx_s_right - start_idx_s;
            let start_idx_here = (start_idx + idx_left) % ncols_mat;
            let ncols_data = idx_right - idx_left;
            debug_assert!(mat.nrows() >= num_valid_rows, "rows must be reserved first");
            let func = |start_idx_: usize, ncols: usize, offset: usize| {
                mat.view_mut(
                    (num_valid_rows - data.nrows(), start_idx_),
                    (data.nrows(), ncols),
                )
                .copy_from(&data.view((0, idx_left + offset), (data.nrows(), ncols)));
                if is_negative {
                    mat.view_mut(
                        (num_valid_rows - data.nrows(), start_idx_),
                        (data.nrows(), ncols),
                    )
                    .scale_mut(-1.0);
                }
            };
            Self::circular_process(ncols_mat, start_idx_here, ncols_data, func);
        }
    }

    /// Append a right-side interval with constant valid-row count.
    ///
    /// # Parameters
    /// - `valid_rows`: piecewise-constant map to update.
    /// - `base_idx_s`: logical start station index of the newly appended block.
    /// - `n_cols`: number of appended stations.
    /// - `num_valid_rows`: row count assigned to each appended station.
    ///
    /// If the new interval has the same row count as the current tail interval,
    /// both are merged to keep the map compact.
    fn push_back_valid_rows(
        valid_rows: &mut ValidRows,
        base_idx_s: usize,
        n_cols: usize,
        num_valid_rows: usize,
    ) {
        if n_cols == 0 {
            return;
        }
        if valid_rows.is_empty() {
            valid_rows.insert(base_idx_s + n_cols, (base_idx_s, num_valid_rows));
            return;
        }
        let (&last_idx_right, &(last_idx_left, last_n_rows)) = valid_rows.iter().last().unwrap();
        let (idx_left, n_cols_) = if last_n_rows == num_valid_rows {
            // Remove the last entry
            valid_rows.pop_last();
            (last_idx_left, n_cols + last_idx_right - last_idx_left)
        } else {
            (last_idx_right, n_cols)
        };
        // Insert a new entry
        valid_rows.insert(idx_left + n_cols_, (idx_left, num_valid_rows));
    }

    /// Validate whether `[idx_left, idx_left + len)` is inside current station window.
    ///
    /// # Notes
    /// This check uses `checked_add` to avoid potential `usize` overflow in range-end
    /// computations. If overflow occurs, the interval is treated as out-of-bounds.
    #[inline(always)]
    pub(crate) fn check_s_in_bounds(
        &self,
        idx_left: usize,
        len: usize,
    ) -> Result<(), ConstraintError> {
        let idx_right = idx_left.checked_add(len);
        let valid_right = self.idx_s.checked_add(self.len);
        if let (Some(idx_right), Some(valid_right)) = (idx_right, valid_right)
            && idx_left >= self.idx_s
            && idx_right <= valid_right
        {
            Ok(())
        } else {
            Err(ConstraintError::OutOfSBounds {
                idx_s: idx_left,
                len,
            })
        }
    }

    /// Validate that every entry in a constraint matrix is finite (`!NaN` and `!Inf`).
    fn check_matrix_all_finite(
        mat: &InputMatrix,
        name: &'static str,
    ) -> Result<(), ConstraintError> {
        for col in 0..mat.ncols() {
            for row in 0..mat.nrows() {
                let value = mat[(row, col)];
                if !value.is_finite() {
                    return Err(ConstraintError::NonFiniteValue {
                        name,
                        row,
                        col,
                        value,
                    });
                }
            }
        }
        Ok(())
    }

    // The value checks of `with_constraint_1order` on nonempty input, which
    // change nothing: every `amax` must be positive.
    pub(crate) fn check_rows_1order(amax: &InputMatrix) -> Result<(), ConstraintError> {
        if amax.iter().any(|&v| v.is_nan() || v <= 0.0) {
            return Err(ConstraintError::NonPositiveA);
        }
        Ok(())
    }

    // The value checks of `with_constraint_2order` on nonempty input of one
    // shape, which change nothing.
    pub(crate) fn check_rows_2order(
        a: &InputMatrix,
        b: &InputMatrix,
        max: &InputMatrix,
        is_negative: bool,
    ) -> Result<(), ConstraintError> {
        Self::check_matrix_all_finite(a, "acc_a")?;
        Self::check_matrix_all_finite(b, "acc_b")?;
        Self::check_rhs_bound_matrix(max, "acc_max", is_negative)
    }

    // The value checks of `with_constraint_3order` on nonempty input of one
    // shape, which change nothing.
    pub(crate) fn check_rows_3order(
        [a, b, c, d]: [&InputMatrix; 4],
        max: &InputMatrix,
        is_negative: bool,
    ) -> Result<(), ConstraintError> {
        Self::check_matrix_all_finite(a, "jerk_a")?;
        Self::check_matrix_all_finite(b, "jerk_b")?;
        Self::check_matrix_all_finite(c, "jerk_c")?;
        Self::check_matrix_all_finite(d, "jerk_d")?;
        Self::check_rhs_bound_matrix(max, "jerk_max", is_negative)
    }

    /// Validate an upper-bound RHS matrix (`acc_max` or `jerk_max`) with optional sign flip.
    ///
    /// Rejects `NaN` and any infinity that becomes `-Inf` after applying `is_negative`,
    /// while preserving post-sign-flip `+Inf` as the documented unconstrained upper bound.
    fn check_rhs_bound_matrix(
        mat: &InputMatrix,
        name: &'static str,
        is_negative: bool,
    ) -> Result<(), ConstraintError> {
        for col in 0..mat.ncols() {
            for row in 0..mat.nrows() {
                let value = mat[(row, col)];
                let effective = if is_negative { -value } else { value };
                if effective.is_nan() || effective == f64::NEG_INFINITY {
                    return Err(ConstraintError::NonFiniteValue {
                        name,
                        row,
                        col,
                        value,
                    });
                }
            }
        }
        Ok(())
    }

    /// Add / tighten first-order bound `amax` over an interval.
    ///
    /// # Parameters
    /// - `amax_new`: candidate upper bounds as `R x N`; each column is reduced
    ///   to its minimum before being fused into storage.
    /// - `idx_s`: global start station id.
    ///
    /// # Fusion rule
    /// Stored value is updated as `self.amax = min(self.amax, amax_new_reduced)`.
    ///
    /// # Errors
    /// - [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if interval is invalid.
    /// - [`ConstraintError::NonPositiveA`](crate::diag::ConstraintError::NonPositiveA) if any reduced bound is non-positive.
    ///
    /// # Returns
    /// Returns `&mut Self` for chaining on success.
    pub fn with_constraint_1order<T: AsInputMatrix1D + ?Sized>(
        &mut self,
        amax_new: &T,
        idx_s: usize,
    ) -> Result<&mut Self, ConstraintError> {
        let amax_new = amax_new.as_input_matrix();
        // Check bounds
        self.check_s_in_bounds(idx_s, amax_new.ncols())?;
        if amax_new.ncols() == 0 || amax_new.nrows() == 0 {
            return Ok(self);
        }
        Self::check_rows_1order(&amax_new)?;
        let amax_row: RowDVector<f64> = RowDVector::from_iterator(
            amax_new.ncols(),
            amax_new.column_iter().map(|col| col.min()),
        );
        if amax_row.min() <= 0.0 {
            return Err(ConstraintError::NonPositiveA);
        }
        // Update amax
        let start_idx = self.idx(idx_s - self.idx_s);
        let ncols_mat = self.amax.ncols();
        let ncols_data = amax_row.ncols();
        let func = |start_idx_: usize, ncols: usize, offset: usize| {
            self.amax
                .columns_mut(start_idx_, ncols)
                .iter_mut()
                .zip(amax_row.columns(offset, ncols).iter())
                .for_each(|(a_self, &a_new)| {
                    *a_self = a_self.min(a_new);
                });
        };
        Self::circular_process(ncols_mat, start_idx, ncols_data, func);

        Ok(self)
    }

    /// Append second-order inequality rows over station interval starting at `idx_s`.
    ///
    /// # Model
    /// For each station column, rows satisfy:
    /// `acc_a * a + acc_b * b <= acc_max`.
    ///
    /// # Parameters
    /// - `acc_a_new`, `acc_b_new`, `acc_max_new`: same-shape matrices (`R x N`).
    /// - `idx_s`: global start station id.
    /// - `is_negative`: whether to negate inserted rows (used to build symmetric
    ///   upper/lower bounds from one physical expression).
    ///
    /// # Behavior
    /// - Increases row counts by `R` on affected stations.
    /// - Appends new rows below existing rows per station.
    /// - Merges adjacent validity intervals when row counts match.
    ///
    /// # Errors
    /// - [`ConstraintError::NoMatchDimensions`](crate::diag::ConstraintError::NoMatchDimensions) for shape mismatch.
    /// - [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) for invalid interval.
    ///
    /// # Returns
    /// Returns `&mut Self` for chaining on success.
    pub fn with_constraint_2order(
        &mut self,
        acc_a_new: &InputMatrix,
        acc_b_new: &InputMatrix,
        acc_max_new: &InputMatrix,
        idx_s: usize,
        is_negative: bool,
    ) -> Result<&mut Self, ConstraintError> {
        // Check dimensions and bounds
        if acc_a_new.shape() != acc_b_new.shape() || acc_a_new.shape() != acc_max_new.shape() {
            return Err(ConstraintError::NoMatchDimensions);
        }
        self.check_s_in_bounds(idx_s, acc_a_new.ncols())?;
        if acc_a_new.ncols() == 0 || acc_a_new.nrows() == 0 {
            return Ok(self);
        }
        Self::check_rows_2order(acc_a_new, acc_b_new, acc_max_new, is_negative)?;
        let idx_end =
            idx_s
                .checked_add(acc_a_new.ncols())
                .ok_or(ConstraintError::OutOfSBounds {
                    idx_s,
                    len: acc_a_new.ncols(),
                })?;
        let target_rows =
            Self::max_rows_after_add(&self.valid_rows_acc, idx_s, idx_end, acc_a_new.nrows())?;
        self.reserve_rows(target_rows, 0)?;
        self.write_rows_2order(acc_a_new, acc_b_new, acc_max_new, idx_s, is_negative);
        Ok(self)
    }

    /// Append third-order nonlinear inequality rows over station interval.
    ///
    /// # Model
    /// `sqrt(a) * (jerk_a*a + jerk_b*b + jerk_c*c + jerk_d) <= jerk_max`
    ///
    /// # Parameters
    /// - `jerk_*_new`: same-shape matrices (`R x N`).
    /// - `idx_s`: global start station id.
    /// - `is_negative`: if `true`, inserted rows are sign-flipped.
    ///
    /// # Errors
    /// - [`ConstraintError::NoMatchDimensions`](crate::diag::ConstraintError::NoMatchDimensions) for shape mismatch.
    /// - [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) for invalid interval.
    ///
    /// # Returns
    /// Returns `&mut Self` for chaining on success.
    ///
    /// # Example
    /// The example below installs a single jerk upper-bound row at three
    /// stations. A problem built with `build_with_linearization()` linearizes
    /// these rows; the container itself keeps only their nonlinear form.
    ///
    /// ```rust
    /// # fn main() -> Result<(), copp::diag::CoppError> {
    /// use copp::constraints::Constraints;
    /// use nalgebra::DMatrix;
    ///
    /// let mut constraints = Constraints::with_capacity(3)?;
    /// let s = [0.0, 0.5, 1.0];
    /// constraints.with_s(s.as_slice())?;
    ///
    /// let zero = DMatrix::from_row_slice(2, 3, &[
    ///     0.0, 0.0, 0.0,
    ///     0.0, 0.0, 0.0,
    /// ]);
    /// let jerk_c = DMatrix::from_row_slice(2, 3, &[
    ///     1.0, 1.0, 1.0,
    ///     -1.0, -1.0, -1.0,
    /// ]);
    /// let jerk_max = DMatrix::from_row_slice(2, 3, &[
    ///     5.0, 5.0, 5.0,
    ///     5.0, 5.0, 5.0,
    /// ]);
    ///
    /// constraints.with_constraint_3order(
    ///     &zero.as_view(),
    ///     &zero.as_view(),
    ///     &jerk_c.as_view(),
    ///     &zero.as_view(),
    ///     &jerk_max.as_view(),
    ///     0,
    ///     false,
    /// )?;
    /// assert_eq!(constraints.get_jerk_constraints(1)?.0.nrows(), 2);
    /// # Ok(())
    /// # }
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn with_constraint_3order(
        &mut self,
        jerk_a_new: &InputMatrix,
        jerk_b_new: &InputMatrix,
        jerk_c_new: &InputMatrix,
        jerk_d_new: &InputMatrix,
        jerk_max_new: &InputMatrix,
        idx_s: usize,
        is_negative: bool,
    ) -> Result<&mut Self, ConstraintError> {
        // Check dimensions and bounds
        if [&jerk_b_new, &jerk_c_new, &jerk_d_new, &jerk_max_new]
            .iter()
            .any(|mat| mat.shape() != jerk_a_new.shape())
        {
            return Err(ConstraintError::NoMatchDimensions);
        }
        self.check_s_in_bounds(idx_s, jerk_a_new.ncols())?;
        if jerk_a_new.ncols() == 0 || jerk_a_new.nrows() == 0 {
            return Ok(self);
        }
        Self::check_rows_3order(
            [jerk_a_new, jerk_b_new, jerk_c_new, jerk_d_new],
            jerk_max_new,
            is_negative,
        )?;
        let idx_end =
            idx_s
                .checked_add(jerk_a_new.ncols())
                .ok_or(ConstraintError::OutOfSBounds {
                    idx_s,
                    len: jerk_a_new.ncols(),
                })?;
        let target_rows =
            Self::max_rows_after_add(&self.valid_rows_jerk, idx_s, idx_end, jerk_a_new.nrows())?;
        self.reserve_rows(0, target_rows)?;
        self.write_rows_3order(
            [jerk_a_new, jerk_b_new, jerk_c_new, jerk_d_new],
            jerk_max_new,
            idx_s,
            is_negative,
        );
        Ok(self)
    }

    // Grow the second-order matrices to at least `acc` rows and the
    // third-order matrices to at least `jerk` rows. New rows hold the
    // defaults and no station counts them, so growing changes no constraint,
    // and a failure leaves the constraints as they were. Each family grows at
    // once, so its matrices keep one height.
    pub(crate) fn reserve_rows(&mut self, acc: usize, jerk: usize) -> Result<(), ConstraintError> {
        const CALLER: &str = "Constraints::reserve_rows";
        // Three second-order and five third-order matrices grow.
        let acc_extra = acc
            .saturating_sub(self.acc_a.nrows())
            .checked_mul(3);
        let jerk_extra = jerk
            .saturating_sub(self.jerk_a.nrows())
            .checked_mul(5);
        let extra_rows = acc_extra
            .zip(jerk_extra)
            .and_then(|(acc, jerk)| acc.checked_add(jerk))
            .ok_or_else(|| ConstraintError::AllocationFailed {
                message: format!("{CALLER} row count overflow"),
            })?;
        self.check_row_growth_budget(extra_rows, CALLER)?;
        let grow = |m: &DMatrix<f64>, rows: usize, default_val: f64| {
            Self::prepare_grown_matrix(m, rows, default_val, CALLER)
        };
        let acc_a = grow(&self.acc_a, acc, 0.0)?;
        let acc_b = grow(&self.acc_b, acc, 0.0)?;
        let acc_max = grow(&self.acc_max, acc, f64::INFINITY)?;
        for (slot, grown) in [
            (&mut self.acc_a, acc_a),
            (&mut self.acc_b, acc_b),
            (&mut self.acc_max, acc_max),
        ] {
            if let Some(m) = grown {
                *slot = m;
            }
        }
        let jerk_a = grow(&self.jerk_a, jerk, 0.0)?;
        let jerk_b = grow(&self.jerk_b, jerk, 0.0)?;
        let jerk_c = grow(&self.jerk_c, jerk, 0.0)?;
        let jerk_d = grow(&self.jerk_d, jerk, 0.0)?;
        let jerk_max = grow(&self.jerk_max, jerk, f64::INFINITY)?;
        for (slot, grown) in [
            (&mut self.jerk_a, jerk_a),
            (&mut self.jerk_b, jerk_b),
            (&mut self.jerk_c, jerk_c),
            (&mut self.jerk_d, jerk_d),
            (&mut self.jerk_max, jerk_max),
        ] {
            if let Some(m) = grown {
                *slot = m;
            }
        }
        Ok(())
    }

    // Rows that the second- and third-order matrices need after `acc[j]`
    // and `jerk[j]` rows are added at station id `idx_from + j`. Stations
    // after the last one have no rows yet.
    pub(crate) fn rows_after_adding(
        &self,
        idx_from: usize,
        acc: &[usize],
        jerk: &[usize],
    ) -> Result<(usize, usize), ConstraintError> {
        Ok((
            Self::height_after(&self.valid_rows_acc, idx_from, acc)?,
            Self::height_after(&self.valid_rows_jerk, idx_from, jerk)?,
        ))
    }

    fn height_after(
        valid_rows: &ValidRows,
        idx_from: usize,
        added: &[usize],
    ) -> Result<usize, ConstraintError> {
        let idx_to = idx_from + added.len();
        let most = |lo: usize, hi: usize| {
            added[lo - idx_from..hi - idx_from]
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
        };
        let mut height = 0;
        let mut done = idx_from;
        for (&idx_right, &(idx_left, n_rows)) in valid_rows.range((Excluded(idx_from), Unbounded)) {
            if idx_left >= idx_to {
                break;
            }
            let (lo, hi) = (idx_left.max(idx_from), idx_right.min(idx_to));
            if lo > done {
                height = height.max(most(done, lo));
            }
            let add = most(lo, hi);
            if add > 0 {
                let rows =
                    n_rows
                        .checked_add(add)
                        .ok_or_else(|| ConstraintError::AllocationFailed {
                            message: "Constraints row count overflow".into(),
                        })?;
                height = height.max(rows);
            }
            done = hi;
        }
        if done < idx_to {
            height = height.max(most(done, idx_to));
        }
        Ok(height)
    }

    // Lower the first-order bounds from station id `idx_s` on to `amax`, one
    // positive value per station. The values must be checked already.
    pub(crate) fn write_rows_1order(&mut self, amax: &[f64], idx_s: usize) {
        debug_assert!(self.check_s_in_bounds(idx_s, amax.len()).is_ok());
        if amax.is_empty() {
            return;
        }
        let start_idx = self.idx(idx_s - self.idx_s);
        let ncols_mat = self.amax.ncols();
        let func = |start_idx_: usize, ncols: usize, offset: usize| {
            self.amax
                .columns_mut(start_idx_, ncols)
                .iter_mut()
                .zip(&amax[offset..offset + ncols])
                .for_each(|(a_self, &a_new)| *a_self = a_self.min(a_new));
        };
        Self::circular_process(ncols_mat, start_idx, amax.len(), func);
    }

    // Append second-order rows from station id `idx_s` on. The values must be
    // checked and the rows reserved with `reserve_rows`, so nothing here can
    // fail.
    pub(crate) fn write_rows_2order(
        &mut self,
        a: &InputMatrix,
        b: &InputMatrix,
        max: &InputMatrix,
        idx_s: usize,
        is_negative: bool,
    ) {
        debug_assert!(a.shape() == b.shape() && a.shape() == max.shape());
        debug_assert!(self.check_s_in_bounds(idx_s, a.ncols()).is_ok());
        if a.ncols() == 0 || a.nrows() == 0 {
            return;
        }
        let idx_end = idx_s + a.ncols();
        let start_idx = self.idx(idx_s - self.idx_s);
        Self::update_valid_rows(&mut self.valid_rows_acc, idx_s, idx_end, a.nrows());
        for (mat, new) in [
            (&mut self.acc_a, a),
            (&mut self.acc_b, b),
            (&mut self.acc_max, max),
        ] {
            Self::concat_from_matrix_to_cirmatrix(
                mat,
                &self.valid_rows_acc,
                new,
                start_idx,
                idx_s,
                is_negative,
            );
        }
        Self::merge_valid_rows(&mut self.valid_rows_acc, idx_s, idx_end);
    }

    // Append third-order rows from station id `idx_s` on, under the same
    // conditions as `write_rows_2order`.
    pub(crate) fn write_rows_3order(
        &mut self,
        [a, b, c, d]: [&InputMatrix; 4],
        max: &InputMatrix,
        idx_s: usize,
        is_negative: bool,
    ) {
        debug_assert!([b, c, d, max].iter().all(|m| m.shape() == a.shape()));
        debug_assert!(self.check_s_in_bounds(idx_s, a.ncols()).is_ok());
        if a.ncols() == 0 || a.nrows() == 0 {
            return;
        }
        let idx_end = idx_s + a.ncols();
        let start_idx = self.idx(idx_s - self.idx_s);
        Self::update_valid_rows(&mut self.valid_rows_jerk, idx_s, idx_end, a.nrows());
        for (mat, new) in [
            (&mut self.jerk_a, a),
            (&mut self.jerk_b, b),
            (&mut self.jerk_c, c),
            (&mut self.jerk_d, d),
            (&mut self.jerk_max, max),
        ] {
            Self::concat_from_matrix_to_cirmatrix(
                mat,
                &self.valid_rows_jerk,
                new,
                start_idx,
                idx_s,
                is_negative,
            );
        }
        Self::merge_valid_rows(&mut self.valid_rows_jerk, idx_s, idx_end);
    }

    /// Linearize third-order jerk constraints around a reference profile `a_linear`.
    ///
    /// # Purpose
    /// The original third-order inequality contains a nonlinear factor `1/sqrt(a)`:
    /// `sqrt(a) * (jerk_a*a + jerk_b*b + jerk_c*c + jerk_d) <= jerk_max`, i.e.,
    /// `jerk_a*a + jerk_b*b + jerk_c*c + jerk_d <= jerk_max / sqrt(a)`.
    ///
    /// This method performs a first-order affine approximation around reference
    /// `a_linear` and returns, as a [`JerkLinearization`], the affine coefficients
    /// `jerk_a_linear` and `jerk_max_linear` on `[start_idx_s, start_idx_s + a_linear.len())`.
    /// The constraint rows are not modified: the TOPP3 or COPP3 problem that
    /// requests the linearization owns the result. Public callers normally trigger
    /// this through
    /// [`Topp3ProblemBuilder::build_with_linearization`](crate::solver::topp3_socp::Topp3ProblemBuilder::build_with_linearization)
    /// or [`Copp3ProblemBuilder::build_with_linearization`](crate::solver::copp3_socp::Copp3ProblemBuilder::build_with_linearization).
    ///
    /// # Numerical safety
    /// - Negative `a_linear` is rejected.
    /// - `a_linear == 0` is allowed.
    /// - To avoid singularity of `1/sqrt(a)` near zero, this method uses
    ///   `1.0 / max(a_linear, a_linearization_floor).sqrt()`.
    ///
    /// # Parameters
    /// - `a_linear`: reference profile for linearization.
    /// - `start_idx_s`: global start index of `a_linear`.
    /// - `a_linearization_floor`: strictly positive denominator floor for
    ///   `1/sqrt(a)` evaluation.
    pub(crate) fn linearize_constraint_3order_with_floor(
        &self,
        a_linear: &[f64],
        start_idx_s: usize,
        a_linearization_floor: f64,
    ) -> Result<JerkLinearization, ConstraintError> {
        const CALLER: &str = "Constraints::linearize_constraint_3order_with_floor";
        if a_linear.is_empty() {
            return Ok(JerkLinearization::empty(start_idx_s, a_linearization_floor));
        }
        self.check_s_in_bounds(start_idx_s, a_linear.len())?;
        if !a_linearization_floor.is_finite() || a_linearization_floor <= 0.0 {
            return Err(ConstraintError::NonPositiveLinearizationFloor);
        }
        if a_linear.iter().any(|&a| !a.is_finite() || a < 0.0) {
            return Err(ConstraintError::NonPositiveA);
        }

        let a_linear_half = a_linear
            .iter()
            .map(|a| 1.0 / a.max(a_linearization_floor).sqrt())
            .collect_vec(); // 1 / sqrt(a_linear)
        let a_linear_one_half = a_linear_half.iter().map(|a| *a * *a * *a).collect_vec(); // 1 / (a_linear)^(3/2)

        let target_rows = Self::max_rows_after_add(
            &self.valid_rows_jerk,
            start_idx_s,
            start_idx_s + a_linear.len(),
            0,
        )?;
        let mut jerk_a_linear =
            Self::try_alloc_constraint_matrix(target_rows, a_linear.len(), 0.0, CALLER)?;
        let mut jerk_max_linear =
            Self::try_alloc_constraint_matrix(target_rows, a_linear.len(), f64::INFINITY, CALLER)?;

        let start_idx = self.idx(start_idx_s - self.idx_s);
        let ncols_mat = self.jerk_max.ncols();
        let mut non_finite_err: Option<ConstraintError> = None;
        for (&idx_s_right, &(idx_s_left, num_valid_rows)) in self
            .valid_rows_jerk
            .range((Excluded(start_idx_s), Unbounded))
        {
            if idx_s_left >= start_idx_s + a_linear.len() {
                break;
            }
            let idx_left = idx_s_left.max(start_idx_s) - start_idx_s;
            let idx_right = idx_s_right.min(start_idx_s + a_linear.len()) - start_idx_s;
            let start_idx_here = (start_idx + idx_left) % ncols_mat;
            let ncols_data = idx_right - idx_left;
            // jerk_a * a[k] + jerk_b * b[k] + jerk_c * c[k] + jerk_d <= jerk_max / sqrt(a[k])
            // jerk_a * a[k] + jerk_b * b[k] + jerk_c * c[k] <= jerk_max * (1.5 * a_linear_half - 0.5 * a_linear_one_half * a[k]) - jerk_d
            // (jerk_a + 0.5 * jerk_max * a_linear_one_half) * a[k] + jerk_b * b[k] + jerk_c * c[k] <= 1.5 * jerk_max * a_linear_half - jerk_d
            let func = |start_idx_: usize, ncols: usize, offset: usize| {
                for c_local in 0..ncols {
                    let col_phys = start_idx_ + c_local;
                    let col = idx_left + offset + c_local;
                    let col_global = start_idx_s + col;
                    let a_lin_o_h = a_linear_one_half[col];
                    let a_lin_h = a_linear_half[col];
                    for row in 0..num_valid_rows {
                        let bound = self.jerk_max[(row, col_phys)];
                        if bound == f64::INFINITY {
                            jerk_a_linear[(row, col)] = f64::INFINITY;
                            jerk_max_linear[(row, col)] = f64::INFINITY;
                            continue;
                        }
                        // jerk_a_linear = jerk_a + 0.5 * jerk_max * a_linear_one_half
                        let a_val = (0.5 * a_lin_o_h).madd(bound, self.jerk_a[(row, col_phys)]);
                        let m_val = (1.5 * a_lin_h).madd(bound, -self.jerk_d[(row, col_phys)]);
                        jerk_a_linear[(row, col)] = a_val;
                        jerk_max_linear[(row, col)] = m_val;
                        if non_finite_err.is_none() {
                            if !a_val.is_finite() {
                                non_finite_err = Some(ConstraintError::NonFiniteValue {
                                    name: "jerk_a_linear",
                                    row,
                                    col: col_global,
                                    value: a_val,
                                });
                            } else if !m_val.is_finite() {
                                non_finite_err = Some(ConstraintError::NonFiniteValue {
                                    name: "jerk_max_linear",
                                    row,
                                    col: col_global,
                                    value: m_val,
                                });
                            }
                        }
                    }
                }
            };
            Self::circular_process(ncols_mat, start_idx_here, ncols_data, func);
        }
        if let Some(err) = non_finite_err {
            return Err(err);
        }
        Ok(JerkLinearization {
            idx_s_start: start_idx_s,
            jerk_a_linear,
            jerk_max_linear,
            floor: a_linearization_floor,
        })
    }

    /// Linearize third-order rows at a per-row anchor recovered from `a_linear`.
    ///
    /// The tangent of `1/sqrt(a)` at `a_L` lies below `1/sqrt(a)` for every
    /// `a_L > 0`, so any anchor keeps the linearized row an inner approximation of
    /// `sqrt(a) * (jerk_a * a + jerk_b * b + jerk_c * c + jerk_d) <= jerk_max`.
    /// One anchor per station is nevertheless harmful when that anchor is small:
    /// the upper and lower row of one axis differ only by an overall sign, so
    /// adding them cancels `b` and `c` and leaves `a <= 3 * a_L` whatever the path
    /// derivatives are, including on an axis that does not move at all.  Anchoring
    /// each row where that row is nearly active breaks the cancellation.
    ///
    /// Writing `value := jerk_a * a + jerk_b * b + jerk_c * c + jerk_d` at the state
    /// recovered from `a_linear`, a row is anchored
    ///
    /// - at [`amax`](Self::amax) when `value <= 0`: the row is slack there for every `a`, and it
    ///   stays slack for every anchor at or above `a_linear[k]`;
    /// - at `sqrt(a_linear[k] * a_active)` when `value > 0`, where
    ///   `a_active := (jerk_max / value)^2` is the `a` at which the row becomes
    ///   active with `(b, c)` frozen.  `a_linear[k] <= a_active` is exactly "the
    ///   reference state satisfies the nonlinear row", the anchors preserving that
    ///   property form an interval spanned by the two, and the geometric mean sits
    ///   inside it.
    ///
    /// The rows are returned as a [`JerkLinearization`], exactly as by
    /// [`Self::linearize_constraint_3order_with_floor`]; the constraint rows are
    /// not modified.
    ///
    /// # Numerical safety
    /// - `b_linear` must belong to the same feasible profile as `a_linear`; the
    ///   anchors are only guaranteed to keep that profile feasible when it does.
    /// - `value <= 0` is tested before `a_active` is formed, so `a_linear[k] == 0`
    ///   together with `value == 0` cannot produce `sqrt(0 * inf)`.
    /// - Rows whose [`jerk_max`](Self::jerk_max) or [`amax`](Self::amax) is not finite keep the uniform anchor.
    /// - The anchor is floored by `a_linearization_floor` exactly as in
    ///   [`Self::linearize_constraint_3order_with_floor`].
    ///
    /// # Parameters
    /// - `amax_override`: optional working copy `(idx_s_start, values)` of the
    ///   first-order bounds; where it covers a station, its value replaces
    ///   [`amax`](Self::amax).
    /// - `a_linear`: reference profile.
    /// - `b_linear`: path acceleration of the same feasible profile as `a_linear`.
    /// - `start_idx_s`: global start index of both slices.
    /// - `a_linearization_floor`: strictly positive denominator floor for
    ///   `1/sqrt(a)` evaluation.
    /// - `num_stationary`: effective boundary pair. Its one-sided
    ///   `delta b / delta s` values are excluded because stationary intervals
    ///   use the separate constant-time-jerk boundary model.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linearize_constraint_3order_adaptive(
        &self,
        amax_override: Option<(usize, &[f64])>,
        a_linear: &[f64],
        b_linear: &[f64],
        start_idx_s: usize,
        a_linearization_floor: f64,
        num_stationary: (usize, usize),
    ) -> Result<JerkLinearization, ConstraintError> {
        const CALLER: &str = "Constraints::linearize_constraint_3order_adaptive";
        if a_linear.is_empty() {
            return Ok(JerkLinearization::empty(start_idx_s, a_linearization_floor));
        }
        self.check_s_in_bounds(start_idx_s, a_linear.len())?;
        if !a_linearization_floor.is_finite() || a_linearization_floor <= 0.0 {
            return Err(ConstraintError::NonPositiveLinearizationFloor);
        }
        if a_linear.iter().any(|&a| !a.is_finite() || a < 0.0) {
            return Err(ConstraintError::NonPositiveA);
        }

        let n = a_linear.len();
        if b_linear.len() != n {
            return Err(ConstraintError::NoMatchDimensions);
        }
        let ordinary_interval_end = (n - 1).saturating_sub(num_stationary.1);

        // `c` is the one-sided difference of `b` the model uses.  One stored row is
        // emitted once with the forward stencil and once with the backward one, so
        // the anchor takes the smaller of the two candidates and stays admissible
        // under both: each admissible set is an interval containing `a_linear[k]`.
        // Stationary boundary intervals use the separate constant-time-jerk model
        // in `stationary_constraint_topp3`; their delta-b/delta-s is not this
        // model's `c` and must not participate in adaptive anchor selection.
        let max_rows = self.jerk_a.nrows();
        let mut anchor_half = Self::try_alloc_constraint_matrix(max_rows, n, 0.0, CALLER)?;
        let mut anchor_one_half = Self::try_alloc_constraint_matrix(max_rows, n, 0.0, CALLER)?;
        for k in 0..n {
            let idx_s = start_idx_s + k;
            let amax = self.amax_with_override_unchecked(amax_override, idx_s);
            let (jerk_a, jerk_b, jerk_c, jerk_d, jerk_max) = self.jerk_constraints_unchecked(idx_s);
            let mut c_stencils = [f64::NAN; 2];
            if k >= num_stationary.0 && k < ordinary_interval_end {
                let ds = self.s_unchecked(idx_s + 1) - self.s_unchecked(idx_s);
                c_stencils[0] = (b_linear[k + 1] - b_linear[k]) / ds;
            }
            if k > num_stationary.0 && k <= ordinary_interval_end {
                let ds = self.s_unchecked(idx_s) - self.s_unchecked(idx_s - 1);
                c_stencils[1] = (b_linear[k] - b_linear[k - 1]) / ds;
            }
            for row in 0..jerk_max.nrows() {
                let coefficients = (
                    jerk_a[(row, 0)],
                    jerk_b[(row, 0)],
                    jerk_c[(row, 0)],
                    jerk_d[(row, 0)],
                    jerk_max[(row, 0)],
                );
                let mut anchor: Option<f64> = None;
                let mut keep_uniform = false;
                for &c_lin in c_stencils.iter().filter(|c| c.is_finite()) {
                    if let Some(value) = adaptive_anchor_3order(
                        coefficients,
                        (a_linear[k], b_linear[k], c_lin),
                        amax,
                    ) {
                        anchor = Some(anchor.map_or(value, |held: f64| held.min(value)));
                    } else {
                        keep_uniform = true;
                        break;
                    }
                }
                let anchor = if keep_uniform {
                    a_linear[k]
                } else {
                    anchor.unwrap_or(a_linear[k])
                };
                let half = 1.0 / anchor.max(a_linearization_floor).sqrt();
                anchor_half[(row, k)] = half;
                anchor_one_half[(row, k)] = half * half * half;
            }
        }

        let target_rows =
            Self::max_rows_after_add(&self.valid_rows_jerk, start_idx_s, start_idx_s + n, 0)?;
        let mut jerk_a_linear = Self::try_alloc_constraint_matrix(target_rows, n, 0.0, CALLER)?;
        let mut jerk_max_linear =
            Self::try_alloc_constraint_matrix(target_rows, n, f64::INFINITY, CALLER)?;

        let start_idx = self.idx(start_idx_s - self.idx_s);
        let ncols_mat = self.jerk_max.ncols();
        let anchor_half = &anchor_half;
        let anchor_one_half = &anchor_one_half;
        let mut non_finite_err: Option<ConstraintError> = None;
        for (&idx_s_right, &(idx_s_left, num_valid_rows)) in self
            .valid_rows_jerk
            .range((Excluded(start_idx_s), Unbounded))
        {
            if idx_s_left >= start_idx_s + n {
                break;
            }
            let idx_left = idx_s_left.max(start_idx_s) - start_idx_s;
            let idx_right = idx_s_right.min(start_idx_s + n) - start_idx_s;
            let start_idx_here = (start_idx + idx_left) % ncols_mat;
            let ncols_data = idx_right - idx_left;
            // Same algebra as `linearize_constraint_3order_with_floor`, but the
            // anchor is per row, so the scalar of `axpy` becomes a column of
            // `anchor_*` and the update turns into a component-wise multiply-add.
            let func = |start_idx_: usize, ncols: usize, offset: usize| {
                for c_local in 0..ncols {
                    let col_phys = start_idx_ + c_local;
                    let col_anchor = idx_left + offset + c_local;
                    let col_global = start_idx_s + col_anchor;
                    for row in 0..num_valid_rows {
                        let bound = self.jerk_max[(row, col_phys)];
                        if bound == f64::INFINITY {
                            jerk_a_linear[(row, col_anchor)] = f64::INFINITY;
                            jerk_max_linear[(row, col_anchor)] = f64::INFINITY;
                            continue;
                        }
                        let a_lin_o_h = anchor_one_half[(row, col_anchor)];
                        let a_lin_h = anchor_half[(row, col_anchor)];
                        let a_val = (0.5 * a_lin_o_h).madd(bound, self.jerk_a[(row, col_phys)]);
                        let m_val = (1.5 * a_lin_h).madd(bound, -self.jerk_d[(row, col_phys)]);
                        jerk_a_linear[(row, col_anchor)] = a_val;
                        jerk_max_linear[(row, col_anchor)] = m_val;
                        if non_finite_err.is_none() {
                            if !a_val.is_finite() {
                                non_finite_err = Some(ConstraintError::NonFiniteValue {
                                    name: "jerk_a_linear",
                                    row,
                                    col: col_global,
                                    value: a_val,
                                });
                            } else if !m_val.is_finite() {
                                non_finite_err = Some(ConstraintError::NonFiniteValue {
                                    name: "jerk_max_linear",
                                    row,
                                    col: col_global,
                                    value: m_val,
                                });
                            }
                        }
                    }
                }
            };
            Self::circular_process(ncols_mat, start_idx_here, ncols_data, func);
        }
        if let Some(err) = non_finite_err {
            return Err(err);
        }
        Ok(JerkLinearization {
            idx_s_start: start_idx_s,
            jerk_a_linear,
            jerk_max_linear,
            floor: a_linearization_floor,
        })
    }

    /// Add rows to the valid-row map on interval `[idx_from, idx_to)`.
    ///
    /// # Parameters
    /// - `valid_rows`: map to modify.
    /// - `idx_from`: inclusive start station id.
    /// - `idx_to`: exclusive end station id.
    /// - `n_rows`: number of rows added at every station of the interval.
    ///
    /// # Invariant handling
    /// The function splits leaves at boundaries when necessary so update is exact
    /// on the requested half-open interval.
    fn update_valid_rows(
        valid_rows: &mut ValidRows,
        idx_from: usize,
        idx_to: usize,
        n_rows: usize,
    ) {
        // Locate idx_to and split the leaf
        if let Some((&idx_right, (idx_left, n_rows_right))) = valid_rows.range_mut(idx_to..).next()
            && idx_right != idx_to
        {
            // Split the entry at idx_to
            let idx_left_old = *idx_left;
            let n_rows_old = *n_rows_right;
            *idx_left = idx_to;
            valid_rows.insert(idx_to, (idx_left_old, n_rows_old));
        }
        // Locate idx_from and split the leaf
        if let Some((_, (idx_left, n_rows_left))) =
            valid_rows.range_mut((Excluded(idx_from), Unbounded)).next()
            && *idx_left != idx_from
        {
            // Split the entry at idx_from
            let idx_left_old = *idx_left;
            let n_rows_old = *n_rows_left;
            *idx_left = idx_from;
            valid_rows.insert(idx_from, (idx_left_old, n_rows_old));
        }
        // Update entries in [idx_from, idx_to)
        for (_, (_, n_rows_entry)) in valid_rows.range_mut((Excluded(idx_from), Included(idx_to))) {
            *n_rows_entry += n_rows;
        }
    }

    /// Merge adjacent map leaves with identical row counts near update boundaries.
    ///
    /// This post-processing keeps [`ValidRows`] compact after splits and updates.
    fn merge_valid_rows(valid_rows: &mut ValidRows, idx_from: usize, idx_to: usize) {
        // Merge those near idx_from
        if let Some((&idx_right, &(idx_left, nrows))) =
            valid_rows.range((Excluded(idx_from), Unbounded)).next()
        {
            // Merge those after idx_from
            let mut idx_right = idx_right;
            while let Some((&idx_right_new, &(_, n_rows_new))) =
                valid_rows.range((Excluded(idx_right), Unbounded)).next()
            {
                if n_rows_new != nrows {
                    break;
                }
                valid_rows.remove(&idx_right);
                idx_right = idx_right_new;
            }
            if let Some((idx_left_final, _)) = valid_rows.get_mut(&idx_right) {
                *idx_left_final = idx_left;
            }

            // Merge those before idx_from
            let mut idx_left = idx_left;
            while let Some((&idx_right_new, &(idx_left_new, n_rows_new))) = valid_rows
                .range((Unbounded, Included(idx_left)))
                .next_back()
            {
                if n_rows_new != nrows {
                    break;
                }
                valid_rows.remove(&idx_right_new);
                idx_left = idx_left_new;
            }
            if let Some((idx_left_final, _)) = valid_rows.get_mut(&idx_right) {
                *idx_left_final = idx_left;
            }
        }

        // Merge those near idx_to
        if let Some((&idx_right, &(idx_left, nrows))) =
            valid_rows.range((Included(idx_to), Unbounded)).next()
        {
            // Merge those before idx_to
            let mut id_left = idx_left;
            while let Some((&idx_right_new, &(idx_left_new, n_rows_new))) =
                valid_rows.range((Unbounded, Included(id_left))).next_back()
            {
                if n_rows_new != nrows {
                    break;
                }
                valid_rows.remove(&idx_right_new);
                id_left = idx_left_new;
            }
            if let Some((idx_left_final, _)) = valid_rows.get_mut(&idx_right) {
                *idx_left_final = id_left;
            }
            // Merge those after idx_to
            let mut idx_right = idx_right;
            while let Some((&idx_right_new, &(_, n_rows_new))) =
                valid_rows.range((Excluded(idx_right), Unbounded)).next()
            {
                if n_rows_new != nrows {
                    break;
                }
                valid_rows.remove(&idx_right);
                idx_right = idx_right_new;
            }
            if let Some((idx_left_final, _)) = valid_rows.get_mut(&idx_right) {
                *idx_left_final = id_left;
            }
        }
    }

    /// Remove a prefix of logical stations from the front.
    ///
    /// # Modes
    /// - [`ModePopConstraints::CutAtIdxS`](crate::constraints::ModePopConstraints::CutAtIdxS)`(cut)`: keep stations with `id >= cut`.
    /// - [`ModePopConstraints::PopNCols`](crate::constraints::ModePopConstraints::PopNCols)`(n)`: remove first `n` logical stations.
    ///
    /// # Notes
    /// - The remaining stations keep their station ids: [`idx_s_start`](Constraints::idx_s_start)
    ///   becomes the id of the first of them, and [`idx_s_end`](Constraints::idx_s_end) stays.
    /// - `amax` values in removed columns are reset to `+inf`.
    /// - Valid-row maps are trimmed and re-anchored.
    pub fn pop_front(&mut self, mode: ModePopConstraints) {
        // Determine ncols to pop and idx_s_cut
        let idx_s_cut = match mode {
            ModePopConstraints::CutAtIdxS(idx_s_cut) => min(idx_s_cut, self.idx_s + self.len),
            ModePopConstraints::PopNCols(n_cols) => self.idx_s + min(n_cols, self.len),
        };
        if idx_s_cut <= self.idx_s {
            return;
        }
        let ncols = idx_s_cut - self.idx_s;
        if ncols >= self.len {
            let idx_s_cut = self.idx_s + self.len;
            self.clear(true);
            self.idx_s = idx_s_cut;
            return;
        }
        // Update amax
        let ncols_mat = self.amax.ncols();
        let start_idx = self.idx(0);
        let clear_amax = |start_idx: usize, ncols: usize, _: usize| {
            self.amax.columns_mut(start_idx, ncols).fill(f64::INFINITY);
        };
        Self::circular_process(ncols_mat, start_idx, ncols, clear_amax);
        // Update valid_rows
        let pop_front_valid_rows = |valid_rows: &mut ValidRows, key_cut: usize| {
            let tree_to_keep = valid_rows.split_off(&(key_cut + 1));
            *valid_rows = tree_to_keep;
            if let Some((&_, (idx_s_left, _))) = valid_rows.iter_mut().next() {
                *idx_s_left = (*idx_s_left).max(key_cut);
            }
        };
        pop_front_valid_rows(&mut self.valid_rows_acc, idx_s_cut);
        pop_front_valid_rows(&mut self.valid_rows_jerk, idx_s_cut);
        // Update parameters
        self.head_col = self.idx(ncols);
        self.idx_s += ncols;
        self.len -= ncols;
    }

    /// Remove a suffix of logical stations from the back.
    ///
    /// # Modes
    /// - [`ModePopConstraints::CutAtIdxS`](crate::constraints::ModePopConstraints::CutAtIdxS)`(cut)`: keep stations with `id < cut`.
    /// - [`ModePopConstraints::PopNCols`](crate::constraints::ModePopConstraints::PopNCols)`(n)`: remove last `n` logical stations.
    ///
    /// # Notes
    /// - `amax` values in removed columns are reset to `+inf`.
    /// - Valid-row maps are trimmed to new right boundary.
    /// - `idx_s` is unchanged; only `len` shrinks.
    pub fn pop_back(&mut self, mode: ModePopConstraints) {
        // Determine ncols to pop
        let idx_s_cut = match mode {
            ModePopConstraints::CutAtIdxS(idx_s_cut) => max(idx_s_cut, self.idx_s),
            ModePopConstraints::PopNCols(n_cols) => self.idx_s + self.len - min(n_cols, self.len),
        };
        if idx_s_cut >= self.idx_s + self.len {
            return;
        }
        let ncols = self.idx_s + self.len - idx_s_cut;
        if ncols >= self.len {
            self.clear(true);
            return;
        }
        // Update amax
        let ncols_mat = self.amax.ncols();
        let start_idx = self.idx(self.len - ncols);
        let clear_amax = |start_idx: usize, ncols: usize, _: usize| {
            self.amax.columns_mut(start_idx, ncols).fill(f64::INFINITY);
        };
        Self::circular_process(ncols_mat, start_idx, ncols, clear_amax);
        // Update valid_rows
        let pop_back_valid_rows = |valid_rows: &mut ValidRows, key_cut: usize| {
            let removed = valid_rows.split_off(&key_cut);
            if let Some((_, &(idx_s_left, n_rows))) = removed.iter().next()
                && idx_s_left < key_cut
            {
                valid_rows.insert(key_cut, (idx_s_left, n_rows));
            }
        };
        pop_back_valid_rows(&mut self.valid_rows_acc, idx_s_cut);
        pop_back_valid_rows(&mut self.valid_rows_jerk, idx_s_cut);
        // Update parameters
        self.len -= ncols;
    }

    /// Reset logical content and validity maps.
    ///
    /// # Parameters
    /// - `keep_idx_s`: when `true`, preserve current global station origin;
    ///   otherwise reset it to `0`.
    ///
    /// # Notes
    /// `amax` is reinitialized to `+inf`; other matrices are kept allocated and may
    /// retain old values outside the active logical window.
    pub fn clear(&mut self, keep_idx_s: bool) {
        self.head_col = 0;
        self.len = 0;
        if !keep_idx_s {
            self.idx_s = 0;
        }
        self.valid_rows_acc.clear();
        self.valid_rows_jerk.clear();
        self.amax.fill(f64::INFINITY);
    }

    // Number the stations from `idx_s_start` on; there are none yet.
    pub(crate) fn start_at(&mut self, idx_s_start: usize) {
        debug_assert!(self.is_empty());
        self.idx_s = idx_s_start;
    }

    /// Compute total row count over station interval in a [`ValidRows`] map.
    ///
    /// Returns:
    /// `sum_{k in [idx_from, idx_to)} valid_rows(k)`.
    fn count_rows(valid_rows: &ValidRows, idx_from: usize, idx_to: usize) -> usize {
        if idx_from >= idx_to {
            return 0;
        }
        let mut n_rows_total: usize = 0;
        for (&idx_right, &(idx_left, n_rows)) in valid_rows.range((Excluded(idx_from), Unbounded)) {
            if idx_left >= idx_to {
                break;
            }
            n_rows_total += (idx_right.min(idx_to) - idx_left.max(idx_from)) * n_rows;
        }
        n_rows_total
    }

    /// Total second-order row count in `[idx_from, idx_to)`.
    pub(crate) fn count_rows_acc(&self, idx_from: usize, idx_to: usize) -> usize {
        Self::count_rows(&self.valid_rows_acc, idx_from, idx_to)
    }

    /// Total third-order row count in `[idx_from, idx_to)`.
    pub(crate) fn count_rows_jerk(&self, idx_from: usize, idx_to: usize) -> usize {
        Self::count_rows(&self.valid_rows_jerk, idx_from, idx_to)
    }

    /// Overwrite first-order bounds in `[idx_from, idx_from + amax_new.len())`.
    ///
    /// # Parameters
    /// - `amax_new`: replacement values.
    /// - `idx_from`: global start station id.
    ///
    /// # Errors
    /// Returns [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if target range is invalid,
    /// or [`ConstraintError::NonPositiveA`](crate::diag::ConstraintError::NonPositiveA) if `amax_new` contains `NaN` or negative values.
    #[cfg(test)]
    pub(crate) fn amax_substitute(
        &mut self,
        amax_new: &[f64],
        idx_from: usize,
    ) -> Result<(), ConstraintError> {
        let ncols_data = amax_new.len();
        self.check_amax_substitute(amax_new, idx_from)?;
        if ncols_data == 0 {
            return Ok(());
        }
        // Step 1. copy old amax
        let start_idx = self.idx(idx_from - self.idx_s);
        let ncols_mat = self.amax.ncols();
        // Step 2. substitute new amax
        let func = |start_idx_: usize, ncols: usize, offset: usize| {
            self.amax
                .columns_mut(start_idx_, ncols)
                .copy_from_slice(&amax_new[offset..(offset + ncols)]);
        };
        Self::circular_process(ncols_mat, start_idx, ncols_data, func);
        Ok(())
    }

    // Check replacement first-order bounds for `[idx_from, idx_from + amax_new.len())`
    // as `amax_substitute` does, without writing them: the range must lie in the
    // stored station window and no value may be `NaN` or negative.
    pub(crate) fn check_amax_substitute(
        &self,
        amax_new: &[f64],
        idx_from: usize,
    ) -> Result<(), ConstraintError> {
        self.check_s_in_bounds(idx_from, amax_new.len())?;
        if amax_new.iter().any(|&v| v.is_nan() || v < 0.0) {
            return Err(ConstraintError::NonPositiveA);
        }
        Ok(())
    }

    /// Bounds on a stationary template's anchor from its zero-parameter-speed endpoint.
    ///
    /// For anchor value `A` at signed distance `D`, the template has
    /// `sqrt(a) * c = A^(3/2) / (4.5 * D^2)`, including at the endpoint.
    /// The other terms in the original jerk row vanish there; substituting
    /// `a = 0` into an ordinary finite-c row would incorrectly drop this limit.
    /// Both the start and end templates have a positive path-jerk limit.
    ///
    /// Returns `(upper, lower)` bounds on the anchor value `A`. Invalid input
    /// and infeasible rows give the crossed pair `(NEG_INFINITY, INFINITY)`,
    /// i.e. an empty interval.
    pub(crate) fn stationary_boundary_jerk_anchor_bounds(
        &self,
        idx_s_boundary: usize,
        ds_anchor: f64,
    ) -> (f64, f64) {
        let distance = ds_anchor.abs();
        if !distance.is_finite() || distance == 0.0 {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let (_, _, jerk_c, _, jerk_max) = self.jerk_constraints_unchecked(idx_s_boundary);
        let mut upper = f64::INFINITY;
        let mut lower = 0.0_f64;
        let distance_cbrt = distance.cbrt();
        let distance_factor = (4.5_f64.cbrt() * distance_cbrt) * distance_cbrt;
        for (&coefficient, &rhs) in jerk_c.iter().zip(jerk_max.iter()) {
            if rhs == f64::INFINITY {
                continue;
            }
            if !rhs.is_finite() || !coefficient.is_finite() {
                return (f64::NEG_INFINITY, f64::INFINITY);
            }
            if coefficient == 0.0 {
                if rhs < 0.0 {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                }
                continue;
            }
            if coefficient > 0.0 && rhs < 0.0 {
                return (f64::NEG_INFINITY, f64::INFINITY);
            }
            if coefficient < 0.0 && rhs >= 0.0 {
                continue;
            }
            // Take cube roots before forming the ratio or D^2, avoiding
            // overflow/underflow when the resulting anchor bound is finite.
            let root_a = (rhs.abs().cbrt() / coefficient.abs().cbrt()) * distance_factor;
            let bound = root_a * root_a;
            if coefficient > 0.0 {
                upper = upper.min(bound);
            } else {
                lower = lower.max(bound);
            }
        }
        // Only compensate for the fixed cbrt/product evaluation above. Do
        // not erase a valid singleton/tiny interval by independently moving
        // two opposite rows inward; the final row audit retains its existing
        // arithmetic allowance for that case.
        let inset = 64.0 * f64::EPSILON;
        let inset_upper = if upper.is_finite() && upper > 0.0 {
            (upper * (1.0 - inset)).next_down().max(0.0)
        } else {
            upper
        };
        let inset_lower = if lower.is_finite() && lower > 0.0 {
            (lower * (1.0 + inset)).next_up()
        } else {
            lower
        };
        if inset_lower <= inset_upper {
            (inset_upper, inset_lower)
        } else {
            (upper, lower)
        }
    }
}

/// Linearized third-order rows, computed for a TOPP3 or COPP3 problem and owned by it.
///
/// Column `k` belongs to station `idx_s_start + k`. Together with `jerk_b` and
/// `jerk_c` of the constraint rows it forms
/// `jerk_a_linear[k]*a[k] + jerk_b[k]*b[k] + jerk_c[k]*c[k] <= jerk_max_linear[k]`.
/// `floor` is the lower bound applied to `a` before `1/sqrt(a)` is evaluated. The
/// stationary-boundary bounds read it back, so both third-order paths floor the
/// same quantity.
#[derive(Clone, Debug)]
pub(crate) struct JerkLinearization {
    idx_s_start: usize,
    jerk_a_linear: DMatrix<f64>,
    jerk_max_linear: DMatrix<f64>,
    floor: f64,
}

impl JerkLinearization {
    // A linearization without stations, as returned for an empty reference profile.
    pub(crate) fn empty(idx_s_start: usize, floor: f64) -> Self {
        Self {
            idx_s_start,
            jerk_a_linear: DMatrix::zeros(0, 0),
            jerk_max_linear: DMatrix::zeros(0, 0),
            floor,
        }
    }

    // Stations `[start, end)` covered by the rows.
    #[inline]
    pub(crate) fn idx_s_range(&self) -> (usize, usize) {
        (
            self.idx_s_start,
            self.idx_s_start + self.jerk_a_linear.ncols(),
        )
    }

    // Test fixtures that read no linearized rows: no stations, default floor.
    #[cfg(test)]
    pub(crate) fn none() -> Self {
        Self::empty(0, EPSILON_NUMERIC)
    }

    // Test fixtures: the view of `constraints` with these rows and without a
    // working copy of the first-order bounds.
    #[cfg(test)]
    pub(crate) fn rows<'a>(&'a self, constraints: &'a Constraints) -> Rows3<'a> {
        Rows3::new(constraints, self, None)
    }
}

/// Read-only view of the rows that third-order solvers read.
///
/// The view joins the borrowed constraint rows with data the problem owns: the
/// linearized third-order rows, and in sequential convex programming with
/// `amax_substitute` a working copy `(idx_s_start, values)` of the first-order
/// bounds. Where the working copy covers a station, its value replaces `amax`.
/// The constraint rows themselves are never modified.
#[derive(Clone, Copy)]
pub(crate) struct Rows3<'a> {
    constraints: &'a Constraints,
    linear: &'a JerkLinearization,
    amax: Option<(usize, &'a [f64])>,
}

impl<'a> Rows3<'a> {
    // View of `constraints` with the linearized rows `linear` and an optional
    // working copy `amax = (idx_s_start, values)` of the first-order bounds.
    #[inline(always)]
    pub(crate) fn new(
        constraints: &'a Constraints,
        linear: &'a JerkLinearization,
        amax: Option<(usize, &'a [f64])>,
    ) -> Self {
        Self {
            constraints,
            linear,
            amax,
        }
    }

    /// First-order upper bound at `idx_s`, taken from the working copy where it
    /// covers the station.
    ///
    /// # Preconditions
    /// Caller must guarantee that `idx_s` is within the stored station window.
    #[inline(always)]
    pub(crate) fn amax_unchecked(&self, idx_s: usize) -> f64 {
        self.constraints
            .amax_with_override_unchecked(self.amax, idx_s)
    }

    /// Linearized third-order rows at station `idx_s` without bounds checking.
    ///
    /// # Returns
    /// `(jerk_a_linear, jerk_b, jerk_c, jerk_max_linear)`, each a `valid_rows x 1` view.
    ///
    /// # Preconditions
    /// Caller must guarantee that `idx_s` is within the stored station window and,
    /// when the station has third-order rows, within the linearized range.
    #[inline(always)]
    pub(crate) fn jerk_linear_constraints_unchecked(
        &self,
        idx_s: usize,
    ) -> (
        InputMatrix<'a>,
        InputMatrix<'a>,
        InputMatrix<'a>,
        InputMatrix<'a>,
    ) {
        let constraints = self.constraints;
        debug_assert!(
            constraints.check_s_in_bounds(idx_s, 1).is_ok(),
            "jerk_linear_constraints_unchecked called with out-of-bounds idx_s={idx_s}"
        );
        let valid_rows = Constraints::valid_row_count_at(&constraints.valid_rows_jerk, idx_s);
        let idx = constraints.idx(idx_s - constraints.idx_s);
        let jerk_b = constraints.jerk_b.view((0, idx), (valid_rows, 1));
        let jerk_c = constraints.jerk_c.view((0, idx), (valid_rows, 1));
        if valid_rows == 0 {
            // Nothing was linearized here: empty views need no linearized column.
            return (
                constraints.jerk_a.view((0, idx), (0, 1)),
                jerk_b,
                jerk_c,
                constraints.jerk_max.view((0, idx), (0, 1)),
            );
        }
        debug_assert!(
            idx_s >= self.linear.idx_s_start
                && idx_s - self.linear.idx_s_start < self.linear.jerk_a_linear.ncols(),
            "jerk_linear_constraints_unchecked called outside linearized range: idx_s={idx_s}, valid={:?}",
            self.linear.idx_s_range()
        );
        let col = idx_s - self.linear.idx_s_start;
        (
            self.linear.jerk_a_linear.view((0, col), (valid_rows, 1)),
            jerk_b,
            jerk_c,
            self.linear.jerk_max_linear.view((0, col), (valid_rows, 1)),
        )
    }

    /// Linearized third-order rows at station `idx_s`.
    ///
    /// # Returns
    /// `(jerk_a_linear, jerk_b, jerk_c, jerk_max_linear)`, each a `valid_rows x 1` view.
    ///
    /// # Errors
    /// - [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if `idx_s` is outside the stored station window.
    /// - [`ConstraintError::LinearJerkNotAvailable`](crate::diag::ConstraintError::LinearJerkNotAvailable) if `idx_s` is outside the linearized range.
    #[allow(clippy::type_complexity)]
    pub(crate) fn get_jerk_linear_constraints(
        &self,
        idx_s: usize,
    ) -> Result<
        (
            InputMatrix<'a>,
            InputMatrix<'a>,
            InputMatrix<'a>,
            InputMatrix<'a>,
        ),
        ConstraintError,
    > {
        self.constraints.check_s_in_bounds(idx_s, 1)?;
        let valid_range = self.linear.idx_s_range();
        if idx_s < valid_range.0 || idx_s >= valid_range.1 {
            return Err(ConstraintError::LinearJerkNotAvailable { idx_s, valid_range });
        }
        Ok(self.jerk_linear_constraints_unchecked(idx_s))
    }

    // Forwarders to the constraint rows, which the working data leaves unchanged.
    // None of them reads `amax`: first-order bounds go through the getters above.
    #[inline(always)]
    pub(crate) fn s_unchecked(&self, idx_s: usize) -> f64 {
        self.constraints.s_unchecked(idx_s)
    }

    #[inline]
    pub(crate) fn s_vec(
        &self,
        idx_s_from: usize,
        idx_s_to: usize,
    ) -> Result<Vec<f64>, ConstraintError> {
        self.constraints.s_vec(idx_s_from, idx_s_to)
    }

    #[inline(always)]
    pub(crate) fn check_s_in_bounds(
        &self,
        idx_left: usize,
        len: usize,
    ) -> Result<(), ConstraintError> {
        self.constraints.check_s_in_bounds(idx_left, len)
    }

    #[inline]
    pub(crate) fn count_rows_acc(&self, idx_from: usize, idx_to: usize) -> usize {
        self.constraints.count_rows_acc(idx_from, idx_to)
    }

    #[inline]
    pub(crate) fn count_rows_jerk(&self, idx_from: usize, idx_to: usize) -> usize {
        self.constraints.count_rows_jerk(idx_from, idx_to)
    }

    #[inline(always)]
    pub(crate) fn acc_constraints_unchecked(
        &self,
        idx_s: usize,
    ) -> (InputMatrix<'a>, InputMatrix<'a>, InputMatrix<'a>) {
        self.constraints.acc_constraints_unchecked(idx_s)
    }

    #[inline(always)]
    pub(crate) fn jerk_constraints_unchecked(
        &self,
        idx_s: usize,
    ) -> (
        InputMatrix<'a>,
        InputMatrix<'a>,
        InputMatrix<'a>,
        InputMatrix<'a>,
        InputMatrix<'a>,
    ) {
        self.constraints.jerk_constraints_unchecked(idx_s)
    }

    #[inline(always)]
    pub(crate) fn stationary_boundary_jerk_anchor_bounds(
        &self,
        idx_s_boundary: usize,
        ds_anchor: f64,
    ) -> (f64, f64) {
        self.constraints
            .stationary_boundary_jerk_anchor_bounds(idx_s_boundary, ds_anchor)
    }

    /// Derive equivalent scalar bounds for stationary boundary handling in TOPP3.
    ///
    /// # Purpose
    /// Condenses first/second/third-order constraints over a stationary boundary
    /// stencil into a single interval bound on one representative `a` variable.
    ///
    /// # Returns
    /// `(amax_stationary, amin_stationary)` such that:
    /// - forward (`REV = false`): `amin <= a[num_stationary] <= amax`
    /// - reverse (`REV = true`): `amin <= a[n - num_stationary] <= amax`
    ///
    /// Returns `(<= 0)` when prerequisite station range is unavailable.
    pub(crate) fn stationary_constraint_topp3<const REV: bool>(
        &self,
        a_linear: &[f64],
        idx_s_start: usize,
        num_stationary: usize,
    ) -> (f64, f64) {
        if num_stationary == 0 {
            return (f64::INFINITY, 0.0);
        }
        let n = a_linear.len() - 1;
        let (id_start, id_a) = if REV {
            if self
                .check_s_in_bounds(idx_s_start + n - num_stationary, num_stationary + 1)
                .is_err()
            {
                return (f64::INFINITY, 0.0);
            }
            (n, n - num_stationary)
        } else {
            if self
                .check_s_in_bounds(idx_s_start, num_stationary + 1)
                .is_err()
            {
                return (f64::INFINITY, 0.0);
            }
            (0, num_stationary)
        };
        // Preconditions already verified above, so `*_unchecked` access is valid here.
        let s_start = self.s_unchecked(idx_s_start + id_start);
        let amax_b = self.amax_unchecked(idx_s_start + id_start);
        if amax_b != f64::INFINITY && !(amax_b.is_finite() && amax_b >= 0.0) {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let (_, _, acc_max_b) = self.acc_constraints_unchecked(idx_s_start + id_start);
        if acc_max_b
            .iter()
            .any(|&m| m != f64::INFINITY && !(m.is_finite() && m >= 0.0))
        {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let ds_stationary = self.s_unchecked(idx_s_start + id_a) - s_start;
        let (mut amax_stationary, mut amin_stationary) =
            self.stationary_boundary_jerk_anchor_bounds(idx_s_start + id_start, ds_stationary);
        if amax_stationary < amin_stationary {
            return (amax_stationary, amin_stationary);
        }

        // ds2start_alpha is the collection of (ds_to_start=s_curr-s_start, alpha) for each stationary interval
        let map_ds2start_alpha = |i_s: (usize, &f64)| {
            // Input: (i_s: (i, &a_linear_curr))
            let s = self.s_unchecked(idx_s_start + i_s.0);
            let ds_to_start = s - s_start;
            let mut alpha = ds_to_start / ds_stationary;
            alpha *= alpha.cbrt();
            // Floor `a`, not `sqrt(a)`: flooring the root squares the effective floor
            // on `a` (1e-10 on the root == 1e-20 on `a`) and inflates `a^{-3/2}` by
            // 1e15. `linearize_constraint_3order_with_floor` floors `a` directly, so
            // both third-order paths must use the same recorded floor.
            let a_linear_half = 1.0 / i_s.1.max(self.linear.floor).sqrt();
            let a_linear_one_half = a_linear_half * a_linear_half * a_linear_half;
            (i_s.0, ds_to_start, alpha, a_linear_half, a_linear_one_half)
        };
        // (i, ds_to_start, alpha, a_linear_half, a_linear_one_half)
        let vec_prepare: Vec<(usize, f64, f64, f64, f64)> = if REV {
            a_linear
                .iter()
                .enumerate()
                .rev()
                .skip(1)
                .take(num_stationary)
                .map(map_ds2start_alpha)
                .collect()
        } else {
            a_linear
                .iter()
                .enumerate()
                .skip(1)
                .take(num_stationary)
                .map(map_ds2start_alpha)
                .collect()
        };
        // 1st-order constraints at the start
        for (i, _, alpha, _, _) in &vec_prepare {
            let amax_curr = self.amax_unchecked(idx_s_start + i);
            if amax_curr.is_finite() {
                amax_stationary = amax_stationary.min(amax_curr / alpha);
            }
        }
        // 2nd-order constraints at the start
        for (i, ds_to_start, alpha, _, _) in &vec_prepare {
            let (acc_a, acc_b, acc_max) = self.acc_constraints_unchecked(idx_s_start + i);
            izip!(acc_a.iter(), acc_b.iter(), acc_max.iter()).for_each(
                |(&a_coeff, &b_coeff, &amax_curr)| {
                    if amax_curr.is_finite() {
                        let coef = (a_coeff + b_coeff / (1.5 * ds_to_start)) * alpha;
                        // This coefficient has physical units. A tiny
                        // nonzero value can still impose a finite bound
                        // on a large anchor; an absolute zero threshold
                        // would discard constraints after a unit change.
                        if coef > 0.0 {
                            amax_stationary = amax_stationary.min(amax_curr / coef);
                        } else if coef < 0.0 {
                            amin_stationary = amin_stationary.max(amax_curr / coef);
                        }
                    }
                },
            );
        }
        // 3rd-order constraints at the start
        for &(i, ds_to_start, alpha, a_linear_half, a_linear_one_half) in &vec_prepare {
            let (jerk_a, jerk_b, jerk_c, jerk_d, jerk_max) =
                self.jerk_constraints_unchecked(idx_s_start + i);
            for (&a_coeff, &b_coeff, &c_coeff, &d_coeff, &jmax_curr) in izip!(
                jerk_a.iter(),
                jerk_b.iter(),
                jerk_c.iter(),
                jerk_d.iter(),
                jerk_max.iter()
            ) {
                if jmax_curr.is_finite() {
                    let coeff: f64 = (a_coeff
                        + b_coeff / (1.5 * ds_to_start)
                        + c_coeff / (4.5 * ds_to_start * ds_to_start)
                        + 0.5 * jmax_curr * a_linear_one_half)
                        * alpha;
                    // Use the same nonzero-row rule as the acceleration
                    // bounds above; small magnitude is not a zero row.
                    if coeff > 0.0 {
                        amax_stationary = amax_stationary
                            .min(((1.5 * jmax_curr).madd(a_linear_half, -d_coeff)) / coeff);
                    } else if coeff < 0.0 {
                        amin_stationary = amin_stationary
                            .max(((1.5 * jmax_curr).madd(a_linear_half, -d_coeff)) / coeff);
                    }
                }
            }
        }

        (amax_stationary, amin_stationary)
    }
}

impl Constraints {
    /// Evaluate maximum violation magnitudes of the TOPP2 constraints for a profile.
    ///
    /// `a_profile` holds `a = s_dot^2` on the stations starting at `idx_s_start`.
    /// The path acceleration of each interval is reconstructed from it by the
    /// TOPP2 relation `b[k] = (a[k+1] - a[k]) / (2 * ds[k])`, and the acceleration
    /// rows of both endpoint stations are checked against that interval's `b`.
    ///
    /// # Returns
    /// `(exceed_1order, exceed_2order)`, each `<= 0` when fully feasible and
    /// positive when violated. The first-order term covers `0 <= a[k] <= amax[k]`.
    /// Returns `NaN`s if the station range is unavailable or `b` cannot be
    /// reconstructed from `a_profile`, e.g. because it contains a non-finite value.
    ///
    /// A solver meets active limits only within its tolerance, so compare the values
    /// of a solved profile with a small positive tolerance rather than with `0`.
    pub fn exceed_topp2(&self, idx_s_start: usize, a_profile: &[f64]) -> (f64, f64) {
        if !a_profile.iter().all(|v| v.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        let Some(idx_s_end) = idx_s_start.checked_add(a_profile.len()) else {
            return (f64::NAN, f64::NAN);
        };
        let Ok(s) = self.s_vec(idx_s_start, idx_s_end) else {
            return (f64::NAN, f64::NAN);
        };
        let Ok(b_profile) = a_to_b_topp2(&s, a_profile) else {
            return (f64::NAN, f64::NAN);
        };
        let mut excced_1order = -a_profile
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b))
            .min(0.0);
        for (i, &a) in a_profile.iter().enumerate() {
            let idx_s = idx_s_start + i;
            let amax_curr = self.amax_unchecked(idx_s);
            if amax_curr.is_finite() {
                let val = a - amax_curr;
                if !val.is_finite() {
                    excced_1order = f64::NAN;
                } else if !excced_1order.is_nan() {
                    excced_1order = excced_1order.max(val);
                }
            }
        }
        let mut excced_2order: f64 = 0.0;
        for (i, (a, &b)) in a_profile.windows(2).zip(b_profile.iter()).enumerate() {
            let idx_s = idx_s_start + i;
            let (acc_a_curr, acc_b_curr, acc_max_curr) = self.acc_constraints_unchecked(idx_s);
            for (&acc_a, &acc_b, &acc_max) in
                izip!(acc_a_curr.iter(), acc_b_curr.iter(), acc_max_curr.iter())
            {
                if acc_max.is_finite() {
                    let val = acc_a.madd(a[0], acc_b * b) - acc_max;
                    if !val.is_finite() {
                        excced_2order = f64::NAN;
                    } else if !excced_2order.is_nan() {
                        excced_2order = excced_2order.max(val);
                    }
                }
            }
            let (acc_a_next, acc_b_next, acc_max_next) = self.acc_constraints_unchecked(idx_s + 1);
            for (&acc_a, &acc_b, &acc_max) in
                izip!(acc_a_next.iter(), acc_b_next.iter(), acc_max_next.iter())
            {
                if acc_max.is_finite() {
                    let val = acc_a.madd(a[1], acc_b * b) - acc_max;
                    if !val.is_finite() {
                        excced_2order = f64::NAN;
                    } else if !excced_2order.is_nan() {
                        excced_2order = excced_2order.max(val);
                    }
                }
            }
        }

        (excced_1order, excced_2order)
    }

    /// Evaluate maximum violation magnitudes of the TOPP3 constraints for a profile.
    ///
    /// The third-order term uses the original `sqrt(a)` form, not the linearized
    /// one, so this certifies the profile that is actually delivered rather than
    /// the model the solver optimized. Run it after any post-processing such as
    /// [`force_positive_a`](crate::solver::topp3_socp::force_positive_a), which rewrites
    /// `a` and `b` without knowing about the acceleration and jerk limits.
    ///
    /// The third-order term covers only the intervals the solver models with a
    /// constant `c`, i.e. it skips the two stationary blocks. There `b` follows the
    /// `sdddot`-constant law and `c = 2a/(9 d^2)`, so a finite difference of `b`
    /// across a block edge overestimates `c` by a factor of three and would report
    /// a violation that the model never claimed.
    ///
    /// # Returns
    /// `(exceed_1order, exceed_2order, exceed_3order)`, each `<= 0` when fully
    /// feasible and positive when violated. Returns `NaN`s if the station range is
    /// unavailable, the two profiles disagree in length, or either profile
    /// contains a non-finite value.
    ///
    /// A solver meets active limits only within its tolerance, so compare the values
    /// of a solved profile with a small positive tolerance rather than with `0`.
    pub fn exceed_topp3(
        &self,
        idx_s_start: usize,
        a_profile: &[f64],
        b_profile: &[f64],
        num_stationary: (usize, usize),
    ) -> (f64, f64, f64) {
        let n = a_profile.len();
        if n < 2
            || b_profile.len() != n
            || !a_profile.iter().chain(b_profile).all(|v| v.is_finite())
        {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        if num_stationary
            .0
            .checked_add(num_stationary.1)
            .and_then(|sum| sum.checked_add(2))
            .is_none_or(|min_n| n < min_n)
        {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let Some(idx_s_end) = idx_s_start.checked_add(n) else {
            return (f64::NAN, f64::NAN, f64::NAN);
        };
        let Ok(s) = self.s_vec(idx_s_start, idx_s_end) else {
            return (f64::NAN, f64::NAN, f64::NAN);
        };

        // First order: 0 <= a[k] <= amax[k].
        let mut exceed_1order: f64 = 0.0;
        for (i, &a) in a_profile.iter().enumerate() {
            if !a.is_finite() {
                exceed_1order = f64::NAN;
            } else if !exceed_1order.is_nan() {
                exceed_1order = exceed_1order.max(-a);
            }
            let amax = self.amax_unchecked(idx_s_start + i);
            if amax.is_finite() {
                let val = a - amax;
                if !val.is_finite() {
                    exceed_1order = f64::NAN;
                } else if !exceed_1order.is_nan() {
                    exceed_1order = exceed_1order.max(val);
                }
            }
        }

        // Second order: acc_a * a[k] + acc_b * b[k] <= acc_max.
        let mut exceed_2order: f64 = 0.0;
        for (i, (&a, &b)) in a_profile.iter().zip(b_profile.iter()).enumerate() {
            let (acc_a, acc_b, acc_max) = self.acc_constraints_unchecked(idx_s_start + i);
            for (&r_a, &r_b, &r_max) in izip!(acc_a.iter(), acc_b.iter(), acc_max.iter()) {
                if r_max.is_finite() {
                    let val = r_a.madd(a, r_b * b) - r_max;
                    if !val.is_finite() {
                        exceed_2order = f64::NAN;
                    } else if !exceed_2order.is_nan() {
                        exceed_2order = exceed_2order.max(val);
                    }
                }
            }
        }

        // Third order: sqrt(a[k]) * (jerk_a * a[k] + jerk_b * b[k] + jerk_c * c + jerk_d) <= jerk_max.
        // Each interval contributes its own `c` at both of its endpoints, matching
        // how the solver emits the rows.
        let mut exceed_3order: f64 = 0.0;
        let k_first = num_stationary.0;
        let k_last = n - 1 - num_stationary.1;
        for k in k_first..k_last {
            let ds = s[k + 1] - s[k];
            if ds <= 0.0 {
                return (f64::NAN, f64::NAN, f64::NAN);
            }
            let c = (b_profile[k + 1] - b_profile[k]) / ds;
            for i in [k, k + 1] {
                let a = a_profile[i];
                // Negative `a` is already reported by the first-order term, and
                // sqrt() of it would poison the maximum. Non-finite input was
                // rejected above, because f64::max drops NaN.
                if a < 0.0 {
                    continue;
                }
                let b = b_profile[i];
                let a_sqrt = a.sqrt();
                let (jerk_a, jerk_b, jerk_c, jerk_d, jerk_max) =
                    self.jerk_constraints_unchecked(idx_s_start + i);
                for (&r_a, &r_b, &r_c, &r_d, &r_max) in izip!(
                    jerk_a.iter(),
                    jerk_b.iter(),
                    jerk_c.iter(),
                    jerk_d.iter(),
                    jerk_max.iter()
                ) {
                    if r_max.is_finite() {
                        let base = r_a.madd(a, r_b * b);
                        let inner = if r_c == 0.0 {
                            base + r_d
                        } else {
                            r_c.madd(c, base) + r_d
                        };
                        let val = a_sqrt.madd(inner, -r_max);
                        if !val.is_finite() {
                            exceed_3order = f64::NAN;
                        } else if !exceed_3order.is_nan() {
                            exceed_3order = exceed_3order.max(val);
                        }
                    }
                }
            }
        }

        (exceed_1order, exceed_2order, exceed_3order)
    }

    /// Test-only projection of `a_ori` toward feasible profile `a_fea` for TOPP2.
    ///
    /// # Returns
    /// Interpolation factor applied to `a_ori` (in `[0, 1]` in typical cases).
    ///
    /// # Errors
    /// Returns [`ConstraintError::InfeasibleReference`](crate::diag::ConstraintError::InfeasibleReference) if provided `a_fea` itself
    /// violates active constraints.
    #[cfg(test)]
    pub(crate) fn project_to_feasible_topp2(
        &self,
        a_ori: &mut [f64],
        a_fea: &[f64],
        idx_s_start: usize,
    ) -> Result<f64, ConstraintError> {
        if a_ori.len() != a_fea.len() {
            return Err(ConstraintError::NoMatchDimensions);
        }
        if a_ori.is_empty() {
            return Ok(1.0);
        }
        if a_ori.len() == 1 {
            let a_ori = a_ori.first_mut().unwrap();
            let a_fea = a_fea.first().unwrap();
            return if (*a_ori - a_fea).abs() > EPSILON_NUMERIC {
                *a_ori = *a_fea;
                Ok(0.0)
            } else {
                return Ok(1.0);
            };
        }
        // Modify a_ori to meet the boundary conditions
        let s = self
            .s_vec(idx_s_start, idx_s_start + a_ori.len())
            .map_err(|_| ConstraintError::NoGivenQInfo)?;
        let delta_a0 = a_fea.first().unwrap() - a_ori.first().unwrap();
        let delta_af = a_fea.last().unwrap() - a_ori.last().unwrap();
        // linear interpolation
        let &s0 = s.first().unwrap();
        let ds_tol_down = 1.0 / (s.last().unwrap() - s0);
        for (a_ori, &s) in a_ori.iter_mut().zip(s.iter()) {
            let alpha = (s - s0) * ds_tol_down;
            *a_ori += alpha * delta_af + (1.0 - alpha) * delta_a0;
        }
        // Project: first-order
        let mut alpha: f64 = 1.0;
        for (i, (&a_o, &a_f)) in a_ori.iter().zip(a_fea.iter()).enumerate() {
            let idx_s = idx_s_start + i;
            let amax_curr = self.amax_unchecked(idx_s);
            if amax_curr.is_finite() {
                let exceed_ori = a_o - amax_curr;
                let exceed_fea = a_f - amax_curr;
                if exceed_fea > 0.0 {
                    crate::diag::copp_log!(
                        crate::diag::Verbosity::Debug,
                        "a_ori[{i}] = {a_o}, a_fea[{i}] = {a_f}, amax_curr = {amax_curr}"
                    );
                    return Err(ConstraintError::InfeasibleReference);
                }
                if exceed_ori > 0.0 {
                    alpha = alpha.min(-exceed_fea / (exceed_ori - exceed_fea));
                }
            }
        }
        // Project: second-order
        let b_ori = a_to_b_topp2(&s, a_ori).map_err(|_| ConstraintError::NoMatchDimensions)?;
        let b_fea = a_to_b_topp2(&s, a_fea).map_err(|_| ConstraintError::NoMatchDimensions)?;
        for (i, (a_o, a_f, &b_o, &b_f)) in izip!(
            a_ori.windows(2),
            a_fea.windows(2),
            b_ori.iter(),
            b_fea.iter()
        )
        .enumerate()
        {
            let idx_s = idx_s_start + i;
            let (acc_a_curr, acc_b_curr, acc_max_curr) = self.acc_constraints_unchecked(idx_s);
            for (&acc_a, &acc_b, &acc_max) in
                izip!(acc_a_curr.iter(), acc_b_curr.iter(), acc_max_curr.iter())
            {
                if acc_max.is_finite() {
                    let exceed_ori = acc_a.madd(a_o[0], acc_b * b_o) - acc_max;
                    let exceed_fea = acc_a.madd(a_f[0], acc_b * b_f) - acc_max;
                    if exceed_fea > 0.0 {
                        crate::diag::copp_log!(
                            crate::diag::Verbosity::Debug,
                            "a_ori[{}] = {}, b_ori[{}] = {}, exceed_ori={}, a_fea[{}] = {}, b_fea[{}] = {}, exceed_fea = {}",
                            i,
                            a_o[0],
                            i,
                            b_o,
                            exceed_ori,
                            i,
                            a_f[0],
                            i,
                            b_f,
                            exceed_fea
                        );
                        return Err(ConstraintError::InfeasibleReference);
                    }
                    if exceed_ori > 0.0 {
                        alpha = alpha.min(-exceed_fea / (exceed_ori - exceed_fea));
                    }
                }
            }
            let (acc_a_next, acc_b_next, acc_max_next) = self.acc_constraints_unchecked(idx_s + 1);
            for (&acc_a, &acc_b, &acc_max) in
                izip!(acc_a_next.iter(), acc_b_next.iter(), acc_max_next.iter())
            {
                if acc_max.is_finite() {
                    let exceed_ori = acc_a.madd(a_o[1], acc_b * b_o) - acc_max;
                    let exceed_fea = acc_a.madd(a_f[1], acc_b * b_f) - acc_max;
                    if exceed_fea > 0.0 {
                        crate::diag::copp_log!(
                            crate::diag::Verbosity::Debug,
                            "a_ori[{}] = {}, b_ori[{}] = {}, exceed_ori={}, a_fea[{}] = {}, b_fea[{}] = {}, exceed_fea = {}",
                            i + 1,
                            a_o[1],
                            i,
                            b_o,
                            exceed_ori,
                            i + 1,
                            a_f[1],
                            i,
                            b_f,
                            exceed_fea
                        );
                        return Err(ConstraintError::InfeasibleReference);
                    }
                    if exceed_ori > 0.0 {
                        alpha = alpha.min(-exceed_fea / (exceed_ori - exceed_fea));
                    }
                }
            }
        }
        alpha = 1.0 - alpha;
        for (a_o, a_f) in a_ori.iter_mut().zip(a_fea.iter()) {
            *a_o = alpha.madd(a_f - *a_o, *a_o);
        }

        Ok(alpha)
    }

    /// Expand second-order TOPP2 constraints at edge `idx_s -> idx_s+1` into linear form.
    ///
    /// # Output format
    /// Push tuples `(coef_left, coef_right, rhs)` into `a_b`.
    /// - `REV = false`: `coef_left * a[idx_s] + coef_right * a[idx_s+1] <= rhs`
    /// - `REV = true`:  `coef_left * a[idx_s+1] + coef_right * a[idx_s] <= rhs`
    ///
    /// The function appends rows and does not clear `a_b`.
    pub(crate) fn fill_acc_topp2<const REV: bool>(
        &self,
        a_b: &mut Vec<(f64, f64, f64)>,
        idx_s: usize,
    ) {
        let ds_double_down = 0.5 / (self.s_unchecked(idx_s + 1) - self.s_unchecked(idx_s));
        let (acc_a_curr, acc_b_curr, acc_max_curr) = self.acc_constraints_unchecked(idx_s);
        let (acc_a_next, acc_b_next, acc_max_next) = self.acc_constraints_unchecked(idx_s + 1);
        if REV {
            for (&acc_a, &acc_b, &acc_max) in
                izip!(acc_a_curr.iter(), acc_b_curr.iter(), acc_max_curr.iter())
            {
                // acc_a * a_curr + acc_b * b_curr <= acc_max
                // acc_a * a_curr + acc_b * (a_next - a_curr) * ds_double_down <= acc_max
                // acc_b * ds_double_down * a_next + (acc_a - acc_b * ds_double_down) * a_curr <= acc_max
                if acc_max.is_finite() {
                    let acc_b_scaled = acc_b * ds_double_down;
                    a_b.push((acc_b_scaled, acc_a - acc_b_scaled, acc_max));
                }
            }
            for (&acc_a, &acc_b, &acc_max) in
                izip!(acc_a_next.iter(), acc_b_next.iter(), acc_max_next.iter())
            {
                // acc_a * a_next + acc_b * b_curr <= acc_max
                // acc_a * a_next + acc_b * (a_next - a_curr) * ds_double_down <= acc_max
                // (acc_a +acc_b * ds_double_down) * a_next - acc_b * ds_double_down *a_curr <= acc_max
                if acc_max.is_finite() {
                    let acc_b_scaled = acc_b * ds_double_down;
                    a_b.push((acc_a + acc_b_scaled, -acc_b_scaled, acc_max));
                }
            }
        } else {
            for (&acc_a, &acc_b, &acc_max) in
                izip!(acc_a_curr.iter(), acc_b_curr.iter(), acc_max_curr.iter())
            {
                // acc_a * a_curr + acc_b * b_curr <= acc_max
                // acc_a * a_curr + acc_b * (a_next - a_curr) * ds_double_down <= acc_max
                // acc_b * ds_double_down * a_next + (acc_a - acc_b * ds_double_down) * a_curr <= acc_max
                if acc_max.is_finite() {
                    let acc_b_scaled = acc_b * ds_double_down;
                    a_b.push((acc_a - acc_b_scaled, acc_b_scaled, acc_max));
                }
            }
            for (&acc_a, &acc_b, &acc_max) in
                izip!(acc_a_next.iter(), acc_b_next.iter(), acc_max_next.iter())
            {
                // acc_a * a_next + acc_b * b_curr <= acc_max
                // acc_a * a_next + acc_b * (a_next - a_curr) * ds_double_down <= acc_max
                // (acc_a +acc_b * ds_double_down) * a_next - acc_b * ds_double_down *a_curr <= acc_max
                if acc_max.is_finite() {
                    let acc_b_scaled = acc_b * ds_double_down;
                    a_b.push((-acc_b_scaled, acc_a + acc_b_scaled, acc_max));
                }
            }
        }
    }
}

/// The mode for popping constraints.
pub enum ModePopConstraints {
    /// [`ModePopConstraints::CutAtIdxS`](crate::constraints::ModePopConstraints::CutAtIdxS)`(cut)`: keep stations with `id >= cut` or `id < cut`.
    CutAtIdxS(usize),
    /// [`ModePopConstraints::PopNCols`](crate::constraints::ModePopConstraints::PopNCols)`(n)`: remove first or last `n` logical stations.
    PopNCols(usize),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_segment_row_count_keeps_exclusive_right_and_ignored_left() {
        let mut rows = ValidRows::new();
        for idx in [0, 7, usize::MAX] {
            assert_eq!(Constraints::valid_row_count_at(&rows, idx), 0);
        }

        rows.insert(10, (4, 3));
        // The original query uses only right endpoints, even before the
        // stored left endpoint. An extra left test would change its contract.
        for idx in [0, 3, 4, 9] {
            assert_eq!(Constraints::valid_row_count_at(&rows, idx), 3);
        }
        for idx in [10, 11, usize::MAX] {
            assert_eq!(Constraints::valid_row_count_at(&rows, idx), 0);
        }
        rows.insert(10, (4, 0));
        assert_eq!(Constraints::valid_row_count_at(&rows, 9), 0);

        rows.clear();
        rows.insert(4, (0, 2));
        rows.insert(7, (4, 0));
        rows.insert(11, (7, 5));
        for (idx, expected) in [
            (0, 2),
            (3, 2),
            (4, 0),
            (6, 0),
            (7, 5),
            (10, 5),
            (11, 0),
            (usize::MAX, 0),
        ] {
            assert_eq!(Constraints::valid_row_count_at(&rows, idx), expected);
        }

        rows.clear();
        rows.insert(0, (0, 9));
        assert_eq!(Constraints::valid_row_count_at(&rows, 0), 0);
    }

    #[test]
    fn circular_non_power_capacity_preserves_constraint_columns() -> Result<(), ConstraintError> {
        fn append(constraints: &mut Constraints, s: &[f64]) -> Result<(), ConstraintError> {
            let start = constraints.idx_s_end();
            constraints.with_s(s)?;
            let row = |offset: f64| DMatrix::from_fn(1, s.len(), |_, col| s[col] + offset);
            constraints.amax_substitute(row(10.0).as_slice(), start)?;
            constraints.with_constraint_2order(
                &row(20.0).as_view(),
                &row(30.0).as_view(),
                &row(40.0).as_view(),
                start,
                false,
            )?;
            let d = DMatrix::from_fn(1, s.len(), |_, col| -s[col] - 80.0);
            let limit = DMatrix::from_element(1, s.len(), 2.0);
            constraints.with_constraint_3order(
                &row(50.0).as_view(),
                &row(60.0).as_view(),
                &row(70.0).as_view(),
                &d.as_view(),
                &limit.as_view(),
                start,
                false,
            )?;
            Ok(())
        }

        fn check(constraints: &Constraints, expected: &[f64]) -> Result<(), ConstraintError> {
            let start = constraints.idx_s_start();
            let ones = vec![1.0; expected.len()];
            let linear =
                constraints.linearize_constraint_3order_with_floor(&ones, start, 1.0e-10)?;
            let rows = linear.rows(constraints);
            assert_eq!(constraints.s_vec(start, start + expected.len())?, expected);
            for (offset, &s) in expected.iter().enumerate() {
                let id = start + offset;
                assert_eq!(constraints.get_s(id)?, s);
                assert_eq!(constraints.get_amax(id)?, s + 10.0);
                let (a, b, rhs) = constraints.get_acc_constraints(id)?;
                assert_eq!(a.shape(), (1, 1));
                assert_eq!(
                    (a[(0, 0)], b[(0, 0)], rhs[(0, 0)]),
                    (s + 20.0, s + 30.0, s + 40.0)
                );
                let (a, b, c, rhs) = rows.get_jerk_linear_constraints(id)?;
                assert_eq!(a.shape(), (1, 1));
                // At a_linear=1 and J=2, affine a gains 1 and RHS is 3-d.
                assert_eq!(
                    (a[(0, 0)], b[(0, 0)], c[(0, 0)], rhs[(0, 0)]),
                    (s + 51.0, s + 60.0, s + 70.0, s + 83.0)
                );
            }
            Ok(())
        }

        let mut constraints = Constraints::with_capacity(7).unwrap();
        append(&mut constraints, &[0.0, 1.0, 2.0])?;
        constraints.pop_front(ModePopConstraints::PopNCols(2));
        append(&mut constraints, &[3.0, 4.0, 5.0])?;
        constraints.pop_front(ModePopConstraints::PopNCols(2));
        append(&mut constraints, &[6.0, 7.0])?;
        assert_eq!((constraints.capacity_col, constraints.head_col), (7, 4));
        check(&constraints, &[4.0, 5.0, 6.0, 7.0])?;

        // Verify pop_back addressing and valid-row cut behavior on a wrapped ring buffer.
        let mut back = constraints.clone();
        back.pop_back(ModePopConstraints::PopNCols(1));
        assert!(back.get_amax(7).is_err());
        assert_eq!(back.s_vec(4, 7)?, [4.0, 5.0, 6.0]);
        assert_eq!(back.amax_vec(4, 7)?, [14.0, 15.0, 16.0]);
        back.with_s(&[7.0, 8.0][..])?;
        back.amax_substitute(&[17.0, 18.0], 7)?;
        assert_eq!((back.capacity_col, back.head_col), (7, 4));
        assert_eq!(back.s_vec(4, 9)?, [4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(back.amax_vec(4, 9)?, [14.0, 15.0, 16.0, 17.0, 18.0]);

        // The main wrap fixture keeps valid physical rows and checks all of them.
        append(&mut constraints, &[8.0])?;
        assert_eq!((constraints.capacity_col, constraints.head_col), (7, 4));
        check(&constraints, &[4.0, 5.0, 6.0, 7.0, 8.0])?;
        constraints.pop_front(ModePopConstraints::PopNCols(3));
        assert_eq!(constraints.head_col, 0);
        check(&constraints, &[7.0, 8.0])?;
        assert!(constraints.get_acc_constraints(6).is_err());
        let linear = constraints.linearize_constraint_3order_with_floor(&[1.0; 2], 7, 1.0e-10)?;
        assert!(
            linear
                .rows(&constraints)
                .get_jerk_linear_constraints(9)
                .is_err()
        );

        let mut empty = Constraints::with_capacity(0).unwrap();
        empty.with_s(&[][..])?;
        assert!(empty.get_s(0).is_err());
        assert!(empty.get_amax(0).is_err());
        assert!(empty.get_acc_constraints(0).is_err());
        assert!(
            JerkLinearization::none()
                .rows(&empty)
                .get_jerk_linear_constraints(0)
                .is_err()
        );
        append(&mut empty, &[0.0])?;
        check(&empty, &[0.0])?;
        Ok(())
    }

    fn stationary_boundary_fixture(
        s: &[f64],
        boundary: usize,
        coefficient: f64,
        rhs: f64,
    ) -> Result<Constraints, ConstraintError> {
        let mut constraints = Constraints::with_capacity(s.len()).unwrap();
        constraints.with_s(s)?;
        let zero = DMatrix::zeros(1, 1);
        let jerk_c = DMatrix::from_element(1, 1, coefficient);
        // This finite term vanishes at the zero-parameter-speed boundary; it must not
        // enter the anchor bound through a floored inverse-parameter-speed formula.
        let jerk_d = DMatrix::from_element(1, 1, 1.0e100);
        let jerk_max = DMatrix::from_element(1, 1, rhs);
        constraints.with_constraint_3order(
            &zero.as_view(),
            &zero.as_view(),
            &jerk_c.as_view(),
            &jerk_d.as_view(),
            &jerk_max.as_view(),
            boundary,
            false,
        )?;
        Ok(constraints)
    }

    #[test]
    fn stationary_boundary_jerk_bounds_cover_head_tail_and_multiple_intervals()
    -> Result<(), ConstraintError> {
        let s = [0.0, 0.25, 1.0, 1.5, 2.0];
        let a_linear = [0.0, 1.0, 1.0, 1.0, 0.0];
        for reverse in [false, true] {
            let boundary = if reverse { s.len() - 1 } else { 0 };
            let constraints = stationary_boundary_fixture(&s, boundary, 0.75, 3.0)?;
            for count in [1, 2] {
                let anchor = if reverse { boundary - count } else { count };
                let distance = (s[anchor] - s[boundary]).abs();
                let (upper, lower) = if reverse {
                    JerkLinearization::none()
                        .rows(&constraints)
                        .stationary_constraint_topp3::<true>(&a_linear, 0, count)
                } else {
                    JerkLinearization::none()
                        .rows(&constraints)
                        .stationary_constraint_topp3::<false>(&a_linear, 0, count)
                };
                let expected = (4.5 * distance * distance * 3.0 / 0.75).cbrt().powi(2);
                assert_eq!(lower, 0.0);
                assert!(upper > 0.0 && upper <= expected);
                assert!((upper / expected - 1.0).abs() < 1.0e-12);
                let path_jerk = (upper.sqrt() / distance / 4.5) * (upper / distance);
                assert!(0.75 * path_jerk <= 3.0);
            }
            let opposite = if reverse {
                JerkLinearization::none()
                    .rows(&constraints)
                    .stationary_constraint_topp3::<false>(&a_linear, 0, 1)
            } else {
                JerkLinearization::none()
                    .rows(&constraints)
                    .stationary_constraint_topp3::<true>(&a_linear, 0, 1)
            };
            assert_eq!(opposite, (f64::INFINITY, 0.0));
        }
        Ok(())
    }

    #[test]
    fn stationary_boundary_jerk_bounds_handle_signed_and_disabled_rows()
    -> Result<(), ConstraintError> {
        let s = [0.0, 1.0];
        for (coefficient, rhs) in [
            (0.0, 0.0),
            (0.0, 1.0),
            (-1.0, 0.0),
            (-1.0, 1.0),
            (1.0, f64::INFINITY),
        ] {
            let constraints = stationary_boundary_fixture(&s, 0, coefficient, rhs)?;
            assert_eq!(
                constraints.stationary_boundary_jerk_anchor_bounds(0, 1.0),
                (f64::INFINITY, 0.0),
            );
        }
        // Public `with_constraint_3order` eagerly rejects non-finite LHS and invalid RHS,
        // while `stationary_boundary_jerk_anchor_bounds` defensively handles them if
        // injected directly into internal storage.
        for (coefficient, rhs) in [
            (f64::NAN, f64::INFINITY),
            (1.0, f64::NAN),
            (1.0, f64::NEG_INFINITY),
            (f64::INFINITY, 1.0),
        ] {
            assert!(matches!(
                stationary_boundary_fixture(&s, 0, coefficient, rhs),
                Err(ConstraintError::NonFiniteValue { .. })
            ));
            let mut constraints = stationary_boundary_fixture(&s, 0, 1.0, 1.0)?;
            constraints.jerk_c[(0, 0)] = coefficient;
            constraints.jerk_max[(0, 0)] = rhs;
            let (upper, lower) = constraints.stationary_boundary_jerk_anchor_bounds(0, 1.0);
            if rhs == f64::INFINITY {
                assert_eq!((upper, lower), (f64::INFINITY, 0.0));
            } else {
                assert!(upper < lower);
            }
        }
        for (coefficient, rhs) in [(0.0, -1.0), (1.0, -1.0)] {
            let constraints = stationary_boundary_fixture(&s, 0, coefficient, rhs)?;
            let (upper, lower) = constraints.stationary_boundary_jerk_anchor_bounds(0, 1.0);
            assert!(upper < lower);
        }
        let mut constraints = stationary_boundary_fixture(&s, 0, -2.0, -4.0)?;
        let (upper, lower) = constraints.stationary_boundary_jerk_anchor_bounds(0, -1.0);
        assert_eq!(upper, f64::INFINITY);
        assert!(lower > 0.0);
        assert!(-2.0 * (lower.sqrt() / 4.5) * lower <= -4.0);
        let zero = DMatrix::zeros(1, 1);
        let positive_c = DMatrix::from_element(1, 1, 2.0);
        let positive_rhs = DMatrix::from_element(1, 1, 4.0);
        constraints.with_constraint_3order(
            &zero.as_view(),
            &zero.as_view(),
            &positive_c.as_view(),
            &zero.as_view(),
            &positive_rhs.as_view(),
            0,
            false,
        )?;
        let (upper, lower) = constraints.stationary_boundary_jerk_anchor_bounds(0, -1.0);
        assert!(upper.is_finite() && upper > 0.0);
        assert_eq!(upper, lower);
        assert!((2.0 * (upper.sqrt() / 4.5) * upper - 4.0).abs() < 1.0e-12);
        let constraints = stationary_boundary_fixture(&s, 0, 1.0, 0.0)?;
        assert_eq!(
            constraints.stationary_boundary_jerk_anchor_bounds(0, 1.0),
            (0.0, 0.0)
        );
        Ok(())
    }

    #[test]
    fn stationary_boundary_jerk_bounds_keep_small_coefficients_and_scaled_limits()
    -> Result<(), ConstraintError> {
        let s = [0.0, 1.0];
        let constraints = stationary_boundary_fixture(&s, 0, 1.0e-20, 1.0e-20)?;
        let (upper, _) = constraints.stationary_boundary_jerk_anchor_bounds(0, 1.0);
        assert!((upper / 4.5_f64.cbrt().powi(2) - 1.0).abs() < 1.0e-12);
        let constraints = stationary_boundary_fixture(&s, 0, 1.0e300, 1.0e-300)?;
        let (upper, _) = constraints.stationary_boundary_jerk_anchor_bounds(0, 1.0e150);
        let expected = (4.5e-300_f64).cbrt().powi(2);
        assert!(upper.is_finite() && upper > 0.0);
        assert!((upper / expected - 1.0).abs() < 1.0e-12);
        Ok(())
    }

    fn assert_stationary_small_signed_bound(bounds: (f64, f64), expected: f64, sign: f64) {
        let (upper, lower) = bounds;
        let actual = if sign > 0.0 {
            assert_eq!(lower, 0.0);
            upper
        } else {
            assert_eq!(upper, f64::INFINITY);
            lower
        };
        assert!(actual.is_finite() && actual > 0.0);
        assert!(
            (actual / expected - 1.0).abs() <= 64.0 * f64::EPSILON,
            "small signed row lost its anchor bound: bounds={bounds:?}, expected={expected}, sign={sign}",
        );
    }

    #[test]
    fn stationary_boundary_acceleration_keeps_small_signed_anchor_coefficients()
    -> Result<(), ConstraintError> {
        let tiny = 2.0_f64.powi(-40);
        for unit in [1.0, 1000.0, 1_048_576.0] {
            let expected = 4.0 * unit * unit;
            for reverse in [false, true] {
                let anchor = usize::from(!reverse);
                let distance = if reverse { -unit } else { unit };
                for sign in [-1.0, 1.0] {
                    let mut constraints = Constraints::with_capacity(2).unwrap();
                    constraints.with_s(&[0.0, unit][..])?;
                    let zero = DMatrix::zeros(1, 1);
                    // b_anchor = a_anchor / (1.5 * signed distance).
                    // The resulting scalar row is
                    // sign * tiny / unit^2 * a_anchor <= sign * 4 * tiny.
                    // Reverse handling must use the negative distance too.
                    let coefficient = sign * tiny / (unit * unit);
                    assert!(coefficient.abs() < EPSILON_NUMERIC);
                    let acc_b = DMatrix::from_element(1, 1, 1.5 * distance * coefficient);
                    let acc_max = DMatrix::from_element(1, 1, sign * 4.0 * tiny);
                    constraints.with_constraint_2order(
                        &zero.as_view(),
                        &acc_b.as_view(),
                        &acc_max.as_view(),
                        anchor,
                        false,
                    )?;
                    let mut a_linear = [0.0; 2];
                    a_linear[anchor] = expected;
                    let bounds = if reverse {
                        JerkLinearization::none()
                            .rows(&constraints)
                            .stationary_constraint_topp3::<true>(&a_linear, 0, 1)
                    } else {
                        JerkLinearization::none()
                            .rows(&constraints)
                            .stationary_constraint_topp3::<false>(&a_linear, 0, 1)
                    };
                    assert_stationary_small_signed_bound(bounds, expected, sign);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn stationary_boundary_jerk_keeps_small_signed_linearized_coefficients()
    -> Result<(), ConstraintError> {
        let tiny = 2.0_f64.powi(-40);
        for unit in [1.0, 1000.0, 1_048_576.0] {
            let expected = 4.0 * unit * unit;
            for reverse in [false, true] {
                let anchor = usize::from(!reverse);
                for sign in [-1.0, 1.0] {
                    let mut constraints = Constraints::with_capacity(2).unwrap();
                    constraints.with_s(&[0.0, unit][..])?;
                    let zero = DMatrix::zeros(1, 1);
                    // With a_linear = 4*unit^2 and distance = +/-unit,
                    // c_coeff/(4.5*distance^2) + J/(2*a_linear^(3/2))
                    // is (sign + 1/16)*tiny/unit^2. Its generated RHS is
                    // (4*sign + 1/4)*tiny, so both signs bound the same A.
                    // J stays positive; this exercises the ordinary anchor
                    // linearization, independently of the zero-parameter-speed row.
                    let coefficient = (sign + 1.0 / 16.0) * tiny / (unit * unit);
                    assert!(coefficient.abs() < EPSILON_NUMERIC);
                    let jerk_c = DMatrix::from_element(1, 1, sign * 4.5 * tiny);
                    let jerk_d = DMatrix::from_element(1, 1, (0.5 - 4.0 * sign) * tiny);
                    let jerk_max = DMatrix::from_element(1, 1, tiny * unit);
                    constraints.with_constraint_3order(
                        &zero.as_view(),
                        &zero.as_view(),
                        &jerk_c.as_view(),
                        &jerk_d.as_view(),
                        &jerk_max.as_view(),
                        anchor,
                        false,
                    )?;
                    let mut a_linear = [0.0; 2];
                    a_linear[anchor] = expected;
                    let bounds = if reverse {
                        JerkLinearization::none()
                            .rows(&constraints)
                            .stationary_constraint_topp3::<true>(&a_linear, 0, 1)
                    } else {
                        JerkLinearization::none()
                            .rows(&constraints)
                            .stationary_constraint_topp3::<false>(&a_linear, 0, 1)
                    };
                    assert_stationary_small_signed_bound(bounds, expected, sign);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn adaptive_linearization_ignores_stationary_boundary_stencils() -> Result<(), ConstraintError>
    {
        let mut constraints = Constraints::with_capacity(3).unwrap();
        constraints.with_s(&[0.0, 1.0, 2.0][..])?;
        constraints.amax.fill(10.0);

        let zero = DMatrix::zeros(1, 1);
        let jerk_c = DMatrix::from_element(1, 1, 1.0);
        let jerk_max = DMatrix::from_element(1, 1, 0.5);
        constraints.with_constraint_3order(
            &zero.as_view(),
            &zero.as_view(),
            &jerk_c.as_view(),
            &zero.as_view(),
            &jerk_max.as_view(),
            1,
            false,
        )?;

        let cases = [
            (
                [2.8233333333333333, 1.0, 0.0],
                [-1.1566666666666667, -2.0 / 3.0, 0.0],
                (0, 1),
                0.49,
            ),
            (
                [0.0, 1.0, 2.8233333333333333],
                [0.0, 2.0 / 3.0, 1.1566666666666667],
                (1, 0),
                0.49,
            ),
            ([1.49, 1.0, 1.49], [-0.49, 0.0, 0.49], (0, 0), 0.49),
        ];
        for (a, b, num_stationary, c_ordinary) in cases {
            let linear = constraints.linearize_constraint_3order_adaptive(
                None,
                &a,
                &b,
                0,
                1.0e-10,
                num_stationary,
            )?;
            let (jerk_a, jerk_b, jerk_c, jerk_max) = linear
                .rows(&constraints)
                .jerk_linear_constraints_unchecked(1);
            let lhs = jerk_a[(0, 0)] * a[1] + jerk_b[(0, 0)] * b[1] + jerk_c[(0, 0)] * c_ordinary;
            assert!(
                lhs <= jerk_max[(0, 0)],
                "ordinary-side witness was excluded for num_stationary={num_stationary:?}: \
                 lhs={lhs}, rhs={}",
                jerk_max[(0, 0)]
            );
        }
        Ok(())
    }

    /// Three stations with `a <= 4`, `b <= 1` and `sqrt(a) * c <= 1` everywhere.
    fn exceed_topp3_fixture() -> Result<Constraints, ConstraintError> {
        let mut constraints = Constraints::with_capacity(3).unwrap();
        constraints.with_s(&[0.0, 1.0, 2.0][..])?;
        constraints.amax.fill(4.0);
        let zero = DMatrix::zeros(1, 3);
        let one = DMatrix::from_element(1, 3, 1.0);
        constraints.with_constraint_2order(
            &zero.as_view(),
            &one.as_view(),
            &one.as_view(),
            0,
            false,
        )?;
        constraints.with_constraint_3order(
            &zero.as_view(),
            &zero.as_view(),
            &one.as_view(),
            &zero.as_view(),
            &one.as_view(),
            0,
            false,
        )?;
        Ok(constraints)
    }

    #[test]
    fn exceed_topp3_keeps_finite_profiles() -> Result<(), ConstraintError> {
        let constraints = exceed_topp3_fixture()?;
        let a = [1.0, 1.0, 1.0];
        assert_eq!(
            constraints.exceed_topp3(0, &a, &[0.0, 0.0, 0.0], (0, 0)),
            (0.0, 0.0, 0.0)
        );
        // b[2] = 4 exceeds 1 by 3, and c = 2 gives sqrt(1) * 2 - 1 = 1.
        assert_eq!(
            constraints.exceed_topp3(0, &a, &[0.0, 2.0, 4.0], (0, 0)),
            (0.0, 3.0, 1.0)
        );
        Ok(())
    }

    #[test]
    fn exceed_topp3_reports_non_finite_profiles_as_nan() -> Result<(), ConstraintError> {
        let constraints = exceed_topp3_fixture()?;
        let finite_a = [1.0, 1.0, 1.0];
        let finite_b = [0.0, 0.0, 0.0];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad_a = [1.0, bad, 1.0];
            let bad_b = [0.0, bad, 0.0];
            for (a, b) in [(&bad_a, &finite_b), (&finite_a, &bad_b), (&bad_a, &bad_b)] {
                let (e1, e2, e3) = constraints.exceed_topp3(0, a, b, (0, 0));
                assert!(
                    e1.is_nan() && e2.is_nan() && e3.is_nan(),
                    "a={a:?}, b={b:?} gave ({e1}, {e2}, {e3})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_constraints() -> Result<(), CoppError> {
        let mut constraints = Constraints::with_capacity(10)?;
        let s = DMatrix::from_fn(1, 54, |_, c| (c as f64) * 0.1);
        constraints.with_s(&s.columns(0, 5))?;
        assert_eq!(constraints.idx_s_start(), 0);
        assert!(constraints.with_s(&s.columns(3, 5)).is_err());
        assert_eq!(constraints.len(), 5);

        constraints.with_s(&s.columns(5, 23))?;
        assert!(constraints.capacity() >= 28);
        assert_eq!(constraints.s_vec(0, 28)?, s.as_slice()[..28]);

        let amax = vec![1.0; 21];
        assert!(constraints.with_constraint_1order(&amax, 10).is_err());
        constraints.with_constraint_1order(&amax, 1)?;
        assert_eq!(constraints.get_amax(0)?, f64::INFINITY);
        assert_eq!(constraints.amax_vec(1, 22)?, amax);
        assert_eq!(constraints.get_amax(22)?, f64::INFINITY);

        let ones = DMatrix::from_element(2, 28, 1.0);
        let acc_max = DMatrix::from_element(2, 28, 0.5);
        constraints.with_constraint_2order(
            &ones.columns(0, 15),
            &ones.columns(0, 15),
            &acc_max.columns(0, 15),
            5,
            false,
        )?;
        assert_eq!(constraints.get_acc_constraints(4)?.0.nrows(), 0);
        assert_eq!(constraints.get_acc_constraints(5)?.0.nrows(), 2);

        constraints.pop_front(ModePopConstraints::PopNCols(10));
        assert_eq!(constraints.idx_s_start(), 10);
        assert_eq!(constraints.len(), 18);
        assert_eq!(constraints.amax[(0, 9)], f64::INFINITY);
        assert_eq!(constraints.get_amax(10)?, 1.0);
        assert_eq!(constraints.get_acc_constraints(10)?.0.nrows(), 2);
        assert_eq!(constraints.get_acc_constraints(20)?.0.nrows(), 0);

        // The two sets of acceleration rows overlap only at station 19.
        constraints.with_s(&s.columns(28, 26))?;
        assert_eq!(constraints.s_vec(10, 54)?, s.as_slice()[10..]);
        constraints.with_constraint_2order(
            &ones.as_view(),
            &ones.as_view(),
            &acc_max.as_view(),
            19,
            false,
        )?;
        for idx in 10..54 {
            let rows = match idx {
                19 => 4,
                10..47 => 2,
                _ => 0,
            };
            assert_eq!(constraints.get_acc_constraints(idx)?.0.nrows(), rows);
        }
        constraints.with_constraint_1order(&amax, 15)?;
        assert_eq!(constraints.amax_vec(10, 36)?, [1.0; 26]);
        assert_eq!(constraints.get_amax(36)?, f64::INFINITY);

        constraints.pop_back(ModePopConstraints::PopNCols(25));
        assert_eq!(constraints.idx_s_start(), 10);
        assert_eq!(constraints.idx_s_end(), 29);
        assert_eq!(constraints.amax_vec(10, 29)?, [1.0; 19]);
        assert_eq!(constraints.get_acc_constraints(19)?.0.nrows(), 4);
        assert_eq!(constraints.get_acc_constraints(28)?.0.nrows(), 2);
        assert!(constraints.get_acc_constraints(29).is_err());

        // Reusing the removed columns must not restore the old bounds or rows.
        constraints.with_s(&s.columns(29, 25))?;
        assert_eq!(constraints.amax_vec(29, 54)?, [f64::INFINITY; 25]);
        for idx in 29..54 {
            assert_eq!(constraints.get_acc_constraints(idx)?.0.nrows(), 0);
        }
        Ok(())
    }

    #[test]
    fn append_uses_all_reserved_columns_before_growing() -> Result<(), CoppError> {
        let mut ring = Constraints::with_capacity(4)?;
        ring.with_s(&[0.0, 1.0, 2.0, 3.0][..])?;
        assert_eq!(ring.capacity(), 4);
        ring.amax_substitute(&[10.0, 11.0, 12.0, 13.0], 0)?;
        ring.pop_front(ModePopConstraints::PopNCols(2));
        ring.with_s(&[4.0, 5.0][..])?;
        assert_eq!(ring.capacity(), 4);
        assert_eq!(ring.s_vec(2, 6)?, [2.0, 3.0, 4.0, 5.0]);
        assert_eq!(
            ring.amax_vec(2, 6)?,
            [12.0, 13.0, f64::INFINITY, f64::INFINITY]
        );
        ring.with_s(&[6.0][..])?;
        assert_eq!(ring.capacity(), 9);
        assert_eq!(ring.s_vec(2, 7)?, [2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(ring.amax_vec(2, 4)?, [12.0, 13.0]);
        Ok(())
    }

    #[test]
    fn row_growth_enforces_combined_workspace_budget() -> Result<(), CoppError> {
        let mut ring = Constraints::with_capacity(4)?;
        let total = ring.total_matrix_rows("test")?;
        let max_cols = MAX_ALLOC_BYTES / std::mem::size_of::<f64>() / total;
        ring.capacity_col = max_cols;
        assert!(matches!(
            ring.check_row_growth_budget(3, "test"),
            Err(ConstraintError::AllocationFailed { .. })
        ));
        assert!(ring.check_row_growth_budget(0, "test").is_ok());
        Ok(())
    }

    #[test]
    fn with_capacity_rejects_overflow_and_excessive_budget() {
        assert!(matches!(
            Constraints::with_capacity(usize::MAX),
            Err(CoppError::InvalidInput(..))
        ));
        assert!(matches!(
            Constraints::with_capacity(usize::MAX / 4),
            Err(CoppError::InvalidInput(..))
        ));
        let ok = Constraints::with_capacity(16).expect("small capacity must succeed");
        assert_eq!(ok.capacity(), 16);
        assert_eq!((ok.amax_rows(), ok.acc_rows(), ok.jerk_rows()), (1, 0, 0));
    }

    #[test]
    fn pop_back_valid_rows_preserves_prior_blocks_and_trims_tail_cut() -> Result<(), ConstraintError>
    {
        let mut constraints = Constraints::with_capacity(8).unwrap();
        let s: Vec<f64> = (0..6).map(|i| i as f64).collect();
        constraints.with_s(s.as_slice())?;

        let ones2 = DMatrix::from_element(2, 3, 1.0);
        constraints.with_constraint_2order(
            &ones2.as_view(),
            &ones2.as_view(),
            &ones2.as_view(),
            0,
            false,
        )?;
        let ones1 = DMatrix::from_element(1, 3, 2.0);
        constraints.with_constraint_2order(
            &ones1.as_view(),
            &ones1.as_view(),
            &ones1.as_view(),
            3,
            false,
        )?;

        constraints.pop_back(ModePopConstraints::PopNCols(1));
        assert_eq!(constraints.idx_s_end(), 5);
        assert!(constraints.get_acc_constraints(5).is_err());
        assert_eq!(constraints.acc_constraints_unchecked(1).0.nrows(), 2);
        assert_eq!(constraints.acc_constraints_unchecked(4).0.nrows(), 1);
        assert_eq!(
            Constraints::valid_row_count_at(&constraints.valid_rows_acc, 5),
            0
        );
        Ok(())
    }

    #[test]
    fn constraints_reject_non_finite_and_preserve_unconstrained_inf() {
        let mut constraints = Constraints::with_capacity(4).unwrap();
        constraints.with_s(&[0.0, 0.5, 1.0][..]).unwrap();

        let valid = DMatrix::from_element(2, 3, 1.0);
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = valid.clone();
            bad[(1, 1)] = bad_val;

            // 2nd-order LHS coefficients reject all non-finite values.
            assert!(matches!(
                constraints.with_constraint_2order(
                    &bad.as_view(),
                    &valid.as_view(),
                    &valid.as_view(),
                    0,
                    false
                ),
                Err(ConstraintError::NonFiniteValue {
                    name: "acc_a",
                    row: 1,
                    col: 1,
                    ..
                })
            ));
            assert!(matches!(
                constraints.with_constraint_2order(
                    &valid.as_view(),
                    &bad.as_view(),
                    &valid.as_view(),
                    0,
                    false
                ),
                Err(ConstraintError::NonFiniteValue {
                    name: "acc_b",
                    row: 1,
                    col: 1,
                    ..
                })
            ));

            // 3rd-order LHS coefficients reject all non-finite values.
            assert!(matches!(
                constraints.with_constraint_3order(
                    &bad.as_view(),
                    &valid.as_view(),
                    &valid.as_view(),
                    &valid.as_view(),
                    &valid.as_view(),
                    0,
                    false
                ),
                Err(ConstraintError::NonFiniteValue {
                    name: "jerk_a",
                    row: 1,
                    col: 1,
                    ..
                })
            ));
            assert!(matches!(
                constraints.with_constraint_3order(
                    &valid.as_view(),
                    &bad.as_view(),
                    &valid.as_view(),
                    &valid.as_view(),
                    &valid.as_view(),
                    0,
                    false
                ),
                Err(ConstraintError::NonFiniteValue {
                    name: "jerk_b",
                    row: 1,
                    col: 1,
                    ..
                })
            ));
            assert!(matches!(
                constraints.with_constraint_3order(
                    &valid.as_view(),
                    &valid.as_view(),
                    &bad.as_view(),
                    &valid.as_view(),
                    &valid.as_view(),
                    0,
                    false
                ),
                Err(ConstraintError::NonFiniteValue {
                    name: "jerk_c",
                    row: 1,
                    col: 1,
                    ..
                })
            ));
            assert!(matches!(
                constraints.with_constraint_3order(
                    &valid.as_view(),
                    &valid.as_view(),
                    &valid.as_view(),
                    &bad.as_view(),
                    &valid.as_view(),
                    0,
                    false
                ),
                Err(ConstraintError::NonFiniteValue {
                    name: "jerk_d",
                    row: 1,
                    col: 1,
                    ..
                })
            ));
        }

        // RHS bounds reject NaN and post-sign-flip -Inf, while preserving post-sign-flip +Inf.
        let mut rhs_nan = valid.clone();
        rhs_nan[(0, 2)] = f64::NAN;
        let mut rhs_neg_inf = valid.clone();
        rhs_neg_inf[(0, 2)] = f64::NEG_INFINITY;
        let mut rhs_pos_inf = valid.clone();
        rhs_pos_inf[(0, 2)] = f64::INFINITY;

        assert!(matches!(
            constraints.with_constraint_2order(
                &valid.as_view(),
                &valid.as_view(),
                &rhs_nan.as_view(),
                0,
                false
            ),
            Err(ConstraintError::NonFiniteValue {
                name: "acc_max",
                row: 0,
                col: 2,
                ..
            })
        ));
        assert!(matches!(
            constraints.with_constraint_2order(
                &valid.as_view(),
                &valid.as_view(),
                &rhs_neg_inf.as_view(),
                0,
                false
            ),
            Err(ConstraintError::NonFiniteValue {
                name: "acc_max",
                row: 0,
                col: 2,
                ..
            })
        ));
        assert!(matches!(
            constraints.with_constraint_2order(
                &valid.as_view(),
                &valid.as_view(),
                &rhs_pos_inf.as_view(),
                0,
                true
            ),
            Err(ConstraintError::NonFiniteValue {
                name: "acc_max",
                row: 0,
                col: 2,
                ..
            })
        ));

        assert!(matches!(
            constraints.with_constraint_3order(
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &rhs_nan.as_view(),
                0,
                false
            ),
            Err(ConstraintError::NonFiniteValue {
                name: "jerk_max",
                row: 0,
                col: 2,
                ..
            })
        ));
        assert!(matches!(
            constraints.with_constraint_3order(
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &rhs_neg_inf.as_view(),
                0,
                false
            ),
            Err(ConstraintError::NonFiniteValue {
                name: "jerk_max",
                row: 0,
                col: 2,
                ..
            })
        ));
        assert!(matches!(
            constraints.with_constraint_3order(
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &rhs_pos_inf.as_view(),
                0,
                true
            ),
            Err(ConstraintError::NonFiniteValue {
                name: "jerk_max",
                row: 0,
                col: 2,
                ..
            })
        ));

        // Failed calls must not have mutated stored row counts.
        assert_eq!(constraints.get_acc_constraints(0).unwrap().0.nrows(), 0);
        assert_eq!(constraints.get_jerk_constraints(0).unwrap().0.nrows(), 0);

        // Documented unconstrained upper bounds (+Inf without flip, -Inf with is_negative=true) succeed.
        constraints
            .with_constraint_2order(
                &valid.as_view(),
                &valid.as_view(),
                &rhs_pos_inf.as_view(),
                0,
                false,
            )
            .unwrap();
        constraints
            .with_constraint_2order(
                &valid.as_view(),
                &valid.as_view(),
                &rhs_neg_inf.as_view(),
                0,
                true,
            )
            .unwrap();
        constraints
            .with_constraint_3order(
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &rhs_pos_inf.as_view(),
                0,
                false,
            )
            .unwrap();
        constraints
            .with_constraint_3order(
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &valid.as_view(),
                &rhs_neg_inf.as_view(),
                0,
                true,
            )
            .unwrap();
        assert_eq!(
            constraints.get_acc_constraints(2).unwrap().2[(0, 0)],
            f64::INFINITY
        );
        assert_eq!(
            constraints.get_acc_constraints(2).unwrap().2[(2, 0)],
            f64::INFINITY
        );
        assert_eq!(
            constraints.get_jerk_constraints(2).unwrap().4[(0, 0)],
            f64::INFINITY
        );
        assert_eq!(
            constraints.get_jerk_constraints(2).unwrap().4[(2, 0)],
            f64::INFINITY
        );
    }

    #[test]
    fn batch4_constraints_edge_cases_and_invalidation() -> Result<(), ConstraintError> {
        let mut constraints = Constraints::with_capacity(4).unwrap();
        // with_s rejects nrows != 1 without mutating len or capacity.
        let bad_s = DMatrix::zeros(2, 2);
        assert!(matches!(
            constraints.with_s(&bad_s.as_view()),
            Err(ConstraintError::NoMatchDimensions)
        ));
        assert_eq!(constraints.len(), 0);

        constraints.with_s(&[0.0, 1.0, 2.0, 3.0][..])?;
        assert_eq!(constraints.idx_s, 0);

        // count_rows includes partial intervals extending past idx_to.
        let one = DMatrix::from_element(1, 4, 1.0);
        let zero = DMatrix::zeros(1, 4);
        constraints.with_constraint_2order(
            &zero.as_view(),
            &one.as_view(),
            &one.as_view(),
            0,
            false,
        )?;
        assert_eq!(constraints.count_rows_acc(0, 2), 2);
        assert_eq!(constraints.count_rows_acc(1, 3), 2);

        // The rows store no linearization: changing amax or adding first-order
        // rows leaves a linearization computed earlier usable.
        constraints.with_constraint_3order(
            &zero.as_view(),
            &zero.as_view(),
            &one.as_view(),
            &zero.as_view(),
            &one.as_view(),
            0,
            false,
        )?;
        let linear =
            constraints.linearize_constraint_3order_with_floor(&[1.0, 1.0, 1.0, 1.0], 0, 1e-6)?;
        assert_eq!(linear.idx_s_range(), (0, 4));
        assert!(
            linear
                .rows(&constraints)
                .get_jerk_linear_constraints(0)
                .is_ok()
        );
        constraints.amax_substitute(&[2.0, 2.0], 0)?;
        assert!(
            linear
                .rows(&constraints)
                .get_jerk_linear_constraints(0)
                .is_ok()
        );
        constraints.with_constraint_1order(&[1.5, 1.5][..], 0)?;
        assert!(
            linear
                .rows(&constraints)
                .get_jerk_linear_constraints(0)
                .is_ok()
        );

        // Popped stations leave the view even inside the linearized range;
        // pop_front of every station advances idx_s while pop_back preserves it.
        constraints.pop_front(ModePopConstraints::PopNCols(1));
        assert!(matches!(
            linear.rows(&constraints).get_jerk_linear_constraints(0),
            Err(ConstraintError::OutOfSBounds { .. })
        ));
        assert!(
            linear
                .rows(&constraints)
                .get_jerk_linear_constraints(1)
                .is_ok()
        );
        constraints.pop_back(ModePopConstraints::PopNCols(1));
        assert!(matches!(
            linear.rows(&constraints).get_jerk_linear_constraints(3),
            Err(ConstraintError::OutOfSBounds { .. })
        ));
        assert!(
            linear
                .rows(&constraints)
                .get_jerk_linear_constraints(2)
                .is_ok()
        );

        let preserved_idx = constraints.idx_s;
        constraints.pop_back(ModePopConstraints::PopNCols(constraints.len()));
        assert_eq!(constraints.len(), 0);
        assert_eq!(constraints.idx_s, preserved_idx);

        // Stations added later have no linearized rows until a problem linearizes them.
        constraints.with_s(&[10.0, 11.0][..])?;
        assert!(matches!(
            JerkLinearization::none()
                .rows(&constraints)
                .get_jerk_linear_constraints(preserved_idx),
            Err(ConstraintError::LinearJerkNotAvailable { .. })
        ));
        let expected_idx = constraints.idx_s + constraints.len();
        constraints.pop_front(ModePopConstraints::PopNCols(constraints.len()));
        assert_eq!(constraints.len(), 0);
        assert_eq!(constraints.idx_s, expected_idx);

        // exceed_topp2/3 handle checked_add overflow and invalid num_stationary.
        let fx = exceed_topp3_fixture()?;
        let (e1, e2) = fx.exceed_topp2(usize::MAX, &[0.0, 0.0]);
        assert!(e1.is_nan() && e2.is_nan());
        let (e1, e2, e3) = fx.exceed_topp3(usize::MAX, &[1.0, 1.0], &[0.0, 0.0], (0, 0));
        assert!(e1.is_nan() && e2.is_nan() && e3.is_nan());
        let (e1, e2, e3) = fx.exceed_topp3(0, &[1.0, 1.0, 1.0], &[0.0, 0.0, 0.0], (2, 1));
        assert!(e1.is_nan() && e2.is_nan() && e3.is_nan());

        // Zero r_c does not poison finite feasibility even when c is huge, and finite overflow produces NaN.
        let mut c0 = Constraints::with_capacity(3).unwrap();
        c0.with_s(&[0.0, 1.0e-10, 2.0e-10][..])?;
        let z = DMatrix::zeros(1, 3);
        let o = DMatrix::from_element(1, 3, 1.0);
        c0.with_constraint_3order(
            &z.as_view(),
            &z.as_view(),
            &z.as_view(),
            &z.as_view(),
            &o.as_view(),
            0,
            false,
        )?;
        let (_, _, e3_ok) = c0.exceed_topp3(0, &[1.0, 1.0, 1.0], &[0.0, 1.0e308, 0.0], (0, 0));
        assert_eq!(e3_ok, 0.0);

        let mut c_ov = Constraints::with_capacity(3).unwrap();
        c_ov.with_s(&[0.0, 1.0, 2.0][..])?;
        let huge = DMatrix::from_element(1, 3, 1.0e308);
        c_ov.with_constraint_3order(
            &huge.as_view(),
            &z.as_view(),
            &z.as_view(),
            &z.as_view(),
            &o.as_view(),
            0,
            false,
        )?;
        let (_, _, e3_ov) = c_ov.exceed_topp3(0, &[4.0, 4.0, 4.0], &[0.0, 0.0, 0.0], (0, 0));
        assert!(e3_ov.is_nan());

        // `exceed_topp3` must preserve the `NaN` overflow sentinel across later finite samples.
        let mut c_e1_nan = Constraints::with_capacity(2).unwrap();
        c_e1_nan.with_s(&[0.0, 1.0][..])?;
        c_e1_nan.with_constraint_1order(&[1.0e308, 10.0][..], 0)?;
        let (e1_nan, _, _) = c_e1_nan.exceed_topp3(0, &[-1.0e308, 1.0], &[0.0, 0.0], (0, 0));
        assert!(e1_nan.is_nan());

        Ok(())
    }
}
