//! Waypoint-based spline path construction and evaluation kernels.
//!
//! Most users should construct waypoint paths through
//! [`Path::from_waypoints_interpolating`](crate::path::Path::from_waypoints_interpolating), passing a
//! [`SplineConfig`] when the default spline settings
//! need to be changed. This module contains the lower-level spline
//! implementation used by that constructor.
//!
//! # Design
//!
//! All splines are **odd-order**:
//! $$
//! p = 2m + 1,\quad 1 \le m \le 10 \quad (3 \le p \le 21).
//! $$
//!   - order 3 (m=1): C2 cubic, boundary specifies normalised `h * q'(s)` at both ends
//!   - order 5 (m=2): C4 quintic, boundary specifies normalised `u_1, u_2` at both ends
//!   - order 7 (m=3): C6 septic, boundary specifies normalised `u_1..u_3` at both ends
//!   - up to order 21 (m=10): C20 polynomial, exact integer endpoint inversion + equilibrated block-Thomas
//!
//! The user supplies [`start_state`](SplineConfig::start_state) and [`end_state`](SplineConfig::end_state) matrices of shape `(dim, m)`,
//! where column `r-1` (`r = 1..=m`) stores the normalized local Taylor coefficient
//! `u_r = (h^r / r!) * d^r q / ds^r` for uniform segment step `h = (s_max - s_min) / (N - 1)`.
//! `None` means all-zero (the most common default).
//!
//! Internally, all orders share a single `solve_general_thomas` solver that
//! implements the O(N) block-Thomas algorithm on the `m x m` block-tridiagonal
//! system arising from Hermite parametrisation and
//! $$
//! C^{m+1}, \ldots, C^{2m}
//! $$
//! continuity.

use crate::diag::{PathError, try_reserve_vec};
use crate::math::float::FloatMulAdd;
use crate::path::OutOfRangeMode;
use nalgebra::{DMatrix, DMatrixView, DVector};
use rayon::prelude::*;

// --- Public configuration ----------------------------------------------------

/// Maximum supported odd spline polynomial order (`p = 2m + 1`, `m = 10`).
///
/// Beyond degree 21, the Hermite endpoint binomial/Vandermonde system is
/// severely ill-conditioned in IEEE-754 `f64`, and unbounded orders would allow
/// arbitrary-size matrix allocations to abort host processes on OOM.
pub const MAX_SPLINE_ORDER: usize = 21;

/// Parameter assignment policy for waypoint splines.
#[derive(Clone, Copy, Debug)]
pub enum Parametrization {
    /// Assign waypoints uniformly over the configured parameter range.
    Uniform,
}

/// Configuration for waypoint-spline path construction.
///
/// The default is a quintic spline on `s in [0, 1]` with zero endpoint
/// derivative boundary conditions and out-of-range errors.
///
/// Most callers use this type through
/// [`Path::from_waypoints_interpolating`](crate::path::Path::from_waypoints_interpolating)
/// rather than
/// constructing [`SplinePath`] directly.
///
/// # Example
/// The example below customizes the waypoint parameter range and endpoint
/// derivative conditions for a two-dimensional quintic spline.
///
/// ```rust
/// # fn main() -> Result<(), copp::diag::CoppError> {
/// use copp::path::{OutOfRangeMode, Parametrization, Path, SplineConfig};
/// use nalgebra::DMatrix;
///
/// let waypoints = DMatrix::from_row_slice(
///     2,
///     3,
///     &[
///         0.0, 0.5, 1.0,
///         0.0, 0.2, 0.0,
///     ],
/// );
///
/// // For order 5, m = 2, so each endpoint state is `(dim x 2)`. With the segment
/// // length `h`, column 0 is `h * q'(s)` and column 1 is `h^2 / 2 * q''(s)`.
/// let start_state = DMatrix::from_row_slice(2, 2, &[0.0, 0.0, 0.0, 0.0]);
/// let end_state = DMatrix::from_row_slice(2, 2, &[0.0, 0.0, 0.0, 0.0]);
///
/// let cfg = SplineConfig {
///     order: 5,
///     parametrization: Parametrization::Uniform,
///     s_min: 0.0,
///     s_max: 2.0,
///     out_of_range_mode: OutOfRangeMode::Error,
///     start_state: Some(start_state),
///     end_state: Some(end_state),
/// };
///
/// let path = Path::from_waypoints_interpolating(&waypoints, cfg)?;
/// assert_eq!(path.dim(), 2);
/// # Ok(())
/// # }
/// ```
pub struct SplineConfig {
    /// Spline order: must be an odd integer in `[3, MAX_SPLINE_ORDER]`.
    pub order: usize,
    /// Waypoint parameter assignment policy.
    pub parametrization: Parametrization,
    /// Lower endpoint of the path parameter range.
    pub s_min: f64,
    /// Upper endpoint of the path parameter range.
    pub s_max: f64,
    /// Behavior when evaluating outside `[s_min, s_max]`.
    pub out_of_range_mode: OutOfRangeMode,
    /// Boundary derivatives at `s_min`: shape `(dim, m)` where `m = (order - 1) / 2`.
    /// Column `r` (0-indexed) stores the normalized local Taylor coefficient
    /// `u_{r+1} = (h^(r+1) / (r+1)!) * q^(r+1)(s_min)` with `h = (s_max - s_min) / (n_points - 1)`.
    /// `None` = all-zero (default).
    pub start_state: Option<DMatrix<f64>>,
    /// Boundary derivatives at `s_max`: same shape and normalized Taylor convention
    /// `(h^(r+1) / (r+1)!) * q^(r+1)(s_max)` as [`start_state`](Self::start_state).
    /// `None` = all-zero (default).
    pub end_state: Option<DMatrix<f64>>,
}

impl Default for SplineConfig {
    fn default() -> Self {
        Self {
            order: 5,
            parametrization: Parametrization::Uniform,
            s_min: 0.0,
            s_max: 1.0,
            out_of_range_mode: OutOfRangeMode::Error,
            start_state: None,
            end_state: None,
        }
    }
}

// --- SplinePath ---------------------------------------------------------------

/// Low-level piecewise-polynomial path in normalised segment coordinates.
///
/// Coefficients are stored in column-major blocks by dimension:
/// `[dim0_seg0.., dim0_seg1.., ..., dim1_seg0.., ...]`.
///
/// Most users should construct a public [`Path`](crate::path::Path) with
/// [`Path::from_waypoints_interpolating`](crate::path::Path::from_waypoints_interpolating)
/// instead of using
/// this implementation type directly.
pub struct SplinePath {
    // --- Evaluation metadata (all cheap Copy types) ----------------------
    /// Polynomial order used for each spline segment.
    pub order: usize,
    /// Lower endpoint of the path parameter range.
    pub s_min: f64,
    /// Upper endpoint of the path parameter range.
    pub s_max: f64,
    /// Behavior when evaluating outside `[s_min, s_max]`.
    pub out_of_range_mode: OutOfRangeMode,
    n_coef: usize,
    n_segments: usize,
    /// Scale factor: maps a change in `s` to normalised segment units.
    /// `inv_ds = n_segments / (s_max - s_min)`.
    /// Each derivative order gains one additional factor of `inv_ds`.
    inv_ds: f64,
    // --- Coefficient storage ---------------------------------------------
    /// Flat Horner coefficients, layout: `[dim][segment][coef]`.
    coeffs: Vec<f64>,
}

impl SplinePath {
    /// Build spline coefficients from a waypoint matrix of shape `(dim, n_points)`.
    pub fn from_waypoints(waypoints: &DMatrix<f64>, cfg: &SplineConfig) -> Result<Self, PathError> {
        Self::from_waypoints_view(waypoints.as_view(), cfg)
    }

    /// Build spline coefficients from a borrowed waypoint matrix view.
    ///
    /// This accepts nalgebra views such as `waypoints.as_view()` and compatible
    /// strided column-major views. See [`SplinePath::from_waypoints`] for the
    /// owned-matrix convenience API and shared behavior.
    pub fn from_waypoints_view(
        waypoints: DMatrixView<'_, f64>,
        cfg: &SplineConfig,
    ) -> Result<Self, PathError> {
        let order = cfg.order;
        if !(3..=MAX_SPLINE_ORDER).contains(&order) || order.is_multiple_of(2) {
            return Err(PathError::InvalidOrder { order });
        }
        let dim = waypoints.nrows();
        let n_points = waypoints.ncols();
        if dim == 0 {
            return Err(PathError::InvalidDimension { dim });
        }
        if n_points < 2 {
            return Err(PathError::NotEnoughWaypoints { n: n_points });
        }
        for col in 0..n_points {
            for row in 0..dim {
                let value = waypoints[(row, col)];
                if !value.is_finite() {
                    return Err(PathError::NonFiniteWaypoint { row, col, value });
                }
            }
        }
        for col in 0..n_points - 1 {
            if (0..dim).all(|row| waypoints[(row, col)] == waypoints[(row, col + 1)]) {
                return Err(PathError::DuplicateWaypoint { index: col });
            }
        }
        super::path_core::validate_range(cfg.s_min, cfg.s_max)?;
        let n_segments = n_points - 1;
        let n_coef = order + 1;
        let m = (order - 1) / 2;

        // Validate / extract boundary state (dim x m)
        let start = extract_boundary(cfg.start_state.as_ref(), dim, m)?;
        let end = extract_boundary(cfg.end_state.as_ref(), dim, m)?;
        let range = cfg.s_max - cfg.s_min;
        let inv_ds = n_segments as f64 / range;
        if !inv_ds.is_finite() || inv_ds <= 0.0 || !(inv_ds * inv_ds * inv_ds).is_finite() {
            return Err(PathError::InvalidRange {
                s_min: cfg.s_min,
                s_max: cfg.s_max,
            });
        }
        let coeffs = solve_general_thomas(waypoints, order, m, &start, &end)?;
        let max_abs_coeff = coeffs.iter().fold(0.0_f64, |acc, &c| acc.max(c.abs()));
        let deriv_scale = ((order + 1) * order * (order - 1) * (order - 2)) as f64;
        let inv_ds3 = inv_ds * inv_ds * inv_ds;
        if coeffs.iter().any(|c| !c.is_finite())
            || !max_abs_coeff.is_finite()
            || !(max_abs_coeff * deriv_scale).is_finite()
            || !(max_abs_coeff * deriv_scale * inv_ds3.max(1.0)).is_finite()
        {
            return Err(PathError::EvaluatorError {
                message: "spline construction produced non-finite coefficients".into(),
            });
        }

        Ok(Self {
            order,
            s_min: cfg.s_min,
            s_max: cfg.s_max,
            out_of_range_mode: cfg.out_of_range_mode,
            n_coef,
            n_segments,
            inv_ds,
            coeffs,
        })
    }

    #[inline(always)]
    fn segment_tau(&self, s: f64) -> (usize, f64) {
        let scaled = (s - self.s_min) * self.inv_ds;
        if scaled <= 0.0 {
            return (0, 0.0);
        }
        let max_scaled = self.n_segments as f64;
        if scaled >= max_scaled {
            return (self.n_segments - 1, 1.0);
        }
        let seg = scaled.floor() as usize;
        (seg, scaled - seg as f64)
    }

    /// Evaluate Horner polynomial and up to 3 derivatives at `t in [0,1]`.
    ///
    /// Returns `(q, dq, ddq, dddq)`.  Specialised fast paths for degree 5 and 3
    /// (the two most common cases); falls back to the general Horner+derivative
    /// accumulation for other degrees.
    #[inline(always)]
    fn eval_poly<const ORDER: u8>(coeffs: &[f64], t: f64) -> (f64, f64, f64, f64) {
        if coeffs.len() == 6 {
            let [a0, a1, a2, a3, a4, a5] = [
                coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4], coeffs[5],
            ];
            let q = a5
                .madd(t, a4)
                .madd(t, a3)
                .madd(t, a2)
                .madd(t, a1)
                .madd(t, a0);
            if ORDER == 0 {
                return (q, 0.0, 0.0, 0.0);
            }
            let dq = (5.0 * a5)
                .madd(t, 4.0 * a4)
                .madd(t, 3.0 * a3)
                .madd(t, 2.0 * a2)
                .madd(t, a1);
            let ddq = (20.0 * a5)
                .madd(t, 12.0 * a4)
                .madd(t, 6.0 * a3)
                .madd(t, 2.0 * a2);
            if ORDER == 2 {
                return (q, dq, ddq, 0.0);
            }
            let dddq = (60.0 * a5).madd(t, 24.0 * a4).madd(t, 6.0 * a3);
            return (q, dq, ddq, dddq);
        }
        if coeffs.len() == 4 {
            let [a0, a1, a2, a3] = [coeffs[0], coeffs[1], coeffs[2], coeffs[3]];
            let q = a3.madd(t, a2).madd(t, a1).madd(t, a0);
            if ORDER == 0 {
                return (q, 0.0, 0.0, 0.0);
            }
            let dq = (3.0 * a3).madd(t, 2.0 * a2).madd(t, a1);
            let ddq = (6.0 * a3).madd(t, 2.0 * a2);
            if ORDER == 2 {
                return (q, dq, ddq, 0.0);
            }
            return (q, dq, ddq, 6.0 * a3);
        }
        // General Horner + simultaneous derivative accumulation (arbitrary degree).
        let n = coeffs.len() - 1;
        let mut b0 = coeffs[n];
        let mut b1 = 0.0_f64;
        let mut b2 = 0.0_f64;
        let mut b3 = 0.0_f64;
        for k in (0..n).rev() {
            if ORDER >= 3 {
                b3 = b3.madd(t, 3.0 * b2);
            }
            if ORDER >= 2 {
                b2 = b2.madd(t, 2.0 * b1);
            }
            if ORDER >= 1 {
                b1 = b1.madd(t, b0);
            }
            b0 = b0.madd(t, coeffs[k]);
        }
        (b0, b1, b2, b3)
    }

    /// Evaluate position and up to `ORDER` derivatives at path parameter `s`
    /// for all `dim` joints, writing results into the supplied column slices.
    ///
    /// `ORDER` controls which slices must be valid:
    ///   - `0` : only `q_col` is written; `dq_col / ddq_col / dddq_col` are ignored
    ///   - `2` : `q_col`, `dq_col`, `ddq_col` are written; `dddq_col` is ignored
    ///   - `3` : all four slices are written
    ///
    /// Callers in `path_core.rs` specialise this with `eval_at::<0>`, `eval_at::<2>`,
    /// and `eval_at::<3>`, replacing the former `eval_at_q_only`, `eval_at_up_to_2nd`,
    /// and `eval_at_full` methods.
    #[inline(always)]
    pub fn eval_at<const ORDER: u8>(
        &self,
        s: f64,
        _dim: usize,
        q_col: &mut [f64],
        dq_col: &mut [f64],
        ddq_col: &mut [f64],
        dddq_col: &mut [f64],
    ) {
        let (seg, tau) = self.segment_tau(s);
        let seg_offset = seg * self.n_coef;
        let inv_ds2 = self.inv_ds * self.inv_ds;
        let inv_ds3 = inv_ds2 * self.inv_ds;
        let stride = self.n_segments * self.n_coef;
        for (i, q_v) in q_col.iter_mut().enumerate() {
            let start = i * stride + seg_offset;
            let (q_val, dq_val, ddq_val, dddq_val) =
                Self::eval_poly::<ORDER>(&self.coeffs[start..start + self.n_coef], tau);
            *q_v = q_val;
            if ORDER >= 2 {
                dq_col[i] = dq_val * self.inv_ds;
                ddq_col[i] = ddq_val * inv_ds2;
            }
            if ORDER >= 3 {
                dddq_col[i] = dddq_val * inv_ds3;
            }
        }
    }
}

// --- Boundary helpers --------------------------------------------------------

/// Extract boundary state as a flat `dim x m` array (row-major: `[d][r]`).
/// Returns `vec![0; dim*m]` when `state` is `None`.
fn extract_boundary(
    state: Option<&DMatrix<f64>>,
    dim: usize,
    m: usize,
) -> Result<Vec<f64>, PathError> {
    let total = dim.checked_mul(m).ok_or_else(|| PathError::EvaluatorError {
        message: format!("spline boundary buffer dimensions overflow: dim={dim}, m={m}"),
    })?;
    let mut out = try_reserve_vec(total).map_err(|reason| PathError::EvaluatorError {
        message: format!("cannot allocate the spline boundary buffer: {reason}"),
    })?;
    out.resize(total, 0.0);
    match state {
        None => Ok(out),
        Some(mat) => {
            if mat.nrows() != dim || mat.ncols() != m {
                return Err(PathError::DimensionMismatch);
            }
            // Row-major: out[d * m + r] = mat[(d, r)]
            for (d, row) in out.chunks_mut(m).enumerate() {
                for (r, val) in row.iter_mut().enumerate() {
                    let v = mat[(d, r)];
                    if !v.is_finite() {
                        return Err(PathError::EvaluatorError {
                            message: format!(
                                "non-finite boundary state at row {d}, column {r}: {v}"
                            ),
                        });
                    }
                    *val = v;
                }
            }
            Ok(out)
        }
    }
}

// --- Unified O(N) block-Thomas solver ----------------------------------------
//
// For any odd order p=2m+1 with uniform parametrisation (h=1 per segment):
//
// Each segment i has 2m+2 Horner coefficients.  The lower m+1 are:
//   a[0] = y_i,  a[r] = u_r(i)  for r=1..m
// where u_r(i) are the m derivative unknowns at node i.
//
// The upper m+1 (a[m+1]..a[2m+1]) are determined by the endpoint conditions
// and expressed as a linear combination of (dy_i, u(i), u(i+1)).
//
// Enforcing C^{m+1}..C^{2m} continuity at each interior node gives:
//
//   A*u_{i-1}  +  B*u_i  +  C*u_{i+1}  =  R*[dy_{i-1}, dy_i]^T
//
// where A, B, C, R are constant m x m (resp. m x 2) matrices depending only on m.
// These are stored as compile-time constants for m=1,2,3 and computed
// at run-time for larger m via the general formula.
//
// The block Thomas algorithm solves this in O(N) time per dimension.
// The solve for each dimension is independent and runs in parallel via Rayon.
//
// Boundary conditions at the two endpoint nodes:
//   u(0)   = start_state[d, :]   (the m boundary derivative values)
//   u(N-1) = end_state[d, :]
//
// These are absorbed as known vectors; the interior system has size (N-2) x m.

// --- Block matrices ----------------------------------------------------------

/// Precomputed block-tridiagonal matrices for a given [`m`](Self::m).
///
/// All `m x m` matrices use [`DMatrix<f64>`](DMatrix) for nalgebra operations.
/// [`h_coeff`](Self::h_coeff) has shape `(m+1) x (1+2m)`.
struct BlockMatrices {
    m: usize,
    a: DMatrix<f64>,
    b: DMatrix<f64>,
    c: DMatrix<f64>,
    /// R: `m x 2`.
    r: DMatrix<f64>,
    /// Shape `(m+1) x (1+2m)`; row i: `a[m+1+i]`.
    h_coeff: DMatrix<f64>,
    /// Right-side diagonal column scaling (`1.0` for `m <= 3`).
    col_scale: DVector<f64>,
}

impl BlockMatrices {
    fn for_order(m: usize) -> Result<Self, PathError> {
        // Use precomputed exact-rational values for m=1,2,3; fall back to
        // the exact-integer Bareiss derivation + equilibration for larger m.
        match m {
            1 => Ok(Self::m1()),
            2 => Ok(Self::m2()),
            3 => Ok(Self::m3()),
            _ => Self::general(m),
        }
    }

    // p=3 (m=1): A=[1], B=[4], C=[1], R=[[3,3]]
    // Hermite: a[2]=3*dy-2*u0-u1, a[3]=-2*dy+u0+u1
    fn m1() -> Self {
        BlockMatrices {
            m: 1,
            a: DMatrix::from_row_slice(1, 1, &[1.0]),
            b: DMatrix::from_row_slice(1, 1, &[4.0]),
            c: DMatrix::from_row_slice(1, 1, &[1.0]),
            r: DMatrix::from_row_slice(1, 2, &[3.0, 3.0]),
            h_coeff: DMatrix::from_row_slice(2, 3, &[3.0, -2.0, -1.0, -2.0, 1.0, 1.0]),
            col_scale: DVector::from_element(1, 1.0),
        }
    }

    // p=5 (m=2): known exact matrices (verified by Python derivation)
    // Hermite: a[3]=10dy-6u0_1-3u0_2-4u1_1+u1_2
    //          a[4]=-15dy+8u0_1+3u0_2+7u1_1-2u1_2
    //          a[5]=6dy-3u0_1-u0_2-3u1_1+u1_2
    // A=[[-4,-1],[-7,-2]], B=[[0,6],[-16,0]], C=[[4,-1],[-7,2]]
    // R=[[-10,10],[-15,-15]]
    fn m2() -> Self {
        BlockMatrices {
            m: 2,
            a: DMatrix::from_row_slice(2, 2, &[-4.0, -1.0, -7.0, -2.0]),
            b: DMatrix::from_row_slice(2, 2, &[0.0, 6.0, -16.0, 0.0]),
            c: DMatrix::from_row_slice(2, 2, &[4.0, -1.0, -7.0, 2.0]),
            r: DMatrix::from_row_slice(2, 2, &[-10.0, 10.0, -15.0, -15.0]),
            h_coeff: DMatrix::from_row_slice(
                3,
                5,
                &[
                    10.0, -6.0, -3.0, -4.0, 1.0, -15.0, 8.0, 3.0, 7.0, -2.0, 6.0, -3.0, -1.0, -3.0,
                    1.0,
                ],
            ),
            col_scale: DVector::from_element(2, 1.0),
        }
    }

    // p=7 (m=3): derived by Python symbolic computation
    // A=[[15,5,1],[39,14,3],[34,13,3]]
    // B=[[40,0,8],[0,-40,0],[72,0,8]]
    // C=[[15,-5,1],[-39,14,-3],[34,-13,3]]
    // R=[[35,35],[84,-84],[70,70]]
    fn m3() -> Self {
        BlockMatrices {
            m: 3,
            a: DMatrix::from_row_slice(3, 3, &[15.0, 5.0, 1.0, 39.0, 14.0, 3.0, 34.0, 13.0, 3.0]),
            b: DMatrix::from_row_slice(3, 3, &[40.0, 0.0, 8.0, 0.0, -40.0, 0.0, 72.0, 0.0, 8.0]),
            c: DMatrix::from_row_slice(
                3,
                3,
                &[15.0, -5.0, 1.0, -39.0, 14.0, -3.0, 34.0, -13.0, 3.0],
            ),
            r: DMatrix::from_row_slice(3, 2, &[35.0, 35.0, 84.0, -84.0, 70.0, 70.0]),
            h_coeff: DMatrix::from_row_slice(
                4,
                7,
                &[
                    35.0, -20.0, -10.0, -4.0, -15.0, 5.0, -1.0, -84.0, 45.0, 20.0, 6.0, 39.0,
                    -14.0, 3.0, 70.0, -36.0, -15.0, -4.0, -34.0, 13.0, -3.0, -20.0, 10.0, 4.0, 1.0,
                    10.0, -4.0, 1.0,
                ],
            ),
            col_scale: DVector::from_element(3, 1.0),
        }
    }

    /// General derivation for m >= 4 via exact i128 Bareiss inversion + equilibration.
    fn general(m: usize) -> Result<Self, PathError> {
        let Some(p) = m.checked_mul(2).and_then(|v| v.checked_add(1)) else {
            return Err(PathError::InvalidOrder { order: usize::MAX });
        };
        if m == 0 || p > MAX_SPLINE_ORDER {
            return Err(PathError::InvalidOrder { order: p });
        }

        // Exact integer M ((m+1) x (m+1)): endpoint conditions at t=1
        // M[r][k-(m+1)] = C(k, r)  for r=0..m, k=m+1..2m+1 (|det M| == 1).
        let n = m + 1;
        let binom_i128 = |nn: usize, k: usize| -> i128 {
            if k > nn {
                return 0;
            }
            let mut acc = 1_i128;
            for i in 0..k {
                acc = acc * ((nn - i) as i128) / ((i + 1) as i128);
            }
            acc
        };

        let mut aug = vec![vec![0_i128; 2 * n]; n];
        for (r, row) in aug.iter_mut().enumerate() {
            for (col_idx, k) in (m + 1..=p).enumerate() {
                row[col_idx] = binom_i128(k, r);
            }
            row[n + r] = 1;
        }
        let mut prev_piv = 1_i128;
        for k in 0..n {
            let piv_row = (k..n)
                .find(|&r| aug[r][k] != 0)
                .ok_or(PathError::SingularSystem)?;
            if piv_row != k {
                aug.swap(k, piv_row);
            }
            let piv = aug[k][k];
            for i in 0..n {
                if i == k {
                    continue;
                }
                let (row_i, row_k) = if i < k {
                    let (left, right) = aug.split_at_mut(k);
                    (&mut left[i], &right[0])
                } else {
                    let (left, right) = aug.split_at_mut(i);
                    (&mut right[0], &left[k])
                };
                let aik = row_i[k];
                for (j, (cell, &piv_val)) in row_i.iter_mut().zip(row_k.iter()).enumerate() {
                    if j == k {
                        continue;
                    }
                    let num = piv * *cell - aik * piv_val;
                    *cell = num / prev_piv;
                }
                row_i[k] = 0;
            }
            prev_piv = piv;
        }
        if prev_piv.abs() != 1 {
            return Err(PathError::SingularSystem);
        }
        let mut minv = vec![vec![0_i128; n]; n];
        for r in 0..n {
            for c in 0..n {
                minv[r][c] = aug[r][n + c] / prev_piv;
            }
        }

        let basis = 1 + 2 * m;
        let mut rhs_mat = vec![vec![0_i128; basis]; n];
        rhs_mat[0][0] = 1;
        for entry in rhs_mat[0].iter_mut().skip(1).take(m) {
            *entry = -1;
        }
        for (r, row) in rhs_mat.iter_mut().enumerate().skip(1) {
            row[m + r] = 1;
            for (k, entry) in row.iter_mut().enumerate().take(n).skip(r) {
                *entry -= binom_i128(k, r);
            }
        }

        let mut h_int = vec![vec![0_i128; basis]; n];
        let mut h_coeff = DMatrix::<f64>::zeros(n, basis);
        for i in 0..n {
            for j in 0..basis {
                let val: i128 = (0..n).map(|k| minv[i][k] * rhs_mat[k][j]).sum();
                h_int[i][j] = val;
                h_coeff[(i, j)] = val as f64;
            }
        }

        // Build exact integer A, B, C, R from continuity equations.
        let bs = 2 + 3 * m;
        let get_coeff_vec = |k: usize, is_left: bool| -> Vec<i128> {
            let mut v = vec![0_i128; bs];
            if k == 0 {
                return v;
            }
            if k <= m {
                let offset = if is_left { 2 } else { 2 + m };
                v[offset + k - 1] = 1;
                return v;
            }
            let ic = k - (m + 1);
            for (b, &cv) in h_int[ic].iter().enumerate() {
                if cv == 0 {
                    continue;
                }
                if b == 0 {
                    v[usize::from(!is_left)] += cv;
                } else if b <= m {
                    let offset = if is_left { 2 } else { 2 + m };
                    v[offset + b - 1] += cv;
                } else {
                    let offset = if is_left { 2 + m } else { 2 + 2 * m };
                    v[offset + b - m - 1] += cv;
                }
            }
            v
        };

        let mut a_mat = DMatrix::<f64>::zeros(m, m);
        let mut b_mat = DMatrix::<f64>::zeros(m, m);
        let mut c_mat = DMatrix::<f64>::zeros(m, m);
        let mut r_mat = DMatrix::<f64>::zeros(m, 2);

        for (eq_idx, r) in (m + 1..=2 * m).enumerate() {
            let mut lhs = vec![0_i128; bs];
            for k in r..=p {
                let cv = get_coeff_vec(k, true);
                let bc = binom_i128(k, r);
                for j in 0..bs {
                    lhs[j] += cv[j] * bc;
                }
            }
            let rhs_v = get_coeff_vec(r, false);
            for j in 0..m {
                a_mat[(eq_idx, j)] = (lhs[2 + j] - rhs_v[2 + j]) as f64;
                b_mat[(eq_idx, j)] = (lhs[2 + m + j] - rhs_v[2 + m + j]) as f64;
                c_mat[(eq_idx, j)] = (lhs[2 + 2 * m + j] - rhs_v[2 + 2 * m + j]) as f64;
            }
            r_mat[(eq_idx, 0)] = -(lhs[0] - rhs_v[0]) as f64;
            r_mat[(eq_idx, 1)] = -(lhs[1] - rhs_v[1]) as f64;
        }

        // Equilibrate rows then columns for high-order block-Thomas stability.
        for eq_idx in 0..m {
            let row_scale = b_mat.row(eq_idx).amax();
            if !row_scale.is_finite() || row_scale == 0.0 {
                return Err(PathError::SingularSystem);
            }
            let inv = 1.0 / row_scale;
            for j in 0..m {
                a_mat[(eq_idx, j)] *= inv;
                b_mat[(eq_idx, j)] *= inv;
                c_mat[(eq_idx, j)] *= inv;
            }
            r_mat[(eq_idx, 0)] *= inv;
            r_mat[(eq_idx, 1)] *= inv;
        }
        let mut col_scale = DVector::<f64>::zeros(m);
        for j in 0..m {
            let col_norm = b_mat.column(j).amax();
            if !col_norm.is_finite() || col_norm == 0.0 {
                return Err(PathError::SingularSystem);
            }
            let dc = 1.0 / col_norm;
            col_scale[j] = dc;
            for eq_idx in 0..m {
                a_mat[(eq_idx, j)] *= dc;
                b_mat[(eq_idx, j)] *= dc;
                c_mat[(eq_idx, j)] *= dc;
            }
        }

        Ok(BlockMatrices {
            m,
            a: a_mat,
            b: b_mat,
            c: c_mat,
            r: r_mat,
            h_coeff,
            col_scale,
        })
    }

    /// Compute RHS: `out = R * [dy_prev, dy_next]^T`
    #[inline(always)]
    fn compute_rhs(&self, dy_prev: f64, dy_next: f64, out: &mut [f64]) {
        let r0 = self.r.column(0);
        let r1 = self.r.column(1);
        for (o, (&c0, &c1)) in out.iter_mut().zip(r0.iter().zip(r1.iter())) {
            *o = c0.madd(dy_prev, c1 * dy_next);
        }
    }

    /// Reconstruct upper Horner coefficients `a[m+1]..a[2m+1]` into `out`.
    ///
    /// [`h_coeff`](Self::h_coeff) row layout: `[dy_coeff, u0_1..m, u1_1..m]` (1 + 2m columns).
    #[inline(always)]
    fn upper_coeffs(&self, dy: f64, u0: &[f64], u1: &[f64], out: &mut [f64]) {
        let m = self.m;
        for (o, row) in out.iter_mut().zip(self.h_coeff.row_iter()) {
            // dot(row[1..=m], u0) + dot(row[m+1..=2m], u1)
            let dot_u0: f64 = row
                .iter()
                .skip(1)
                .take(m)
                .zip(u0.iter())
                .fold(0.0, |sum, (&c, &v)| c.madd(v, sum));
            let dot_u1: f64 = row
                .iter()
                .skip(1 + m)
                .zip(u1.iter())
                .fold(0.0, |sum, (&c, &v)| c.madd(v, sum));
            *o = row[0].madd(dy, dot_u0) + dot_u1;
        }
    }
}

// --- Main solver -------------------------------------------------------------

/// Unified O(N) block-Thomas spline solver for any odd order `p = 2m+1`.
///
/// `start_bd` and `end_bd` are flat `dim x m` arrays (row-major) containing
/// the m boundary derivative values at the first and last waypoint respectively.
fn solve_general_thomas(
    waypoints: DMatrixView<'_, f64>,
    order: usize,
    m: usize,
    start_bd: &[f64],
    end_bd: &[f64],
) -> Result<Vec<f64>, PathError> {
    let dim = waypoints.nrows();
    let n = waypoints.ncols(); // number of nodes
    let ns = n - 1; // number of segments
    let n_coef = order + 1; // = 2m+2

    let bm = BlockMatrices::for_order(m)?;

    let chunk_len = ns
        .checked_mul(n_coef)
        .ok_or_else(|| PathError::EvaluatorError {
            message: format!(
                "spline coefficient buffer dimensions overflow: segments={ns}, n_coef={n_coef}"
            ),
        })?;
    let total_len = dim
        .checked_mul(chunk_len)
        .ok_or_else(|| PathError::EvaluatorError {
            message: format!(
                "spline coefficient buffer dimensions overflow: dim={dim}, chunk_len={chunk_len}"
            ),
        })?;
    let mut coeffs = try_reserve_vec(total_len).map_err(|reason| PathError::EvaluatorError {
        message: format!("cannot allocate the spline coefficient buffer: {reason}"),
    })?;
    coeffs.resize(total_len, 0.0f64);
    let waypoints = &waypoints;

    let solve_dim = |(d, chunk): (usize, &mut [f64])| -> Result<(), PathError> {
        // Boundary derivative slices for this dimension: no allocation needed.
        let u_start = &start_bd[d * m..(d + 1) * m];
        let u_end = &end_bd[d * m..(d + 1) * m];
        thomas_row(
            waypoints,
            (d, n, ns, m, n_coef),
            &bm,
            (u_start, u_end),
            chunk,
        )
    };
    let threshold = if dim <= 1 { usize::MAX } else { 2048 };
    crate::runtime::run_parallel_if_safe(
        &mut coeffs,
        dim.saturating_mul(n),
        threshold,
        |buf| buf.chunks_mut(chunk_len).enumerate().try_for_each(solve_dim),
        |buf| buf.par_chunks_mut(chunk_len).enumerate().try_for_each(solve_dim),
    )?;

    Ok(coeffs)
}

/// Solve one dimension with the block-Thomas algorithm.
///
/// # Block-Thomas algorithm
///
/// The block-tridiagonal system is:
///   A*u_{i-1} + B*u_i + C*u_{i+1} = rhs_i,  i=1..N-2
/// with u_0 = u_start, u_{N-1} = u_end (known boundary values).
///
/// Forward sweep: B'_0 = B - A*(0) = B (u_{-1}=u_start contributes only to rhs).
///   B'_i = B - A * (B'_{i-1}^{-1} * C)
///   r'_i = rhs_i - A * (B'_{i-1}^{-1} * r'_{i-1})
///
/// Back substitution: u_{N-2} = B'_{N-2}^{-1} * r'_{N-2}
///   u_i = B'_i^{-1} * (r'_i - C * u_{i+1})
fn thomas_row(
    waypoints: &DMatrixView<'_, f64>,
    (d, n, ns, m, n_coef): (usize, usize, usize, usize, usize),
    bm: &BlockMatrices,
    (u_start, u_end): (&[f64], &[f64]),
    chunk: &mut [f64],
) -> Result<(), PathError> {
    // Segment differences: dy[i] = waypoints[d, i+1] - waypoints[d, i]
    let row_d = waypoints.row(d);
    let dy: Vec<f64> = row_d
        .iter()
        .zip(row_d.iter().skip(1))
        .map(|(&a, &b)| b - a)
        .collect();
    if dy.iter().any(|v| !v.is_finite()) {
        return Err(PathError::EvaluatorError {
            message: "spline waypoint differences overflowed finite range".into(),
        });
    }

    // Scratch buffers
    let mut rhs = vec![0.0f64; m];
    let mut upper_buf = vec![0.0f64; m + 1];

    // Special case: single segment
    if n == 2 {
        bm.upper_coeffs(dy[0], u_start, u_end, &mut upper_buf);
        write_segment_coeffs(chunk, 0, n_coef, m, waypoints[(d, 0)], u_start, &upper_buf);
        return Ok(());
    }

    let ni = n - 2; // number of interior nodes (indices 1..=n-2)

    // --- Forward sweep -------------------------------------------------------
    // b_inv_c_list[i] : B'_i^{-1} * C   (m x m DMatrix)
    // b_inv_r_list[i] : B'_i^{-1} * r'_i (m-DVector)
    // Forward sweep: accumulate B'^{-1}*C and B'^{-1}*rhs using DMatrix
    let mut b_inv_c_list: Vec<DMatrix<f64>> = Vec::with_capacity(ni);
    let mut b_inv_r_list: Vec<DVector<f64>> = Vec::with_capacity(ni);

    // Precompute boundary correction vectors (scaled for m >= 4 equilibration; 0-ulp untouched for m <= 3)
    let mut u_start_vec = DVector::from_column_slice(u_start);
    let mut u_end_vec = DVector::from_column_slice(u_end);
    if m > 3 {
        u_start_vec.component_div_assign(&bm.col_scale);
        u_end_vec.component_div_assign(&bm.col_scale);
    }

    for i in 0..ni {
        let node = i + 1;
        bm.compute_rhs(dy[node - 1], dy[node], &mut rhs);
        let mut rhs_curr = DVector::from_column_slice(&rhs);

        // Absorb boundary nodes into the RHS at the two ends of the interior system
        if i == 0 {
            rhs_curr -= &bm.a * &u_start_vec;
        }
        if i == ni - 1 {
            rhs_curr -= &bm.c * &u_end_vec;
        }

        // B'_i = B  (i=0) or  B - A * (B'_{i-1}^{-1} * C)
        let b_cur = if i == 0 {
            bm.b.clone()
        } else {
            &bm.b - &bm.a * &b_inv_c_list[i - 1]
        };

        // r'_i -= A * (B'_{i-1}^{-1} * r'_{i-1})  for i > 0
        if i > 0 {
            rhs_curr -= &bm.a * &b_inv_r_list[i - 1];
        }

        let lu = b_cur.lu();
        b_inv_c_list.push(lu.solve(&bm.c).ok_or(PathError::SingularSystem)?);
        b_inv_r_list.push(lu.solve(&rhs_curr).ok_or(PathError::SingularSystem)?);
    }

    // --- Back substitution ---------------------------------------------------
    // u_list[i] stores the recovered derivative DVector at interior node i+1.
    let mut u_list: Vec<DVector<f64>> = vec![DVector::zeros(m); ni];
    u_list[ni - 1] = b_inv_r_list[ni - 1].clone();
    for i in (0..ni - 1).rev() {
        u_list[i] = &b_inv_r_list[i] - &b_inv_c_list[i] * &u_list[i + 1];
    }
    if m > 3 {
        for u in &mut u_list {
            u.component_mul_assign(&bm.col_scale);
        }
    }

    // --- Reconstruct Horner coefficients ------------------------------------
    let u_at = |k: usize| -> &[f64] {
        if k == 0 {
            u_start
        } else if k >= n - 1 {
            u_end
        } else {
            u_list[k - 1].as_slice()
        }
    };

    for seg in 0..ns {
        let ul = u_at(seg);
        let ur = u_at(seg + 1);
        bm.upper_coeffs(dy[seg], ul, ur, &mut upper_buf);
        write_segment_coeffs(chunk, seg, n_coef, m, waypoints[(d, seg)], ul, &upper_buf);
    }

    Ok(())
}

/// Write the full Horner coefficient block for one segment into `chunk`.
/// Layout: `chunk[seg * n_coef .. (seg+1) * n_coef]`
///   - a[0]       = y_left
///   - a[1..m]    = u_left[0..m-1]  (derivatives 1..m)
///   - a[m+1..2m+1] = upper[0..m]
#[inline(always)]
fn write_segment_coeffs(
    chunk: &mut [f64],
    seg: usize,
    n_coef: usize,
    m: usize,
    y_left: f64,
    u_left: &[f64],
    upper: &[f64],
) {
    let base = seg * n_coef;
    chunk[base] = y_left;
    chunk[base + 1..base + 1 + m].copy_from_slice(u_left);
    chunk[base + m + 1..base + m + 1 + (m + 1)].copy_from_slice(upper);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::path::Path;

    #[test]
    fn invalid_and_unbounded_spline_orders_return_err_without_aborting() {
        let waypoints = DMatrix::from_row_slice(2, 3, &[0.0, 0.5, 1.0, 0.0, 0.25, 1.0]);
        for bad_order in [0, 1, 2, 4, 6, 22, 23, 100_001, 1_000_000_001, usize::MAX] {
            let cfg = SplineConfig {
                order: bad_order,
                ..SplineConfig::default()
            };
            let err = Path::from_waypoints_interpolating(&waypoints, cfg)
                .err()
                .unwrap_or_else(|| panic!("expected Err for order={bad_order}"));
            assert!(
                matches!(err, PathError::InvalidOrder { order } if order == bad_order),
                "unexpected error for order={bad_order}: {err}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("odd integer") && msg.contains("21"),
                "message missing odd/range contract for order={bad_order}: {msg}"
            );

            let cfg_low = SplineConfig {
                order: bad_order,
                ..SplineConfig::default()
            };
            let err_low = SplinePath::from_waypoints(&waypoints, &cfg_low)
                .err()
                .unwrap_or_else(|| panic!("expected Err for low-level order={bad_order}"));
            assert!(matches!(
                err_low,
                PathError::InvalidOrder { order } if order == bad_order
            ));
        }

        for good_order in [3, 5, 7, 9, 11, 13, 15, 17, 19, MAX_SPLINE_ORDER] {
            let cfg = SplineConfig {
                order: good_order,
                ..SplineConfig::default()
            };
            let path = Path::from_waypoints_interpolating(&waypoints, cfg)
                .unwrap_or_else(|e| panic!("valid odd order {good_order} failed: {e}"));
            let eval = path.evaluate_up_to_3rd(&[0.0, 0.5, 1.0]).unwrap();
            assert!(eval.q.iter().all(|v| v.is_finite()));
            let tol = if good_order <= 15 { 1e-10 } else { 1e-7 };
            assert!((eval.q[(0, 0)] - 0.0).abs() < tol, "order={good_order}");
            assert!((eval.q[(0, 1)] - 0.5).abs() < tol, "order={good_order}");
            assert!((eval.q[(0, 2)] - 1.0).abs() < tol, "order={good_order}");
            assert!((eval.q[(1, 0)] - 0.0).abs() < tol, "order={good_order}");
            assert!((eval.q[(1, 1)] - 0.25).abs() < tol, "order={good_order}");
            assert!((eval.q[(1, 2)] - 1.0).abs() < tol, "order={good_order}");
            let dq = eval.dq.as_ref().unwrap();
            let tol_dq = tol * (good_order as f64) * 3.0;
            // Zero boundary states mean normalized derivative u_1 == 0 -> q'(0)=q'(1)=0.
            assert!(
                dq[(0, 0)].abs() < tol_dq && dq[(0, 2)].abs() < tol_dq,
                "order={good_order} dq=({}, {})",
                dq[(0, 0)],
                dq[(0, 2)]
            );
        }

        // Multi-segment test for orders 15 and 21 with non-zero endpoint derivative.
        let multi = DMatrix::from_fn(2, 10, |r, c| {
            let x = c as f64 / 9.0;
            if r == 0 { x } else { (std::f64::consts::PI * x).sin() }
        });
        for high_order in [15, MAX_SPLINE_ORDER] {
            let m = (high_order - 1) / 2;
            let mut start_state = DMatrix::zeros(2, m);
            let h = 1.0 / 9.0;
            start_state[(0, 0)] = h;
            let cfg = SplineConfig {
                order: high_order,
                start_state: Some(start_state),
                ..SplineConfig::default()
            };
            let path = Path::from_waypoints_interpolating(&multi, cfg).unwrap();
            let s_grid: Vec<f64> = (0..10).map(|c| c as f64 / 9.0).collect();
            let eval = path.evaluate_up_to_2nd(&s_grid).unwrap();
            let tol = if high_order <= 15 { 1e-9 } else { 1e-6 };
            let tol_dq = tol * (high_order as f64) * 3.0;
            for c in 0..10 {
                for r in 0..2 {
                    assert!(
                        (eval.q[(r, c)] - multi[(r, c)]).abs() < tol,
                        "order={high_order} ({r},{c}) err={}",
                        (eval.q[(r, c)] - multi[(r, c)]).abs()
                    );
                }
            }
            assert!((eval.dq.as_ref().unwrap()[(0, 0)] - 1.0).abs() < tol_dq);
        }

        // Reject overflowing inv_ds^3 or dy.
        assert!(matches!(
            SplinePath::from_waypoints(
                &waypoints,
                &SplineConfig { s_min: 0.0, s_max: 1e-120, ..SplineConfig::default() },
            ),
            Err(PathError::InvalidRange { .. })
        ));
        let bad_dy = DMatrix::from_row_slice(1, 3, &[-1e308, 0.0, 1e308]);
        assert!(matches!(
            SplinePath::from_waypoints(&bad_dy, &SplineConfig::default()),
            Err(PathError::EvaluatorError { .. })
        ));
        let tiny_range_huge_wp = DMatrix::from_row_slice(1, 2, &[0.0, 1.0e200]);
        assert!(matches!(
            SplinePath::from_waypoints(
                &tiny_range_huge_wp,
                &SplineConfig {
                    order: 5,
                    s_min: 0.0,
                    s_max: 1.0e-50,
                    ..SplineConfig::default()
                },
            ),
            Err(PathError::EvaluatorError { .. })
        ));
        let unit_range_deriv_overflow = DMatrix::from_row_slice(1, 2, &[0.0, 1.0e307]);
        assert!(matches!(
            SplinePath::from_waypoints(
                &unit_range_deriv_overflow,
                &SplineConfig {
                    order: 5,
                    s_min: 0.0,
                    s_max: 1.0,
                    ..SplineConfig::default()
                },
            ),
            Err(PathError::EvaluatorError { .. })
        ));
    }
}
