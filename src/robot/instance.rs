//! Path instances: a path of a robot on a grid of stations.

use super::limits::Rates;
use super::model::{Robot, Space};
use crate::constraints::{Constraints, DEFAULT_PATH_REGULARITY_TOL};
use crate::copp::constraints::try_alloc_vec_elem;
use crate::copp::problem_input::{
    PathModel, ProblemInput, TorqueCoefficients, robot_without_dynamics,
};
use crate::diag::{ConstraintError, CoppError, PathError, RobotDynamicsError};
use crate::math::float::FloatMulAdd;
use crate::path::{Path, PathDerivatives};
use nalgebra::DMatrix;
use std::borrow::Cow;
use std::f64::consts::SQRT_2;
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// The path of a [`PathInstance`], given in one space of the robot.
///
/// Convert into it from:
/// - a [`Path`], moved in, or an `Arc<Path>`, shared between instances: a
///   continuous path, evaluated at the stations and, by
///   [`PathInstance::eval`], anywhere in its range;
/// - [`PathDerivatives`], moved in: derivatives computed elsewhere, one column
///   per station, with at least `q`, `dq`, and `ddq`. [`PathInstance::eval`]
///   reads them only at the stations.
pub enum PathSource {
    /// A continuous path.
    Path(Arc<Path>),
    /// Derivatives at the stations, one column per station.
    Derivatives(PathDerivatives),
}

impl fmt::Debug for PathSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Path(path) => f
                .debug_struct("Path")
                .field("dim", &path.dim())
                .field("s_range", &path.s_range())
                .finish(),
            Self::Derivatives(d) => f
                .debug_struct("Derivatives")
                .field("shape", &d.q.shape())
                .field("third_order", &d.dddq.is_some())
                .finish(),
        }
    }
}

impl From<Path> for PathSource {
    fn from(path: Path) -> Self {
        Self::Path(Arc::new(path))
    }
}

impl From<Arc<Path>> for PathSource {
    fn from(path: Arc<Path>) -> Self {
        Self::Path(path)
    }
}

impl From<PathDerivatives> for PathSource {
    fn from(derivatives: PathDerivatives) -> Self {
        Self::Derivatives(derivatives)
    }
}

// Derivatives of a path at consecutive stations: `q` and its first three
// derivatives with respect to `s`, `dim` values per station, column-major.
// The third derivative is kept only when every station has it.
pub(crate) struct Jets {
    pub(crate) dim: usize,
    pub(crate) q: Vec<f64>,
    pub(crate) dq: Vec<f64>,
    pub(crate) ddq: Vec<f64>,
    pub(crate) dddq: Option<Vec<f64>>,
}

impl Jets {
    // Take derivatives with one column per station: `q`, `dq`, and `ddq` are
    // required, `dddq` is kept when present. The storage moves.
    pub(crate) fn from_derivatives(d: PathDerivatives, caller: &str) -> Result<Self, CoppError> {
        let PathDerivatives { q, dq, ddq, dddq } = d;
        let (Some(dq), Some(ddq)) = (dq, ddq) else {
            return Err(CoppError::InvalidInput(
                caller.into(),
                "the derivatives need at least dq and ddq".into(),
            ));
        };
        let shape = q.shape();
        if shape.0 == 0 || [&dq, &ddq].into_iter().chain(&dddq).any(|m| m.shape() != shape) {
            return Err(ConstraintError::NoMatchDimensions.into());
        }
        let named = [("q", &q), ("dq", &dq), ("ddq", &ddq)];
        for (name, m) in named.into_iter().chain(dddq.as_ref().map(|m| ("dddq", m))) {
            if let Some(i) = m.iter().position(|v| !v.is_finite()) {
                return Err(ConstraintError::NonFiniteValue {
                    name,
                    row: i % shape.0,
                    col: i / shape.0,
                    value: m[i],
                }
                .into());
            }
        }
        Ok(Self {
            dim: shape.0,
            q: q.data.into(),
            dq: dq.data.into(),
            ddq: ddq.data.into(),
            dddq: dddq.map(|m| m.data.into()),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.q.len() / self.dim
    }

    pub(crate) fn into_derivatives(self) -> PathDerivatives {
        let (dim, n) = (self.dim, self.len());
        PathDerivatives {
            q: DMatrix::from_vec(dim, n, self.q),
            dq: Some(DMatrix::from_vec(dim, n, self.dq)),
            ddq: Some(DMatrix::from_vec(dim, n, self.ddq)),
            dddq: self.dddq.map(|v| DMatrix::from_vec(dim, n, v)),
        }
    }
}

// Derivatives at consecutive stations, borrowed, laid out like `Jets`.
#[derive(Clone, Copy)]
pub(crate) struct JetsView<'a> {
    pub(crate) dim: usize,
    pub(crate) n: usize,
    pub(crate) q: &'a [f64],
    pub(crate) dq: &'a [f64],
    pub(crate) ddq: &'a [f64],
    pub(crate) dddq: Option<&'a [f64]>,
}

impl<'a> JetsView<'a> {
    // The rate of the coordinates along the path: `r = q' * s_dot`.
    pub(crate) fn rates(self) -> Rates<'a> {
        Rates {
            k: self.dim,
            n: self.n,
            u: self.dq,
            du: self.ddq,
            ddu: self.dddq,
        }
    }

    // `q`, `dq`, and `ddq` of station `j`.
    fn column(&self, j: usize) -> (&'a [f64], &'a [f64], &'a [f64]) {
        let r = j * self.dim..(j + 1) * self.dim;
        (&self.q[r.clone()], &self.dq[r.clone()], &self.ddq[r])
    }

    // Copy the stations `cols`, in that order.
    fn select(&self, cols: &[usize]) -> Jets {
        let dim = self.dim;
        let pick = |v: &[f64]| -> Vec<f64> {
            cols.iter()
                .flat_map(|&j| v[j * dim..(j + 1) * dim].iter().copied())
                .collect()
        };
        Jets {
            dim,
            q: pick(self.q),
            dq: pick(self.dq),
            ddq: pick(self.ddq),
            dddq: self.dddq.map(pick),
        }
    }
}

// Check that `s` is finite and strictly increasing, before anything is
// evaluated on it.
fn check_stations(s: &[f64]) -> Result<(), ConstraintError> {
    let bad = s.iter().position(|v| !v.is_finite());
    match bad.or_else(|| s.windows(2).position(|w| w[0] >= w[1])) {
        Some(index) => Err(ConstraintError::NonIncreasingS { index }),
        None => Ok(()),
    }
}

// Evaluate a path up to third order, or up to second order when it supports
// no more.
fn evaluate_path(path: &Path, s: &[f64]) -> Result<PathDerivatives, CoppError> {
    match path.evaluate_up_to_3rd(s) {
        Ok(d) => Ok(d),
        Err(PathError::UnsupportedDerivativeOrder { .. }) => Ok(path.evaluate_up_to_2nd(s)?),
        Err(e) => Err(e.into()),
    }
}

// The derivatives of a source at the stations `s`, in a space with `dim`
// coordinates: a path up to second order, derivatives as given.
fn evaluate(
    source: PathSource,
    s: &[f64],
    dim: usize,
    caller: &str,
) -> Result<(Option<Arc<Path>>, Jets), CoppError> {
    let (path, derivatives) = match source {
        PathSource::Path(path) => {
            if path.dim() != dim {
                return Err(CoppError::InvalidInput(
                    caller.into(),
                    format!("the path has {} coordinates, but the space has {dim}", path.dim()),
                ));
            }
            let d = path.evaluate_up_to_2nd(s)?;
            (Some(path), d)
        }
        PathSource::Derivatives(d) => {
            if d.q.shape() != (dim, s.len()) {
                return Err(CoppError::InvalidInput(
                    caller.into(),
                    format!(
                        "the derivatives have shape {:?}, but the space has {dim} coordinates and there are {} stations",
                        d.q.shape(),
                        s.len()
                    ),
                ));
            }
            (None, d)
        }
    };
    Ok((path, Jets::from_derivatives(derivatives, caller)?))
}

// Evaluate the dynamics at station `idx_s` and check the result.
fn inverse_dynamics_at(
    robot: &Robot,
    idx_s: usize,
    call: &str,
    (q, dq, ddq): (&[f64], &[f64], &[f64]),
    tau: &mut [f64],
) -> Result<(), RobotDynamicsError> {
    robot.inverse_dynamics(q, dq, ddq, tau).map_err(|error| {
        RobotDynamicsError::new(format!(
            "inverse_dynamics failed at idx_s={idx_s} during {call}: {error}"
        ))
    })?;
    if let Some((index, value)) = tau
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(RobotDynamicsError::new(format!(
            "inverse_dynamics returned non-finite tau[{index}] = {value} at idx_s={idx_s} during {call}"
        )));
    }
    Ok(())
}

// Torque coefficients `(A, B, G)`, one column per station:
// `tau = A * a + B * b + G`.
type Coefficients = (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>);

// Torque coefficients of the stations of `jets`, the first of which has
// station id `idx_s`.
fn torque_coeff(robot: &Robot, jets: JetsView<'_>, idx_s: usize) -> Result<Coefficients, RobotDynamicsError> {
    let (dim, ncols) = (robot.dim(), jets.n);
    let mut coeff_a = DMatrix::<f64>::zeros(dim, ncols);
    let mut coeff_b = DMatrix::<f64>::zeros(dim, ncols);
    let mut coeff_g = DMatrix::<f64>::zeros(dim, ncols);
    let mut dq_sqrt2 = vec![0.0; dim];
    let mut ddq_2 = vec![0.0; dim];
    let zero = vec![0.0; dim];
    for (j, ((mut a, mut b), mut g)) in coeff_a
        .column_iter_mut()
        .zip(coeff_b.column_iter_mut())
        .zip(coeff_g.column_iter_mut())
        .enumerate()
    {
        let at = idx_s + j;
        let (q, dq, ddq) = jets.column(j);
        // tau(q, dq/dt, ddq/dt^2) = M(q) ddq/dt^2 + C(q, dq/dt) dq/dt + g(q) + f(q, sgn(dq/dt)).
        // With dq/dt = q' s_dot and ddq/dt^2 = q'' a + q' b, where a = s_dot^2 and b = s_ddot:
        // - B = M q' = tau(q, 0, q') - tau(q, 0, 0)
        // - A = M q'' + C(q, q') q' = tau(q, sqrt(2) q', 2 q'') - tau(q, q', q'')
        // - G = g + f = tau(q, q', q'') - A
        inverse_dynamics_at(
            robot,
            at,
            crate::diag::copp_diag!("evaluation", "tau(q, 0, 0)"),
            (q, &zero, &zero),
            g.as_mut_slice(),
        )?;
        inverse_dynamics_at(
            robot,
            at,
            crate::diag::copp_diag!("evaluation", "tau(q, 0, dq)"),
            (q, &zero, dq),
            b.as_mut_slice(),
        )?;
        b.iter_mut().zip(g.iter()).for_each(|(b_i, &g_i)| *b_i -= g_i);
        dq_sqrt2
            .iter_mut()
            .zip(dq)
            .for_each(|(dq_sqrt2_i, &dq_i)| *dq_sqrt2_i = SQRT_2 * dq_i);
        ddq_2
            .iter_mut()
            .zip(ddq)
            .for_each(|(ddq_2_i, &ddq_i)| *ddq_2_i = 2.0 * ddq_i);
        inverse_dynamics_at(
            robot,
            at,
            crate::diag::copp_diag!("evaluation", "tau(q, sqrt(2) * dq, 2 * ddq)"),
            (q, &dq_sqrt2, &ddq_2),
            a.as_mut_slice(),
        )?;
        inverse_dynamics_at(
            robot,
            at,
            crate::diag::copp_diag!("evaluation", "tau(q, dq, ddq)"),
            (q, dq, ddq),
            g.as_mut_slice(),
        )?;
        a.iter_mut().zip(g.iter()).for_each(|(a_i, &g_i)| *a_i -= g_i);
        g.iter_mut().zip(a.iter()).for_each(|(g_i, &a_i)| *g_i -= a_i);
    }
    Ok((coeff_a, coeff_b, coeff_g))
}

// The robot of a path. Rust code borrows it; the language bindings cannot
// express the borrow, so their paths share it instead of copying it.
#[derive(Clone)]
pub(crate) enum RobotRef<'r> {
    Borrowed(&'r Robot),
    #[cfg(any(feature = "c", feature = "cpp", feature = "python"))]
    Shared(Arc<Robot>),
}

impl std::ops::Deref for RobotRef<'_> {
    type Target = Robot;

    #[inline]
    fn deref(&self) -> &Robot {
        match self {
            Self::Borrowed(robot) => robot,
            #[cfg(any(feature = "c", feature = "cpp", feature = "python"))]
            Self::Shared(robot) => robot,
        }
    }
}

// What the regularity check reads at one station: the path parameter and the
// derivatives in the configuration space, without the third one where it is
// not known.
#[derive(Clone, Copy)]
pub(super) struct StationJets<'a> {
    s: f64,
    dq: &'a [f64],
    ddq: &'a [f64],
    dddq: Option<&'a [f64]>,
}

// A tolerance of the regularity check must be nonnegative; infinity skips the
// check.
pub(super) fn check_regularity_tol(caller: &str, tol: f64) -> Result<(), CoppError> {
    if tol.is_nan() || tol < 0.0 {
        return Err(CoppError::InvalidInput(
            caller.into(),
            format!("tol = {tol} must be nonnegative"),
        ));
    }
    Ok(())
}

// Check that a path is regular enough for a problem of `order` on `n` stations,
// the first of which has station id `idx_s_start`; `at` gives station `j` of
// them. See `PathInstance::check_path_regularity`.
pub(super) fn check_regularity<'a>(
    function_name: &str,
    idx_s_start: usize,
    n: usize,
    order: u8,
    tol: f64,
    at: impl Fn(usize) -> StationJets<'a>,
) -> Result<(), CoppError> {
    if !(2..=3).contains(&order) {
        return Err(CoppError::InvalidInput(
            function_name.into(),
            format!("order = {order} must be 2 or 3"),
        ));
    }
    check_regularity_tol(function_name, tol)?;
    if n < 2 || tol.is_infinite() {
        return Ok(());
    }
    let has_dddq = order == 3 && (0..n).all(|j| at(j).dddq.is_some());

    // Overflow/underflow-safe scaled L2 norm.
    let norm = |slice: &[f64]| -> f64 {
        let max_abs = slice.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        if max_abs == 0.0 || !max_abs.is_finite() {
            return max_abs;
        }
        let inv = 1.0 / max_abs;
        let sum2: f64 = slice
            .iter()
            .map(|&v| {
                let t = v * inv;
                t * t
            })
            .sum();
        max_abs * sum2.sqrt()
    };
    let max_norm = |value: fn(StationJets<'a>) -> &'a [f64]| -> f64 {
        (0..n).map(|j| norm(value(at(j)))).fold(0.0_f64, f64::max)
    };

    // Reject degenerate zero-derivative windows and zero-length plateau intervals.
    if max_norm(|x| x.dq) == 0.0 {
        return Err(CoppError::InvalidInput(
            function_name.into(),
            format!(
                "path derivative `dq` vanishes identically over [idx_s = {idx_s_start}, {}]: cannot time-parameterize a stationary path segment; split and insert a dwell instead",
                idx_s_start + n - 1
            ),
        ));
    }
    let still = |j: usize| {
        let x = at(j);
        let dddq = x.dddq.filter(|_| has_dddq).unwrap_or_default();
        [x.dq, x.ddq, dddq].into_iter().flatten().all(|&v| v == 0.0)
    };
    for j in 0..n - 1 {
        if still(j) && still(j + 1) {
            let idx = idx_s_start + j;
            return Err(CoppError::InvalidInput(
                function_name.into(),
                format!(
                    "path derivatives vanish across interval idx_s = {idx} to {} (zero-length plateau): remove duplicate waypoints or split and represent pauses as explicit dwells",
                    idx + 1
                ),
            ));
        }
    }

    // (derivative, next derivative, continuity class, names)
    type Level = for<'b> fn(StationJets<'b>) -> &'b [f64];
    let levels: [(Level, Level, u8, &str, &str); 2] = [
        (|x| x.dq, |x| x.ddq, 1, "dq", "ddq"),
        (|x| x.ddq, |x| x.dddq.unwrap_or_default(), 2, "ddq", "dddq"),
    ];
    let num_levels = if has_dddq { 2 } else { 1 };
    for &(deriv, next, class, name, next_name) in &levels[..num_levels] {
        let floor = 1e-2 * max_norm(deriv);
        if floor == 0.0 && max_norm(next) == 0.0 {
            continue;
        }
        for j in 0..n - 1 {
            let idx = idx_s_start + j;
            let (x0, x1) = (at(j), at(j + 1));
            let (d0, d1) = (deriv(x0), deriv(x1));
            let (n0, n1) = (next(x0), next(x1));
            let half_ds = 0.5 * (x1.s - x0.s);
            let scale = norm(d0).max(norm(d1)).max(floor);
            let dim = d0.len();
            // First pass: find componentwise maxima so extreme scales (<1e-154 or >1e154)
            // never underflow/overflow when squaring.
            let (mut max_c, mut max_s, mut max_m) = (0.0_f64, 0.0_f64, 0.0_f64);
            for row in 0..dim {
                let change = d1[row] - d0[row];
                let step = (n0[row] + n1[row]) * half_ds;
                max_c = max_c.max(change.abs());
                max_s = max_s.max(step.abs());
                max_m = max_m.max((change - step).abs());
            }
            let mismatch = if max_m == 0.0 || !max_m.is_finite() {
                max_m
            } else {
                let inv_m = 1.0 / max_m;
                let mut m2 = 0.0_f64;
                for row in 0..dim {
                    let change = d1[row] - d0[row];
                    let step = (n0[row] + n1[row]) * half_ds;
                    let r = (change - step) * inv_m;
                    m2 += r * r;
                }
                max_m * m2.sqrt()
            };
            if mismatch <= tol.madd(scale, 16.0 * f64::EPSILON * scale) {
                continue;
            }
            let (mut change2, mut step2) = (0.0_f64, 0.0_f64);
            let inv_c = if max_c > 0.0 && max_c.is_finite() {
                1.0 / max_c
            } else {
                0.0
            };
            let inv_s = if max_s > 0.0 && max_s.is_finite() {
                1.0 / max_s
            } else {
                0.0
            };
            for row in 0..dim {
                let change = (d1[row] - d0[row]) * inv_c;
                let step = ((n0[row] + n1[row]) * half_ds) * inv_s;
                change2 += change * change;
                step2 += step * step;
            }
            let change = if max_c.is_finite() {
                max_c * change2.sqrt()
            } else {
                max_c
            };
            let predicted = if max_s.is_finite() {
                max_s * step2.sqrt()
            } else {
                max_s
            };
            let remedy = if predicted < 0.1 * change {
                format!(
                    "`{next_name}` is too small on both sides to explain the change, so this is an exact corner or reversal (C^0): split the problem at idx_s = {} with a = 0 (and b = 0 for third-order problems), or smooth the path with a tolerance",
                    idx + 1
                )
            } else {
                format!(
                    "the station grid does not resolve the path here: refine the grid around idx_s = {} and {}, or split the problem there",
                    idx,
                    idx + 1
                )
            };
            return Err(CoppError::InvalidInput(
                function_name.into(),
                format!(
                    "the path is not C^{class} at working resolution between idx_s = {idx} and {}: `{name}` changes by {:.3e} while the trapezoidal step from `{next_name}` predicts {:.3e} (mismatch {:.3e} > {tol} x scale {:.3e}); {remedy}",
                    idx + 1,
                    change,
                    predicted,
                    mismatch,
                    scale
                ),
            ));
        }
    }
    Ok(())
}

/// A path of a robot on a grid of stations.
///
/// Created by [`Robot::track`]. The instance holds the path and what follows
/// from the path and the robot:
/// - the path parameter $s$ of every station, and the station ids;
/// - the derivatives of the path in the configuration space at every station,
///   up to second order;
/// - the third derivatives and the torque coefficients, computed when a limit
///   or an objective first needs them;
/// - the path itself, for [`PathInstance::eval`].
///
/// It holds no limits and no constraint rows.
/// [`PathInstance::generate_constraints`] turns a
/// [`LimitSet`](super::limit_set::LimitSet) into the constraint rows of this
/// path, and [`Constraints::add_limits`] adds further rows. Both only read the
/// instance, so one instance serves any number of limit sets.
///
/// Give a problem builder the instance and its rows as a pair, as in
/// `Topp2ProblemBuilder::new((&instance, &constraints), ..)`. The builder
/// checks that the path is regular enough to be time-parameterized, and takes
/// the torque coefficients of COPP objectives from the instance.
///
/// The instance borrows the robot, so the robot cannot change while the
/// instance exists. The stations of an instance never change. For online
/// planning, create one instance per batch of stations, and number them with
/// [`PathInstance::with_idx_s_start`].
pub struct PathInstance<'r> {
    robot: RobotRef<'r>,
    source: Space,
    // `None` when the derivatives were given at the stations.
    pub(super) path: Option<Arc<Path>>,
    idx_s_start: usize,
    s: Vec<f64>,
    // In the configuration space, up to second order.
    config: Jets,
    // The third derivative there at every station, once it was needed: `None`
    // inside when only second derivatives can be computed.
    third: OnceLock<Option<Vec<f64>>>,
    // On every station, once something needed all of them.
    torque: OnceLock<TorqueCoefficients>,
    path_regularity_tol: f64,
}

impl fmt::Debug for PathInstance<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PathInstance")
            .field("source", &self.source)
            .field("idx_s_start", &self.idx_s_start)
            .field("stations", &self.s.len())
            .finish_non_exhaustive()
    }
}

impl<'r> PathInstance<'r> {
    pub(super) fn new(
        robot: RobotRef<'r>,
        space: Space,
        source: PathSource,
        s: &[f64],
    ) -> Result<Self, CoppError> {
        const CALLER: &str = "Robot::track";
        robot.check_space(space, CALLER)?;
        if s.is_empty() {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                "a path instance needs at least one station".into(),
            ));
        }
        check_stations(s)?;
        let (path, jets) = evaluate(source, s, robot.space_dim(space), CALLER)?;
        let mut config = jets;
        let third = match (&path, config.dddq.take()) {
            (Some(_), _) => OnceLock::new(),
            (None, dddq) => OnceLock::from(dddq),
        };
        let mut stations = try_alloc_vec_elem(s.len(), 0.0, CALLER)?;
        stations.copy_from_slice(s);
        Ok(Self {
            robot,
            source: space,
            path,
            idx_s_start: 0,
            s: stations,
            config,
            third,
            torque: OnceLock::new(),
            path_regularity_tol: DEFAULT_PATH_REGULARITY_TOL,
        })
    }

    /// Number the stations from `idx_s_start` on, instead of from 0.
    ///
    /// Station ids say where the path lies within a longer one, whose
    /// [`Constraints`] grow batch by batch: [`Constraints::add_limits`] puts
    /// the rows at these ids. For the batch after the last one, pass
    /// [`Constraints::idx_s_end`].
    ///
    /// # Errors
    /// Returns an error when the station ids exceed the range of `usize`.
    pub fn with_idx_s_start(mut self, idx_s_start: usize) -> Result<Self, CoppError> {
        self.set_idx_s_start(idx_s_start)?;
        Ok(self)
    }

    // `with_idx_s_start` in place, for a binding whose handle cannot be moved.
    // The instance is unchanged on error.
    pub(crate) fn set_idx_s_start(&mut self, idx_s_start: usize) -> Result<(), CoppError> {
        if idx_s_start.checked_add(self.len()).is_none() {
            return Err(CoppError::InvalidInput(
                "PathInstance::with_idx_s_start".into(),
                format!(
                    "{} stations from station id {idx_s_start} on exceed the range of ids",
                    self.len()
                ),
            ));
        }
        self.idx_s_start = idx_s_start;
        if let Some(torque) = self.torque.get_mut() {
            torque.renumber(idx_s_start);
        }
        Ok(())
    }

    /// Set the tolerance of the path regularity check that problem builders
    /// run.
    ///
    /// Pass a finite non-negative tolerance (default
    /// [`DEFAULT_PATH_REGULARITY_TOL`]), or `f64::INFINITY` to skip the check.
    ///
    /// # Errors
    /// Returns an error when `tol` is negative or `NaN`.
    pub fn with_path_regularity_tol(mut self, tol: f64) -> Result<Self, CoppError> {
        self.set_path_regularity_tol(tol)?;
        Ok(self)
    }

    // `with_path_regularity_tol` in place, for a binding whose handle cannot be
    // moved. The instance is unchanged on error.
    pub(crate) fn set_path_regularity_tol(&mut self, tol: f64) -> Result<(), CoppError> {
        check_regularity_tol("PathInstance::with_path_regularity_tol", tol)?;
        self.path_regularity_tol = tol;
        Ok(())
    }

    /// The robot of this instance.
    pub fn robot(&self) -> &Robot {
        &self.robot
    }

    /// The space the path is given in.
    pub fn source(&self) -> Space {
        self.source
    }

    /// The path parameters of the stations, in increasing order.
    pub fn s(&self) -> &[f64] {
        &self.s
    }

    /// Number of stations, at least one.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.s.len()
    }

    /// Station id of the first station: 0, unless
    /// [`PathInstance::with_idx_s_start`] set another one.
    pub fn idx_s_start(&self) -> usize {
        self.idx_s_start
    }

    /// Tolerance of the path regularity check that problem builders run.
    pub fn path_regularity_tol(&self) -> f64 {
        self.path_regularity_tol
    }

    /// Torque coefficients of the robot dynamics on the stations
    /// `idx_s_start..idx_s_start + len`.
    ///
    /// A problem builder given the instance takes them by itself. Call this
    /// when a COPP problem is built from [`Constraints`] alone and an objective
    /// uses torque; pass the result to the builder's
    /// `with_torque_coefficients`. Coefficients that a torque limit computed
    /// are copied from the instance; the others are computed from the robot
    /// dynamics.
    ///
    /// # Errors
    /// Returns an error when the robot has no dynamics, a station is not in the
    /// instance, or the dynamics fail at a station.
    pub fn torque_coefficients(
        &self,
        idx_s_start: usize,
        len: usize,
    ) -> Result<TorqueCoefficients, CoppError> {
        if !self.robot.has_dynamics() {
            return Err(robot_without_dynamics(
                "PathInstance::torque_coefficients",
                "torque coefficients",
            ));
        }
        match self.torque_on(self.cols(idx_s_start, len)?)? {
            Cow::Owned(torque) => Ok(torque),
            Cow::Borrowed(torque) => {
                let (a, b, g) = torque.columns(idx_s_start, len)?;
                Ok(TorqueCoefficients::from_parts(idx_s_start, a, b, g))
            }
        }
    }

    /// Evaluate the path in `space` at the parameters `s`, with derivatives
    /// with respect to $s$.
    ///
    /// Each matrix of the result has one row per coordinate of `space` and one
    /// column per value of `s`.
    ///
    /// For example, after solving, evaluate the configuration space on a time
    /// grid to get the commands of every axis. `s` needs no order. A continuous
    /// path is evaluated anywhere in its range; derivatives given to
    /// [`Robot::track`] are read only at their stations. The result has no
    /// third derivatives when the path gives only second derivatives.
    ///
    /// # Errors
    /// Returns an error when `space` belongs to another robot, a value of `s`
    /// is outside the path or not a station of given derivatives, or
    /// evaluation fails.
    pub fn eval(&self, space: Space, s: &[f64]) -> Result<PathDerivatives, CoppError> {
        Ok(self.eval_jets(space, s)?.into_derivatives())
    }

    pub(super) fn eval_jets(&self, space: Space, s: &[f64]) -> Result<Jets, CoppError> {
        const CALLER: &str = "PathInstance::eval";
        self.robot.check_space(space, CALLER)?;
        let jets = match &self.path {
            Some(path) => Jets::from_derivatives(evaluate_path(path, s)?, CALLER)?,
            None => self.given_at(s, CALLER)?,
        };
        Ok(jets)
    }

    // The given derivatives at the stations whose parameters are `s`.
    fn given_at(&self, s: &[f64], caller: &str) -> Result<Jets, CoppError> {
        let col = |&x: &f64| {
            let j = self.s.partition_point(|&station| station < x);
            (self.s.get(j) == Some(&x)).then_some(j).ok_or_else(|| {
                CoppError::InvalidInput(
                    caller.into(),
                    format!(
                        "s = {x} is not a station; derivatives are known only at their stations"
                    ),
                )
            })
        };
        let cols = s.iter().map(col).collect::<Result<Vec<_>, _>>()?;
        Ok(self
            .view(0..self.len(), self.known_third_order())
            .select(&cols))
    }

    /// Check that the path is regular enough for a problem of `order` on the
    /// stations `[idx_s_start, idx_s_start + s_len)`.
    ///
    /// A second-order problem needs $\boldsymbol{q} \in C^1$ (continuous
    /// $\boldsymbol{q}^{\prime}$, bounded $\boldsymbol{q}^{\prime\prime}$);
    /// a third-order problem also needs $\boldsymbol{q} \in C^2$. The solvers
    /// see the derivatives only at the stations, so both requirements are tested
    /// interval by interval: the trapezoidal step of the next derivative must
    /// reproduce the change across the interval, within `tol` times the
    /// derivative scale. The $C^2$ test needs
    /// $\boldsymbol{q}^{\prime\prime\prime}$, which the instance has once a
    /// jerk limit needed it, or when the given derivatives include it;
    /// otherwise only the $C^1$ test runs. Problem builders run this check with
    /// [`PathInstance::path_regularity_tol`].
    ///
    /// # Errors
    /// Returns an error when `order` is not 2 or 3, `tol` is negative or
    /// `NaN`, the stations are not in the instance, or an interval fails; the
    /// message names the interval and the remedy.
    pub fn check_path_regularity(
        &self,
        idx_s_start: usize,
        s_len: usize,
        order: u8,
        tol: f64,
    ) -> Result<(), CoppError> {
        PathModel::check_path_regularity(
            self,
            "PathInstance::check_path_regularity",
            idx_s_start,
            s_len,
            order,
            tol,
        )
    }

    // The station ids.
    pub(super) fn ids(&self) -> Range<usize> {
        self.idx_s_start..self.idx_s_start + self.len()
    }

    // The columns of the station ids `[idx_s_start, idx_s_start + len)`.
    fn cols(&self, idx_s_start: usize, len: usize) -> Result<Range<usize>, ConstraintError> {
        idx_s_start
            .checked_sub(self.idx_s_start)
            .and_then(|start| Some(start..start.checked_add(len)?))
            .filter(|cols| cols.end <= self.len())
            .ok_or(ConstraintError::OutOfSBounds {
                idx_s: idx_s_start,
                len,
            })
    }

    // The derivatives on the columns `cols`; `third` covers every station.
    pub(super) fn view<'a>(&'a self, cols: Range<usize>, third: Option<&'a [f64]>) -> JetsView<'a> {
        let (n, dim) = (cols.len(), self.config.dim);
        let part = cols.start * dim..cols.end * dim;
        JetsView {
            dim,
            n,
            q: &self.config.q[part.clone()],
            dq: &self.config.dq[part.clone()],
            ddq: &self.config.ddq[part.clone()],
            dddq: third.map(|third| &third[part]),
        }
    }

    // `q'''` at every station, evaluated on first use; `None` when only second
    // derivatives can be computed.
    pub(super) fn third_order(&self) -> Result<Option<&[f64]>, CoppError> {
        if let Some(path) = self.path.as_deref().filter(|_| self.third.get().is_none()) {
            let jets = Jets::from_derivatives(evaluate_path(path, &self.s)?, "PathInstance")?;
            // Another thread may have been faster, with the same values.
            let _ = self.third.set(jets.dddq);
        }
        Ok(self.known_third_order())
    }

    // `q'''` at every station, if it is known already.
    fn known_third_order(&self) -> Option<&[f64]> {
        self.third.get().and_then(Option::as_deref)
    }

    // The torque coefficients on the columns `cols`: borrowed, possibly with
    // more columns, when the instance keeps them. It does so once all stations
    // were asked for.
    pub(super) fn torque_on(
        &self,
        cols: Range<usize>,
    ) -> Result<Cow<'_, TorqueCoefficients>, CoppError> {
        if let Some(torque) = self.torque.get() {
            return Ok(Cow::Borrowed(torque));
        }
        let (all, first) = (cols.len() == self.len(), self.idx_s_start + cols.start);
        let (a, b, g) = torque_coeff(&self.robot, self.view(cols, None), first)?;
        let torque = TorqueCoefficients::from_parts(first, a, b, g);
        if all {
            Ok(Cow::Borrowed(self.torque.get_or_init(|| torque)))
        } else {
            Ok(Cow::Owned(torque))
        }
    }

    // Station `j`, as the regularity check reads it.
    pub(super) fn station(&self, j: usize) -> StationJets<'_> {
        let dim = self.config.dim;
        let part = j * dim..(j + 1) * dim;
        StationJets {
            s: self.s[j],
            dq: &self.config.dq[part.clone()],
            ddq: &self.config.ddq[part.clone()],
            dddq: self.known_third_order().map(|third| &third[part]),
        }
    }

    // Check that the instance and `constraints` put the station ids `ids`, which
    // `constraints` covers, at the same path parameters.
    pub(super) fn check_same_stations(
        &self,
        caller: &str,
        constraints: &Constraints,
        ids: Range<usize>,
    ) -> Result<(), CoppError> {
        let mine = self.ids();
        if ids.start < mine.start || ids.end > mine.end {
            return Err(CoppError::InvalidInput(
                caller.into(),
                format!(
                    "the path instance covers the station ids [{}, {}), not [{}, {}); see PathInstance::with_idx_s_start",
                    mine.start, mine.end, ids.start, ids.end
                ),
            ));
        }
        for id in ids {
            let (path, rows) = (self.s[id - mine.start], constraints.s_unchecked(id));
            if path.to_bits() != rows.to_bits() {
                return Err(CoppError::InvalidInput(
                    caller.into(),
                    format!(
                        "station id {id} is at s = {path} in the path instance, but at s = {rows} in the constraints"
                    ),
                ));
            }
        }
        Ok(())
    }
}

// What problem builders read of an instance: the regularity check reads the
// stored derivatives, and the torque coefficients are borrowed when the
// instance keeps them, else computed from the robot dynamics.
impl PathModel for PathInstance<'_> {
    fn path_regularity_tol(&self) -> f64 {
        self.path_regularity_tol
    }

    fn check_stations(
        &self,
        caller: &str,
        constraints: &Constraints,
        idx_s_start: usize,
        s_len: usize,
    ) -> Result<(), CoppError> {
        constraints.check_s_in_bounds(idx_s_start, s_len)?;
        self.check_same_stations(caller, constraints, idx_s_start..idx_s_start + s_len)
    }

    fn check_path_regularity(
        &self,
        caller: &str,
        idx_s_start: usize,
        s_len: usize,
        order: u8,
        tol: f64,
    ) -> Result<(), CoppError> {
        let cols = self.cols(idx_s_start, s_len)?;
        check_regularity(caller, idx_s_start, s_len, order, tol, |j| {
            self.station(cols.start + j)
        })
    }

    fn dynamics_dim(&self) -> Option<usize> {
        self.robot.has_dynamics().then_some(self.robot.dim())
    }

    fn torque_coefficients(
        &self,
        idx_s_start: usize,
        s_len: usize,
    ) -> Result<Cow<'_, TorqueCoefficients>, CoppError> {
        self.torque_on(self.cols(idx_s_start, s_len)?)
    }
}

// A path and the rows that limit sets gave on its stations. The builders check
// that both describe the same stations.
impl<'a> From<(&'a PathInstance<'_>, &'a Constraints)> for ProblemInput<'a> {
    fn from((instance, constraints): (&'a PathInstance<'_>, &'a Constraints)) -> Self {
        ProblemInput::with_path(constraints, instance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::path::Jet3;
    use crate::robot::KinematicLimits;
    use crate::robot::limit_set::LimitSet;
    use crate::robot::test_models::{FrictionArm, arm_limits, arm_path, bits, grid};

    #[test]
    fn third_order_and_torque_are_computed_when_needed() -> Result<(), CoppError> {
        let (path, s) = (arm_path()?, grid(21));
        let robot = Robot::new(2)?.with_dynamics(FrictionArm::new())?;
        let instance = robot.track(robot.config(), path.clone(), &s)?;
        let mut limits = LimitSet::new(&robot);
        limits.add_kinematic(
            robot.config(),
            KinematicLimits::new().with_component_velocity(1.0, -1.0),
        )?;
        instance.generate_constraints(&limits)?;
        assert!(instance.third.get().is_none() && instance.torque.get().is_none());

        // A part of the stations is computed, not kept; all of them are kept and
        // then borrowed.
        let part = PathModel::torque_coefficients(&instance, 3, 5)?;
        assert!(matches!(part, Cow::Owned(_)) && instance.torque.get().is_none());
        instance.generate_constraints(&arm_limits::all(&robot)?)?;
        assert_eq!(
            instance.known_third_order(),
            path.evaluate_up_to_3rd(&s)?
                .dddq
                .as_ref()
                .map(|m| m.as_slice())
        );
        let kept = PathModel::torque_coefficients(&instance, 3, 5)?;
        assert!(matches!(kept, Cow::Borrowed(_)));
        assert_eq!(
            kept.columns(3, 5)?,
            (part.a().clone(), part.b().clone(), part.g().clone())
        );

        // They follow the station ids.
        let a = part.a().clone();
        let moved = instance.with_idx_s_start(7)?;
        assert_eq!(moved.torque_coefficients(10, 5)?.a(), &a);
        assert!(moved.torque_coefficients(3, 5).is_err());
        Ok(())
    }

    #[test]
    fn eval_reproduces_the_path_and_reads_derivatives_at_stations() -> Result<(), CoppError> {
        let (path, s) = (arm_path()?, grid(21));
        let robot = Robot::new(2)?;
        let instance = robot.track(robot.config(), path.clone(), &s)?;
        let t = [0.33, 0.01, 0.99];
        let got = instance.eval(robot.config(), &t)?;
        let want = path.evaluate_up_to_3rd(&t)?;
        assert_eq!(bits(got.q.iter().copied()), bits(want.q.iter().copied()));
        assert_eq!(got.dddq, want.dddq);
        assert!(instance.eval(robot.config(), &[1.5]).is_err());
        assert_eq!(instance.eval(robot.config(), &[])?.q.shape(), (2, 0));

        for d in [path.evaluate_up_to_2nd(&s)?, path.evaluate_up_to_3rd(&s)?] {
            let want = (
                d.q.column(7).into_owned(),
                d.dddq.as_ref().map(|m| m.column(7).into_owned()),
            );
            let stored = robot.track(robot.config(), d, &s)?;
            let at = stored.eval(robot.config(), &[s[3], s[7]])?;
            assert_eq!(
                (
                    at.q.column(1).into_owned(),
                    at.dddq.map(|m| m.column(1).into_owned())
                ),
                want
            );
            assert!(stored.eval(robot.config(), &[0.123]).is_err());
            assert!(stored.eval(robot.config(), &[f64::NAN]).is_err());
        }
        Ok(())
    }

    #[test]
    fn bad_paths_are_rejected() -> Result<(), CoppError> {
        let s = grid(11);
        let (robot, other) = (Robot::new(2)?, Robot::new(2)?);
        assert!(robot.track(other.config(), arm_path()?, &s).is_err());
        for s in [
            &[][..],
            &[0.0, 0.5, 0.5],
            &[0.0, f64::NAN, 0.5],
            &[0.0, 0.5, 2.0],
        ] {
            assert!(
                robot.track(robot.config(), arm_path()?, s).is_err(),
                "{s:?}"
            );
        }
        let three = Path::from_parametric(|s: Jet3| vec![s, s, s], 0.0, 1.0)?;
        assert!(robot.track(robot.config(), three, &s).is_err());
        let mut d = arm_path()?.evaluate_up_to_2nd(&s)?;
        assert!(
            robot
                .track(robot.config(), arm_path()?.evaluate_up_to_2nd(&s)?, &s[1..])
                .is_err()
        );
        d.ddq = None;
        assert!(robot.track(robot.config(), d, &s).is_err());

        let instance = robot.track(robot.config(), arm_path()?, &s)?;
        assert_eq!(
            (instance.len(), instance.idx_s_start(), instance.s()),
            (11, 0, &s[..])
        );
        assert!(instance.with_path_regularity_tol(-1.0).is_err());
        Ok(())
    }

    // An instance of a two-joint robot on `n` stations spread over the range of
    // `path`.
    fn plain_instance(
        robot: &Robot,
        path: Arc<Path>,
        n: usize,
    ) -> Result<PathInstance<'_>, CoppError> {
        let (s_min, s_max) = path.s_range();
        let s: Vec<f64> = (0..n)
            .map(|j| s_min + (s_max - s_min) * j as f64 / (n - 1) as f64)
            .collect();
        robot.track(robot.config(), path, &s)
    }

    #[test]
    fn path_regularity_accepts_smooth_resolved_paths() -> Result<(), CoppError> {
        let robot = Robot::new(2)?;
        let m = DMatrix::from_row_slice(2, 4, &[0.0, 1.0, 2.0, 3.0, 0.0, 0.5, 0.0, 0.5]);
        let spline = Arc::new(Path::from_waypoints_interpolating(
            &m,
            crate::path::SplineConfig::default(),
        )?);
        for n in [61, 401] {
            let instance = plain_instance(&robot, spline.clone(), n)?;
            instance.check_path_regularity(0, n, 2, 0.1)?;
            instance.check_path_regularity(0, n, 3, 0.1)?;
        }
        Ok(())
    }

    #[test]
    fn path_regularity_rejects_exact_corner_and_degenerate_plateau() -> Result<(), CoppError> {
        let robot = Robot::new(2)?;
        let n = 201;
        let s: Vec<f64> = (0..n).map(|j| 2.0 * j as f64 / (n - 1) as f64).collect();
        let q = DMatrix::from_fn(2, n, |i, j| {
            let sj = s[j];
            match (i, sj <= 1.0) {
                (0, true) => sj,
                (0, false) => 1.0,
                (1, true) => 0.0,
                (1, false) => sj - 1.0,
                _ => unreachable!(),
            }
        });
        let dq = DMatrix::from_fn(2, n, |i, j| {
            let first_leg = s[j] <= 1.0;
            if (i == 0) == first_leg { 1.0 } else { 0.0 }
        });
        let corner = |dq: DMatrix<f64>| PathDerivatives {
            q: q.clone(),
            dq: Some(dq),
            ddq: Some(DMatrix::zeros(2, n)),
            dddq: Some(DMatrix::zeros(2, n)),
        };
        let instance = robot.track(robot.config(), corner(dq.clone()), &s)?;
        let err = instance
            .check_path_regularity(0, n, 2, 0.1)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("idx_s = 100") && err.contains("split"),
            "{err}"
        );
        assert!(!err.contains("refine"), "{err}");

        // A stationary plateau inside the window is rejected too.
        let mut dq_plat = dq;
        dq_plat.column_mut(50).fill(0.0);
        dq_plat.column_mut(51).fill(0.0);
        let plat = robot.track(robot.config(), corner(dq_plat), &s)?;
        let err_plat = plat
            .check_path_regularity(0, n, 3, 0.1)
            .unwrap_err()
            .to_string();
        assert!(
            err_plat.contains("idx_s = 50") && err_plat.contains("dwell"),
            "{err_plat}"
        );
        Ok(())
    }

    #[test]
    fn path_regularity_rejects_unresolved_cusp_and_bad_arguments() -> Result<(), CoppError> {
        let robot = Robot::new(2)?;
        let n = 401;
        let pts = DMatrix::from_row_slice(2, 3, &[0.0, 1.0, 0.0, 0.0, 0.0, 0.02]);
        let fitted = Path::from_waypoints_fitting(&pts, crate::path::SmoothingConfig::default())?;
        let instance = plain_instance(&robot, Arc::new(fitted), n)?;
        let msg = instance
            .check_path_regularity(0, n, 2, 0.1)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("refine"), "{msg}");
        instance.check_path_regularity(0, n, 2, f64::INFINITY)?;
        assert!(instance.check_path_regularity(0, n, 3, 0.1).is_err());

        assert!(instance.check_path_regularity(0, n + 1, 2, 0.1).is_err());
        assert!(instance.check_path_regularity(0, n, 1, 0.1).is_err());
        assert!(instance.check_path_regularity(0, n, 2, -0.1).is_err());
        assert!(instance.check_path_regularity(0, n, 2, f64::NAN).is_err());
        Ok(())
    }
}
