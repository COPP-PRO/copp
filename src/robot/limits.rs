//! Limits on the motion of a robot along a path, and the bounds they take.
//!
//! [`KinematicLimits`] bound velocities, accelerations, and jerks, and
//! [`TorqueLimits`] bound joint torques. Each bound value is a [`Bound`]: a
//! constant, one value per component, one value per component and station, a
//! piecewise-constant function of the path parameter $s$, or any function of
//! $s$.

use crate::copp::constraints::InputMatrix;
use crate::diag::{ConstraintError, CoppError};
use nalgebra::{Const, DMatrix, Dyn};
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

/// A bound that is constant on each segment of the path parameter.
///
/// With breaks $b_0 < b_1 < \dots < b_m$ and values $v_0, \dots, v_{m-1}$, the
/// bound is $v_j$ for $b_j \le s \le b_{j+1}$, the same for every component.
/// At an interior break $b_j$ both neighboring values hold, so the stricter one
/// applies: the smaller for an upper bound and the larger for a lower bound.
/// A station outside $[b_0, b_m]$ is an error. An infinite value leaves its
/// segment unbounded.
#[derive(Clone, Debug, PartialEq)]
pub struct Piecewise {
    breaks: Vec<f64>,
    values: Vec<f64>,
}

impl Piecewise {
    /// Create a piecewise bound from `m + 1` breaks and `m` values.
    ///
    /// # Errors
    /// Returns an error when there are fewer than two breaks, the breaks are
    /// not finite or not strictly increasing, the number of values is not one
    /// less than the number of breaks, or a value is `NaN`.
    pub fn new(breaks: &[f64], values: &[f64]) -> Result<Self, CoppError> {
        const CALLER: &str = "Piecewise::new";
        if breaks.len() < 2 || values.len() + 1 != breaks.len() {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                format!(
                    "{} breaks need {} values, got {}",
                    breaks.len(),
                    breaks.len().saturating_sub(1),
                    values.len()
                ),
            ));
        }
        if let Some(i) = breaks.iter().position(|b| !b.is_finite()) {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                format!("break {i} = {} must be finite", breaks[i]),
            ));
        }
        if let Some(i) = breaks.windows(2).position(|w| w[0] >= w[1]) {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                format!("breaks must increase strictly, but break {} does not", i + 1),
            ));
        }
        if let Some(i) = values.iter().position(|v| v.is_nan()) {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                format!("value {i} is NaN"),
            ));
        }
        Ok(Self {
            breaks: breaks.to_vec(),
            values: values.to_vec(),
        })
    }

    /// The breaks $b_0 < \dots < b_m$.
    pub fn breaks(&self) -> &[f64] {
        &self.breaks
    }

    /// The values $v_0, \dots, v_{m-1}$, one per segment.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    // Value at `s`: the stricter neighbor at an interior break, `None` outside
    // the breaks.
    fn value_at(&self, s: f64, side: Side) -> Option<f64> {
        let (b, v) = (&self.breaks, &self.values);
        let last = b.len() - 1;
        if !(s >= b[0] && s <= b[last]) {
            return None;
        }
        // Number of breaks at or below `s`, in `1..=last + 1`.
        let p = b.partition_point(|&x| x <= s);
        if p > last {
            return Some(v[last - 1]);
        }
        if s == b[p - 1] && p >= 2 {
            return Some(side.stricter(v[p - 2], v[p - 1]));
        }
        Some(v[p - 1])
    }
}

/// Values of one bound, for every component and every station.
///
/// A bound gives the value $b_i(s)$ for component $i$ at the path parameter
/// $s$. Upper values must be positive and lower values negative. An infinite
/// value, `f64::INFINITY` above or `f64::NEG_INFINITY` below, means no limit, and
/// no constraint row is added for it. The values at a station are computed when
/// the limit becomes constraint rows there, so one bound serves any number of
/// paths.
///
/// Plain values convert into a bound: a number into [`Bound::Constant`], an
/// array, a slice, or a vector into [`Bound::PerComponent`], and a matrix into
/// [`Bound::PerStation`]. Vectors and matrices move in without a copy, so they
/// convert only by value.
#[derive(Clone)]
pub enum Bound {
    /// The same value for every component and every $s$: $b_i(s) = b$.
    Constant(f64),
    /// One value per component, the same for every $s$: $b_i(s) = b_i$.
    PerComponent(Vec<f64>),
    /// One value per component and per station of a path instance: a
    /// $k \times n$ matrix, with $k$ the number of components and $n$ the
    /// number of stations. Column $j$ holds the values at station $j$ of the
    /// instance, counted from 0. A bound with one component takes a
    /// $1 \times n$ matrix.
    ///
    /// Such a limit fits only path instances with $n$ stations and is an error
    /// on any other. To limit a part of a longer path, use a path instance on
    /// just these stations, see
    /// [`Constraints::add_limits`](crate::constraints::Constraints::add_limits).
    PerStation(DMatrix<f64>),
    /// A piecewise-constant function of $s$, the same for every component; see
    /// [`Piecewise`].
    Piecewise(Piecewise),
    /// Any function of $s$. Given $s$, it writes $b_i(s)$ into entry $i$ of the
    /// slice, which has one entry per component. Entries left unwritten are
    /// `NaN` and cause an error.
    #[allow(clippy::type_complexity)]
    Function(Arc<dyn Fn(f64, &mut [f64]) + Send + Sync>),
}

impl Bound {
    /// A piecewise bound; shorthand for [`Piecewise::new`] wrapped in
    /// [`Bound::Piecewise`].
    ///
    /// # Errors
    /// Returns the errors of [`Piecewise::new`].
    pub fn piecewise(breaks: &[f64], values: &[f64]) -> Result<Self, CoppError> {
        Ok(Self::Piecewise(Piecewise::new(breaks, values)?))
    }

    /// A bound given by a function of $s$; see [`Bound::Function`].
    pub fn from_fn(f: impl Fn(f64, &mut [f64]) + Send + Sync + 'static) -> Self {
        Self::Function(Arc::new(f))
    }
}

impl fmt::Debug for Bound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Constant(v) => f.debug_tuple("Constant").field(v).finish(),
            Self::PerComponent(v) => f.debug_tuple("PerComponent").field(v).finish(),
            Self::PerStation(m) => f.debug_struct("PerStation").field("shape", &m.shape()).finish(),
            Self::Piecewise(p) => f.debug_tuple("Piecewise").field(p).finish(),
            Self::Function(_) => f.write_str("Function(..)"),
        }
    }
}

impl From<f64> for Bound {
    fn from(value: f64) -> Self {
        Self::Constant(value)
    }
}

impl From<Vec<f64>> for Bound {
    fn from(values: Vec<f64>) -> Self {
        Self::PerComponent(values)
    }
}

impl From<&[f64]> for Bound {
    fn from(values: &[f64]) -> Self {
        Self::PerComponent(values.to_vec())
    }
}

impl<const N: usize> From<[f64; N]> for Bound {
    fn from(values: [f64; N]) -> Self {
        Self::PerComponent(values.to_vec())
    }
}

impl<const N: usize> From<&[f64; N]> for Bound {
    fn from(values: &[f64; N]) -> Self {
        Self::PerComponent(values.to_vec())
    }
}

impl From<DMatrix<f64>> for Bound {
    fn from(values: DMatrix<f64>) -> Self {
        Self::PerStation(values)
    }
}

impl From<Piecewise> for Bound {
    fn from(piecewise: Piecewise) -> Self {
        Self::Piecewise(piecewise)
    }
}

/// Upper and lower values of a two-sided bound.
///
/// It bounds a value $c$ from both sides, $c^{\min} \le c \le c^{\max}$, with
/// $c^{\max}$ from [`max`](Self::max) and $c^{\min}$ from [`min`](Self::min).
/// The two need not be symmetric.
#[derive(Clone, Debug)]
pub struct SignedBound {
    /// Upper value; must be positive.
    pub max: Bound,
    /// Lower value; must be negative.
    pub min: Bound,
}

impl SignedBound {
    /// Bound with separate upper and lower values.
    pub fn new(max: impl Into<Bound>, min: impl Into<Bound>) -> Self {
        Self {
            max: max.into(),
            min: min.into(),
        }
    }

    /// Bound `[-limit, limit]` with a constant positive `limit`.
    pub fn symmetric(limit: f64) -> Self {
        Self::new(limit, -limit)
    }
}

/// Kinematic limits on a space of a robot: bounds on the velocity,
/// acceleration, and jerk of each of its coordinates.
///
/// Kinematic means velocity, acceleration, and jerk, as opposed to forces and
/// torques, which [`TorqueLimits`] bound. Pass the limits to
/// [`LimitSet::add_kinematic`](super::limit_set::LimitSet::add_kinematic),
/// together with the space they bound.
///
/// In the configuration space the velocity is
/// $\boldsymbol{r} = \dot{\boldsymbol{q}} = \boldsymbol{q}^{\prime} \dot{s}$, and the
/// fields bound each joint or axis:
///
/// | Field | Definition | Bound |
/// |---|---|---|
/// | [`component_velocity`](Self::component_velocity) | $r_i$, component $i$ of $\boldsymbol{r}$ | $v_i^{\min} \le r_i \le v_i^{\max}$ |
/// | [`component_acceleration`](Self::component_acceleration) | $\dot r_i$ | $a_i^{\min} \le \dot r_i \le a_i^{\max}$ |
/// | [`component_jerk`](Self::component_jerk) | $\ddot r_i$ | $j_i^{\min} \le \ddot r_i \le j_i^{\max}$ |
///
/// Each bound is a constant, one value per component, one value per component
/// and station, a piecewise table in $s$, or a function of $s$; see [`Bound`].
///
/// Every field is optional; the builder methods set them. The jerk field needs
/// third derivatives of the path. Constraint rows are added in a fixed order:
/// velocity, acceleration, and jerk.
#[derive(Clone, Debug, Default)]
pub struct KinematicLimits {
    /// Bounds $v_i^{\min} \le r_i \le v_i^{\max}$ on each component of the
    /// velocity.
    pub component_velocity: Option<SignedBound>,
    /// Bounds $a_i^{\min} \le \dot r_i \le a_i^{\max}$ on the acceleration of
    /// each component.
    pub component_acceleration: Option<SignedBound>,
    /// Bounds $j_i^{\min} \le \ddot r_i \le j_i^{\max}$ on the jerk of each
    /// component. Needs third derivatives of the path.
    pub component_jerk: Option<SignedBound>,
}

impl KinematicLimits {
    /// No limits; add them with the builder methods.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`component_velocity`](Self::component_velocity): `max` gives
    /// $v_i^{\max}$ and `min` gives $v_i^{\min}$.
    pub fn with_component_velocity(mut self, max: impl Into<Bound>, min: impl Into<Bound>) -> Self {
        self.component_velocity = Some(SignedBound::new(max, min));
        self
    }

    /// Set [`component_acceleration`](Self::component_acceleration): `max`
    /// gives $a_i^{\max}$ and `min` gives $a_i^{\min}$.
    pub fn with_component_acceleration(
        mut self,
        max: impl Into<Bound>,
        min: impl Into<Bound>,
    ) -> Self {
        self.component_acceleration = Some(SignedBound::new(max, min));
        self
    }

    /// Set [`component_jerk`](Self::component_jerk): `max` gives $j_i^{\max}$
    /// and `min` gives $j_i^{\min}$.
    pub fn with_component_jerk(mut self, max: impl Into<Bound>, min: impl Into<Bound>) -> Self {
        self.component_jerk = Some(SignedBound::new(max, min));
        self
    }

    // Whether a jerk field is set: jerk rows need the third derivative of the
    // path.
    pub(crate) fn has_jerk_fields(&self) -> bool {
        self.component_jerk.is_some()
    }


    // Check the number and the sign of the values of every field, as far as they
    // are known without stations. `k` is the number of components of the space.
    pub(crate) fn check(&self, k: usize) -> Result<(), CoppError> {
        let signed = [
            (&self.component_velocity, k, "component_velocity"),
            (&self.component_acceleration, k, "component_acceleration"),
            (&self.component_jerk, k, "component_jerk"),
        ];
        for (bound, k, name) in signed {
            if let Some(b) = bound {
                b.check(k, name)?;
            }
        }
        Ok(())
    }
}

/// Torque limits on the joints of a robot.
///
/// The torque bound gives $\tau_i^{\min} \le \tau_i \le \tau_i^{\max}$ for each
/// joint $i$, with one value per joint. The torque comes from the dynamics of
/// the robot, so the robot needs dynamics when the limits become constraint
/// rows; attach [`PointMass`](super::model::PointMass) for
/// $\boldsymbol{\tau} = \ddot{\boldsymbol{q}}$. Pass the limits to
/// [`LimitSet::add_dynamic`](super::limit_set::LimitSet::add_dynamic).
#[derive(Clone, Debug, Default)]
pub struct TorqueLimits {
    /// Bounds $\tau_i^{\min} \le \tau_i \le \tau_i^{\max}$ on each joint torque.
    pub torque: Option<SignedBound>,
}

impl TorqueLimits {
    /// No limits; add them with the builder methods.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`torque`](Self::torque): `max` gives $\tau_i^{\max}$ and `min`
    /// gives $\tau_i^{\min}$.
    pub fn with_torque(mut self, max: impl Into<Bound>, min: impl Into<Bound>) -> Self {
        self.torque = Some(SignedBound::new(max, min));
        self
    }

    // Check the number and the sign of the values, as far as they are known
    // without stations; `dim` is the number of joints.
    pub(crate) fn check(&self, dim: usize) -> Result<(), CoppError> {
        if let Some(b) = &self.torque {
            b.check(dim, "torque")?;
        }
        Ok(())
    }
}

// Which side of a two-sided bound a value belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Upper,
    Lower,
}

impl Side {
    // Upper values are positive and lower values negative; infinities pass,
    // `NaN` does not.
    fn admits(self, v: f64) -> bool {
        match self {
            Self::Upper => v > 0.0,
            Self::Lower => v < 0.0,
        }
    }

    fn stricter(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Upper => a.min(b),
            Self::Lower => a.max(b),
        }
    }
}

fn sign_error(name: &'static str) -> CoppError {
    ConstraintError::InvalidSignedBounds { bound_name: name }.into()
}

// A `k x n` column-major slice as a matrix view, without a copy.
pub(crate) fn matrix(data: &[f64], k: usize, n: usize) -> InputMatrix<'_> {
    debug_assert!(k > 0 && n > 0 && data.len() == k * n);
    InputMatrix::from_slice_with_strides_generic(data, Dyn(k), Dyn(n), Const::<1>, Dyn(k))
}

// `values`, one per row, repeated on `n` stations: a view with column stride
// 0, so nothing is copied.
pub(crate) fn repeated(values: &[f64], n: usize) -> InputMatrix<'_> {
    debug_assert!(!values.is_empty() && n > 0);
    InputMatrix::from_slice_with_strides_generic(values, Dyn(values.len()), Dyn(n), Const::<1>, Dyn(0))
}

// Values of a bound on `n` stations, `k x n`: the same `k`
// values at every station, borrowed from the bound or, for a constant, `k`
// copies of it; or one column per station, borrowed from a per-station bound
// or computed from a function of `s`.
pub(crate) enum BoundValues<'a> {
    Uniform(Cow<'a, [f64]>),
    Stations(Cow<'a, DMatrix<f64>>),
}

impl BoundValues<'_> {
    pub(crate) fn at(&self, i: usize, j: usize) -> f64 {
        match self {
            Self::Uniform(values) => values[i],
            Self::Stations(m) => m[(i, j)],
        }
    }

    // The values on `n` stations.
    pub(crate) fn view(&self, n: usize) -> InputMatrix<'_> {
        match self {
            Self::Uniform(values) => repeated(values, n),
            Self::Stations(m) => {
                debug_assert_eq!(m.ncols(), n);
                m.as_view()
            }
        }
    }

    fn all_finite(&self) -> bool {
        match self {
            Self::Uniform(values) => values.iter().all(|v| v.is_finite()),
            Self::Stations(m) => m.iter().all(|v| v.is_finite()),
        }
    }

    // Runs `[start, end)` of consecutive finite entries in row `i` of `n`
    // stations.
    fn finite_runs(&self, i: usize, n: usize) -> Vec<(usize, usize)> {
        match self {
            Self::Uniform(values) => {
                if values[i].is_finite() {
                    vec![(0, n)]
                } else {
                    Vec::new()
                }
            }
            Self::Stations(m) => finite_runs(m, i),
        }
    }
}

impl Bound {
    // Check all that is known without stations: the number of values, `k` per
    // station, and their sign. `resolve` checks the rest.
    pub(crate) fn check(&self, k: usize, side: Side, name: &'static str) -> Result<(), CoppError> {
        let (len, values) = match self {
            Self::Constant(v) => (k, std::slice::from_ref(v)),
            Self::PerComponent(values) => (values.len(), values.as_slice()),
            Self::PerStation(m) => (m.nrows(), m.as_slice()),
            Self::Piecewise(p) => (k, p.values.as_slice()),
            Self::Function(_) => return Ok(()),
        };
        if len != k {
            return Err(CoppError::InvalidInput(
                name.into(),
                format!("expected {k} values, one per component, got {len}"),
            ));
        }
        if values.iter().all(|&v| side.admits(v)) {
            Ok(())
        } else {
            Err(sign_error(name))
        }
    }

    // Values at the stations `s`, `k x s.len()`, of a bound that passed `check`.
    // Constant and per-component values are not repeated per station, and a
    // per-station bound is borrowed.
    pub(crate) fn resolve(
        &self,
        k: usize,
        s: &[f64],
        side: Side,
        name: &'static str,
    ) -> Result<BoundValues<'_>, CoppError> {
        debug_assert!(self.check(k, side, name).is_ok());
        let n = s.len();
        Ok(match self {
            Self::Constant(v) => BoundValues::Uniform(Cow::Owned(vec![*v; k])),
            Self::PerComponent(values) => BoundValues::Uniform(Cow::Borrowed(values)),
            Self::PerStation(m) => {
                if m.ncols() != n {
                    return Err(CoppError::InvalidInput(
                        name.into(),
                        format!(
                            "the matrix has {} columns, but the path instance has {n} stations",
                            m.ncols()
                        ),
                    ));
                }
                BoundValues::Stations(Cow::Borrowed(m))
            }
            Self::Piecewise(p) => {
                let mut m = DMatrix::<f64>::zeros(k, n);
                for (j, &sj) in s.iter().enumerate() {
                    let v = p.value_at(sj, side).ok_or_else(|| {
                        CoppError::InvalidInput(
                            name.into(),
                            format!(
                                "the piecewise bound covers [{}, {}], but a station has s = {sj}",
                                p.breaks[0],
                                p.breaks[p.breaks.len() - 1]
                            ),
                        )
                    })?;
                    m.column_mut(j).fill(v);
                }
                BoundValues::Stations(Cow::Owned(m))
            }
            Self::Function(f) => {
                let mut m = DMatrix::<f64>::zeros(k, n);
                let mut column = vec![f64::NAN; k];
                for (j, &sj) in s.iter().enumerate() {
                    column.fill(f64::NAN);
                    {
                        f(sj, &mut column);
                    }
                    if let Some(i) = column.iter().position(|v| v.is_nan()) {
                        return Err(CoppError::InvalidInput(
                            name.into(),
                            format!("the bound function left entry {i} unset or NaN at s = {sj}"),
                        ));
                    }
                    if !column.iter().all(|&v| side.admits(v)) {
                        return Err(sign_error(name));
                    }
                    m.column_mut(j).copy_from_slice(&column);
                }
                BoundValues::Stations(Cow::Owned(m))
            }
        })
    }
}

// Upper and lower values of a two-sided bound at stations.
pub(crate) type SignedValues<'a> = (BoundValues<'a>, BoundValues<'a>);

impl SignedBound {
    fn check(&self, k: usize, name: &'static str) -> Result<(), CoppError> {
        self.max.check(k, Side::Upper, name)?;
        self.min.check(k, Side::Lower, name)
    }

    pub(crate) fn resolve(
        &self,
        k: usize,
        s: &[f64],
        name: &'static str,
    ) -> Result<SignedValues<'_>, CoppError> {
        Ok((
            self.max.resolve(k, s, Side::Upper, name)?,
            self.min.resolve(k, s, Side::Lower, name)?,
        ))
    }
}

// Runs `[start, end)` of consecutive finite entries in row `i`.
fn finite_runs(m: &DMatrix<f64>, i: usize) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = None;
    for j in 0..m.ncols() {
        match (m[(i, j)].is_finite(), start) {
            (true, None) => start = Some(j),
            (false, Some(j0)) => {
                runs.push((j0, j));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(j0) = start {
        runs.push((j0, m.ncols()));
    }
    runs
}

// One block of rows `coeffs` within `max` (or, when `negative`, at least
// `-max` after the sign flip of the constraints), from local station `at`
// on. `N` is 2 for second-order rows and 4 for third-order rows.
pub(crate) struct Block<'x, const N: usize> {
    pub(crate) at: usize,
    pub(crate) coeffs: [InputMatrix<'x>; N],
    pub(crate) max: InputMatrix<'x>,
    pub(crate) negative: bool,
}

// What is done with each block of rows: count, check, or write.
pub(crate) type Visit<'v, const N: usize> = dyn FnMut(Block<'_, N>) -> Result<(), ConstraintError> + 'v;

// Visit the rows with coefficients `coeffs` (`k x n` each) within
// `[min, max]` on `n` stations: the upper rows first, then the lower ones.
// Entries with an infinite bound get no row.
pub(crate) fn visit_rows<const N: usize>(
    coeffs: &[InputMatrix<'_>; N],
    (max, min): (&BoundValues<'_>, &BoundValues<'_>),
    n: usize,
    visit: &mut Visit<'_, N>,
) -> Result<(), ConstraintError> {
    for (bound, negative) in [(max, false), (min, true)] {
        let full = bound.view(n);
        if bound.all_finite() {
            visit(Block {
                at: 0,
                coeffs: *coeffs,
                max: full,
                negative,
            })?;
            continue;
        }
        for i in 0..coeffs[0].nrows() {
            for (j0, j1) in bound.finite_runs(i, n) {
                let (at, shape) = ((i, j0), (1, j1 - j0));
                visit(Block {
                    at: j0,
                    coeffs: std::array::from_fn(|c| coeffs[c].view(at, shape)),
                    max: full.view(at, shape),
                    negative,
                })?;
            }
        }
    }
    Ok(())
}

// Rate of a quantity along the path: its velocity is `r = u * s_dot`. `u`,
// `u' = du/ds`, and `u'' = d^2u/ds^2` are `k x n`, column-major.
#[derive(Clone, Copy)]
pub(crate) struct Rates<'a> {
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) u: &'a [f64],
    pub(crate) du: &'a [f64],
    pub(crate) ddu: Option<&'a [f64]>,
}

// Component rows on some stations, borrowed from the rates and the bounds:
// * velocity `u_i * s_dot`, giving `a <= (v / u_i)^2`;
// * acceleration `u_i' * a + u_i * b`;
// * jerk `sqrt(a) * (u_i'' * a + 3 * u_i' * b + u_i * c)`.
pub(crate) struct ComponentRows<'a> {
    rates: Rates<'a>,
    amax: Option<Vec<f64>>,
    acceleration: Option<SignedValues<'a>>,
    jerk: Option<ComponentJerk<'a>>,
}

// Jerk rows: the bounds, `3 * u'`, and `k` zeros for the constant term.
struct ComponentJerk<'a> {
    bounds: SignedValues<'a>,
    jb: DMatrix<f64>,
    zeros: Vec<f64>,
}

// Resolve the component bounds at the stations `s` and compute the
// first-order bounds. Nothing is added to the constraints here.
pub(crate) fn prepare_component_rows<'a>(
    r: Rates<'a>,
    limits: &'a KinematicLimits,
    s: &[f64],
) -> Result<Option<ComponentRows<'a>>, CoppError> {
    let (k, n) = (r.k, r.n);
    let resolve = |b: &'a Option<SignedBound>, name| b.as_ref().map(|b| b.resolve(k, s, name)).transpose();
    let velocity = resolve(&limits.component_velocity, "component_velocity")?;
    let acceleration = resolve(&limits.component_acceleration, "component_acceleration")?;
    let jerk = resolve(&limits.component_jerk, "component_jerk")?;
    if velocity.is_none() && acceleration.is_none() && jerk.is_none() {
        return Ok(None);
    }
    let jerk = match (jerk, r.ddu) {
        (Some(bounds), Some(_)) => Some(ComponentJerk {
            bounds,
            jb: DMatrix::from_iterator(k, n, r.du.iter().map(|&v| v * 3.0)),
            zeros: vec![0.0; k],
        }),
        (Some(_), None) => return Err(missing_third_order("component_jerk")),
        (None, _) => None,
    };
    let amax = match velocity {
        Some((max, min)) => {
            let mut amax = vec![f64::INFINITY; n];
            for (j, a) in amax.iter_mut().enumerate() {
                for (i, &v) in r.u[j * k..(j + 1) * k].iter().enumerate() {
                    let bound = if v > 0.0 {
                        (max.at(i, j) / v).powi(2)
                    } else if v < 0.0 {
                        (min.at(i, j) / v).powi(2)
                    } else {
                        f64::INFINITY
                    };
                    if bound.is_nan() || bound <= 0.0 {
                        return Err(ConstraintError::NonPositiveA.into());
                    }
                    *a = a.min(bound);
                }
            }
            Some(amax)
        }
        None => None,
    };
    Ok(Some(ComponentRows {
        rates: r,
        amax,
        acceleration,
        jerk,
    }))
}

impl ComponentRows<'_> {
    pub(crate) fn amax(&self) -> Option<&[f64]> {
        self.amax.as_deref()
    }

    pub(crate) fn rows_2order(&self, visit: &mut Visit<'_, 2>) -> Result<(), ConstraintError> {
        let Rates { k, n, u, du, .. } = self.rates;
        if let Some((max, min)) = &self.acceleration {
            visit_rows(&[matrix(du, k, n), matrix(u, k, n)], (max, min), n, visit)?;
        }
        Ok(())
    }

    pub(crate) fn rows_3order(&self, visit: &mut Visit<'_, 4>) -> Result<(), ConstraintError> {
        let Rates { k, n, u, ddu, .. } = self.rates;
        if let (Some(jerk), Some(ddu)) = (&self.jerk, ddu) {
            let coeffs = [
                matrix(ddu, k, n),
                jerk.jb.as_view(),
                matrix(u, k, n),
                repeated(&jerk.zeros, n),
            ];
            let (max, min) = &jerk.bounds;
            visit_rows(&coeffs, (max, min), n, visit)?;
        }
        Ok(())
    }
}

// Error for a jerk limit on stations without third derivatives.
pub(crate) fn missing_third_order(name: &str) -> CoppError {
    CoppError::InvalidInput(
        name.into(),
        "jerk limits need third derivatives of the path, but the source gives only second derivatives".into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn piecewise_takes_the_stricter_value_at_interior_breaks() -> Result<(), CoppError> {
        let p = Piecewise::new(&[0.0, 1.0, 2.0, 3.0], &[5.0, 2.0, 4.0])?;
        assert_eq!(p.value_at(0.0, Side::Upper), Some(5.0));
        assert_eq!(p.value_at(0.5, Side::Upper), Some(5.0));
        assert_eq!(p.value_at(1.0, Side::Upper), Some(2.0));
        assert_eq!(p.value_at(2.0, Side::Upper), Some(2.0));
        assert_eq!(p.value_at(2.5, Side::Upper), Some(4.0));
        assert_eq!(p.value_at(3.0, Side::Upper), Some(4.0));
        assert_eq!(p.value_at(3.5, Side::Upper), None);
        assert_eq!(p.value_at(-0.5, Side::Upper), None);
        let q = Piecewise::new(&[0.0, 1.0, 2.0], &[-5.0, -2.0])?;
        assert_eq!(q.value_at(1.0, Side::Lower), Some(-2.0));
        assert_eq!(q.value_at(0.0, Side::Lower), Some(-5.0));
        Ok(())
    }

    #[test]
    fn piecewise_rejects_malformed_input() {
        assert!(Piecewise::new(&[0.0], &[]).is_err());
        assert!(Piecewise::new(&[0.0, 1.0], &[1.0, 2.0]).is_err());
        assert!(Piecewise::new(&[0.0, 0.0], &[1.0]).is_err());
        assert!(Piecewise::new(&[0.0, f64::INFINITY], &[1.0]).is_err());
        assert!(Piecewise::new(&[0.0, 1.0], &[f64::NAN]).is_err());
        assert!(Piecewise::new(&[0.0, 1.0], &[f64::INFINITY]).is_ok());
    }

    #[test]
    fn bounds_check_signs_and_lengths() {
        let check = |bound: Bound, side| bound.check(3, side, "x").is_ok();
        assert!(check(1.0.into(), Side::Upper));
        assert!(check(f64::INFINITY.into(), Side::Upper));
        assert!(check([-1.0, -2.0, -3.0].into(), Side::Lower));
        // A function is known only at stations.
        assert!(check(Bound::from_fn(|_, _| ()), Side::Upper));
        for bad in [-1.0, 0.0, -0.0, f64::NAN, f64::NEG_INFINITY] {
            assert!(!check(bad.into(), Side::Upper), "{bad}");
            assert!(!check((-bad).into(), Side::Lower), "{bad}");
            assert!(!check([1.0, bad, 1.0].into(), Side::Upper), "{bad}");
            assert!(!check(
                DMatrix::from_row_slice(3, 1, &[1.0, 1.0, bad]).into(),
                Side::Upper
            ));
        }
        assert!(!check([1.0, 2.0].into(), Side::Upper));
        let table = |v| Bound::piecewise(&[0.0, 1.0, 2.0], &[1.0, v]).expect("valid table");
        assert!(check(table(2.0), Side::Upper) && !check(table(0.0), Side::Upper));
    }

    #[test]
    fn per_station_bounds_have_one_column_per_station() {
        let m = DMatrix::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, f64::INFINITY, 6.0]);
        let bound = Bound::from(m.clone());
        assert!(bound.check(2, Side::Upper, "x").is_ok());
        assert!(bound.check(3, Side::Upper, "x").is_err());

        // The matrix is borrowed, one column per station, whatever the
        // stations are.
        let s = [0.4, 0.9, 1.3];
        let values = bound.resolve(2, &s, Side::Upper, "x").expect("valid bound");
        assert!(matches!(values, BoundValues::Stations(Cow::Borrowed(v)) if *v == m));
        assert!(bound.resolve(2, &s[..2], Side::Upper, "x").is_err());
    }

    #[test]
    fn uniform_bounds_are_not_repeated_per_station() {
        let s = [0.0, 0.5, 1.0];
        let two = Bound::from(2.0);
        let constant = two.resolve(2, &s, Side::Upper, "x").expect("valid bound");
        assert!(matches!(&constant, BoundValues::Uniform(Cow::Owned(v)) if *v == vec![2.0, 2.0]));
        let per_component = Bound::from([1.0, f64::INFINITY]);
        let values = per_component
            .resolve(2, &s, Side::Upper, "x")
            .expect("valid bound");
        assert!(matches!(&values, BoundValues::Uniform(Cow::Borrowed(_))));
        // The view repeats the column without a copy; an infinite entry gets
        // no rows.
        let view = values.view(3);
        assert_eq!(view.shape(), (2, 3));
        assert_eq!(view.column(2).iter().copied().collect::<Vec<_>>(), vec![1.0, f64::INFINITY]);
        assert_eq!(values.finite_runs(0, 3), vec![(0, 3)]);
        assert!(values.finite_runs(1, 3).is_empty());
    }

    #[test]
    fn function_bounds_must_write_every_entry() {
        let full = Bound::from_fn(|s, out: &mut [f64]| out.fill(1.0 + s));
        let s = [0.0, 1.0];
        let m = full.resolve(2, &s, Side::Upper, "x").expect("valid bound");
        let want = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 1.0, 2.0]);
        assert!(matches!(m, BoundValues::Stations(Cow::Owned(m)) if m == want));
        let partial = Bound::from_fn(|_, out: &mut [f64]| out[0] = 1.0);
        assert!(partial.resolve(2, &s[..1], Side::Upper, "x").is_err());
    }

    #[test]
    fn finite_runs_split_rows_at_infinite_entries() {
        let inf = f64::INFINITY;
        let m = DMatrix::from_row_slice(2, 5, &[1.0, inf, 2.0, 3.0, inf, inf, inf, 1.0, 1.0, 1.0]);
        assert_eq!(finite_runs(&m, 0), vec![(0, 1), (2, 4)]);
        assert_eq!(finite_runs(&m, 1), vec![(2, 5)]);
    }
}
