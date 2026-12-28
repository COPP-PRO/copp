//! Limits in physical terms, kept apart from paths and constraint rows.

use super::instance::{JetsView, PathInstance};
use super::limits::{
    self, Block, BoundValues, ComponentRows, KinematicLimits, SignedBound, TorqueLimits, Visit,
    visit_rows,
};
use super::model::{Robot, Space};
use crate::constraints::{Constraints, InputMatrix};
use crate::copp::problem_input::{TorqueCoefficients, robot_without_dynamics};
use crate::diag::{ConstraintError, CoppError};
use nalgebra::DMatrix;
use std::borrow::Cow;
use std::ops::Range;

/// Limits in physical terms: how fast a machine, a tool, or a process may move.
///
/// A set holds any number of limits. [`LimitSet::add_kinematic`] bounds the
/// motion in one space of the robot, and [`LimitSet::add_dynamic`] bounds the
/// torque. Limits may overlap: each one gives its own constraint rows, so the
/// stricter limit holds.
///
/// Bound at least the velocity and the acceleration of every joint. Without
/// acceleration or torque limits, the speed jumps between neighboring stations,
/// for example from rest to full speed. When no limit bounds the motion at some
/// station, the solver returns an error.
///
/// A set belongs to one robot, but it knows no path and no station, so it
/// serves any number of paths of this robot. It becomes constraint rows on the
/// stations of a [`PathInstance`](super::instance::PathInstance) in one of two
/// ways:
///
/// - [`PathInstance::generate_constraints`](super::instance::PathInstance::generate_constraints)
///   creates the [`Constraints`](crate::constraints::Constraints) of one path;
/// - [`Constraints::add_limits`](crate::constraints::Constraints::add_limits)
///   adds rows to existing constraints, for new stations after the last one or
///   for stations that are there already.
///
/// The values of a limit may be any kind of [`Bound`](super::limits::Bound): a
/// constant, one value per component, a piecewise-constant function of $s$, any
/// function of $s$, or a matrix with one column per station. A matrix fits only
/// a path instance with as many stations as it has columns.
///
/// Mistakes are reported as early as they can be known:
///
/// - When a limit is added: a space of another robot, a wrong number of values,
///   an upper value that is not positive, a lower value that is not negative, or
///   `NaN`.
/// - When the set becomes constraint rows: a piecewise bound that does not cover
///   the stations, a matrix without one column per station, or a wrong value from
///   a function of $s$.
///
/// ```
/// use copp::path::{Jet3, Path};
/// use copp::robot::{KinematicLimits, LimitSet, PointMass, Robot, TorqueLimits};
///
/// # fn main() -> Result<(), copp::diag::CoppError> {
/// let robot = Robot::new(2)?.with_dynamics(PointMass::new(2))?;
/// let path = Path::from_parametric(|s: Jet3| vec![s.sin(), s.cos()], 0.0, 1.0)?;
/// let s: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// let instance = robot.track(robot.config(), path, &s)?;
///
/// let mut limits = LimitSet::new(&robot);
/// limits
///     .add_kinematic(
///         robot.config(),
///         KinematicLimits::new().with_component_velocity([1.0, 2.0], [-1.0, -2.0]),
///     )?
///     .add_dynamic(TorqueLimits::new().with_torque(5.0, -5.0))?;
/// let constraints = instance.generate_constraints(&limits)?;
/// assert_eq!(constraints.len(), s.len());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct LimitSet {
    // The configuration space of the robot: it tells the robot and the number
    // of joints.
    pub(super) config: Space,
    // Each of them passed `Rule::check`.
    pub(super) rules: Vec<Rule>,
}

impl LimitSet {
    /// A set without limits, for the paths of `robot`.
    ///
    /// The set does not borrow the robot. It stays valid when the robot changes
    /// later, for example through [`Robot::with_dynamics`].
    pub fn new(robot: &Robot) -> Self {
        Self {
            config: robot.config(),
            rules: Vec::new(),
        }
    }

    /// Bound the motion in `space`.
    ///
    /// # Errors
    /// Returns an error when `space` belongs to another robot, a bound has the
    /// wrong number of values, an upper value is not positive, a lower value is
    /// not negative, or a value is `NaN`. The set is then unchanged.
    pub fn add_kinematic(
        &mut self,
        space: Space,
        limits: KinematicLimits,
    ) -> Result<&mut Self, CoppError> {
        let rule = Rule::Kinematic(space, Box::new(limits));
        self.push(rule, "LimitSet::add_kinematic")
    }

    /// Bound the torque that the dynamics of the robot give, see
    /// [`Robot::with_dynamics`](super::model::Robot::with_dynamics).
    ///
    /// The robot needs dynamics when the rows are generated, not yet when the
    /// limit is added.
    ///
    /// # Errors
    /// Returns an error when the bound does not have one value per joint, an
    /// upper value is not positive, a lower value is not negative, or a value is
    /// `NaN`. The set is then unchanged.
    pub fn add_dynamic(&mut self, limits: TorqueLimits) -> Result<&mut Self, CoppError> {
        self.push(Rule::Torque(limits), "LimitSet::add_dynamic")
    }

    // Add a rule that passes the check.
    pub(super) fn push(&mut self, rule: Rule, caller: &str) -> Result<&mut Self, CoppError> {
        rule.check(self.config, caller)?;
        self.rules.push(rule);
        Ok(self)
    }

    /// Whether the set has no limits.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
}

// One limit of a set.
#[derive(Clone, Debug)]
pub(crate) enum Rule {
    Kinematic(Space, Box<KinematicLimits>),
    Torque(TorqueLimits),
}

impl Rule {
    // Check all that is known without stations: the robot, and the number and
    // the sign of the values. `config` is the configuration space.
    pub(super) fn check(&self, config: Space, caller: &str) -> Result<(), CoppError> {
        match self {
            Self::Kinematic(space, limits) => {
                config.check_same_robot(*space, caller)?;
                limits.check(space.components())
            }
            Self::Torque(limits) => limits.check(config.components()),
        }
    }

    // Whether the rule has jerk rows, which need the third derivative of the
    // path.
    fn needs_third_order(&self) -> bool {
        match self {
            Self::Kinematic(_, limits) => limits.has_jerk_fields(),
            Self::Torque(_) => false,
        }
    }

    // Whether the rule bounds the torque, which needs the torque coefficients.
    fn needs_torque(&self) -> bool {
        matches!(self, Self::Torque(limits) if limits.torque.is_some())
    }
}

// What the limits read at consecutive stations of one path: the derivatives in
// the configuration space and, when a limit needs them, the torque
// coefficients.
pub(crate) struct Stations<'a> {
    // Station id of the first one.
    first: usize,
    pub(crate) s: &'a [f64],
    pub(crate) config: JetsView<'a>,
    torque: Option<Cow<'a, TorqueCoefficients>>,
}

// Torque rows `A * a + B * b + G` within the bounds at every station, as
// `A * a + B * b` within the bounds minus `G`.
pub(crate) struct TorqueRows<'a> {
    a: InputMatrix<'a>,
    b: InputMatrix<'a>,
    upper: BoundValues<'a>,
    lower: BoundValues<'a>,
}

// The rows of one limit on some stations, ready to check and write. They borrow
// from the limit and the stations.
pub(crate) enum Prepared<'a> {
    Component(ComponentRows<'a>),
    Torque(TorqueRows<'a>),
}

impl<'a> Stations<'a> {
    // The columns `cols` of `path`, with what `rules` need there.
    fn new(
        path: &'a PathInstance<'_>,
        cols: Range<usize>,
        rules: &[Rule],
    ) -> Result<Self, CoppError> {
        let third = if rules.iter().any(Rule::needs_third_order) {
            path.third_order()?
        } else {
            None
        };
        let torque = if rules.iter().any(Rule::needs_torque) {
            Some(path.torque_on(cols.clone())?)
        } else {
            None
        };
        let (first, s) = (path.idx_s_start() + cols.start, &path.s()[cols.clone()]);
        let config = path.view(cols, third);
        Ok(Self {
            first,
            s,
            config,
            torque,
        })
    }

    // The rows of `rules` on these stations, in order. Nothing is added to any
    // constraints here.
    fn rows(&'a self, rules: &'a [Rule]) -> Result<Vec<Prepared<'a>>, CoppError> {
        let mut out = Vec::new();
        for rule in rules {
            match rule {
                Rule::Kinematic(space, limits) => {
                    debug_assert_eq!(space.index(), 0);
                    if let Some(rows) =
                        limits::prepare_component_rows(self.config.rates(), limits, self.s)?
                    {
                        out.push(Prepared::Component(rows));
                    }
                }
                Rule::Torque(limits) => {
                    if let (Some(bound), Some(torque)) = (&limits.torque, &self.torque) {
                        out.push(Prepared::Torque(self.torque_rows(bound, torque)?));
                    }
                }
            }
        }
        Ok(out)
    }

    fn torque_rows(
        &self,
        bound: &SignedBound,
        torque: &'a TorqueCoefficients,
    ) -> Result<TorqueRows<'a>, CoppError> {
        let (k, n) = (torque.dim(), self.s.len());
        let at = self.first - torque.idx_s_start();
        let g = torque.g().columns(at, n);
        let (max, min) = bound.resolve(k, self.s, "torque")?;
        let minus_g = |v: &BoundValues<'_>| {
            BoundValues::Stations(Cow::Owned(DMatrix::from_fn(k, n, |i, j| {
                v.at(i, j) - g[(i, j)]
            })))
        };
        Ok(TorqueRows {
            a: torque.a().columns(at, n),
            b: torque.b().columns(at, n),
            upper: minus_g(&max),
            lower: minus_g(&min),
        })
    }
}

impl Prepared<'_> {
    // First-order bounds, one per station.
    fn amax(&self) -> Option<&[f64]> {
        match self {
            Self::Component(rows) => rows.amax(),
            Self::Torque(_) => None,
        }
    }

    fn rows_2order(&self, visit: &mut Visit<'_, 2>) -> Result<(), ConstraintError> {
        match self {
            Self::Component(rows) => rows.rows_2order(visit),
            Self::Torque(t) => visit_rows(&[t.a, t.b], (&t.upper, &t.lower), t.a.ncols(), visit),
        }
    }

    fn rows_3order(&self, visit: &mut Visit<'_, 4>) -> Result<(), ConstraintError> {
        match self {
            Self::Component(rows) => rows.rows_3order(visit),
            Self::Torque(_) => Ok(()),
        }
    }
}

// Rows that each of consecutive stations gets, counted block by block: a block
// on the stations `[at, at + len)` starts at `at` and stops at `at + len`.
struct RowCount {
    starts: Vec<usize>,
    stops: Vec<usize>,
}

impl RowCount {
    fn new(n: usize) -> Self {
        Self {
            starts: vec![0; n],
            stops: vec![0; n + 1],
        }
    }

    fn add(&mut self, at: usize, len: usize, rows: usize) {
        self.starts[at] += rows;
        self.stops[at + len] += rows;
    }

    fn per_station(&self) -> Vec<usize> {
        let mut rows = 0;
        self.starts
            .iter()
            .zip(&self.stops)
            .map(|(&start, &stop)| {
                rows = rows + start - stop;
                rows
            })
            .collect()
    }
}

// Check rows on `n` stations from station id `idx`, and make room for all of
// them in `c` at once, so that `write_rows` cannot fail. The room is not
// visible in the rows: when this fails, `c` is unchanged.
fn check_and_reserve(
    c: &mut Constraints,
    idx: usize,
    n: usize,
    prepared: &[Prepared<'_>],
) -> Result<(), ConstraintError> {
    let (mut acc, mut jerk) = (RowCount::new(n), RowCount::new(n));
    for rows in prepared {
        rows.rows_2order(&mut |block: Block<'_, 2>| -> Result<(), ConstraintError> {
            let [a, b] = &block.coeffs;
            Constraints::check_rows_2order(a, b, &block.max, block.negative)?;
            acc.add(block.at, block.max.ncols(), block.max.nrows());
            Ok(())
        })?;
        rows.rows_3order(&mut |block: Block<'_, 4>| -> Result<(), ConstraintError> {
            let [a, b, c3, d] = &block.coeffs;
            Constraints::check_rows_3order([a, b, c3, d], &block.max, block.negative)?;
            jerk.add(block.at, block.max.ncols(), block.max.nrows());
            Ok(())
        })?;
    }
    let (acc_rows, jerk_rows) =
        c.rows_after_adding(idx, &acc.per_station(), &jerk.per_station())?;
    c.reserve_rows(acc_rows, jerk_rows)
}

// Write rows from station id `idx` on, after `check_and_reserve`.
fn write_rows(c: &mut Constraints, idx: usize, prepared: &[Prepared<'_>]) {
    for rows in prepared {
        if let Some(amax) = rows.amax() {
            c.write_rows_1order(amax, idx);
        }
        let second = rows.rows_2order(&mut |block: Block<'_, 2>| -> Result<(), ConstraintError> {
            let [a, b] = &block.coeffs;
            c.write_rows_2order(a, b, &block.max, idx + block.at, block.negative);
            Ok(())
        });
        let third = rows.rows_3order(&mut |block: Block<'_, 4>| -> Result<(), ConstraintError> {
            let [a, b, c3, d] = &block.coeffs;
            c.write_rows_3order([a, b, c3, d], &block.max, idx + block.at, block.negative);
            Ok(())
        });
        debug_assert!(second.is_ok() && third.is_ok());
    }
}

// Add the rows of `rules` to `c` on parts of paths: each part is a path and its
// columns, whose station ids `c` has. With `new`, the parameters of the
// stations after the last one, the single part holds these stations, and `c`
// gets them first. On an error, `c` is unchanged.
pub(super) fn add_rows(
    c: &mut Constraints,
    rules: &[Rule],
    parts: &[(&PathInstance<'_>, Range<usize>)],
    new: Option<&[f64]>,
) -> Result<(), CoppError> {
    let stations = parts
        .iter()
        .map(|(path, cols)| Stations::new(path, cols.clone(), rules))
        .collect::<Result<Vec<_>, _>>()?;
    let rows = stations
        .iter()
        .map(|part| part.rows(rules))
        .collect::<Result<Vec<_>, _>>()?;
    for (part, rows) in stations.iter().zip(&rows) {
        check_and_reserve(c, part.first, part.s.len(), rows)?;
    }
    if let Some(s) = new {
        c.with_s(s)?;
    }
    for (part, rows) in stations.iter().zip(&rows) {
        write_rows(c, part.first, rows);
    }
    Ok(())
}

impl PathInstance<'_> {
    /// Turn limits into constraint rows on every station of this path.
    ///
    /// The rows carry the station ids of the instance and refer to neither the
    /// instance nor the limits. Give a problem both the instance and the rows,
    /// as in `Topp2ProblemBuilder::new((&instance, &constraints), ..)`: it then
    /// checks that the path can be time-parameterized, and its objectives may
    /// use the torque. From `&constraints` alone, it reads only the rows.
    ///
    /// To add further limits to the rows, or the stations of the next path,
    /// use [`Constraints::add_limits`].
    ///
    /// # Errors
    /// Returns the errors of [`Constraints::add_limits`].
    pub fn generate_constraints(&self, limits: &LimitSet) -> Result<Constraints, CoppError> {
        let mut constraints = Constraints::with_capacity(self.len())?;
        constraints.start_at(self.idx_s_start());
        constraints.add_limits(limits, self)?;
        Ok(constraints)
    }
}

impl Constraints {
    /// Add the rows of `limits` on the stations of `path`.
    ///
    /// The station ids of `path` choose between two uses:
    ///
    /// - They start right after the last station: the stations are added, with
    ///   their rows. Online planning grows one `Constraints` in this way,
    ///   batch by batch, and each batch brings its own limits. Number a batch
    ///   with [`PathInstance::with_idx_s_start`] and [`Constraints::idx_s_end`];
    ///   new constraints start at station id 0.
    /// - They name stations that exist, at the same path parameters: these
    ///   stations get more rows, and the stricter limit holds. Use a short path
    ///   instance to limit only a part of a path.
    ///
    /// # Errors
    /// Returns an error when the station ids of `path` do neither, a path
    /// parameter of an existing station differs, the parameters of new stations
    /// do not increase from the last one, `limits` belongs to another robot, a
    /// piecewise bound does not cover the stations, a per-station bound does not
    /// have one column per station of `path`, a bound function gives `NaN` or a
    /// value with the wrong sign, a jerk limit meets a path without third
    /// derivatives, a torque limit meets a robot without dynamics, or the
    /// dynamics fail. The constraints are then unchanged.
    ///
    /// # Examples
    /// Constraints that grow by two batches, get a further limit on a part of the
    /// path, and drop the stations at the front. A problem whose stations come
    /// from several batches takes the constraints alone, see
    /// [`ProblemInput`](crate::solver::topp2_ra::ProblemInput).
    ///
    /// ```
    /// use copp::constraints::{Constraints, ModePopConstraints};
    /// use copp::path::{Jet3, Path};
    /// use copp::robot::{KinematicLimits, LimitSet, Robot};
    /// use std::sync::Arc;
    ///
    /// # fn main() -> Result<(), copp::diag::CoppError> {
    /// let robot = Robot::new(2)?;
    /// let joints = robot.config();
    /// let path = Arc::new(Path::from_parametric(|s: Jet3| vec![s.sin(), s.cos()], 0.0, 1.0)?);
    /// let s: Vec<f64> = (0..100).map(|j| j as f64 / 99.0).collect();
    ///
    /// // Two batches of 50 stations, each with its own limits.
    /// let mut constraints = Constraints::new();
    /// for (stations, speed) in [(0..50, 1.0), (50..100, 0.5)] {
    ///     let batch = robot
    ///         .track(joints, Arc::clone(&path), &s[stations])?
    ///         .with_idx_s_start(constraints.idx_s_end())?;
    ///     let mut limits = LimitSet::new(&robot);
    ///     limits.add_kinematic(
    ///         joints,
    ///         KinematicLimits::new()
    ///             .with_component_velocity(speed, -speed)
    ///             .with_component_acceleration(2.0, -2.0),
    ///     )?;
    ///     constraints.add_limits(&limits, &batch)?;
    /// }
    ///
    /// // A further limit on the stations 60 to 69 only.
    /// let part = robot.track(joints, path, &s[60..70])?.with_idx_s_start(60)?;
    /// let mut slow = LimitSet::new(&robot);
    /// slow.add_kinematic(joints, KinematicLimits::new().with_component_velocity(0.2, -0.2))?;
    /// constraints.add_limits(&slow, &part)?;
    ///
    /// // Drop the first 30 stations. The others keep their ids.
    /// constraints.pop_front(ModePopConstraints::PopNCols(30));
    /// assert_eq!((constraints.idx_s_start(), constraints.idx_s_end()), (30, 100));
    /// # Ok(())
    /// # }
    /// ```
    pub fn add_limits(
        &mut self,
        limits: &LimitSet,
        path: &PathInstance<'_>,
    ) -> Result<&mut Self, CoppError> {
        const CALLER: &str = "Constraints::add_limits";
        if limits.config != path.robot().config() {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                "the limit set belongs to another robot".into(),
            ));
        }
        if !path.robot().has_dynamics() && limits.rules.iter().any(Rule::needs_torque) {
            return Err(robot_without_dynamics(CALLER, "a torque limit"));
        }
        let ids = path.ids();
        let new = if ids.start == self.idx_s_end() {
            if !self.is_empty() && path.s()[0] <= self.s_unchecked(ids.start - 1) {
                return Err(ConstraintError::NonIncreasingS { index: 0 }.into());
            }
            Some(path.s())
        } else {
            if ids.start < self.idx_s_start() || ids.end > self.idx_s_end() {
                return Err(CoppError::InvalidInput(
                    CALLER.into(),
                    format!(
                        "the path instance covers the station ids [{}, {}), but the constraints have [{}, {}): \
                         a path must start right after the last station or lie within the stations; \
                         see PathInstance::with_idx_s_start",
                        ids.start,
                        ids.end,
                        self.idx_s_start(),
                        self.idx_s_end()
                    ),
                ));
            }
            path.check_same_stations(CALLER, self, ids)?;
            None
        };
        add_rows(self, &limits.rules, &[(path, 0..path.len())], new)?;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::path::Path;
    use crate::robot::PointMass;
    use crate::robot::limits::Bound;
    use crate::robot::test_models::arm_limits::{ACC, JERK, TORQUE, VEL};
    use crate::robot::test_models::{
        FrictionArm, arm_limits, arm_path, assert_rows_with_acc_cmp, assert_same_rows, grid,
    };
    use std::f64::consts::SQRT_2;

    // Torque coefficients `(a, b, g)`, one column per station.
    type Coefficients = (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>);

    // Torque coefficients of the arm on the stations `s`, computed column by
    // column:
    // `b = tau(q, 0, dq) - tau(q, 0, 0)`,
    // `a = tau(q, sqrt(2) dq, 2 ddq) - tau(q, dq, ddq)`, and
    // `g = tau(q, dq, ddq) - a`.
    fn reference_torque(path: &Path, s: &[f64]) -> Result<Coefficients, CoppError> {
        let (n, arm) = (s.len(), FrictionArm::new());
        let d = path.evaluate_up_to_3rd(s)?;
        let (dq, ddq) = (d.dq.as_ref().unwrap(), d.ddq.as_ref().unwrap());
        let (mut a, mut b, mut g) = (
            DMatrix::zeros(2, n),
            DMatrix::zeros(2, n),
            DMatrix::zeros(2, n),
        );
        let zero = [0.0; 2];
        for k in 0..n {
            let q = [d.q[(0, k)], d.q[(1, k)]];
            let dq_k = [dq[(0, k)], dq[(1, k)]];
            let ddq_k = [ddq[(0, k)], ddq[(1, k)]];
            let (mut tau_g, mut tau_b, mut tau_a, mut tau) =
                ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]);
            arm.tau(&q, &zero, &zero, &mut tau_g);
            arm.tau(&q, &zero, &dq_k, &mut tau_b);
            arm.tau(
                &q,
                &dq_k.map(|v| SQRT_2 * v),
                &ddq_k.map(|v| 2.0 * v),
                &mut tau_a,
            );
            arm.tau(&q, &dq_k, &ddq_k, &mut tau);
            for i in 0..2 {
                b[(i, k)] = tau_b[i] - tau_g[i];
                a[(i, k)] = tau_a[i] - tau[i];
                g[(i, k)] = tau[i] - a[(i, k)];
            }
        }
        Ok((a, b, g))
    }

    // The rows of `arm_limits::all` on `path`, written by hand in their order:
    // velocity `amax = (v / dq)^2`, acceleration `(ddq, dq)`, jerk
    // `(dddq, 3 ddq, dq, 0)`, then torque `(a, b)` with right-hand side
    // `limit - g`.
    fn reference_rows(path: &Path, s: &[f64]) -> Result<Constraints, CoppError> {
        let n = s.len();
        let d = path.evaluate_up_to_3rd(s)?;
        let (dq, ddq, dddq) = (
            d.dq.as_ref().unwrap(),
            d.ddq.as_ref().unwrap(),
            d.dddq.as_ref().unwrap(),
        );
        let per_joint = |pair: [f64; 2]| DMatrix::from_fn(2, n, |i, _| pair[i]);
        let mut rows = Constraints::with_capacity(n)?;
        rows.with_s(s)?;
        let amax = DMatrix::from_fn(2, n, |i, k| {
            let v = dq[(i, k)];
            if v > 0.0 {
                (VEL.0[i] / v).powi(2)
            } else if v < 0.0 {
                (VEL.1[i] / v).powi(2)
            } else {
                f64::INFINITY
            }
        });
        rows.with_constraint_1order(&amax.as_view(), 0)?;
        for (bound, negative) in [(ACC.0, false), (ACC.1, true)] {
            rows.with_constraint_2order(
                &ddq.as_view(),
                &dq.as_view(),
                &per_joint(bound).as_view(),
                0,
                negative,
            )?;
        }
        let (jerk_b, jerk_d) = (ddq * 3.0, DMatrix::zeros(2, n));
        for (bound, negative) in [(JERK.0, false), (JERK.1, true)] {
            rows.with_constraint_3order(
                &dddq.as_view(),
                &jerk_b.as_view(),
                &dq.as_view(),
                &jerk_d.as_view(),
                &per_joint(bound).as_view(),
                0,
                negative,
            )?;
        }
        let (a, b, g) = reference_torque(path, s)?;
        for (bound, negative) in [(TORQUE.0, false), (TORQUE.1, true)] {
            let rhs = per_joint(bound) - &g;
            rows.with_constraint_2order(&a.as_view(), &b.as_view(), &rhs.as_view(), 0, negative)?;
        }
        Ok(rows)
    }

    #[test]
    fn rows_match_rows_written_by_hand() -> Result<(), CoppError> {
        let (path, s) = (arm_path()?, grid(41));
        let robot = Robot::new(2)?.with_dynamics(FrictionArm::new())?;
        let instance = robot.track(robot.config(), path.clone(), &s)?;
        let rows = instance.generate_constraints(&arm_limits::all(&robot)?)?;
        // Independent evaluations of the arm's trigonometric terms can round
        // differently. Subtracting torques can magnify the relative error near zero.
        let same_torque = |x: f64, y: f64| (x - y).abs() <= 1e-12;
        let first_torque_row = ACC.0.len() + ACC.1.len();
        assert_rows_with_acc_cmp(&rows, &reference_rows(&path, &s)?, |row, x, y| {
            if row < first_torque_row {
                x.to_bits() == y.to_bits()
            } else {
                same_torque(x, y)
            }
        })?;

        let n = s.len();
        let (a, b, g) = reference_torque(&path, &s)?;
        let part = instance.torque_coefficients(3, n - 5)?;
        assert_eq!(part.idx_s_start(), 3);
        for (name, got, full) in [("a", part.a(), a), ("b", part.b(), b), ("g", part.g(), g)] {
            let want = full.columns(3, n - 5);
            assert_eq!(got.shape(), want.shape());
            for (k, (&value, &expected)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    same_torque(value, expected),
                    "torque {name} at idx_s = {}, joint {}: got {value}, expected {expected}",
                    part.idx_s_start() + k / got.nrows(),
                    k % got.nrows()
                );
            }
        }
        Ok(())
    }

    // A robot without dynamics has no torques: torque limits fail when they
    // become rows, and leave the constraints unchanged. The point mass gives the
    // rows of an acceleration limit.
    #[test]
    fn torque_limits_need_dynamics() -> Result<(), CoppError> {
        let (path, s) = (arm_path()?, grid(11));
        let (max, min) = TORQUE;
        let plain = Robot::new(2)?;
        let mut limits = LimitSet::new(&plain);
        limits.add_dynamic(TorqueLimits::new().with_torque(max.to_vec(), min.to_vec()))?;
        let instance = plain.track(plain.config(), path.clone(), &s)?;
        match instance.generate_constraints(&limits) {
            Err(CoppError::InvalidInput(caller, message)) => {
                assert_eq!(caller, "Constraints::add_limits");
                assert!(message.contains("a torque limit"), "{message}");
            }
            Err(other) => panic!("expected InvalidInput, got {other:?}"),
            Ok(_) => panic!("expected InvalidInput"),
        }
        let mut rows = Constraints::new();
        assert!(rows.add_limits(&limits, &instance).is_err());
        assert!(rows.is_empty());
        assert!(instance.torque_coefficients(0, s.len()).is_err());

        let robot = Robot::new(2)?.with_dynamics(PointMass::new(2))?;
        let mut torque = LimitSet::new(&robot);
        torque.add_dynamic(TorqueLimits::new().with_torque(max.to_vec(), min.to_vec()))?;
        let mut acc = LimitSet::new(&robot);
        acc.add_kinematic(
            robot.config(),
            KinematicLimits::new().with_component_acceleration(max.to_vec(), min.to_vec()),
        )?;
        let instance = robot.track(robot.config(), path, &s)?;
        assert_same_rows(
            &instance.generate_constraints(&torque)?,
            &instance.generate_constraints(&acc)?,
        )?;
        Ok(())
    }

    #[test]
    fn infinite_bounds_add_no_rows() -> Result<(), CoppError> {
        let s = grid(11);
        let robot = Robot::new(2)?;
        let acc = Bound::from_fn(|s, out: &mut [f64]| {
            out[0] = if s < 0.5 { 1.0 } else { f64::INFINITY };
            out[1] = 2.0;
        });
        let mut limits = LimitSet::new(&robot);
        limits.add_kinematic(
            robot.config(),
            KinematicLimits::new().with_component_acceleration(acc, -3.0),
        )?;
        let rows = robot
            .track(robot.config(), arm_path()?, &s)?
            .generate_constraints(&limits)?;
        for (idx, &s_idx) in s.iter().enumerate() {
            let n = rows.get_acc_constraints(idx)?.0.nrows();
            assert_eq!(n, if s_idx < 0.5 { 4 } else { 3 }, "idx_s = {idx}");
        }
        Ok(())
    }

    // Limits on a part of the path: a short instance with one matrix column per
    // station gives the rows of functions of `s` that are infinite elsewhere.
    #[test]
    fn a_short_instance_limits_a_part() -> Result<(), CoppError> {
        let (path, s) = (arm_path()?, grid(41));
        let robot = Robot::new(2)?.with_dynamics(FrictionArm::new())?;
        let (first, last) = (10, 25);
        let n = last - first + 1;
        let vmax = DMatrix::from_fn(2, n, |i, j| 1.0 + 0.1 * i as f64 + 0.02 * j as f64);
        let amax = DMatrix::from_fn(2, n, |i, j| 5.0 + i as f64 + 0.3 * j as f64);
        let tmax = DMatrix::from_fn(2, n, |i, j| 15.0 + i as f64 + 0.5 * j as f64);
        let base = arm_limits::all(&robot)?;
        let whole = robot.track(robot.config(), path.clone(), &s)?;

        let mut near = LimitSet::new(&robot);
        near.add_kinematic(
            robot.config(),
            KinematicLimits::new()
                .with_component_velocity(vmax.clone(), -&vmax)
                .with_component_acceleration(amax.clone(), -&amax),
        )?
        .add_dynamic(TorqueLimits::new().with_torque(tmax.clone(), -&tmax))?;
        let short = robot
            .track(robot.config(), path, &s[first..=last])?
            .with_idx_s_start(first)?;
        let mut by_part = whole.generate_constraints(&base)?;
        by_part.add_limits(&near, &short)?;

        let by_station = |m: &DMatrix<f64>, sign: f64| {
            let (m, s) = (m.clone(), s.clone());
            Bound::from_fn(
                move |x, out: &mut [f64]| match s.iter().position(|&y| y == x) {
                    Some(j) if (first..=last).contains(&j) => {
                        for (i, v) in out.iter_mut().enumerate() {
                            *v = sign * m[(i, j - first)];
                        }
                    }
                    _ => out.fill(sign * f64::INFINITY),
                },
            )
        };
        let mut functions = base.clone();
        functions
            .add_kinematic(
                robot.config(),
                KinematicLimits::new()
                    .with_component_velocity(by_station(&vmax, 1.0), by_station(&vmax, -1.0))
                    .with_component_acceleration(by_station(&amax, 1.0), by_station(&amax, -1.0)),
            )?
            .add_dynamic(
                TorqueLimits::new().with_torque(by_station(&tmax, 1.0), by_station(&tmax, -1.0)),
            )?;
        assert_same_rows(&by_part, &whole.generate_constraints(&functions)?)?;

        // Outside the part, the rows are those of the arm alone.
        let alone = whole.generate_constraints(&base)?;
        for idx in 0..s.len() {
            let extra = by_part.get_acc_constraints(idx)?.0.nrows()
                - alone.get_acc_constraints(idx)?.0.nrows();
            assert_eq!(
                extra,
                if (first..=last).contains(&idx) { 8 } else { 0 },
                "idx_s = {idx}"
            );
        }
        Ok(())
    }

    #[test]
    fn wrong_values_never_enter_a_set() -> Result<(), CoppError> {
        let (robot, other) = (Robot::new(2)?, Robot::new(2)?);
        let velocity = |max: Bound| KinematicLimits::new().with_component_velocity(max, -1.0);
        let mut limits = LimitSet::new(&robot);
        limits.add_kinematic(robot.config(), velocity(1.0.into()))?;
        for (max, what) in [
            (0.0.into(), "component_velocity"),
            ((-1.0).into(), "component_velocity"),
            (f64::NAN.into(), "NaN"),
            ([1.0, f64::NAN].into(), "NaN"),
            ([1.0; 3].into(), "expected 2 values"),
            (
                DMatrix::from_element(2, 5, -1.0).into(),
                "component_velocity",
            ),
            (DMatrix::from_element(3, 5, 1.0).into(), "expected 2 values"),
            (
                Bound::piecewise(&[0.0, 0.5, 1.0], &[1.0, 0.0])?,
                "component_velocity",
            ),
        ] {
            let error = limits
                .add_kinematic(robot.config(), velocity(max))
                .unwrap_err();
            assert!(error.to_string().contains(what), "{error}");
        }
        let error = limits
            .add_kinematic(other.config(), velocity(1.0.into()))
            .unwrap_err();
        assert!(error.to_string().contains("another robot"), "{error}");
        for (max, min) in [
            ([1.0; 3].as_slice(), -1.0),
            (&[1.0; 2], 1.0),
            (&[1.0; 2], f64::NAN),
        ] {
            assert!(
                limits
                    .add_dynamic(TorqueLimits::new().with_torque(max, min))
                    .is_err()
            );
        }
        assert_eq!(limits.rules.len(), 1);

        // Infinite values mean no limit, and functions are known at stations only.
        limits
            .add_kinematic(robot.config(), velocity([1.0, f64::INFINITY].into()))?
            .add_kinematic(robot.config(), velocity(Bound::from_fn(|_, _| ())))?
            .add_dynamic(TorqueLimits::new().with_torque(1.0, f64::NEG_INFINITY))?;
        assert_eq!(limits.rules.len(), 4);
        Ok(())
    }

    // What only the stations can tell: the constraints are then unchanged.
    #[test]
    fn failed_limits_leave_the_rows_unchanged() -> Result<(), CoppError> {
        let (path, s) = (arm_path()?, grid(41));
        let robot = Robot::new(2)?.with_dynamics(FrictionArm { nan_above: 0.6 })?;
        let kinematic = |added: KinematicLimits| -> Result<LimitSet, CoppError> {
            let velocity = KinematicLimits::new().with_component_velocity(1.0, -1.0);
            let mut limits = LimitSet::new(&robot);
            limits
                .add_kinematic(robot.config(), velocity)?
                .add_kinematic(robot.config(), added)?;
            Ok(limits)
        };
        let component =
            |max: Bound| kinematic(KinematicLimits::new().with_component_velocity(max, -1.0));
        let mut torque = LimitSet::new(&robot);
        torque.add_dynamic(arm_limits::torque())?;
        let bad = [
            // The dynamics give a NaN torque from station 4 on.
            torque,
            // The first-order bound underflows to 0.
            kinematic(KinematicLimits::new().with_component_velocity(1.0e-200, -1.0e-200))?,
            component(DMatrix::from_element(2, 40, 1.0).into())?,
            component(Bound::piecewise(&[0.0, 0.5], &[1.0])?)?,
            component(Bound::from_fn(|s, out: &mut [f64]| out.fill(0.5 - s)))?,
            component(Bound::from_fn(|_, out: &mut [f64]| out[0] = 1.0))?,
        ];
        let instance = robot.track(robot.config(), path.clone(), &s)?;
        let first = kinematic(arm_limits::kinematic())?;
        let mut rows = instance.generate_constraints(&first)?;
        for limits in &bad {
            assert!(instance.generate_constraints(limits).is_err(), "{limits:?}");
            assert!(rows.add_limits(limits, &instance).is_err(), "{limits:?}");
        }
        assert_same_rows(&rows, &instance.generate_constraints(&first)?)?;

        // Stations whose limits fail are not added.
        let short = robot.track(robot.config(), path.clone(), &s[..3])?;
        let mut rows = short.generate_constraints(&bad[0])?;
        let rest = robot
            .track(robot.config(), path, &s[3..])?
            .with_idx_s_start(3)?;
        assert!(rows.add_limits(&bad[0], &rest).is_err());
        assert_same_rows(&rows, &short.generate_constraints(&bad[0])?)
    }
}
