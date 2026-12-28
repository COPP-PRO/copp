//! Problem data models and builders for second-order path parameterization.
//!
//! # Method identity
//! This module defines validated formulation objects for:
//! - **Time-Optimal Path Parameterization (TOPP2)**,
//! - **Convex-Objective Path Parameterization (COPP2)**.
//!
//! # Discrete variables (shared notation)
//! On a station grid with closed index interval `[idx_s_start, idx_s_final]`:
//! - state profile is `a(s)=\dot{s}^2`;
//! - boundary tuple is `a_boundary = (a_start, a_final)`;
//! - station count is `s_len = idx_s_final - idx_s_start + 1`.
//!
//! # High-level pipeline
//! 1. Construct [`Topp2ProblemBuilder`](crate::solver::topp2_ra::Topp2ProblemBuilder) or [`Copp2ProblemBuilder`](crate::solver::copp2_socp::Copp2ProblemBuilder) from caller data.
//! 2. Run builder validation (index interval, bounds, objective compatibility).
//! 3. Build immutable problem objects used by DP/optimization backends.

use crate::copp::constraints::Constraints;
use crate::copp::problem_input::{
    PathModel, ProblemInput, TorqueCoefficients, missing_torque_coefficients,
    problem_without_torque, robot_without_dynamics,
};
use crate::copp::{CoppObjective, validate_copp2_objectives};
use crate::diag::{CoppError, check_non_negative, check_s_interval_valid};
use crate::math::float::FloatMulAdd;
use nalgebra::DMatrix;
use std::borrow::Cow;

/// Formulated TOPP2 problem data.
///
/// # Fields
/// - `constraints`: path-dependent kinematic/dynamic bounds on the selected interval;
/// - `idx_s_interval`: closed interval `[idx_s_start, idx_s_final]` of station ids;
/// - `a_boundary`: endpoint state tuple `(a_start, a_final)`.
pub struct Topp2Problem<'a> {
    pub(crate) constraints: &'a Constraints,
    pub(crate) idx_s_interval: (usize, usize),
    pub(crate) a_boundary: (f64, f64),
}

impl Topp2Problem<'_> {
    /// Return station count on the closed interval.
    ///
    /// For `[idx_s_start, idx_s_final]`, this returns
    /// `idx_s_final - idx_s_start + 1`.
    #[inline]
    pub fn s_len(&self) -> usize {
        self.idx_s_interval.1 - self.idx_s_interval.0 + 1
    }
}

/// Builder for [`Topp2Problem`](crate::solver::topp2_ra::Topp2Problem).
///
/// # Example
/// The example below puts a path on three stations, turns an acceleration
/// limit into constraint rows there, and builds a TOPP2 problem.
///
/// ```rust
/// # fn main() -> Result<(), copp::diag::CoppError> {
/// use copp::path::{Jet3, Path};
/// use copp::robot::{KinematicLimits, LimitSet, Robot};
/// use copp::solver::topp2_ra::Topp2ProblemBuilder;
///
/// // A robot with two coordinates, on a straight line.
/// let robot = Robot::new(2)?;
/// let path = Path::from_parametric(|s: Jet3| vec![s, 0.5 * s], 0.0, 1.0)?;
/// let instance = robot.track(robot.config(), path, &[0.0, 0.5, 1.0])?;
///
/// // Both accelerations stay within -1 and 1.
/// let mut limits = LimitSet::new(&robot);
/// limits.add_kinematic(
///     robot.config(),
///     KinematicLimits::new().with_component_acceleration(1.0, -1.0),
/// )?;
/// let constraints = instance.generate_constraints(&limits)?;
///
/// let problem =
///     Topp2ProblemBuilder::new((&instance, &constraints), (0, 2), (0.0, 0.0)).build()?;
/// assert_eq!(problem.s_len(), 3);
/// # Ok(())
/// # }
/// ```
pub struct Topp2ProblemBuilder<'a> {
    /// Reference to path constraints.
    pub constraints: &'a Constraints,
    /// Closed interval `(idx_s_start, idx_s_final)` of station ids.
    pub idx_s_interval: (usize, usize),
    /// Endpoint state tuple `(a_start, a_final)`.
    pub a_boundary: (f64, f64),
    path: Option<&'a dyn PathModel>,
    path_regularity_tol: Option<f64>,
}

impl<'a> Topp2ProblemBuilder<'a> {
    /// Create a TOPP2 builder.
    ///
    /// # Parameters
    /// - `input`: the constraint rows that define the problem domain, either
    ///   with the path instance behind them, `(&instance, &constraints)`, or
    ///   alone, `&constraints`, see
    ///   [`ProblemInput`](crate::solver::topp2_ra::ProblemInput).
    /// - `idx_s_interval`: closed interval `(idx_s_start, idx_s_final)` of station ids.
    /// - `a_boundary`: endpoint state tuple `(a_start, a_final)`.
    #[inline]
    pub fn new(
        input: impl Into<ProblemInput<'a>>,
        idx_s_interval: (usize, usize),
        a_boundary: (f64, f64),
    ) -> Self {
        let input = input.into();
        Self {
            constraints: input.constraints,
            idx_s_interval,
            a_boundary,
            path: input.path,
            path_regularity_tol: None,
        }
    }

    /// Create a TOPP2 builder with all required fields.
    ///
    /// # Parameters
    /// - `constraints`: reference to path constraints defining the problem domain.
    /// - `idx_s_interval`: closed interval `(idx_s_start, idx_s_final)` of station ids.
    /// - `a_boundary`: endpoint state tuple `(a_start, a_final)`.
    #[inline]
    pub fn with_constraint(
        constraints: &'a Constraints,
        idx_s_interval: (usize, usize),
        a_boundary: (f64, f64),
    ) -> Self {
        Self::new(constraints, idx_s_interval, a_boundary)
    }

    /// Set the tolerance of the path-regularity check; `f64::INFINITY` disables it.
    #[inline]
    pub fn with_path_regularity_tol(mut self, tol: f64) -> Self {
        self.path_regularity_tol = Some(tol);
        self
    }

    /// Build a validated [`Topp2Problem`](crate::solver::topp2_ra::Topp2Problem).
    #[inline]
    pub fn build(&self) -> Result<Topp2Problem<'a>, CoppError> {
        self.validate()?;
        Ok(Topp2Problem {
            constraints: self.constraints,
            idx_s_interval: self.idx_s_interval,
            a_boundary: self.a_boundary,
        })
    }

    /// Validate builder fields and consistency.
    #[inline]
    pub fn validate(&self) -> Result<(), CoppError> {
        check_s_interval_valid(
            "Topp2ProblemBuilder",
            self.idx_s_interval.0,
            self.idx_s_interval.1,
        )?;
        let Some(s_len) = self
            .idx_s_interval
            .1
            .checked_sub(self.idx_s_interval.0)
            .and_then(|d| d.checked_add(1))
        else {
            return Err(CoppError::InvalidInput(
                "Topp2ProblemBuilder".into(),
                "station index range overflow".into(),
            ));
        };
        self.constraints
            .check_s_in_bounds(self.idx_s_interval.0, s_len)?;
        check_non_negative(
            "Topp2ProblemBuilder",
            "a_start (a_boundary.0)",
            self.a_boundary.0,
        )?;
        check_non_negative(
            "Topp2ProblemBuilder",
            "a_final (a_boundary.1)",
            self.a_boundary.1,
        )?;
        check_segment_admits_motion_topp2(
            "Topp2ProblemBuilder",
            self.constraints,
            self.path,
            self.idx_s_interval.0,
            s_len,
            self.path_regularity_tol,
        )?;
        Ok(())
    }
}

/// Formulated COPP2 problem data.
///
/// # Fields
/// - `constraints`: constraint rows on the selected interval;
/// - `torque`: torque coefficients, present when an objective uses torque;
/// - `objectives`: objective list for COPP2 optimization;
/// - `idx_s_interval`: closed interval `[idx_s_start, idx_s_final]` of station ids;
/// - `a_boundary`: endpoint state tuple `(a_start, a_final)`.
pub struct Copp2Problem<'a> {
    pub(crate) constraints: &'a Constraints,
    pub(crate) torque: Option<Cow<'a, TorqueCoefficients>>,
    pub(crate) dim: usize,
    pub(crate) objectives: &'a [CoppObjective<'a>],
    pub(crate) idx_s_interval: (usize, usize),
    pub(crate) a_boundary: (f64, f64),
}

impl Copp2Problem<'_> {
    /// Return station count on the closed interval.
    ///
    /// For `[idx_s_start, idx_s_final]`, this returns
    /// `idx_s_final - idx_s_start + 1`.
    #[inline]
    pub fn s_len(&self) -> usize {
        self.idx_s_interval.1 - self.idx_s_interval.0 + 1
    }
}

/// Builder for [`Copp2Problem`](crate::solver::copp2_socp::Copp2Problem).
///
/// # Example
/// The example below builds a COPP2 problem with time and thermal objectives.
///
/// ```rust
/// # fn main() -> Result<(), copp::diag::CoppError> {
/// use copp::path::{Jet3, Path};
/// use copp::robot::{KinematicLimits, LimitSet, PointMass, Robot};
/// use copp::solver::copp2_socp::{Copp2ProblemBuilder, CoppObjective};
///
/// // A point mass with two coordinates: its torque is the acceleration.
/// let robot = Robot::new(2)?.with_dynamics(PointMass::new(2))?;
/// let path = Path::from_parametric(|s: Jet3| vec![s, s * s], 0.0, 1.0)?;
/// let instance = robot.track(robot.config(), path, &[0.0, 0.5, 1.0])?;
///
/// // Both accelerations stay within -1 and 1.
/// let mut limits = LimitSet::new(&robot);
/// limits.add_kinematic(
///     robot.config(),
///     KinematicLimits::new().with_component_acceleration(1.0, -1.0),
/// )?;
/// let constraints = instance.generate_constraints(&limits)?;
///
/// let normalize = [1.0, 1.0];
/// let objectives = [
///     CoppObjective::Time(1.0),
///     CoppObjective::ThermalEnergy(0.1, &normalize),
/// ];
///
/// let problem =
///     Copp2ProblemBuilder::new((&instance, &constraints), (0, 2), (0.0, 0.0), &objectives)
///         .build()?;
/// assert_eq!(problem.s_len(), 3);
/// # Ok(())
/// # }
/// ```
pub struct Copp2ProblemBuilder<'a> {
    /// Reference to the constraint rows.
    pub constraints: &'a Constraints,
    /// Closed interval `(idx_s_start, idx_s_final)` of station ids.
    pub idx_s_interval: (usize, usize),
    /// Endpoint state tuple `(a_start, a_final)`.
    pub a_boundary: (f64, f64),
    /// Objectives for COPP2 optimization.
    pub objectives: &'a [CoppObjective<'a>],
    path: Option<&'a dyn PathModel>,
    torque: Option<&'a TorqueCoefficients>,
    path_regularity_tol: Option<f64>,
}

impl<'a> Copp2ProblemBuilder<'a> {
    /// Create a COPP2 builder with all required fields.
    ///
    /// # Parameters
    /// - `input`: the constraint rows that define the problem domain, either
    ///   with the path instance behind them, `(&instance, &constraints)`, or
    ///   alone, `&constraints`, see
    ///   [`ProblemInput`](crate::solver::copp2_socp::ProblemInput). Torque
    ///   objectives take the dynamics from the robot of the path instance.
    /// - `idx_s_interval`: closed interval `(idx_s_start, idx_s_final)` of station ids.
    /// - `a_boundary`: endpoint state tuple `(a_start, a_final)`.
    #[inline]
    pub fn new(
        input: impl Into<ProblemInput<'a>>,
        idx_s_interval: (usize, usize),
        a_boundary: (f64, f64),
        objectives: &'a [CoppObjective<'a>],
    ) -> Self {
        let input = input.into();
        Self {
            constraints: input.constraints,
            idx_s_interval,
            a_boundary,
            objectives,
            path: input.path,
            torque: None,
            path_regularity_tol: None,
        }
    }

    /// Use the given torque coefficients for torque objectives instead of
    /// computing them from the robot dynamics.
    ///
    /// The coefficients must cover the stations of the problem. The problem
    /// borrows them.
    #[inline]
    pub fn with_torque_coefficients(mut self, coefficients: &'a TorqueCoefficients) -> Self {
        self.torque = Some(coefficients);
        self
    }

    // Number of joints known from the torque coefficients or the dynamics.
    fn dim(&self) -> Option<usize> {
        self.torque
            .map(TorqueCoefficients::dim)
            .or_else(|| self.path.and_then(PathModel::dynamics_dim))
    }

    /// Set the tolerance of the path-regularity check; `f64::INFINITY` disables it.
    #[inline]
    pub fn with_path_regularity_tol(mut self, tol: f64) -> Self {
        self.path_regularity_tol = Some(tol);
        self
    }

    /// Build a validated [`Copp2Problem`](crate::solver::copp2_socp::Copp2Problem).
    #[inline]
    pub fn build(&self) -> Result<Copp2Problem<'a>, CoppError> {
        self.validate()?;
        // Second-order torque terms live on the intervals `[s_k, s_{k+1}]`, so
        // the coefficients cover every station but the last.
        let num_intervals = self.idx_s_interval.1 - self.idx_s_interval.0;
        let torque = torque_coefficients_for(
            "Copp2ProblemBuilder",
            self.objectives,
            self.torque,
            self.path,
            self.idx_s_interval.0,
            num_intervals,
        )?;
        Ok(Copp2Problem {
            constraints: self.constraints,
            torque,
            dim: self.dim().unwrap_or(0),
            idx_s_interval: self.idx_s_interval,
            a_boundary: self.a_boundary,
            objectives: self.objectives,
        })
    }

    /// Validate builder fields and objective compatibility.
    #[inline]
    pub fn validate(&self) -> Result<(), CoppError> {
        check_s_interval_valid(
            "Copp2ProblemBuilder",
            self.idx_s_interval.0,
            self.idx_s_interval.1,
        )?;
        let Some(s_len) = self
            .idx_s_interval
            .1
            .checked_sub(self.idx_s_interval.0)
            .and_then(|d| d.checked_add(1))
        else {
            return Err(CoppError::InvalidInput(
                "Copp2ProblemBuilder".into(),
                "station index range overflow".into(),
            ));
        };
        self.constraints
            .check_s_in_bounds(self.idx_s_interval.0, s_len)?;
        check_non_negative(
            "Copp2ProblemBuilder",
            "a_start (a_boundary.0)",
            self.a_boundary.0,
        )?;
        check_non_negative(
            "Copp2ProblemBuilder",
            "a_final (a_boundary.1)",
            self.a_boundary.1,
        )?;

        validate_copp2_objectives(
            "Copp2ProblemBuilder",
            self.objectives,
            objective_dim(
                "Copp2ProblemBuilder",
                self.objectives,
                self.dim(),
                self.path,
                "problem",
            )?,
            s_len,
        )?;
        check_segment_admits_motion_topp2(
            "Copp2ProblemBuilder",
            self.constraints,
            self.path,
            self.idx_s_interval.0,
            s_len,
            self.path_regularity_tol,
        )?;
        Ok(())
    }
}

impl<'a> Copp2Problem<'a> {
    /// Convert to the TOPP2 view that shares interval and boundary fields.
    ///
    /// This is used by internal stages that only need standard TOPP2 constraints.
    pub(crate) fn as_topp2_problem(&self) -> Topp2Problem<'a> {
        Topp2Problem {
            constraints: self.constraints,
            idx_s_interval: self.idx_s_interval,
            a_boundary: self.a_boundary,
        }
    }

    // Number of joints of the torque terms; `0` when no objective uses torque
    // and the input had no dynamics.
    #[inline]
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    // Torque coefficients `(A, B, G)` of `[idx_s_start, idx_s_start + ncols)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn torque_coeff(
        &self,
        idx_s_start: usize,
        ncols: usize,
    ) -> Result<(DMatrix<f64>, DMatrix<f64>, DMatrix<f64>), CoppError> {
        self.torque
            .as_deref()
            .ok_or_else(|| problem_without_torque("Copp2Problem"))?
            .columns(idx_s_start, ncols)
    }

    // Torque on the intervals as `tau[k] = A * a[k] + B * a[k + 1] + G`, using
    // `b[k] = (a[k + 1] - a[k]) / (2 * (s[k + 1] - s[k]))`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn torque2_coeff_a(
        &self,
        start_idx_s: usize,
        ncols: usize,
    ) -> Result<(DMatrix<f64>, DMatrix<f64>, DMatrix<f64>), CoppError> {
        let s = self
            .constraints
            .s_vec(start_idx_s, start_idx_s + ncols + 1)?;
        let ds_double_down = s
            .windows(2)
            .map(|s_pair| 0.5 / (s_pair[1] - s_pair[0]))
            .collect::<Vec<f64>>();

        // tau[k] = coeff_a * a[k] + coeff_b * b[k] + coeff_g
        let (mut coeff_a, mut coeff_b, coeff_g) = self.torque_coeff(start_idx_s, ncols)?;
        // tau[k] = coeff_a * a[k] + coeff_b * (a[k+1] - a[k]) * ds_double_down + coeff_g
        for ((mut v_a, mut v_b), &scale) in coeff_a
            .column_iter_mut()
            .zip(coeff_b.column_iter_mut())
            .zip(ds_double_down.iter())
        {
            for (a, b) in v_a.iter_mut().zip(v_b.iter_mut()) {
                *a = (-*b).madd(scale, *a);
                *b *= scale;
            }
        }
        // tau[k] = coeff_a * a[k] + coeff_b * a[k+1] + coeff_g
        Ok((coeff_a, coeff_b, coeff_g))
    }

    // Torque along a profile: `tau[k] = A[k] * a[k] + B[k] * b[k] + G[k]`.
    #[cfg(any(feature = "c", feature = "cpp", feature = "python", test))]
    pub(crate) fn torque_with_ab(
        &self,
        a_profile: &[f64],
        b_profile: &[f64],
        start_idx_s: usize,
    ) -> Result<DMatrix<f64>, CoppError> {
        self.torque
            .as_deref()
            .ok_or_else(|| problem_without_torque("Copp2Problem"))?
            .torque_with_ab(a_profile, b_profile, start_idx_s)
    }
}

// Whether any objective needs torque coefficients.
pub(crate) fn objectives_need_torque(objectives: &[CoppObjective<'_>]) -> bool {
    objectives.iter().any(|objective| {
        matches!(
            objective,
            CoppObjective::ThermalEnergy(_, _) | CoppObjective::TotalVariationTorque(_, _)
        )
    })
}

// Error for torque objectives without torque coefficients: the robot of `path`
// has no dynamics, or there is no path. `built` names what the caller builds.
pub(crate) fn no_torque_source(
    caller: &str,
    path: Option<&dyn PathModel>,
    built: &str,
) -> CoppError {
    match path {
        Some(_) => robot_without_dynamics(caller, "a torque objective"),
        None => missing_torque_coefficients(caller, built),
    }
}

// Number of joints that torque objectives must match. Without torque
// objectives the value is unused.
pub(crate) fn objective_dim(
    caller: &str,
    objectives: &[CoppObjective<'_>],
    dim: Option<usize>,
    path: Option<&dyn PathModel>,
    built: &str,
) -> Result<usize, CoppError> {
    match dim {
        Some(dim) => Ok(dim),
        None if objectives_need_torque(objectives) => Err(no_torque_source(caller, path, built)),
        None => Ok(0),
    }
}

// Torque coefficients for the objectives on `[idx_s_start, idx_s_start + ncols)`:
// given ones are borrowed, then those the path keeps; otherwise the dynamics
// compute them once.
pub(crate) fn torque_coefficients_for<'a>(
    caller: &str,
    objectives: &[CoppObjective<'_>],
    given: Option<&'a TorqueCoefficients>,
    path: Option<&'a dyn PathModel>,
    idx_s_start: usize,
    ncols: usize,
) -> Result<Option<Cow<'a, TorqueCoefficients>>, CoppError> {
    if !objectives_need_torque(objectives) {
        return Ok(None);
    }
    if let Some(coefficients) = given {
        if !coefficients.covers(idx_s_start, ncols) {
            return Err(CoppError::InvalidInput(
                caller.into(),
                format!(
                    "the torque coefficients cover stations [{}, {}), not [{idx_s_start}, {})",
                    coefficients.idx_s_start(),
                    coefficients.idx_s_start() + coefficients.len(),
                    idx_s_start + ncols
                ),
            ));
        }
        return Ok(Some(Cow::Borrowed(coefficients)));
    }
    match path {
        Some(path) if path.dynamics_dim().is_some() => {
            Ok(Some(path.torque_coefficients(idx_s_start, ncols)?))
        }
        _ => Err(no_torque_source(caller, path, "problem")),
    }
}

/// Input contract shared by the second-order builders.
fn check_segment_admits_motion_topp2(
    function_name: &str,
    constraints: &Constraints,
    path: Option<&dyn PathModel>,
    idx_s_start: usize,
    s_len: usize,
    path_regularity_tol: Option<f64>,
) -> Result<(), CoppError> {
    if let Some(path) = path {
        let tol = path_regularity_tol.unwrap_or_else(|| path.path_regularity_tol());
        path.check_stations(function_name, constraints, idx_s_start, s_len)?;
        path.check_path_regularity(function_name, idx_s_start, s_len, 2, tol)?;
    }
    let mut prev_zero = false;
    for idx_s in idx_s_start..idx_s_start + s_len {
        let amax = constraints.get_amax(idx_s)?;
        if amax < 0.0 || amax.is_nan() {
            return Err(CoppError::InvalidInput(
                function_name.into(),
                format!("amax = {amax:e} at idx_s = {idx_s} must be nonnegative"),
            ));
        }
        let is_zero = amax == 0.0;
        if prev_zero && is_zero {
            return Err(CoppError::InvalidInput(
                function_name.into(),
                format!(
                    "consecutive zero parameter-speed limits amax = 0 across idx_s = {} and {idx_s} cannot be traversed: split the problem there and represent any pause as an explicit dwell",
                    idx_s - 1
                ),
            ));
        }
        prev_zero = is_zero;
    }
    Ok(())
}
