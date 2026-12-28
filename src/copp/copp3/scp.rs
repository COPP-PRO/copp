use super::formulation::{
    Copp3Problem, Copp3ProblemBuilder, DEFAULT_A_LINEARIZATION_FLOOR, LinearizationModeTopp3,
    ScpOptions, ScpResult, Topp3Problem, Topp3Profile, check_scp_problem_input,
    determine_num_stationary_pair, get_weight_a_topp3, scp_amax_override, scp_iterations,
    scp_run_summary,
};
use super::opt3::copp3_socp::{ScpCoppObjectiveCache, copp3_socp};
use super::opt3::topp3_lp::topp3_lp;
use super::opt3::topp3_socp::topp3_socp;
use crate::copp::copp2::dp2::reach_set2::ReachSet2OptionsBuilder;
use crate::copp::copp2::dp2::topp2_ra::topp2_ra;
use crate::copp::copp2::formulation::{
    Topp2ProblemBuilder, no_torque_source, objective_dim, objectives_need_torque,
};
use crate::copp::problem_input::{ProblemInput, TorqueCoefficients};
use crate::copp::{ClarabelOptions, CoppObjective};
use crate::diag::{CoppError, Verbosity};
use crate::math::float::FloatMulAdd;
use std::borrow::Cow;

const DEFAULT_OBJECTIVES: &[CoppObjective<'static>] = &[CoppObjective::Time(1.0)];

/// Boundary data for the start and end of a third-order path interval.
#[derive(Debug, Clone, Copy)]
pub struct Copp3Boundary {
    /// Squared parameter speeds at the start and end.
    pub a_boundary: (f64, f64),
    /// Parameter accelerations at the start and end.
    pub b_boundary: (f64, f64),
    /// Maximum numbers of stationary intervals at the start and end.
    pub num_stationary_max: (usize, usize),
}

/// Stateful third-order SCP solver for a complete path interval.
///
/// This is the recommended way to solve a third-order problem. Each iteration
/// linearizes the third-order constraints around the current reference profile
/// and solves the resulting problem with the chosen backend. By default,
/// [`ScpOptions`](crate::solver::topp3_socp::ScpOptions) sets `max_iterations`
/// to 1, so each call performs one third-order solve. Raise this limit to
/// allow further iterations around each new profile.
///
/// The first solve generates a TOPP2-RA seed when an initial reference
/// is absent. Pass `true` as `update_reference` to retain the successful
/// squared-speed profile.
///
/// Each solve returns its [`ScpResult`](crate::solver::topp3_socp::ScpResult):
/// the profile, the number of third-order solves, and the reason the
/// iteration stopped. [`result`](Self::result) borrows it again later.
///
/// **Torque objectives need a path instance whose robot has dynamics.**
/// [`CoppObjective::ThermalEnergy`] and [`CoppObjective::TotalVariationTorque`]
/// read the joint torques, so build the solver on
/// `(&instance, &constraints)`, and attach dynamics to the robot with
/// [`Robot::with_dynamics`](crate::robot::Robot::with_dynamics):
/// [`PointMass`](crate::robot::PointMass) for
/// $\boldsymbol{\tau} = \ddot{\boldsymbol{q}}$. Each COPP3 solve computes the
/// torque coefficients once from these dynamics. Otherwise the solver
/// returns [`CoppError::InvalidInput`]: when it is built with such an
/// objective, or when a solve names one. Time and linear objectives need no
/// robot.
///
/// To linearize around a reference of your own and solve a single step, build
/// the problem with
/// [`Topp3ProblemBuilder`](crate::solver::topp3_socp::Topp3ProblemBuilder)
/// or [`Copp3ProblemBuilder`](crate::solver::copp3_socp::Copp3ProblemBuilder)
/// instead.
pub struct ScpSolver<'a> {
    input: ProblemInput<'a>,
    objectives: &'a [CoppObjective<'a>],
    a_ref: Cow<'a, [f64]>,
    boundary: Copp3Boundary,
    idx_s_start: usize,
    result: Option<ScpResult>,
    a_linearization_floor: f64,
    path_regularity_tol: Option<f64>,
    idx_s_end: usize,
}

impl<'a> ScpSolver<'a> {
    /// Borrow the last successful profile, if a solve has succeeded.
    pub fn profile(&self) -> Option<&Topp3Profile> {
        self.result.as_ref().map(|result| &result.profile)
    }

    /// Borrow the result of the last successful solve, if a solve has succeeded:
    /// its profile, the number of third-order solves, and the reason the
    /// iteration stopped.
    pub fn result(&self) -> Option<&ScpResult> {
        self.result.as_ref()
    }

    // The reference the next solve linearizes around: empty before the first
    // solve when none was given. The solvers of the C, C++, and Python
    // bindings keep it between calls.
    #[cfg(any(feature = "c", feature = "cpp", feature = "python"))]
    pub(crate) fn a_ref(&self) -> &[f64] {
        &self.a_ref
    }


    /// Solve with TOPP3-LP and store the successful profile.
    ///
    /// The stop criterion compares the LP objective `-sum_k weight_a[k] * a[k]`,
    /// not the traversal time.
    ///
    /// # Errors
    /// Propagates solver errors.
    pub fn topp3_lp(
        &mut self,
        options: &ClarabelOptions,
        options_scp: &ScpOptions,
        update_reference: bool,
    ) -> Result<&ScpResult, CoppError> {
        let mut weights = Vec::new();
        self.run_scp(
            options_scp,
            update_reference,
            DEFAULT_OBJECTIVES,
            ("ScpSolver::topp3_lp", options.verbosity()),
            |local, _, need_objective| {
                let local = local.as_topp3_problem();
                let profile = topp3_lp(&local, options)?;
                let objective = need_objective
                    .then(|| lp_cost(&local, &profile, &mut weights))
                    .transpose()?;
                Ok((profile, objective))
            },
        )
    }

    /// Minimize time with TOPP3-SOCP and store the successful profile.
    ///
    /// # Errors
    /// Propagates solver errors.
    pub fn topp3_socp(
        &mut self,
        options: &ClarabelOptions,
        options_scp: &ScpOptions,
        update_reference: bool,
    ) -> Result<&ScpResult, CoppError> {
        let mut weights = Vec::new();
        self.run_scp(
            options_scp,
            update_reference,
            DEFAULT_OBJECTIVES,
            ("ScpSolver::topp3_socp", options.verbosity()),
            |local, _, need_objective| {
                let local = local.as_topp3_problem();
                let profile = topp3_socp(&local, options)?;
                let objective = need_objective
                    .then(|| time_cost(&local, &profile, &mut weights, 0.0))
                    .transpose()?;
                Ok((profile, objective))
            },
        )
    }

    /// Solve with COPP3-SOCP and store the successful profile.
    ///
    /// A supplied `objectives` list overrides the builder's objectives for this
    /// solve. Pass `None` to use the builder's objectives.
    ///
    /// # Errors
    /// Returns [`CoppError::InvalidInput`] when an objective reads the joint
    /// torques and the solver was built on constraints alone, or its robot has
    /// no dynamics. Propagates
    /// objective validation and solver errors.
    pub fn copp3_socp(
        &mut self,
        options: &ClarabelOptions,
        options_scp: &ScpOptions,
        update_reference: bool,
        objectives: Option<&[CoppObjective<'_>]>,
    ) -> Result<&ScpResult, CoppError> {
        let mut objective_cache = None;
        self.run_scp(
            options_scp,
            update_reference,
            objectives.unwrap_or(self.objectives),
            ("ScpSolver::copp3_socp", options.verbosity()),
            |local, _, need_objective| {
                let profile = copp3_socp(local, options)?;
                let objective = if need_objective {
                    if objective_cache.is_none() {
                        objective_cache = Some(ScpCoppObjectiveCache::new(local, &profile)?);
                    }
                    objective_cache
                        .as_mut()
                        .map(|cache| cache.evaluate(local.objectives, &profile))
                } else {
                    None
                };
                Ok((profile, objective))
            },
        )
    }


    fn run_scp(
        &mut self,
        options_scp: &ScpOptions,
        update_reference: bool,
        objectives: &[CoppObjective<'_>],
        (caller, verbosity): (&'static str, Verbosity),
        mut solve_iteration: impl FnMut(
            &Copp3Problem<'_>,
            Option<&Topp3Profile>,
            bool,
        ) -> Result<(Topp3Profile, Option<f64>), CoppError>,
    ) -> Result<&ScpResult, CoppError> {
        let start = self.idx_s_start;
        let Copp3Boundary {
            a_boundary,
            b_boundary,
            num_stationary_max,
        } = self.boundary;
        let len = self.idx_s_end - start;
        // The torque coefficients depend on the path only: compute them once
        // for every iteration of this solve, before the seed, so that a robot
        // without dynamics fails at once.
        let torque = scp_torque_coefficients(self.input, objectives, start, len, caller)?;
        if self.a_ref.is_empty() {
            let mut builder =
                Topp2ProblemBuilder::new(self.input, (start, self.idx_s_end - 1), a_boundary);
            if let Some(tol) = self.path_regularity_tol {
                builder = builder.with_path_regularity_tol(tol);
            }
            let options = ReachSet2OptionsBuilder::new().build()?;
            self.a_ref = Cow::Owned(topp2_ra(&builder.build()?, &options)?);
        }
        let stationary = determine_num_stationary_pair(a_boundary, b_boundary, num_stationary_max);
        let amax_override =
            scp_amax_override(self.input.constraints(), options_scp, &self.a_ref, start)?;
        let result = scp_run_summary(caller, len, verbosity, || {
            scp_iterations(
                &self.a_ref,
                stationary,
                options_scp,
                caller,
                |reference, previous, need_objective| {
                    let mode = previous.map_or(LinearizationModeTopp3::Direct, |profile| {
                        LinearizationModeTopp3::GivenFeasibleAdaptive(&profile.b)
                    });
                    let mut builder = Copp3ProblemBuilder::new(
                        self.input, objectives, start, reference, a_boundary, b_boundary,
                    )
                    .with_num_stationary_max_pair(num_stationary_max)
                    .with_a_linearization_floor(self.a_linearization_floor)
                    .with_linearization_mode(mode);
                    builder.amax_override = amax_override;
                    if let Some(torque) = torque.as_deref() {
                        builder = builder.with_torque_coefficients(torque);
                    }
                    if let Some(tol) = self.path_regularity_tol {
                        builder = builder.with_path_regularity_tol(tol);
                    }
                    let problem = builder.build_with_linearization()?;
                    solve_iteration(&problem, previous, need_objective)
                },
            )
        });
        let result = result?;
        if update_reference {
            if let Cow::Owned(reference) = &mut self.a_ref {
                reference.copy_from_slice(&result.profile.a);
            } else {
                let mut reference = Vec::new();
                reference
                    .try_reserve_exact(result.profile.a.len())
                    .map_err(|_| {
                        CoppError::InvalidInput(
                            caller.into(),
                            "could not allocate the updated reference".into(),
                        )
                    })?;
                reference.extend_from_slice(&result.profile.a);
                self.a_ref = Cow::Owned(reference);
            }
        }
        Ok(self.result.insert(result))
    }
}

// Torque coefficients of `[start, start + len)` for the objectives of one
// solve, from the robot of the path instance; `None` without torque objectives.
fn scp_torque_coefficients<'p>(
    input: ProblemInput<'p>,
    objectives: &[CoppObjective<'_>],
    start: usize,
    len: usize,
    caller: &str,
) -> Result<Option<Cow<'p, TorqueCoefficients>>, CoppError> {
    if !objectives_need_torque(objectives) {
        return Ok(None);
    }
    match input.path {
        Some(path) if path.dynamics_dim().is_some() => {
            path.torque_coefficients(start, len).map(Some)
        }
        path => Err(no_torque_source(caller, path, "solver")),
    }
}

/// Builder for [`ScpSolver`].
pub struct ScpSolverBuilder<'a> {
    input: ProblemInput<'a>,
    idx_s_interval: (usize, usize),
    boundary: Copp3Boundary,
    objectives: Option<&'a [CoppObjective<'a>]>,
    a_ref: Option<&'a [f64]>,
    a_linearization_floor: f64,
    path_regularity_tol: Option<f64>,
}

impl<'a> ScpSolverBuilder<'a> {
    /// Create a builder for the closed station interval `idx_s_interval`.
    ///
    /// Both endpoint indices are included. Default settings use a unit-weight
    /// time objective, a TOPP2-RA reference, a linearization floor of `1E-10`,
    /// and the path-regularity tolerance of the path instance. The initial
    /// reference is reused across solves by default.
    pub fn new(
        input: impl Into<ProblemInput<'a>>,
        idx_s_interval: (usize, usize),
        boundary: Copp3Boundary,
    ) -> Self {
        Self {
            input: input.into(),
            idx_s_interval,
            boundary,
            objectives: None,
            a_ref: None,
            a_linearization_floor: DEFAULT_A_LINEARIZATION_FLOOR,
            path_regularity_tol: None,
        }
    }

    /// Set the default objectives for COPP3 solves.
    ///
    /// **Torque objectives need a path instance whose robot has dynamics**:
    /// build the solver on `(&instance, &constraints)`, not on constraints
    /// alone, and attach dynamics to the robot, a
    /// [`PointMass`](crate::robot::PointMass) for
    /// $\boldsymbol{\tau} = \ddot{\boldsymbol{q}}$.
    ///
    /// # Errors
    /// [`build`](Self::build) returns [`CoppError::InvalidInput`] when a torque
    /// objective meets constraints alone or a robot without dynamics.
    #[inline]
    pub fn with_objectives(mut self, objectives: &'a [CoppObjective<'a>]) -> Self {
        self.objectives = Some(objectives);
        self
    }

    /// Supply one initial squared parameter speed per station.
    #[inline]
    pub fn with_a_ref(mut self, a_ref: &'a [f64]) -> Self {
        self.a_ref = Some(a_ref);
        self
    }

    /// Set the denominator floor used in third-order linearization near `a = 0`.
    #[inline]
    pub fn with_a_linearization_floor(mut self, floor: f64) -> Self {
        self.a_linearization_floor = floor;
        self
    }

    /// Set the path-regularity tolerance. Use `f64::INFINITY` to disable the check.
    #[inline]
    pub fn with_path_regularity_tol(mut self, tol: f64) -> Self {
        self.path_regularity_tol = Some(tol);
        self
    }

    /// Validate the initial settings and construct the solver.
    ///
    /// # Errors
    /// Returns an error for invalid settings.
    pub fn build(self) -> Result<ScpSolver<'a>, CoppError> {
        let caller = "ScpSolverBuilder::build";
        let (start, last) = self.idx_s_interval;
        let end = last.checked_add(1).ok_or_else(|| {
            CoppError::InvalidInput(caller.into(), "station range overflow".into())
        })?;
        let range = start..end;
        let Copp3Boundary {
            a_boundary,
            b_boundary,
            num_stationary_max,
        } = self.boundary;
        check_scp_problem_input(
            self.input.constraints(),
            &range,
            a_boundary,
            b_boundary,
            num_stationary_max,
            self.a_ref,
            self.a_linearization_floor,
            self.path_regularity_tol,
            caller,
        )?;
        let objectives = self.objectives.unwrap_or(DEFAULT_OBJECTIVES);
        let path = self.input.path;
        crate::copp::objectives::validate_copp3_objectives(
            caller,
            objectives,
            objective_dim(
                caller,
                objectives,
                path.and_then(|path| path.dynamics_dim()),
                path,
                "solver",
            )?,
            range.len(),
        )?;
        Ok(ScpSolver {
            input: self.input,
            objectives,
            a_ref: Cow::Borrowed(self.a_ref.unwrap_or(&[])),
            boundary: self.boundary,
            idx_s_start: start,
            result: None,
            a_linearization_floor: self.a_linearization_floor,
            path_regularity_tol: self.path_regularity_tol,
            idx_s_end: end,
        })
    }
}

fn time_cost(
    problem: &Topp3Problem<'_>,
    profile: &Topp3Profile,
    weights: &mut Vec<f64>,
    speed_floor: f64,
) -> Result<f64, CoppError> {
    if weights.is_empty() {
        let start = problem.idx_s_start;
        let end = start + profile.a.len();
        let s = problem.constraints.s_vec(start, end)?;
        *weights = get_weight_a_topp3(&s, profile.num_stationary);
    }
    let start = profile.num_stationary.0.max(1);
    let end = profile.a.len() - profile.num_stationary.1.max(1);
    Ok(weights[start..end]
        .iter()
        .zip(&profile.a[start..end])
        .fold(0.0, |cost, (&weight, &a)| {
            weight.madd(1.0 / a.sqrt().max(speed_floor), cost)
        }))
}

fn lp_cost(
    problem: &Topp3Problem<'_>,
    profile: &Topp3Profile,
    weights: &mut Vec<f64>,
) -> Result<f64, CoppError> {
    if weights.is_empty() {
        let start = problem.idx_s_start;
        let end = start + profile.a.len();
        let s = problem.constraints.s_vec(start, end)?;
        *weights = get_weight_a_topp3(&s, profile.num_stationary);
    }
    Ok(weights
        .iter()
        .zip(&profile.a)
        .fold(0.0, |cost, (&weight, &a)| (-weight).madd(a, cost)))
}

