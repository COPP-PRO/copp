//! Shared Clarabel backend options for TOPP/COPP optimization solvers.
//! COPP2-SOCP, TOPP3-LP, TOPP3-SOCP, and COPP3-SOCP share these settings.
//! Design goals:
//! - Keep one stable, user-facing option model across multiple solvers;
//! - Allow advanced users to pass raw [`DefaultSettings<f64>`](clarabel::solver::DefaultSettings) when needed;
//! - Prevent duplicated console output by coordinating crate-level [`Verbosity`](crate::diag::Verbosity) and Clarabel's internal `settings.verbose`.

use crate::copp::copp3::{Topp3Profile, formulation::set_ab_stationary_topp3};
use crate::diag::{CoppError, Verbosity};
use clarabel::solver::{DefaultSettings, DefaultSolution, SolverStatus, SupportedConeT};

/// Maximum relative primal-dual objective gap used by [`ClarabelOptions::is_allow_solution`]
/// when checking an iterate with status [`SolverStatus::InsufficientProgress`].
pub(crate) const STALLED_GAP_REL: f64 = 1e-3;

/// Return the crate's default Clarabel settings.
///
/// - `verbose = cfg!(debug_assertions)` enables logging when debug assertions are enabled.
/// - `equilibrate_max_iter = 20` limits equilibration to 20 iterations.
/// - All other fields use Clarabel's defaults ([`Default::default`](std::default::Default::default)).
#[inline]
pub(crate) fn default_clarabel_settings() -> DefaultSettings<f64> {
    DefaultSettings::<f64> {
        verbose: cfg!(debug_assertions),
        equilibrate_max_iter: 20,
        ..Default::default()
    }
}

/// Shared options for Clarabel-based optimization routines.
///
/// Field semantics:
/// - [`verbosity`](Self::verbosity): crate-level diagnostics switch used by this crate's algorithms;
/// - [`clarabel_settings`](Self::clarabel_settings): low-level Clarabel solver configuration passed to [`DefaultSolver::new`](clarabel::solver::DefaultSolver).
/// - The `allow_*` switches control which solutions the solvers accept. See [`Self::is_allow_solution`].
/// - priority rule at build time: if `verbosity <= Verbosity::Summary`, builder will force `clarabel_settings.verbose = false` to avoid duplicate logs from both layers.
pub struct ClarabelOptions {
    /// Crate-level verbosity for algorithm diagnostics and summaries.
    pub(crate) verbosity: Verbosity,
    /// Raw Clarabel settings to be forwarded to solver construction.
    pub(crate) clarabel_settings: DefaultSettings<f64>,
    /// Accept [`SolverStatus::AlmostSolved`](clarabel::solver::SolverStatus::AlmostSolved)
    /// and allow [`ClarabelOptions::is_allow_solution`] to check stalled iterates for acceptance.
    pub(crate) allow_almost_solved: bool,
    /// Allow status [`SolverStatus::MaxIterations`](clarabel::solver::SolverStatus::MaxIterations).
    pub(crate) allow_max_iterations: bool,
    /// Allow status [`SolverStatus::MaxTime`](clarabel::solver::SolverStatus::MaxTime).
    pub(crate) allow_max_time: bool,
    /// Allow status [`SolverStatus::CallbackTerminated`](clarabel::solver::SolverStatus::CallbackTerminated).
    pub(crate) allow_callback_terminated: bool,
    /// Accept [`SolverStatus::InsufficientProgress`](clarabel::solver::SolverStatus::InsufficientProgress)
    /// without additional checks on the iterate.
    pub(crate) allow_insufficient_progress: bool,
}

impl ClarabelOptions {
    /// Get crate-level verbosity.
    #[inline]
    pub fn verbosity(&self) -> Verbosity {
        self.verbosity
    }

    /// Get immutable reference to raw Clarabel settings.
    #[inline]
    pub fn clarabel_settings(&self) -> &DefaultSettings<f64> {
        &self.clarabel_settings
    }

    /// Check acceptance based solely on the [`SolverStatus`](clarabel::solver::SolverStatus).
    ///
    /// This method always accepts [`SolverStatus::Solved`](clarabel::solver::SolverStatus::Solved).
    /// It accepts each status with an `allow_*` switch only when that switch is enabled.
    /// It rejects all remaining statuses.
    ///
    /// Solvers use [`Self::is_allow_solution`], which can also accept
    /// [`SolverStatus::InsufficientProgress`] after inspecting the iterate.
    #[inline]
    pub fn is_allow(&self, status: SolverStatus) -> bool {
        match status {
            SolverStatus::Solved => true,
            SolverStatus::AlmostSolved => self.allow_almost_solved,
            SolverStatus::MaxIterations => self.allow_max_iterations,
            SolverStatus::MaxTime => self.allow_max_time,
            SolverStatus::CallbackTerminated => self.allow_callback_terminated,
            SolverStatus::InsufficientProgress => self.allow_insufficient_progress,
            _ => false,
        }
    }

    /// Check whether the solvers accept a Clarabel solution.
    ///
    /// For every status except [`SolverStatus::InsufficientProgress`], this method
    /// returns the same result as [`Self::is_allow`]. For that status, enabling
    /// [`ClarabelOptionsBuilder::allow_insufficient_progress()`] accepts the solution
    /// unconditionally. Otherwise, [`ClarabelOptionsBuilder::allow_almost_solved()`]
    /// must be enabled and all of the following checks must pass.
    ///
    /// - Both objective values, both residuals, and every entry of `solution.x` are finite.
    /// - Each residual is at most `max(tol_feas, reduced_tol_feas)`.
    /// - The objective gap satisfies `|primal - dual| <= 0.001 * max(1, |primal|, |dual|)`.
    ///
    /// # Example
    /// For expert APIs, check the returned `Option` directly to see whether a profile is available.
    ///
    /// ```rust,no_run
    /// use copp::diag::CoppError;
    /// use copp::solver::copp2_socp::{
    ///     ClarabelOptionsBuilder, Copp2Problem, copp2_socp_expert,
    /// };
    ///
    /// fn inspect(problem: &Copp2Problem<'_>) -> Result<(), CoppError> {
    ///     let options = ClarabelOptionsBuilder::new()
    ///         .allow_almost_solved(true)
    ///         .build()?;
    ///
    ///     let (profile, solution) = copp2_socp_expert(problem, &options)?;
    ///
    ///     if let Some(a) = profile {
    ///         println!("accepted profile length = {}", a.len());
    ///     } else {
    ///         println!("no profile for solver status {:?}", solution.status);
    ///     }
    ///
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub fn is_allow_solution(&self, solution: &DefaultSolution<f64>) -> bool {
        match solution.status {
            SolverStatus::InsufficientProgress => {
                if self.allow_insufficient_progress {
                    return true;
                }
                if !self.allow_almost_solved {
                    return false;
                }
                if !solution.obj_val.is_finite()
                    || !solution.obj_val_dual.is_finite()
                    || !solution.r_prim.is_finite()
                    || !solution.r_dual.is_finite()
                    || solution.x.iter().any(|v| !v.is_finite())
                {
                    return false;
                }
                let feas_tol = self
                    .clarabel_settings
                    .reduced_tol_feas
                    .max(self.clarabel_settings.tol_feas);
                if solution.r_prim > feas_tol || solution.r_dual > feas_tol {
                    return false;
                }
                let scale = 1.0_f64
                    .max(solution.obj_val.abs())
                    .max(solution.obj_val_dual.abs());
                (solution.obj_val - solution.obj_val_dual).abs() <= STALLED_GAP_REL * scale
            }
            other => self.is_allow(other),
        }
    }
}

/// Builder for [`ClarabelOptions`](crate::solver::copp2_socp::ClarabelOptions).
///
/// Usage policy:
/// - Keep default path minimal for common users ([`new`](ClarabelOptionsBuilder::new));
/// - Allow expert tuning with raw Clarabel settings ([`with_clarabel_setting`](ClarabelOptionsBuilder::with_clarabel_setting));
/// - By default, the solvers accept [`SolverStatus::Solved`](clarabel::solver::SolverStatus::Solved)
///   and [`SolverStatus::AlmostSolved`](clarabel::solver::SolverStatus::AlmostSolved).
///   They also accept [`SolverStatus::InsufficientProgress`](clarabel::solver::SolverStatus::InsufficientProgress)
///   if the iterate passes the checks in [`ClarabelOptions::is_allow_solution`].
/// - Normalize output behavior in [`build`](ClarabelOptionsBuilder::build) by applying verbosity-vs-clarabel logging precedence.
pub struct ClarabelOptionsBuilder {
    /// Raw Clarabel settings that will be embedded into built options.
    pub clarabel_settings: DefaultSettings<f64>,
    /// Accept [`SolverStatus::AlmostSolved`](clarabel::solver::SolverStatus::AlmostSolved)
    /// and allow [`ClarabelOptions::is_allow_solution`] to check stalled iterates for acceptance.
    pub allow_almost_solved: bool,
    /// Whether to accept [`SolverStatus::MaxIterations`](clarabel::solver::SolverStatus::MaxIterations) as usable.
    pub allow_max_iterations: bool,
    /// Whether to accept [`SolverStatus::MaxTime`](clarabel::solver::SolverStatus::MaxTime) as usable.
    pub allow_max_time: bool,
    /// Whether to accept [`SolverStatus::CallbackTerminated`](clarabel::solver::SolverStatus::CallbackTerminated) as usable.
    pub allow_callback_terminated: bool,
    /// Accept [`SolverStatus::InsufficientProgress`](clarabel::solver::SolverStatus::InsufficientProgress)
    /// without additional checks on the iterate.
    pub allow_insufficient_progress: bool,
    /// Verbosity level for diagnostics during reachability analysis.
    pub verbosity: Verbosity,
}

impl Default for ClarabelOptionsBuilder {
    #[inline]
    fn default() -> Self {
        Self {
            verbosity: Verbosity::default(),
            clarabel_settings: default_clarabel_settings(),
            allow_almost_solved: true,
            allow_max_iterations: false,
            allow_max_time: false,
            allow_callback_terminated: false,
            allow_insufficient_progress: false,
        }
    }
}

fn invalid_clarabel_setting(msg: String) -> CoppError {
    CoppError::InvalidInput("ClarabelOptionsBuilder::build".to_owned(), msg)
}

fn validate_clarabel_settings(s: &DefaultSettings<f64>) -> Result<(), CoppError> {
    let check_nonneg_finite = |name: &str, v: f64| -> Result<(), CoppError> {
        if !v.is_finite() || v < 0.0 {
            return Err(invalid_clarabel_setting(format!(
                "Clarabel setting `{name}` must be finite and >= 0.0 (got {v})"
            )));
        }
        Ok(())
    };
    let check_unit_open_closed = |name: &str, v: f64| -> Result<(), CoppError> {
        if !v.is_finite() || v <= 0.0 || v > 1.0 {
            return Err(invalid_clarabel_setting(format!(
                "Clarabel setting `{name}` must be finite in (0.0, 1.0] (got {v})"
            )));
        }
        Ok(())
    };

    if s.time_limit.is_nan() || s.time_limit < 0.0 {
        return Err(invalid_clarabel_setting(format!(
            "Clarabel setting `time_limit` must be >= 0.0 (got {})",
            s.time_limit
        )));
    }
    check_unit_open_closed("max_step_fraction", s.max_step_fraction)?;
    check_unit_open_closed("linesearch_backtrack_step", s.linesearch_backtrack_step)?;

    for (name, val) in [
        ("tol_gap_abs", s.tol_gap_abs),
        ("tol_gap_rel", s.tol_gap_rel),
        ("tol_feas", s.tol_feas),
        ("tol_infeas_abs", s.tol_infeas_abs),
        ("tol_infeas_rel", s.tol_infeas_rel),
        ("tol_ktratio", s.tol_ktratio),
        ("reduced_tol_gap_abs", s.reduced_tol_gap_abs),
        ("reduced_tol_gap_rel", s.reduced_tol_gap_rel),
        ("reduced_tol_feas", s.reduced_tol_feas),
        ("reduced_tol_infeas_abs", s.reduced_tol_infeas_abs),
        ("reduced_tol_infeas_rel", s.reduced_tol_infeas_rel),
        ("reduced_tol_ktratio", s.reduced_tol_ktratio),
        ("min_switch_step_length", s.min_switch_step_length),
        ("min_terminate_step_length", s.min_terminate_step_length),
        ("static_regularization_constant", s.static_regularization_constant),
        ("static_regularization_proportional", s.static_regularization_proportional),
        ("dynamic_regularization_eps", s.dynamic_regularization_eps),
        ("dynamic_regularization_delta", s.dynamic_regularization_delta),
        ("iterative_refinement_reltol", s.iterative_refinement_reltol),
        ("iterative_refinement_abstol", s.iterative_refinement_abstol),
        ("iterative_refinement_stop_ratio", s.iterative_refinement_stop_ratio),
    ] {
        check_nonneg_finite(name, val)?;
    }

    if !s.equilibrate_min_scaling.is_finite() || s.equilibrate_min_scaling <= 0.0 {
        return Err(invalid_clarabel_setting(format!(
            "Clarabel setting `equilibrate_min_scaling` must be finite and > 0.0 (got {})",
            s.equilibrate_min_scaling
        )));
    }
    if !s.equilibrate_max_scaling.is_finite()
        || s.equilibrate_max_scaling < s.equilibrate_min_scaling
    {
        return Err(invalid_clarabel_setting(format!(
            "Clarabel setting `equilibrate_max_scaling` ({}) must be finite and >= `equilibrate_min_scaling` ({})",
            s.equilibrate_max_scaling, s.equilibrate_min_scaling
        )));
    }
    Ok(())
}

impl ClarabelOptionsBuilder {
    /// Create a builder with crate default Clarabel settings.
    /// Defaults:
    /// - `verbosity = Verbosity::Silent`;
    /// - `clarabel_settings = default_clarabel_settings()`, including `equilibrate_max_iter = 20`.
    /// - `allow_almost_solved = true`, all other `allow_*` switches are `false`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a builder from caller-provided Clarabel settings.
    /// This is intended for users who need direct control over Clarabel tolerances, limits, or linear-solver behavior.
    /// # Example
    /// The example below starts from raw Clarabel settings and then lets the
    /// shared builder normalize verbosity policy.
    ///
    /// ```rust
    /// use copp::diag::Verbosity;
    /// use copp::solver::copp2_socp::ClarabelOptionsBuilder;
    /// use clarabel::solver::DefaultSettings;
    ///
    /// let custom = DefaultSettings::<f64> {
    ///     tol_gap_rel: 1e-7,
    ///     max_iter: 300,
    ///     verbose: true,
    ///     ..Default::default()
    /// };
    ///
    /// let options = ClarabelOptionsBuilder::with_clarabel_setting(custom)
    ///     .verbosity(Verbosity::Summary)
    ///     .build()
    ///     .expect("valid options");
    ///
    /// assert!(options.clarabel_settings().tol_gap_rel <= 1.01e-7);
    /// ```
    #[inline]
    pub fn with_clarabel_setting(clarabel_settings: DefaultSettings<f64>) -> Self {
        Self {
            verbosity: Verbosity::default(),
            clarabel_settings,
            allow_almost_solved: true,
            allow_max_iterations: false,
            allow_max_time: false,
            allow_callback_terminated: false,
            allow_insufficient_progress: false,
        }
    }

    /// Set crate-level verbosity used by solver wrappers and algorithm diagnostics.
    #[inline]
    pub fn verbosity(mut self, verbosity: Verbosity) -> Self {
        self.verbosity = verbosity;
        self
    }

    /// Replace Clarabel settings in the builder.
    #[inline]
    pub fn clarabel_setting(mut self, clarabel_settings: DefaultSettings<f64>) -> Self {
        self.clarabel_settings = clarabel_settings;
        self
    }

    /// Allow [`SolverStatus::AlmostSolved`](clarabel::solver::SolverStatus::AlmostSolved).
    ///
    /// This option is enabled by default. It also lets [`ClarabelOptions::is_allow_solution`]
    /// accept [`SolverStatus::InsufficientProgress`](clarabel::solver::SolverStatus::InsufficientProgress)
    /// when the iterate passes the feasibility, finiteness, and objective gap checks.
    ///
    /// With all other `allow_*` switches at their defaults, setting this option to `false`
    /// limits acceptance to [`SolverStatus::Solved`](clarabel::solver::SolverStatus::Solved).
    #[inline]
    pub fn allow_almost_solved(mut self, allow: bool) -> Self {
        self.allow_almost_solved = allow;
        self
    }

    /// Allow [`SolverStatus::MaxIterations`](clarabel::solver::SolverStatus::MaxIterations).
    /// Meaning: solver stopped because iteration cap was reached.
    #[inline]
    pub fn allow_max_iterations(mut self, allow: bool) -> Self {
        self.allow_max_iterations = allow;
        self
    }

    /// Allow [`SolverStatus::MaxTime`](clarabel::solver::SolverStatus::MaxTime).
    /// Meaning: solver stopped because time budget was reached.
    #[inline]
    pub fn allow_max_time(mut self, allow: bool) -> Self {
        self.allow_max_time = allow;
        self
    }

    /// Allow [`SolverStatus::CallbackTerminated`](clarabel::solver::SolverStatus::CallbackTerminated).
    /// Meaning: solver was terminated by user callback logic.
    #[inline]
    pub fn allow_callback_terminated(mut self, allow: bool) -> Self {
        self.allow_callback_terminated = allow;
        self
    }

    /// Accept [`SolverStatus::InsufficientProgress`](clarabel::solver::SolverStatus::InsufficientProgress)
    /// without checking the iterate when set to `true`.
    ///
    /// With the default value of `false`, [`Self::allow_almost_solved()`] can still
    /// allow the solution if it passes the checks in [`ClarabelOptions::is_allow_solution`].
    #[inline]
    pub fn allow_insufficient_progress(mut self, allow: bool) -> Self {
        self.allow_insufficient_progress = allow;
        self
    }

    /// Build finalized [`ClarabelOptions`](crate::solver::copp2_socp::ClarabelOptions).
    /// Normalization rule: if `verbosity <= Verbosity::Summary`,
    /// `clarabel_settings.verbose` is forcibly set to `false`.
    /// This keeps output ownership at crate level and avoids interleaved duplicate logs.
    pub fn build(mut self) -> Result<ClarabelOptions, CoppError> {
        validate_clarabel_settings(&self.clarabel_settings)?;
        if self.verbosity <= Verbosity::Summary {
            self.clarabel_settings.verbose = false;
        }
        Ok(ClarabelOptions {
            verbosity: self.verbosity,
            clarabel_settings: self.clarabel_settings,
            allow_almost_solved: self.allow_almost_solved,
            allow_max_iterations: self.allow_max_iterations,
            allow_max_time: self.allow_max_time,
            allow_callback_terminated: self.allow_callback_terminated,
            allow_insufficient_progress: self.allow_insufficient_progress,
        })
    }
}

/// (row, col, val, b, cones) for clarabel optimization
pub(crate) type ConstraintsClarabel<'a> = (
    &'a mut Vec<usize>,               // row
    &'a mut Vec<usize>,               // col
    &'a mut Vec<f64>,                 // val
    &'a mut Vec<f64>,                 // b
    &'a mut Vec<SupportedConeT<f64>>, // cones
);

/// (row, col, val, b, cones, q_object) for clarabel optimization
pub(crate) type ObjConsClarabel<'a> = (
    &'a mut Vec<usize>,               // row
    &'a mut Vec<usize>,               // col
    &'a mut Vec<f64>,                 // val
    &'a mut Vec<f64>,                 // b
    &'a mut Vec<SupportedConeT<f64>>, // cones
    &'a mut Vec<f64>,                 // q_object
);

/// Extract a nonnegative `a` profile from Clarabel solution vector with minimal copying.
/// - `s_len` is expected to be `problem.s_len()` (`problem`: [`Topp2Problem`](crate::solver::topp2_ra::Topp2Problem) or [`Copp2Problem`](crate::solver::copp2_socp::Copp2Problem));
/// - values are copied from `solution.x[..min(s_len, solution.x.len())]`;
/// - missing tail is zero-filled;
/// - all entries are clamped to `>= 0`.
///
/// This helper only converts the solution. To apply the same acceptance policy as the
/// solvers, check [`ClarabelOptions::is_allow_solution`] before conversion.
#[inline]
pub fn clarabel_to_copp2_solution(s_len: usize, solution: &DefaultSolution<f64>) -> Vec<f64> {
    let mut a_res = vec![0.0; s_len];
    let copy_len = s_len.min(solution.x.len());
    a_res[..copy_len].copy_from_slice(&solution.x[..copy_len]);
    for v in &mut a_res {
        *v = v.max(0.0);
    }
    a_res
}

/// Fallible internal implementation of [`clarabel_to_copp3_solution`].
#[inline]
pub(crate) fn try_clarabel_to_copp3_solution(
    solution_x: &[f64],
    s: &[f64],
    num_stationary: (usize, usize),
) -> Result<Topp3Profile, CoppError> {
    assert!(
        s.len() >= 2,
        "clarabel_to_copp3_solution requires s.len() >= 2, got {}",
        s.len()
    );
    let n = s.len() - 1;
    assert!(
        num_stationary
            .0
            .checked_add(num_stationary.1)
            .is_some_and(|sum| sum <= n),
        "clarabel_to_copp3_solution stationary intervals {num_stationary:?} exceed n={n}"
    );
    assert!(
        solution_x.len() >= 2 * s.len(),
        "clarabel_to_copp3_solution expects solution_x.len() >= {}, got {}",
        2 * s.len(),
        solution_x.len()
    );
    let mut a = Vec::new();
    a.try_reserve_exact(n + 1).map_err(|_| {
        CoppError::ConstraintError(crate::diag::ConstraintError::AllocationFailed {
            message: format!("failed to allocate TOPP3 profile buffer a of length {}", n + 1),
        })
    })?;
    a.resize(n + 1, 0.0);
    let mut b = Vec::new();
    b.try_reserve_exact(n + 1).map_err(|_| {
        CoppError::ConstraintError(crate::diag::ConstraintError::AllocationFailed {
            message: format!("failed to allocate TOPP3 profile buffer b of length {}", n + 1),
        })
    })?;
    b.resize(n + 1, 0.0);
    for (dst, &src) in a[num_stationary.0..=(n - num_stationary.1)]
        .iter_mut()
        .zip(&solution_x[num_stationary.0..=(n - num_stationary.1)])
    {
        *dst = src.max(0.0);
    }
    b[num_stationary.0..=(n - num_stationary.1)]
        .copy_from_slice(&solution_x[(n + 1 + num_stationary.0)..=(2 * n + 1 - num_stationary.1)]);
    if num_stationary.0 > 0 {
        let a_start = a[num_stationary.0];
        set_ab_stationary_topp3::<true>(s, &mut a, &mut b, a_start, num_stationary.0);
    }
    if num_stationary.1 > 0 {
        let a_end = a[n - num_stationary.1];
        set_ab_stationary_topp3::<false>(s, &mut a, &mut b, a_end, num_stationary.1);
    }

    Ok(Topp3Profile::new(a, b, num_stationary))
}

/// Extract a [`Topp3Profile`](crate::solver::topp3_lp::Topp3Profile) from Clarabel decision vector for TOPP3/COPP3.
/// - `solution_x` is expected in the layout `[a[0], ..., a[n], b[0], ..., b[n], x_others]`;
/// - `s` is expected to be the path-grid slice used by the TOPP3/COPP3 optimization interval;
/// - non-stationary segments are copied directly from `solution_x`;
/// - `num_stationary` is carried into the returned profile.
///
/// This helper only converts the solution. To apply the same acceptance policy as the
/// solvers, check [`ClarabelOptions::is_allow_solution`] before conversion.
#[inline]
pub fn clarabel_to_copp3_solution(
    solution_x: &[f64],
    s: &[f64],
    num_stationary: (usize, usize),
) -> Topp3Profile {
    try_clarabel_to_copp3_solution(solution_x, s, num_stationary)
        .expect("clarabel_to_copp3_solution allocation failed")
}

/// Emit the unified outer `Verbosity::Summary` completion/error log for a
/// Clarabel-backed public entry point (`strict` vs `expert`).
#[inline]
pub(crate) fn finish_clarabel_solve<T>(
    name: &'static str,
    verboser: &impl crate::diag::Verboser,
    strict: bool,
    solve_res: Result<T, CoppError>,
    inspect: impl FnOnce(&T) -> (bool, SolverStatus, f64),
) -> Result<T, CoppError> {
    match solve_res {
        Err(err) => {
            crate::diag::log_solver_err(verboser, name, &err);
            Err(err)
        }
        Ok(info) => {
            let (accepted, status, obj_val) = inspect(&info);
            if accepted {
                let outcome = match status {
                    SolverStatus::Solved => crate::diag::SolverSummaryOutcome::Completed,
                    SolverStatus::MaxIterations
                    | SolverStatus::MaxTime
                    | SolverStatus::CallbackTerminated
                    | SolverStatus::InsufficientProgress => {
                        crate::diag::SolverSummaryOutcome::Stopped
                    }
                    _ => crate::diag::SolverSummaryOutcome::Feasible,
                };
                crate::diag::log_solver_ok(verboser, name, outcome, Some(obj_val));
                Ok(info)
            } else if strict {
                let err = CoppError::ClarabelSolverStatus(name.into(), status);
                crate::diag::log_solver_err(verboser, name, &err);
                Err(err)
            } else {
                crate::diag::log_solver_ok(
                    verboser,
                    name,
                    crate::diag::SolverSummaryOutcome::NoAcceptedSolution,
                    None,
                );
                Ok(info)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_solution(
        status: SolverStatus,
        obj_val: f64,
        obj_val_dual: f64,
    ) -> DefaultSolution<f64> {
        DefaultSolution {
            x: vec![],
            z: vec![],
            s: vec![],
            status,
            obj_val,
            obj_val_dual,
            solve_time: 0.0,
            iterations: 0,
            r_prim: 0.0,
            r_dual: 0.0,
        }
    }

    #[test]
    fn stalled_iterate_is_gated_like_almost_solved() {
        let default_opts = ClarabelOptionsBuilder::new().build().unwrap();
        let strict_opts = ClarabelOptionsBuilder::new()
            .allow_almost_solved(false)
            .build()
            .unwrap();
        let force_stalled_opts = ClarabelOptionsBuilder::new()
            .allow_almost_solved(false)
            .allow_insufficient_progress(true)
            .build()
            .unwrap();

        let small_gap = dummy_solution(SolverStatus::InsufficientProgress, 10.0, 10.0 - 1e-4);
        assert!(default_opts.is_allow_solution(&small_gap));
        assert!(!strict_opts.is_allow_solution(&small_gap));
        assert!(force_stalled_opts.is_allow_solution(&small_gap));

        let large_gap = dummy_solution(SolverStatus::InsufficientProgress, 10.0, 9.5);
        assert!(!default_opts.is_allow_solution(&large_gap));
        assert!(force_stalled_opts.is_allow_solution(&large_gap));

        let non_finite_gap = dummy_solution(SolverStatus::InsufficientProgress, f64::NAN, 10.0);
        assert!(!default_opts.is_allow_solution(&non_finite_gap));

        let mut high_r_prim = dummy_solution(SolverStatus::InsufficientProgress, 10.0, 10.0);
        high_r_prim.r_prim = 10.0;
        assert!(!default_opts.is_allow_solution(&high_r_prim));

        let mut high_r_dual = dummy_solution(SolverStatus::InsufficientProgress, 10.0, 10.0);
        high_r_dual.r_dual = 10.0;
        assert!(!default_opts.is_allow_solution(&high_r_dual));

        let mut nan_x = dummy_solution(SolverStatus::InsufficientProgress, 10.0, 10.0);
        nan_x.x = vec![0.0, f64::NAN];
        assert!(!default_opts.is_allow_solution(&nan_x));
    }

    #[test]
    fn copp3_solution_clamps_a_to_nonnegative() {
        let s = [0.0, 0.25, 0.5, 0.75, 1.0];
        let x = [
            0.0, -1e-12, 0.5, -3e-13, 0.0, // a[0..=4]
            0.0, 0.2, 0.0, -0.2, 0.0, // b[0..=4]
        ];
        let profile = clarabel_to_copp3_solution(&x, &s, (1, 1));
        assert!(
            profile.a.iter().all(|&ai| ai >= 0.0),
            "expected all a >= 0, got {:?}",
            profile.a
        );
        assert_eq!(profile.b[1], 0.0);
        assert_eq!(profile.b[3], 0.0);
    }

    #[test]
    fn clarabel_options_builder_rejects_invalid_numerical_settings() {
        let mut bad_tol = default_clarabel_settings();
        bad_tol.tol_feas = f64::INFINITY;
        assert!(matches!(
            ClarabelOptionsBuilder::with_clarabel_setting(bad_tol).build(),
            Err(CoppError::InvalidInput(..))
        ));

        let mut bad_gap = default_clarabel_settings();
        bad_gap.tol_gap_abs = f64::NAN;
        assert!(matches!(
            ClarabelOptionsBuilder::with_clarabel_setting(bad_gap).build(),
            Err(CoppError::InvalidInput(..))
        ));

        let mut bad_neg = default_clarabel_settings();
        bad_neg.tol_feas = -1.0;
        assert!(matches!(
            ClarabelOptionsBuilder::with_clarabel_setting(bad_neg).build(),
            Err(CoppError::InvalidInput(..))
        ));

        let mut inf_limit = default_clarabel_settings();
        inf_limit.time_limit = f64::INFINITY;
        assert!(ClarabelOptionsBuilder::with_clarabel_setting(inf_limit).build().is_ok());
    }
}
