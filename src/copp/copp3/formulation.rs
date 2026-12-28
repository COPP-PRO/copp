//! Problem data models and builders for TOPP3/COPP3.
//!
//! # Notation policy (math + code)
//! To help users map paper notation to API fields without ambiguity,
//! this module follows a dual notation style:
//! - mathematical definition uses KaTeX, e.g. $a_k = \dot{s}_k^2$ and $b_k = \ddot{s}_k$;
//! - discrete implementation uses code symbols, e.g. `a[k]`, `b[k]`, `s[k]`.
//!
//! # Reference
//! Wang, Y., Hu, C., Li, Y., Yu, J., Yan, J., Liang, Y., & Jin, Z. (2026).
//! Online time-optimal trajectory planning along parametric toolpaths with strict constraint
//! satisfaction and certifiable feasibility guarantee.
//! *International Journal of Machine Tools and Manufacture*, 215, 104355.
//! <https://doi.org/10.1016/j.ijmachtools.2025.104355>
//!
//! # Stationary-boundary modeling note
//! This module exposes `num_stationary_max=(start,end)` on builders as a **user input upper
//! bound** and derives effective `num_stationary` during `build_with_linearization()`.
//! For typical users, `num_stationary_max=(1,1)` is recommended.
//!
//! For stationary boundaries (`a=b=0`), using zero stationary intervals is allowed, but the
//! boundary-time model can become ill-conditioned because the regular
//! $c=\frac{\dddot{s}}{\dot{s}}$-constant formulation degenerates near zero parameter speed.
//! A short boundary neighborhood modeled by $\dddot{s}$-constant stationary intervals is the
//! practical remedy.

use crate::copp::CoppObjective;
use crate::copp::constraints::{Constraints, InputMatrix, JerkLinearization, Rows3};
use crate::copp::copp2::formulation::{
    objective_dim, objectives_need_torque, torque_coefficients_for,
};
use crate::copp::problem_input::{
    PathModel, ProblemInput, TorqueCoefficients, problem_without_torque,
};
use crate::diag::{
    ConstraintError, CoppError, NonSilentVerboser, SilentVerboser, SolverSummaryOutcome, Verboser,
    Verbosity, check_boundary_state_copp3_valid, check_s_interval_valid, log_solver_err,
    log_solver_ok, log_solver_start, without_subsolver_summary,
};
use crate::math::float::FloatMulAdd;
use itertools::izip;
use nalgebra::DMatrix;
use std::borrow::Cow;
use std::ops::Range;

pub(crate) const DEFAULT_A_LINEARIZATION_FLOOR: f64 = 1E-10;
const DEFAULT_NUM_STATIONARY_MAX: (usize, usize) = (1, 1);

/// Validated outer sequential convex programming (SCP) settings.
///
/// Build with [`ScpOptionsBuilder`]. Defaults are `max_iterations = 1`,
/// `objective_rel_tol = Some(1e-4)`, `consecutive_hits = 1`, and `amax_substitute = false`.
/// The iteration limit counts third-order solves, including the first one,
/// and excludes the optional TOPP2-RA initialization. It is independent of
/// the backend's own iteration or refinement settings.
///
/// Only consecutive successful third-order results are compared. With objective
/// values `old` and `new`, a hit means
/// `abs(new - old) <= objective_rel_tol * max(abs(old), abs(new))`.
/// A miss resets the hit count. Reaching the iteration limit or the requested
/// number of consecutive hits stops the loop. This does not certify optimality.
/// Each backend documents the fixed objective used for this comparison.
/// No additional objective evaluation is needed when the iteration limit is one
/// or the objective criterion is disabled.
///
/// When [`amax_substitute`](ScpOptions::amax_substitute) is enabled, every
/// third-order solve of the run reads the initial reference as the selected
/// first-order upper bounds. Later iterations update only the linearization.
/// The constraint rows are not modified.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScpOptions {
    pub(crate) max_iterations: usize,
    pub(crate) objective_rel_tol: Option<f64>,
    pub(crate) consecutive_hits: usize,
    pub(crate) amax_substitute: bool,
}

impl Default for ScpOptions {
    fn default() -> Self {
        Self {
            max_iterations: 1,
            objective_rel_tol: Some(1e-4),
            consecutive_hits: 1,
            amax_substitute: false,
        }
    }
}

impl ScpOptions {
    /// Return the maximum number of third-order solves, including the first.
    #[inline]
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Return the relative objective-change tolerance, or `None` if disabled.
    #[inline]
    pub fn objective_rel_tol(&self) -> Option<f64> {
        self.objective_rel_tol
    }

    /// Return the number of consecutive objective-change hits required to stop.
    #[inline]
    pub fn consecutive_hits(&self) -> usize {
        self.consecutive_hits
    }

    /// Return whether the initial reference replaces the selected first-order upper bounds.
    ///
    /// Defaults to `false`. If `true`, every third-order solve of the run reads
    /// the initial reference as the first-order upper bounds `amax` on `range`,
    /// in place of the bounds of the constraint rows. With `a_ref = None`, the
    /// reference is the TOPP2-RA seed; with `Some(a_ref)`, it is the supplied
    /// reference, and TOPP2-RA does not run. The reference is checked once,
    /// before the first third-order solve.
    ///
    /// The reference replaces the existing upper bounds instead of taking their
    /// minimum. The caller must ensure a supplied reference is suitable as an
    /// upper bound; otherwise it may loosen original speed limits or exclude
    /// desired states. The bounds outside `range` are unchanged. The
    /// replacement lasts only for the run: the constraint rows are never
    /// modified, so later solves see the original bounds.
    #[inline]
    pub fn amax_substitute(&self) -> bool {
        self.amax_substitute
    }
}

/// Builder for [`ScpOptions`].
///
/// # Examples
///
/// ```rust
/// use copp::solver::topp3_socp::ScpOptionsBuilder;
/// let options = ScpOptionsBuilder::new()
///     .max_iterations(10)
///     .objective_rel_tol(Some(1e-4))
///     .consecutive_hits(2)
///     .build()?;
/// # Ok::<(), copp::diag::CoppError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScpOptionsBuilder {
    /// Maximum third-order solve count, at least one. Defaults to `1`.
    pub max_iterations: usize,
    /// Finite nonnegative relative tolerance; `None` disables objective stopping.
    /// Defaults to `Some(1e-4)`. `Some(0.0)` requires equal objective values.
    pub objective_rel_tol: Option<f64>,
    /// Positive consecutive-hit count. Defaults to `1`.
    /// Ignored when the objective criterion is disabled.
    pub consecutive_hits: usize,
    /// Read the initial reference as the selected first-order upper bounds during the run.
    /// Defaults to `false`. See [`ScpOptions::amax_substitute`] for the replacement
    /// semantics.
    pub amax_substitute: bool,
}

impl Default for ScpOptionsBuilder {
    fn default() -> Self {
        let options = ScpOptions::default();
        Self {
            max_iterations: options.max_iterations,
            objective_rel_tol: options.objective_rel_tol,
            consecutive_hits: options.consecutive_hits,
            amax_substitute: options.amax_substitute,
        }
    }
}

impl ScpOptionsBuilder {
    /// Create a builder with the default single third-order solve.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum number of third-order solves, excluding initialization.
    #[inline]
    pub fn max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set the relative objective-change tolerance, or disable it with `None`.
    #[inline]
    pub fn objective_rel_tol(mut self, objective_rel_tol: Option<f64>) -> Self {
        self.objective_rel_tol = objective_rel_tol;
        self
    }

    /// Set the positive number of consecutive hits required to stop.
    #[inline]
    pub fn consecutive_hits(mut self, consecutive_hits: usize) -> Self {
        self.consecutive_hits = consecutive_hits;
        self
    }

    /// Enable or disable the replacement of the selected upper bounds by the initial reference.
    ///
    /// See [`ScpOptions::amax_substitute`] for its effect with supplied references.
    #[inline]
    pub fn amax_substitute(mut self, amax_substitute: bool) -> Self {
        self.amax_substitute = amax_substitute;
        self
    }

    /// Validate and build immutable SCP settings.
    ///
    /// # Errors
    ///
    /// Returns an error if either count is zero, or an enabled tolerance is
    /// negative or nonfinite. All objective criteria may be disabled.
    pub fn build(self) -> Result<ScpOptions, CoppError> {
        let caller = "ScpOptionsBuilder";
        if self.max_iterations == 0 || self.consecutive_hits == 0 {
            return Err(CoppError::InvalidInput(
                caller.into(),
                "max_iterations and consecutive_hits must be positive".into(),
            ));
        }
        if self
            .objective_rel_tol
            .is_some_and(|tol| !tol.is_finite() || tol < 0.0)
        {
            return Err(CoppError::InvalidInput(
                caller.into(),
                "objective_rel_tol must be finite and nonnegative".into(),
            ));
        }
        Ok(ScpOptions {
            max_iterations: self.max_iterations,
            objective_rel_tol: self.objective_rel_tol,
            consecutive_hits: self.consecutive_hits,
            amax_substitute: self.amax_substitute,
        })
    }
}

/// Why a successful SCP call stopped; neither reason certifies optimality.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScpStopReason {
    /// The requested number of third-order solves was completed.
    IterationLimit,
    /// The objective-change criterion reached its consecutive-hit count.
    ObjectiveTolerance,
}

/// Last successful third-order profile and outer SCP termination information.
///
/// [`ScpSolver`](crate::solver::scp::ScpSolver) returns it. When a later solve
/// or modeling step fails, the solver returns that error; it does not silently
/// return an earlier result.
#[derive(Clone, Debug, PartialEq)]
pub struct ScpResult {
    /// Last profile accepted by the selected backend.
    pub profile: Topp3Profile,
    /// Number of third-order solves performed, excluding TOPP2-RA initialization.
    pub iterations: usize,
    /// Criterion that stopped the outer iteration.
    pub stop_reason: ScpStopReason,
}

fn scp_summary<V: Verboser>(
    caller: &'static str,
    len: usize,
    verboser: V,
    solve: impl FnOnce() -> Result<ScpResult, CoppError>,
) -> Result<ScpResult, CoppError> {
    log_solver_start(&verboser, caller, len);
    let result = without_subsolver_summary(solve);
    match &result {
        Ok(_) => log_solver_ok(&verboser, caller, SolverSummaryOutcome::Completed, None),
        Err(error) => log_solver_err(&verboser, caller, error),
    }
    result
}

pub(crate) fn scp_run_summary(
    caller: &'static str,
    len: usize,
    verbosity: Verbosity,
    solve: impl FnOnce() -> Result<ScpResult, CoppError>,
) -> Result<ScpResult, CoppError> {
    match verbosity {
        Verbosity::Silent => scp_summary(caller, len, SilentVerboser, solve),
        level => scp_summary(caller, len, NonSilentVerboser::new(level), solve),
    }
}

fn check_scp_reference(
    caller: &'static str,
    reference: &[f64],
    len: usize,
) -> Result<(), CoppError> {
    if reference.len() != len {
        return Err(CoppError::InvalidInput(
            caller.into(),
            "a_ref length must match the station range".into(),
        ));
    }
    if reference.iter().any(|a| !a.is_finite() || *a < 0.0) {
        return Err(CoppError::InvalidInput(
            caller.into(),
            "a_ref values must be finite and nonnegative".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_scp_problem_input(
    constraints: &Constraints,
    range: &Range<usize>,
    a_boundary: (f64, f64),
    b_boundary: (f64, f64),
    num_stationary_max: (usize, usize),
    a_ref: Option<&[f64]>,
    a_linearization_floor: f64,
    path_regularity_tol: Option<f64>,
    caller: &'static str,
) -> Result<(), CoppError> {
    check_boundary_state_copp3_valid(a_boundary, b_boundary)?;
    if range.start >= range.end {
        return Err(CoppError::InvalidInput(
            caller.into(),
            "range must contain a nonempty station interval".into(),
        ));
    }
    let len = range.end - range.start;
    constraints.check_s_in_bounds(range.start, len)?;
    check_num_station_intervals(
        caller,
        len,
        determine_num_stationary_pair(a_boundary, b_boundary, num_stationary_max),
    )?;
    if let Some(reference) = a_ref {
        check_scp_reference(caller, reference, len)?;
    }
    if !a_linearization_floor.is_finite() || a_linearization_floor <= 0.0 {
        return Err(CoppError::InvalidInput(
            caller.into(),
            "a_linearization_floor must be positive and finite".into(),
        ));
    }
    if path_regularity_tol.is_some_and(|tol| tol.is_nan() || tol < 0.0) {
        return Err(CoppError::InvalidInput(
            caller.into(),
            "path_regularity_tol must be nonnegative".into(),
        ));
    }
    Ok(())
}

fn scp_objective(caller: &'static str, value: Option<f64>) -> Result<f64, CoppError> {
    value.filter(|value| value.is_finite()).ok_or_else(|| {
        CoppError::Infeasible(
            caller.into(),
            "The solver did not produce a finite objective value for comparison.".into(),
        )
    })
}

fn scp_objective_hit(old: f64, new: f64, tol: f64) -> bool {
    let scale = old.abs().max(new.abs());
    let change = (new - old).abs();
    if change.is_finite() {
        change <= tol * scale
    } else {
        // Opposite large finite values can overflow their subtraction.
        (new / scale - old / scale).abs() <= tol
    }
}

fn scp_check_profile(
    caller: &'static str,
    profile: &Topp3Profile,
    len: usize,
    num_stationary: (usize, usize),
) -> Result<(), CoppError> {
    if profile.a.len() != len || profile.b.len() != len || profile.num_stationary != num_stationary
    {
        return Err(CoppError::Infeasible(
            caller.into(),
            "The solver returned an incompatible profile layout.".into(),
        ));
    }
    Ok(())
}

// With `amax_substitute`, the iterations read `initial_reference` as the
// first-order bounds on its stations. The reference is borrowed, and the
// constraint rows stay unchanged.
pub(crate) fn scp_amax_override<'r>(
    constraints: &Constraints,
    options: &ScpOptions,
    initial_reference: &'r [f64],
    idx_s_start: usize,
) -> Result<Option<(usize, &'r [f64])>, CoppError> {
    if !options.amax_substitute {
        return Ok(None);
    }
    constraints.check_amax_substitute(initial_reference, idx_s_start)?;
    Ok(Some((idx_s_start, initial_reference)))
}

// The first-order bounds a problem reads: the public substitute, checked here,
// or the working copy an SCP iteration passes down.
fn resolve_amax_substitute<'r>(
    caller: &str,
    constraints: &Constraints,
    substitute: Option<&'r [f64]>,
    amax_override: Option<(usize, &'r [f64])>,
    idx_s_start: usize,
    num_stations: usize,
) -> Result<Option<(usize, &'r [f64])>, CoppError> {
    let Some(values) = substitute else {
        return Ok(amax_override);
    };
    if values.len() != num_stations {
        return Err(CoppError::InvalidInput(
            caller.into(),
            format!(
                "the amax substitute has {} values, but the problem has {num_stations} stations",
                values.len()
            ),
        ));
    }
    if let Some(k) = values.iter().position(|&v| v.is_nan() || v < 0.0) {
        return Err(CoppError::InvalidInput(
            caller.into(),
            format!("the amax substitute is NaN or negative at station {}", idx_s_start + k),
        ));
    }
    constraints.check_amax_substitute(values, idx_s_start)?;
    Ok(Some((idx_s_start, values)))
}

pub(crate) fn scp_iterations(
    initial_reference: &[f64],
    num_stationary: (usize, usize),
    options: &ScpOptions,
    caller: &'static str,
    mut solve: impl FnMut(
        &[f64],
        Option<&Topp3Profile>,
        bool,
    ) -> Result<(Topp3Profile, Option<f64>), CoppError>,
) -> Result<ScpResult, CoppError> {
    let tolerance = options
        .objective_rel_tol
        .filter(|_| options.max_iterations > 1);
    let need_objective = tolerance.is_some();
    let (mut profile, objective) = solve(initial_reference, None, need_objective)?;
    scp_check_profile(caller, &profile, initial_reference.len(), num_stationary)?;
    let mut previous_objective = if need_objective {
        scp_objective(caller, objective)?
    } else {
        0.0
    };
    let mut hits = 0usize;
    for iteration in 1..options.max_iterations {
        let (candidate, objective) = solve(&profile.a, Some(&profile), need_objective)?;
        scp_check_profile(caller, &candidate, initial_reference.len(), num_stationary)?;
        if let Some(tol) = tolerance {
            let objective = scp_objective(caller, objective)?;
            hits = if scp_objective_hit(previous_objective, objective, tol) {
                hits + 1
            } else {
                0
            };
            previous_objective = objective;
            if hits >= options.consecutive_hits {
                return Ok(ScpResult {
                    profile: candidate,
                    iterations: iteration + 1,
                    stop_reason: ScpStopReason::ObjectiveTolerance,
                });
            }
        }
        profile = candidate;
    }
    Ok(ScpResult {
        profile,
        iterations: options.max_iterations,
        stop_reason: ScpStopReason::IterationLimit,
    })
}

/// Where the third-order rows of a station take their linearization point.
///
/// The tangent of `1/sqrt(a)` lies below `1/sqrt(a)` for every positive anchor, so
/// both variants keep the linearized rows an inner approximation of the nonlinear
/// ones; they differ only in how tight that approximation is and in which `a` the
/// rows still admit.
///
/// Typical usage:
/// - Default to [`LinearizationModeTopp3::Direct`], which reproduces the historical
///   behaviour.
/// - [`LinearizationModeTopp3::GivenFeasibleAdaptive`] requires `a_linearization` to
///   be the `a` of a previously solved third-order profile and that profile's `b`
///   to be at hand; a lower-order profile discretizes `b` as
///   `(a[k+1] - a[k]) / (2 * ds[k])` rather than through
///   `a[k+1] = a[k] + (b[k] + b[k+1]) * ds[k]`, so its state cannot be used here.
/// - Given those, prefer it whenever `a` spans a wide range over the window, and
///   especially when `a` can reach the `1e-10` scale of `EPS_ZERO`. With finite,
///   distinct upper and lower jerk limits on one axis, direct linearization uses
///   the same anchor for both rows. Adding them cancels `b` and `c` and gives
///   `a[k] <= 3 * max(a_linearization[k], a_linearization_floor)`.
///   Adapting the rows separately can avoid this cap.
/// - On a profile that stays well away from zero the two agree closely, and
///   [`LinearizationModeTopp3::Direct`] is the cheaper of the two.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LinearizationModeTopp3<'a> {
    /// Linearize every row of a station at `max(a_linearization[k], a_linearization_floor)`.
    #[default]
    Direct,
    /// GivenFeasibleAdaptive(b_linearization):
    /// each row is anchored where that row is nearly active at the feasible state
    /// `(a_linearization, b_linearization)`, so a slack row is anchored high and a
    /// tight one stays near the state. Use `a_linearization` and the path
    /// acceleration `b_linearization` from the same feasible third-order profile.
    /// The two slices must have the same length.
    GivenFeasibleAdaptive(&'a [f64]),
}

/// Borrowed third-order TOPP/COPP profile parts.
///
/// This view keeps APIs lightweight for callers that already own separate
/// `a`/`b` slices while preserving the same semantic grouping as
/// [`Topp3Profile`]. The tuple layout is `(a, b, num_stationary)`.
pub type Topp3ProfileRef<'a> = (&'a [f64], &'a [f64], (usize, usize));

/// Mutable borrowed third-order TOPP/COPP profile parts.
///
/// This view is intended for in-place profile post-processing. The tuple
/// layout is `(a, b, num_stationary)`, where only the `a` and `b` slices are
/// mutable and the stationary boundary counts remain immutable metadata.
pub type Topp3ProfileMut<'a> = (&'a mut [f64], &'a mut [f64], (usize, usize));

/// Node-based third-order TOPP/COPP profile.
///
/// The three fields are tied together by convention: `a.len() == b.len()`,
/// and [`num_stationary`](Self::num_stationary) describes stationary head/tail intervals on the same
/// path grid used with those node profiles.
#[derive(Clone, Debug, PartialEq)]
pub struct Topp3Profile {
    /// Node samples of $a_k = \dot{s}_k^2$.
    pub a: Vec<f64>,
    /// Node samples of $b_k = \ddot{s}_k$.
    pub b: Vec<f64>,
    /// Stationary boundary interval counts as `(head, tail)`.
    ///
    /// `head` counts stationary intervals at the start of the grid, and
    /// `tail` counts stationary intervals at the end. These markers are used
    /// by TOPP3/COPP3 interpolation and timing reconstruction.
    pub num_stationary: (usize, usize),
}

impl Topp3Profile {
    /// Build a third-order profile from owned parts.
    #[inline]
    pub fn new(a: Vec<f64>, b: Vec<f64>, num_stationary: (usize, usize)) -> Self {
        Self {
            a,
            b,
            num_stationary,
        }
    }

    /// Borrow the profile as `(a, b, num_stationary)` parts.
    #[inline]
    pub fn as_parts(&self) -> Topp3ProfileRef<'_> {
        (&self.a, &self.b, self.num_stationary)
    }

    /// Mutably borrow the profile as `(a, b, num_stationary)` parts.
    #[inline]
    pub fn as_parts_mut(&mut self) -> Topp3ProfileMut<'_> {
        (&mut self.a, &mut self.b, self.num_stationary)
    }

    /// Consume the profile and return `(a, b, num_stationary)`.
    #[inline]
    pub fn into_parts(self) -> (Vec<f64>, Vec<f64>, (usize, usize)) {
        (self.a, self.b, self.num_stationary)
    }
}

#[inline(always)]
pub(crate) fn boundary_state_is_stationary(a: f64, b: f64) -> bool {
    a == 0.0 && b == 0.0
}

#[inline(always)]
fn determine_num_stationary_side(a: f64, b: f64, num_stationary_max: usize) -> usize {
    if boundary_state_is_stationary(a, b) {
        num_stationary_max
    } else {
        0
    }
}

#[inline(always)]
pub(crate) fn determine_num_stationary_pair(
    a_boundary: (f64, f64),
    b_boundary: (f64, f64),
    num_stationary_max: (usize, usize),
) -> (usize, usize) {
    (
        determine_num_stationary_side(a_boundary.0, b_boundary.0, num_stationary_max.0),
        determine_num_stationary_side(a_boundary.1, b_boundary.1, num_stationary_max.1),
    )
}

pub(crate) const NUM_STATIONARY_MID: usize = 1;

pub(crate) fn min_station_intervals(num_stationary: (usize, usize)) -> usize {
    num_stationary
        .0
        .max(1)
        .saturating_add(num_stationary.1.max(1))
        .saturating_add(NUM_STATIONARY_MID)
}

/// Check that the window keeps more station intervals than its two boundary blocks.
///
/// Each boundary reserves `num_stationary.max(1)` intervals, so the window of
/// `s_len` stations must satisfy
/// `s_len - 1 > num_stationary.0.max(1) + num_stationary.1.max(1)`.
fn check_num_station_intervals(
    function_name: &str,
    s_len: usize,
    num_stationary: (usize, usize),
) -> Result<(), CoppError> {
    let num_intervals = s_len.saturating_sub(1);
    let reserved = min_station_intervals(num_stationary) - 1;
    if num_intervals <= reserved {
        return Err(CoppError::InvalidInput(
            function_name.into(),
            crate::diag::copp_diag!(
                format!(
                    "The number of station intervals ({num_intervals}) must exceed {reserved} for the requested boundary conditions."
                ),
                format!(
                    "{num_intervals} station intervals must exceed \
                     num_stationary.0.max(1) + num_stationary.1.max(1) = {reserved} \
                     (num_stationary = {num_stationary:?})"
                ),
            ),
        ));
    }
    Ok(())
}

/// Check that an adaptive linearization state pairs one `b` with every `a`.
fn check_linearization_mode(
    function_name: &str,
    a_linearization: &[f64],
    linearization_mode: LinearizationModeTopp3<'_>,
) -> Result<(), CoppError> {
    match linearization_mode {
        LinearizationModeTopp3::GivenFeasibleAdaptive(b_linearization) => {
            if b_linearization.len() != a_linearization.len() {
                return Err(CoppError::InvalidInput(
                    function_name.into(),
                    format!(
                        "b_linearization.len() = {} must equal a_linearization.len() = {}",
                        b_linearization.len(),
                        a_linearization.len()
                    ),
                ));
            }
            if let Some((idx, &val)) = b_linearization
                .iter()
                .enumerate()
                .find(|(_, v)| !v.is_finite())
            {
                return Err(CoppError::InvalidInput(
                    function_name.into(),
                    format!("b_linearization[{idx}] = {val} must be finite"),
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Prepared TOPP3 problem view.
///
/// # Method identity
/// This is the **read-only runtime view** consumed by TOPP3/COPP3 solvers after
/// third-order constraints have been linearized.
///
/// # Important invariant
/// The builder computes the linearized jerk rows, and the problem owns them:
/// - `jerk_a_linear`
/// - `jerk_max_linear`
///
/// The constraint rows are borrowed read-only ([`&Constraints`](Constraints)) and never
/// modified, so several problems built from the same rows can be kept at the same time.
///
/// # Why this works
/// Original third-order inequality includes a nonlinear denominator term:
/// $$
/// \sqrt{a(s)}\left(g\_a(s) a(s) + g\_b(s) b(s) + g\_c(s) c(s) + g\_d(s)\right) \le g\_{\text{max}}(s).
/// $$
///
/// Around reference `a_linearization`, it is approximated into affine form:
/// $$
/// \left(g\_a(s) + \frac{g\_{\text{max}}(s)}{2a_{\text{lin}}^{3/2}}\right)a + g\_b(s) b + g\_c(s) c
/// \le \frac{3g\_{\text{max}}(s)}{2a_{\text{lin}}^{1/2}} - g\_d(s).
/// $$
/// In direct mode, $a_{\text{lin}}$ is `max(a_linearization[k], a_linearization_floor)`.
///
/// Third-order solvers read the affine coefficients from the problem's linearized rows;
/// [`get_jerk_linear_constraints`](Self::get_jerk_linear_constraints) returns them at one station.
pub struct Topp3Problem<'a> {
    pub(crate) constraints: &'a Constraints,
    pub(crate) linearization: Cow<'a, JerkLinearization>,
    pub(crate) amax_override: Option<(usize, &'a [f64])>,
    pub(crate) idx_s_start: usize,
    pub(crate) a_linearization: &'a [f64],
    pub(crate) a_boundary: (f64, f64),
    pub(crate) b_boundary: (f64, f64),
    /// Effective stationary intervals at (start, end), derived in [`build_with_linearization()`](Topp3ProblemBuilder::build_with_linearization) from
    /// boundary conditions and `num_stationary_max`.
    pub(crate) num_stationary: (usize, usize),
}

/// Builder for [`Topp3Problem`](crate::solver::topp3_socp::Topp3Problem), including in-build linearization.
///
/// # Linearization
/// Third-order jerk rows are stored in nonconvex form, whether
/// [`Constraints::add_limits`](crate::constraints::Constraints::add_limits)
/// builds them from jerk limits or
/// [`Constraints::with_constraint_3order`](crate::constraints::Constraints::with_constraint_3order)
/// adds them.
/// [`build_with_linearization`](Topp3ProblemBuilder::build_with_linearization)
/// evaluates an affine approximation around
/// [`a_linearization`](Topp3ProblemBuilder::a_linearization) and stores the
/// generated coefficients in the built problem. The constraint rows are only
/// read, so the builder borrows them immutably. Rebuild the problem whenever
/// the linearization profile changes.
///
/// # Example
/// The example below builds a TOPP3 problem and lets the builder linearize the third-order constraints.
///
/// ```rust
/// # fn main() -> Result<(), copp::diag::CoppError> {
/// use copp::constraints::Constraints;
/// use copp::solver::topp3_lp::Topp3ProblemBuilder;
///
/// // Five stations without constraint rows.
/// let mut constraints = Constraints::with_capacity(5)?;
/// let s = [0.0, 0.25, 0.5, 0.75, 1.0];
/// constraints.with_s(s.as_slice())?;
///
/// let a_linearization = [0.0, 0.25, 0.25, 0.25, 0.0];
/// let _problem = Topp3ProblemBuilder::new(
///     &constraints,
///     0,
///     &a_linearization,
///     (0.0, 0.0),
///     (0.0, 0.0),
/// )
/// .build_with_linearization()?;
/// # Ok(())
/// # }
/// ```
pub struct Topp3ProblemBuilder<'a> {
    /// Constraint rows read to build the linearized TOPP3 problem data.
    pub constraints: &'a Constraints,
    /// Station id at which the optimization interval starts.
    pub idx_s_start: usize,
    /// Reference profile `a[k]` used to linearize third-order constraints.
    pub a_linearization: &'a [f64],
    /// Initial and final squared parameter speeds, `a = (ds/dt)^2`.
    pub a_boundary: (f64, f64),
    /// Initial and final path accelerations, `b = d^2s/dt^2`.
    pub b_boundary: (f64, f64),
    /// User-input upper bound of stationary intervals at (start, end).
    pub num_stationary_max: (usize, usize),
    /// Denominator floor for stable evaluation of `1/sqrt(a_linearization)` near `a=0`.
    ///
    /// Effective usage in linearization is:
    /// $$
    /// \frac{1}{\sqrt{\max(a_{lin}, a_{floor})}}.
    /// $$
    /// Discrete code form:
    /// `1.0 / max(a_linearization, a_linearization_floor).sqrt()`.
    ///
    /// More details are available in the [`Topp3Problem`](crate::solver::topp3_socp::Topp3Problem) documentation.
    pub a_linearization_floor: f64,

    /// Where the third-order rows take their linearization point.
    ///
    /// Defaults to [`LinearizationModeTopp3::Direct`], which reproduces the historical
    /// behaviour exactly.
    pub linearization_mode: LinearizationModeTopp3<'a>,
    path: Option<&'a dyn PathModel>,
    amax_substitute: Option<&'a [f64]>,
    path_regularity_tol: Option<f64>,
}

impl<'a> Topp3ProblemBuilder<'a> {
    /// Create a TOPP3 builder with required fields.
    ///
    /// `input` gives the constraint rows, either with the path instance behind
    /// them, `(&instance, &constraints)`, or alone, `&constraints`, see
    /// [`ProblemInput`].
    ///
    /// Defaults:
    /// - `num_stationary_max = (1, 1)`
    /// - `a_linearization_floor = 1E-10`
    pub fn new(
        input: impl Into<ProblemInput<'a>>,
        idx_s_start: usize,
        a_linearization: &'a [f64],
        a_boundary: (f64, f64),
        b_boundary: (f64, f64),
    ) -> Self {
        let input = input.into();
        Self {
            constraints: input.constraints,
            idx_s_start,
            a_linearization,
            a_boundary,
            b_boundary,
            num_stationary_max: DEFAULT_NUM_STATIONARY_MAX,
            a_linearization_floor: DEFAULT_A_LINEARIZATION_FLOOR,
            linearization_mode: LinearizationModeTopp3::Direct,
            path: input.path,
            amax_substitute: None,
            path_regularity_tol: None,
        }
    }

    /// Create a TOPP3 builder with required fields.
    ///
    /// Defaults:
    /// - `num_stationary_max = (1, 1)`
    /// - `a_linearization_floor = 1E-10`
    pub fn with_constraint(
        constraints: &'a Constraints,
        idx_s_start: usize,
        a_linearization: &'a [f64],
        a_boundary: (f64, f64),
        b_boundary: (f64, f64),
    ) -> Self {
        Self::new(
            constraints,
            idx_s_start,
            a_linearization,
            a_boundary,
            b_boundary,
        )
    }

    /// Set symmetric stationary upper bound: `num_stationary_max=(n,n)`.
    ///
    /// See module-level **Stationary-boundary modeling note** for guidance.
    #[inline]
    pub fn with_num_stationary_max(mut self, num_stationary_max: usize) -> Self {
        self.num_stationary_max = (num_stationary_max, num_stationary_max);
        self
    }

    /// Set asymmetric stationary upper bound: `num_stationary_max=(start,end)`.
    ///
    /// See module-level **Stationary-boundary modeling note** for guidance.
    #[inline]
    pub fn with_num_stationary_max_pair(mut self, num_stationary_max: (usize, usize)) -> Self {
        self.num_stationary_max = num_stationary_max;
        self
    }

    /// Set denominator floor used in third-order linearization near `a = 0`.
    ///
    /// [`build_with_linearization`](Self::build_with_linearization) applies
    /// `1.0 / max(a_linearization[k], floor).sqrt()` when converting nonlinear
    /// jerk rows into affine rows.
    #[inline]
    pub fn with_a_linearization_floor(mut self, floor: f64) -> Self {
        self.a_linearization_floor = floor;
        self
    }

    /// Choose where the third-order rows take their linearization point.
    ///
    /// The default is [`LinearizationModeTopp3::Direct`].  The conditions
    /// [`LinearizationModeTopp3::GivenFeasibleAdaptive`] requires of
    /// [`a_linearization`](Self::a_linearization), and when it is worth selecting over the default, are
    /// listed under *Typical usage* on [`LinearizationModeTopp3`].
    #[inline]
    pub fn with_linearization_mode(
        mut self,
        linearization_mode: LinearizationModeTopp3<'a>,
    ) -> Self {
        self.linearization_mode = linearization_mode;
        self
    }

    /// Read `values` as the first-order upper bounds $a \le a_{\max}$ on the
    /// stations of the problem, in place of the bounds of the constraint rows.
    ///
    /// `values[k]` bounds station `idx_s_start + k`, with one value per station
    /// of the problem. A common choice is a TOPP2-RA profile, which tightens the
    /// linearized third-order rows. The problem keeps a reference to `values`;
    /// the constraint rows do not change.
    ///
    /// # Errors
    /// [`build_with_linearization`](Self::build_with_linearization) returns an
    /// error when `values` does not have one value per station, or a value is
    /// `NaN` or negative.
    #[inline]
    pub fn with_amax_substitute(mut self, values: &'a [f64]) -> Self {
        self.amax_substitute = Some(values);
        self
    }

    /// Set the tolerance of the path-regularity check; `f64::INFINITY` disables it.
    #[inline]
    pub fn with_path_regularity_tol(mut self, tol: f64) -> Self {
        self.path_regularity_tol = Some(tol);
        self
    }

    /// Build a TOPP3 problem and linearize third-order constraints in one step.
    ///
    /// This validates boundaries/interval/station count/floor first, then computes
    /// the linearized jerk rows, which the returned problem owns. The generated
    /// rows can be inspected with
    /// [`Topp3Problem::get_jerk_linear_constraints`](crate::solver::topp3_socp::Topp3Problem::get_jerk_linear_constraints).
    ///
    /// # Rebuilding rule
    /// If a later solver result is used as a new
    /// [`a_linearization`](Topp3ProblemBuilder::a_linearization), create a new
    /// builder and call [`build_with_linearization`](Topp3ProblemBuilder::build_with_linearization)
    /// again before solving.
    pub fn build_with_linearization(self) -> Result<Topp3Problem<'a>, CoppError> {
        const CALLER: &str = "Topp3ProblemBuilder::build_with_linearization";
        check_boundary_state_copp3_valid(self.a_boundary, self.b_boundary)?;
        if self.a_linearization.is_empty() {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                "a_linearization cannot be empty".into(),
            ));
        }
        let Some(idx_s_final) = self.idx_s_start.checked_add(self.a_linearization.len() - 1) else {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                "station index range overflow".into(),
            ));
        };
        check_s_interval_valid(CALLER, self.idx_s_start, idx_s_final)?;
        let amax_override = resolve_amax_substitute(
            CALLER,
            self.constraints,
            self.amax_substitute,
            None,
            self.idx_s_start,
            self.a_linearization.len(),
        )?;
        if !self.a_linearization_floor.is_finite() || self.a_linearization_floor <= 0.0 {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                format!(
                    "a_linearization_floor must be positive and finite, got {}",
                    self.a_linearization_floor
                ),
            ));
        }

        let num_stationary = determine_num_stationary_pair(
            self.a_boundary,
            self.b_boundary,
            self.num_stationary_max,
        );
        check_num_station_intervals(CALLER, self.a_linearization.len(), num_stationary)?;
        check_linearization_mode(CALLER, self.a_linearization, self.linearization_mode)?;
        check_segment_admits_motion_topp3(
            CALLER,
            self.constraints,
            amax_override,
            self.path,
            self.idx_s_start,
            self.a_linearization.len(),
            self.path_regularity_tol,
        )?;
        let linearization = linearize_rows(
            CALLER,
            self.constraints,
            amax_override,
            self.linearization_mode,
            self.a_linearization,
            self.idx_s_start,
            self.a_linearization_floor,
            num_stationary,
        )?;
        Ok(Topp3Problem {
            constraints: self.constraints,
            linearization: Cow::Owned(linearization),
            amax_override,
            idx_s_start: self.idx_s_start,
            a_linearization: self.a_linearization,
            a_boundary: self.a_boundary,
            b_boundary: self.b_boundary,
            num_stationary,
        })
    }
}

impl Topp3Problem<'_> {
    // The rows the third-order solvers read: the constraint rows together with
    // this problem's linearized rows and first-order working bounds.
    #[inline]
    pub(crate) fn rows(&self) -> Rows3<'_> {
        Rows3::new(self.constraints, &self.linearization, self.amax_override)
    }

    /// Get the linearized third-order row views of this problem at station `idx_s`.
    ///
    /// # Returns
    /// `(jerk_a_linear, jerk_b, jerk_c, jerk_max_linear)`, each a `valid_rows x 1`
    /// view: `jerk_b` and `jerk_c` into the constraint rows, the other two into
    /// the linearized rows of this problem.
    ///
    /// # Errors
    /// - [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if `idx_s` is outside the current station window.
    /// - [`ConstraintError::LinearJerkNotAvailable`](crate::diag::ConstraintError::LinearJerkNotAvailable) if `idx_s` is outside the stations of this problem.
    #[allow(clippy::type_complexity)]
    pub fn get_jerk_linear_constraints(
        &self,
        idx_s: usize,
    ) -> Result<
        (
            InputMatrix<'_>,
            InputMatrix<'_>,
            InputMatrix<'_>,
            InputMatrix<'_>,
        ),
        ConstraintError,
    > {
        self.rows().get_jerk_linear_constraints(idx_s)
    }
}

/// The problem of COPP3.
/// # Arguments
/// * `constraints` - The constraint rows of the problem, borrowed read-only.
/// * `torque` - Torque coefficients, present when an objective uses torque.
/// * `objectives` - Objectives for COPP3 optimization.
/// * `idx_s_start` - The starting index along the path (reached).
/// * `a_linearization` - Linearization reference profile for third-order constraints.
/// * `a_boundary` - Initial and final squared parameter speeds, `a = (ds/dt)^2`.
/// * `b_boundary` - Initial and final path accelerations, `b = d^2s/dt^2`.
/// * `num_stationary=(start,end)` - Effective stationary intervals derived in [`build_with_linearization()`](Copp3ProblemBuilder::build_with_linearization).
///
/// The problem owns its linearized third-order rows, as [`Topp3Problem`] does.
pub struct Copp3Problem<'a> {
    pub(crate) constraints: &'a Constraints,
    pub(crate) linearization: Cow<'a, JerkLinearization>,
    pub(crate) amax_override: Option<(usize, &'a [f64])>,
    pub(crate) torque: Option<Cow<'a, TorqueCoefficients>>,
    pub(crate) dim: usize,
    pub(crate) objectives: &'a [CoppObjective<'a>],
    pub(crate) idx_s_start: usize,
    pub(crate) a_linearization: &'a [f64],
    pub(crate) a_boundary: (f64, f64),
    pub(crate) b_boundary: (f64, f64),
    /// Effective stationary intervals at (start, end), derived in [`build_with_linearization()`](Copp3ProblemBuilder::build_with_linearization) from
    /// boundary conditions and `num_stationary_max`.
    pub(crate) num_stationary: (usize, usize),
}

/// Builder for [`Copp3Problem`](crate::solver::copp3_socp::Copp3Problem).
///
/// # Linearization
/// COPP3 linearizes the third-order rows as TOPP3 does.
/// [`build_with_linearization`](Copp3ProblemBuilder::build_with_linearization) converts nonconvex
/// jerk rows into affine rows around [`a_linearization`](Copp3ProblemBuilder::a_linearization) and stores those rows in
/// the built problem; the constraint rows are only read. The torque
/// coefficients of torque objectives are computed once at build from the robot
/// dynamics, or borrowed from
/// [`with_torque_coefficients`](Copp3ProblemBuilder::with_torque_coefficients).
/// Rebuild the problem whenever the linearization profile changes.
///
/// # Example
/// The example below builds a COPP3 problem with time and thermal objectives, including the required third-order linearization profile.
///
/// ```rust
/// # fn main() -> Result<(), copp::diag::CoppError> {
/// use copp::path::{Jet3, Path};
/// use copp::robot::{KinematicLimits, LimitSet, PointMass, Robot};
/// use copp::solver::copp3_socp::{Copp3ProblemBuilder, CoppObjective};
///
/// // A point mass with two coordinates: its torque is the acceleration.
/// let robot = Robot::new(2)?.with_dynamics(PointMass::new(2))?;
/// let path = Path::from_parametric(|s: Jet3| vec![s, s * s], 0.0, 1.0)?;
/// let s = [0.0, 0.25, 0.5, 0.75, 1.0];
/// let instance = robot.track(robot.config(), path, &s)?;
///
/// // Accelerations and jerks stay within -1 and 1.
/// let mut limits = LimitSet::new(&robot);
/// limits.add_kinematic(
///     robot.config(),
///     KinematicLimits::new()
///         .with_component_acceleration(1.0, -1.0)
///         .with_component_jerk(1.0, -1.0),
/// )?;
/// let constraints = instance.generate_constraints(&limits)?;
///
/// let a_linearization = [0.0, 0.25, 0.25, 0.25, 0.0];
/// let normalize = [1.0, 1.0];
/// let objectives = [
///     CoppObjective::Time(1.0),
///     CoppObjective::ThermalEnergy(0.1, &normalize),
/// ];
///
/// let mut problem = Copp3ProblemBuilder::new(
///     (&instance, &constraints),
///     &objectives,
///     0,
///     &a_linearization,
///     (0.0, 0.0),
///     (0.0, 0.0),
/// )
/// .build_with_linearization()?;
///
/// problem.set_objective(&[CoppObjective::Time(1.0)])?;
/// # Ok(())
/// # }
/// ```
pub struct Copp3ProblemBuilder<'a> {
    /// Constraint rows read to build the linearized COPP3 problem data.
    pub constraints: &'a Constraints,
    /// Objectives for COPP3 optimization.
    pub objectives: &'a [CoppObjective<'a>],
    /// The starting index along the path (reached).
    pub idx_s_start: usize,
    /// Linearization reference profile for third-order constraints.
    pub a_linearization: &'a [f64],
    /// Initial and final squared parameter speeds, `a = (ds/dt)^2`.
    pub a_boundary: (f64, f64),
    /// Initial and final path accelerations, `b = d^2s/dt^2`.
    pub b_boundary: (f64, f64),
    /// User-input upper bound of stationary intervals at (start, end).
    pub num_stationary_max: (usize, usize),
    /// Denominator floor for stable evaluation of `1/sqrt(a_linearization)` near `a=0`.
    ///
    /// Effective usage in linearization is:
    /// $$
    /// \frac{1}{\sqrt{\max(a_{lin}, a_{floor})}}.
    /// $$
    /// Discrete code form:
    /// `1.0 / max(a_linearization, a_linearization_floor).sqrt()`.
    ///
    /// See [`Topp3Problem`](crate::solver::topp3_lp::Topp3Problem) for the linearized constraint formulation.
    pub a_linearization_floor: f64,

    /// Where the third-order rows take their linearization point.
    ///
    /// Defaults to [`LinearizationModeTopp3::Direct`], which reproduces the historical
    /// behaviour exactly.
    pub linearization_mode: LinearizationModeTopp3<'a>,
    path: Option<&'a dyn PathModel>,
    torque: Option<&'a TorqueCoefficients>,
    pub(crate) amax_override: Option<(usize, &'a [f64])>,
    amax_substitute: Option<&'a [f64]>,
    path_regularity_tol: Option<f64>,
}

impl<'a> Copp3ProblemBuilder<'a> {
    /// Create a COPP3 builder with required fields.
    ///
    /// `input` gives the constraint rows, either with the path instance behind
    /// them, `(&instance, &constraints)`, or alone, `&constraints`, see
    /// [`ProblemInput`]. Torque objectives take the dynamics from the robot of
    /// the path instance.
    ///
    /// Defaults:
    /// - `num_stationary_max = (1, 1)`
    /// - `a_linearization_floor = 1E-10`
    pub fn new(
        input: impl Into<ProblemInput<'a>>,
        objectives: &'a [CoppObjective<'a>],
        idx_s_start: usize,
        a_linearization: &'a [f64],
        a_boundary: (f64, f64),
        b_boundary: (f64, f64),
    ) -> Self {
        let input = input.into();
        Self {
            constraints: input.constraints,
            objectives,
            idx_s_start,
            a_linearization,
            a_boundary,
            b_boundary,
            num_stationary_max: DEFAULT_NUM_STATIONARY_MAX,
            a_linearization_floor: DEFAULT_A_LINEARIZATION_FLOOR,
            linearization_mode: LinearizationModeTopp3::Direct,
            path: input.path,
            torque: None,
            amax_override: None,
            amax_substitute: None,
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

    /// Set symmetric stationary upper bound: `num_stationary_max=(n,n)`.
    ///
    /// See module-level **Stationary-boundary modeling note** for guidance.
    #[inline]
    pub fn with_num_stationary_max(mut self, num_stationary_max: usize) -> Self {
        self.num_stationary_max = (num_stationary_max, num_stationary_max);
        self
    }

    /// Set asymmetric stationary upper bound: `num_stationary_max=(start,end)`.
    ///
    /// See module-level **Stationary-boundary modeling note** for guidance.
    #[inline]
    pub fn with_num_stationary_max_pair(mut self, num_stationary_max: (usize, usize)) -> Self {
        self.num_stationary_max = num_stationary_max;
        self
    }

    /// Set denominator floor used in third-order linearization near `a = 0`.
    ///
    /// [`build_with_linearization`](Self::build_with_linearization) applies
    /// `1.0 / max(a_linearization[k], floor).sqrt()` when converting nonlinear
    /// jerk rows into affine rows.
    #[inline]
    pub fn with_a_linearization_floor(mut self, floor: f64) -> Self {
        self.a_linearization_floor = floor;
        self
    }

    /// Choose where the third-order rows take their linearization point.
    ///
    /// The default is [`LinearizationModeTopp3::Direct`].  The conditions
    /// [`LinearizationModeTopp3::GivenFeasibleAdaptive`] requires of
    /// [`a_linearization`](Self::a_linearization), and when it is worth selecting over the default, are
    /// listed under *Typical usage* on [`LinearizationModeTopp3`].
    #[inline]
    pub fn with_linearization_mode(
        mut self,
        linearization_mode: LinearizationModeTopp3<'a>,
    ) -> Self {
        self.linearization_mode = linearization_mode;
        self
    }

    /// Read `values` as the first-order upper bounds $a \le a_{\max}$ on the
    /// stations of the problem, in place of the bounds of the constraint rows.
    ///
    /// `values[k]` bounds station `idx_s_start + k`, with one value per station
    /// of the problem. A common choice is a TOPP2-RA profile, which tightens the
    /// linearized third-order rows. The problem keeps a reference to `values`;
    /// the constraint rows do not change.
    ///
    /// # Errors
    /// [`build_with_linearization`](Self::build_with_linearization) returns an
    /// error when `values` does not have one value per station, or a value is
    /// `NaN` or negative.
    #[inline]
    pub fn with_amax_substitute(mut self, values: &'a [f64]) -> Self {
        self.amax_substitute = Some(values);
        self
    }

    /// Set the tolerance of the path-regularity check; `f64::INFINITY` disables it.
    #[inline]
    pub fn with_path_regularity_tol(mut self, tol: f64) -> Self {
        self.path_regularity_tol = Some(tol);
        self
    }

    /// Build a validated COPP3 problem and linearize third-order constraints in one step.
    ///
    /// This validates boundaries/interval/station count/floor first, then computes
    /// the linearized jerk rows, which the returned problem owns. The generated
    /// rows can be inspected with
    /// [`Copp3Problem::get_jerk_linear_constraints`](crate::solver::copp3_socp::Copp3Problem::get_jerk_linear_constraints).
    /// Torque objectives also get their torque coefficients here.
    ///
    /// # Rebuilding rule
    /// If a later solver result is used as a new [`a_linearization`](Copp3ProblemBuilder::a_linearization), create a new
    /// builder and call [`build_with_linearization`](Copp3ProblemBuilder::build_with_linearization) again before solving.
    pub fn build_with_linearization(self) -> Result<Copp3Problem<'a>, CoppError> {
        const CALLER: &str = "Copp3ProblemBuilder::build_with_linearization";
        check_boundary_state_copp3_valid(self.a_boundary, self.b_boundary)?;
        if self.a_linearization.is_empty() {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                "a_linearization cannot be empty".into(),
            ));
        }
        let Some(idx_s_final) = self.idx_s_start.checked_add(self.a_linearization.len() - 1) else {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                "station index range overflow".into(),
            ));
        };
        check_s_interval_valid(CALLER, self.idx_s_start, idx_s_final)?;
        self.constraints
            .check_s_in_bounds(self.idx_s_start, self.a_linearization.len())?;
        let amax_override = resolve_amax_substitute(
            CALLER,
            self.constraints,
            self.amax_substitute,
            self.amax_override,
            self.idx_s_start,
            self.a_linearization.len(),
        )?;
        if !self.a_linearization_floor.is_finite() || self.a_linearization_floor <= 0.0 {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                format!(
                    "a_linearization_floor must be positive and finite, got {}",
                    self.a_linearization_floor
                ),
            ));
        }
        let dim = self.dim();
        crate::copp::objectives::validate_copp3_objectives(
            CALLER,
            self.objectives,
            objective_dim(CALLER, self.objectives, dim, self.path, "problem")?,
            self.a_linearization.len(),
        )?;

        let num_stationary = determine_num_stationary_pair(
            self.a_boundary,
            self.b_boundary,
            self.num_stationary_max,
        );
        check_num_station_intervals(CALLER, self.a_linearization.len(), num_stationary)?;
        check_linearization_mode(CALLER, self.a_linearization, self.linearization_mode)?;
        check_segment_admits_motion_topp3(
            CALLER,
            self.constraints,
            amax_override,
            self.path,
            self.idx_s_start,
            self.a_linearization.len(),
            self.path_regularity_tol,
        )?;
        let linearization = linearize_rows(
            CALLER,
            self.constraints,
            amax_override,
            self.linearization_mode,
            self.a_linearization,
            self.idx_s_start,
            self.a_linearization_floor,
            num_stationary,
        )?;
        let torque = torque_coefficients_for(
            CALLER,
            self.objectives,
            self.torque,
            self.path,
            self.idx_s_start,
            self.a_linearization.len(),
        )?;
        Ok(Copp3Problem {
            constraints: self.constraints,
            linearization: Cow::Owned(linearization),
            amax_override,
            torque,
            dim: dim.unwrap_or(0),
            objectives: self.objectives,
            idx_s_start: self.idx_s_start,
            a_linearization: self.a_linearization,
            a_boundary: self.a_boundary,
            b_boundary: self.b_boundary,
            num_stationary,
        })
    }
}

impl<'a> Copp3Problem<'a> {
    /// Replace the objectives for subsequent solves using the same linearization.
    ///
    /// # Errors
    /// Returns [`CoppError::InvalidInput`] for an empty list, incompatible dimensions,
    /// non-finite values, or negative weights or normalization factors, and for a
    /// torque objective when the problem has no torque coefficients: build it with
    /// a torque objective or with
    /// [`with_torque_coefficients`](Copp3ProblemBuilder::with_torque_coefficients).
    /// On error the problem keeps its previous objectives.
    #[inline]
    pub fn set_objective(&mut self, objectives: &'a [CoppObjective<'a>]) -> Result<(), CoppError> {
        const CALLER: &str = "Copp3Problem::set_objective";
        if self.torque.is_none() && objectives_need_torque(objectives) {
            return Err(problem_without_torque(CALLER));
        }
        crate::copp::objectives::validate_copp3_objectives(
            CALLER,
            objectives,
            self.dim,
            self.a_linearization.len(),
        )?;
        self.objectives = objectives;
        Ok(())
    }

    /// Convert to the TOPP3 view that shares interval/boundary/linearization fields.
    pub fn as_topp3_problem(&self) -> Topp3Problem<'_> {
        Topp3Problem {
            constraints: self.constraints,
            linearization: Cow::Borrowed(&self.linearization),
            amax_override: self.amax_override,
            idx_s_start: self.idx_s_start,
            a_linearization: self.a_linearization,
            a_boundary: self.a_boundary,
            b_boundary: self.b_boundary,
            num_stationary: self.num_stationary,
        }
    }

    // The rows the third-order solvers read, as for the TOPP3 view.
    #[inline]
    pub(crate) fn rows(&self) -> Rows3<'_> {
        Rows3::new(self.constraints, &self.linearization, self.amax_override)
    }

    /// Get the linearized third-order row views of this problem at station `idx_s`.
    ///
    /// See [`Topp3Problem::get_jerk_linear_constraints`] for the returned views.
    ///
    /// # Errors
    /// - [`ConstraintError::OutOfSBounds`](crate::diag::ConstraintError::OutOfSBounds) if `idx_s` is outside the current station window.
    /// - [`ConstraintError::LinearJerkNotAvailable`](crate::diag::ConstraintError::LinearJerkNotAvailable) if `idx_s` is outside the stations of this problem.
    #[allow(clippy::type_complexity)]
    pub fn get_jerk_linear_constraints(
        &self,
        idx_s: usize,
    ) -> Result<
        (
            InputMatrix<'_>,
            InputMatrix<'_>,
            InputMatrix<'_>,
            InputMatrix<'_>,
        ),
        ConstraintError,
    > {
        self.rows().get_jerk_linear_constraints(idx_s)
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
            .ok_or_else(|| problem_without_torque("Copp3Problem"))?
            .columns(idx_s_start, ncols)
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
            .ok_or_else(|| problem_without_torque("Copp3Problem"))?
            .torque_with_ab(a_profile, b_profile, start_idx_s)
    }
}

// Linearize the third-order rows of
// `[idx_s_start, idx_s_start + a_linearization.len())` for a built problem.
#[allow(clippy::too_many_arguments)]
fn linearize_rows(
    function_name: &str,
    constraints: &Constraints,
    amax_override: Option<(usize, &[f64])>,
    mode: LinearizationModeTopp3<'_>,
    a_linearization: &[f64],
    idx_s_start: usize,
    a_linearization_floor: f64,
    num_stationary: (usize, usize),
) -> Result<JerkLinearization, CoppError> {
    match mode {
        LinearizationModeTopp3::Direct => constraints.linearize_constraint_3order_with_floor(
            a_linearization,
            idx_s_start,
            a_linearization_floor,
        ),
        LinearizationModeTopp3::GivenFeasibleAdaptive(b_linearization) => constraints
            .linearize_constraint_3order_adaptive(
                amax_override,
                a_linearization,
                b_linearization,
                idx_s_start,
                a_linearization_floor,
                num_stationary,
            ),
    }
    .map_err(|e| {
        CoppError::InvalidInput(
            function_name.into(),
            crate::diag::copp_diag!(
                format!("Constraint linearization failed: {e}"),
                format!("linearize_constraint_3order failed: {e}"),
            ),
        )
    })
}

/// Input contract shared by the third-order builders.
///
/// The path must be `C^2` at working resolution (see
/// [`PathInstance::check_path_regularity`](crate::robot::PathInstance::check_path_regularity)),
/// and no interior station may demand a stop: the interval model cannot
/// represent `a = 0` inside a segment (the time through it is infinite), so a
/// stop belongs on a segment boundary.  An interior `amax = 0` typically comes
/// from a substituted second-order profile that stops there. `amax` is read
/// through `amax_override` where it covers the station.
fn check_segment_admits_motion_topp3(
    function_name: &str,
    constraints: &Constraints,
    amax_override: Option<(usize, &[f64])>,
    path: Option<&dyn PathModel>,
    idx_s_start: usize,
    s_len: usize,
    path_regularity_tol: Option<f64>,
) -> Result<(), CoppError> {
    if let Some(path) = path {
        let tol = path_regularity_tol.unwrap_or_else(|| path.path_regularity_tol());
        path.check_stations(function_name, constraints, idx_s_start, s_len)?;
        path.check_path_regularity(function_name, idx_s_start, s_len, 3, tol)?;
    }
    constraints.check_s_in_bounds(idx_s_start, s_len)?;
    for idx_s in idx_s_start..idx_s_start + s_len {
        // The whole range was checked above.
        let amax = constraints.amax_with_override_unchecked(amax_override, idx_s);
        if amax < 0.0 || amax.is_nan() {
            return Err(CoppError::InvalidInput(
                function_name.into(),
                format!("amax = {amax:e} at idx_s = {idx_s} must be nonnegative"),
            ));
        }
        if idx_s > idx_s_start && idx_s + 1 < idx_s_start + s_len && amax <= 0.0 {
            return Err(CoppError::InvalidInput(
                function_name.into(),
                format!(
                    "amax = {amax:e} at the interior station idx_s = {idx_s} demands a stop inside the segment, which the third-order interval model cannot represent: split the problem at that station (a = 0, b = 0 on both sides)"
                ),
            ));
        }
    }
    Ok(())
}

/// Get the weight of `a` in the time objective.
/// Time loss = \sum_{k=0}^n weight_a[k] / sqrt(a[k]) \approx Time
pub(crate) fn get_weight_a_topp3(s: &[f64], num_stationary: (usize, usize)) -> Vec<f64> {
    let n = s.len() - 1;
    let mut weight_a = vec![0.0; s.len()];
    if num_stationary.0 > 0 {
        weight_a[num_stationary.0] = 0.5
            * ((-6.0_f64).madd(
                s[0],
                5.0_f64.madd(s[num_stationary.0], s[num_stationary.0 + 1]),
            ));
    }
    if num_stationary.1 > 0 {
        weight_a[n - num_stationary.1] = 0.5
            * ((-5.0_f64).madd(s[n - num_stationary.1], 6.0 * s[n]) - s[n - num_stationary.1 - 1]);
    }
    weight_a
        .iter_mut()
        .skip(1)
        .zip(s.windows(3))
        .skip(num_stationary.0)
        .take(n - num_stationary.0 - num_stationary.1 - 1)
        .for_each(|(w_a, s_slice)| {
            *w_a = 0.5 * (s_slice[2] - s_slice[0]);
        });

    weight_a
}

/// Compute the grid weights for the thermal-energy objective.
/// With `n = s.len() - 1` and `(l, r) = num_stationary`, the sum of
/// `weight[k] * loss[k] / sqrt(a[k])` covers `max(1, l)..=n - max(1, r)`.
/// For each stationary end segment, the endpoint weight scales the loss
/// at the mean torque divided by the anchor's parameter speed.
pub(crate) fn get_weight_a_copp3(s: &[f64], num_stationary: (usize, usize)) -> Vec<f64> {
    let n = s.len() - 1;
    let mut weight_a = vec![0.0; s.len()];
    if num_stationary.0 > 0 {
        let s_n1 = s[num_stationary.0];
        weight_a[num_stationary.0] = 0.5 * (s[num_stationary.0 + 1] - s_n1);
        weight_a[0] = 3.0 * (s_n1 - s[0]);
    }
    if num_stationary.1 > 0 {
        let s_n2 = s[n - num_stationary.1];
        weight_a[n - num_stationary.1] = 0.5 * (s_n2 - s[n - num_stationary.1 - 1]);
        weight_a[n] = 3.0 * (s[n] - s_n2);
    }
    weight_a
        .iter_mut()
        .skip(1)
        .zip(s.windows(3))
        .skip(num_stationary.0)
        .take(n - num_stationary.0 - num_stationary.1 - 1)
        .for_each(|(w_a, s_slice)| {
            *w_a = 0.5 * (s_slice[2] - s_slice[0]);
        });

    weight_a
}

/// Get the `a` and `b` profiles for stationary intervals.
pub(crate) fn set_ab_stationary_topp3<const START: bool>(
    s: &[f64],
    a: &mut [f64],
    b: &mut [f64],
    a_stationary: f64,
    num_stationary: usize,
) {
    if num_stationary == 0 {
        return;
    }
    if START {
        let s_start = s[0];
        let ds_start = s[num_stationary] - s_start;
        *a.first_mut().unwrap() = 0.0;
        *b.first_mut().unwrap() = 0.0;
        a[num_stationary] = a_stationary;
        b[num_stationary] = a_stationary / (1.5 * ds_start);
        if num_stationary > 1 {
            for (a_k, b_k, &s_k) in izip!(a.iter_mut(), b.iter_mut(), s.iter())
                .skip(1)
                .take(num_stationary - 1)
            {
                let dsk_start = s_k - s_start;
                let mut alpha = dsk_start / ds_start;
                alpha *= alpha.cbrt();
                *a_k = a_stationary * alpha;
                *b_k = *a_k / (1.5 * dsk_start);
            }
        }
    } else {
        let &s_final = s.last().unwrap();
        let n = s.len() - 1;
        let ds_final = s[n - num_stationary] - s_final;
        *a.last_mut().unwrap() = 0.0;
        *b.last_mut().unwrap() = 0.0;
        a[a.len() - 1 - num_stationary] = a_stationary;
        b[b.len() - 1 - num_stationary] = a_stationary / (1.5 * ds_final);
        if num_stationary > 1 {
            for (a_k, b_k, &s_k) in izip!(a.iter_mut().rev(), b.iter_mut().rev(), s.iter().rev())
                .skip(1)
                .take(num_stationary - 1)
            {
                let dsk_final = s_k - s_final;
                let mut alpha = dsk_final / ds_final;
                alpha *= alpha.cbrt();
                *a_k = a_stationary * alpha;
                *b_k = *a_k / (1.5 * dsk_final);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Copp3ProblemBuilder, CoppError, CoppObjective, LinearizationModeTopp3, Topp3ProblemBuilder,
        boundary_state_is_stationary, check_linearization_mode, check_num_station_intervals,
        determine_num_stationary_pair,
    };
    use crate::copp::constraints::Constraints;
    use crate::diag::ConstraintError;

    #[test]
    fn set_objective_keeps_previous_terms_on_invalid_coefficients() -> Result<(), CoppError> {
        let grid = [0.0, 0.25, 0.5, 0.75, 1.0];
        let profile = [0.0, 0.25, 0.25, 0.25, 0.0];
        let coefficients = [-1.0, 0.0, 1.0, 0.0, -1.0];
        let initial = [CoppObjective::Time(1.0)];
        let updated = [CoppObjective::Linear(1.0, &coefficients, &coefficients)];
        let invalid = [
            CoppObjective::Linear(1.0, &[f64::NAN; 5], &coefficients),
            CoppObjective::Linear(1.0, &coefficients, &[f64::INFINITY; 5]),
            CoppObjective::Linear(1.0, &coefficients, &[f64::NEG_INFINITY; 5]),
        ];
        let mut constraints = Constraints::with_capacity(grid.len()).unwrap();
        constraints.with_s(grid.as_slice())?;
        let mut problem =
            Copp3ProblemBuilder::new(&constraints, &initial, 0, &profile, (0.0, 0.0), (0.0, 0.0))
                .build_with_linearization()?;

        problem.set_objective(&updated)?;
        assert!(std::ptr::eq(problem.objectives, updated.as_slice()));
        for term in &invalid {
            assert!(matches!(
                problem.set_objective(std::slice::from_ref(term)),
                Err(CoppError::InvalidInput(..))
            ));
            assert!(std::ptr::eq(problem.objectives, updated.as_slice()));
        }
        Ok(())
    }

    #[test]
    fn test_determine_num_stationary_pair_respects_boundary_state() {
        let pair = determine_num_stationary_pair((0.0, 0.0), (0.0, 0.0), (2, 3));
        assert_eq!(pair, (2, 3));

        let pair = determine_num_stationary_pair((1.0, 0.0), (0.0, 0.0), (2, 3));
        assert_eq!(pair, (0, 3));

        let pair = determine_num_stationary_pair((0.0, 1.0), (0.0, 1.0), (2, 3));
        assert_eq!(pair, (2, 0));

        let tiny_a = f64::from_bits(1);
        let tiny_b = f64::from_bits(2);
        let pair = determine_num_stationary_pair((tiny_a, tiny_a), (tiny_b, tiny_b), (2, 3));
        assert_eq!(pair, (0, 0));
        assert!(!boundary_state_is_stationary(tiny_a, tiny_b));
        assert!(boundary_state_is_stationary(-0.0, 0.0));
    }

    #[test]
    fn test_check_num_station_intervals_reserves_both_boundary_blocks() {
        // Each side reserves `num_stationary.max(1)` intervals.
        assert!(check_num_station_intervals("test", 4, (0, 0)).is_ok());
        assert!(check_num_station_intervals("test", 3, (0, 0)).is_err());
        assert!(check_num_station_intervals("test", 4, (1, 1)).is_ok());
        assert!(check_num_station_intervals("test", 3, (1, 1)).is_err());
        assert!(check_num_station_intervals("test", 6, (1, 3)).is_ok());
        assert!(check_num_station_intervals("test", 5, (1, 3)).is_err());
        assert!(check_num_station_intervals("test", 0, (0, 0)).is_err());
        assert!(check_num_station_intervals("test", usize::MAX, (usize::MAX, 1)).is_err());
    }

    #[test]
    fn test_check_linearization_mode_requires_one_b_per_a() {
        let a = [0.25; 5];
        let b = [0.0; 5];
        let b_short = [0.0; 4];
        assert!(check_linearization_mode("test", &a, LinearizationModeTopp3::Direct).is_ok());
        assert!(
            check_linearization_mode(
                "test",
                &a,
                LinearizationModeTopp3::GivenFeasibleAdaptive(&b)
            )
            .is_ok()
        );
        assert!(
            check_linearization_mode(
                "test",
                &a,
                LinearizationModeTopp3::GivenFeasibleAdaptive(&b_short)
            )
            .is_err()
        );
    }

    #[test]
    fn problems_own_their_linearization_while_sharing_the_rows() -> Result<(), CoppError> {
        use nalgebra::DMatrix;

        let grid = [0.0, 0.25, 0.5, 0.75, 1.0];
        let profile_1 = [0.0, 0.25, 0.25, 0.25, 0.0];
        let profile_2 = [0.0, 1.0, 1.0, 1.0, 0.0];
        let tail = [0.0, 0.25, 0.25, 0.0];
        let mut rows = Constraints::with_capacity(grid.len()).unwrap();
        rows.with_s(grid.as_slice())?;
        // One row per station: sqrt(a) * c <= 1.
        let zeros = DMatrix::zeros(1, grid.len());
        let ones = DMatrix::from_element(1, grid.len(), 1.0);
        rows.with_constraint_3order(
            &zeros.as_view(),
            &zeros.as_view(),
            &ones.as_view(),
            &zeros.as_view(),
            &ones.as_view(),
            0,
            false,
        )?;

        // Two problems on the same rows are alive at once, each with its own
        // linearization: jerk_a_linear = 0.5 / a^1.5 and
        // jerk_max_linear = 1.5 / sqrt(a), both exact for a = 0.25 and a = 1.
        let constraints = &rows;
        let first = Topp3ProblemBuilder::with_constraint(
            constraints,
            0,
            &profile_1,
            (0.0, 0.0),
            (0.0, 0.0),
        )
        .build_with_linearization()?;
        let second = Topp3ProblemBuilder::with_constraint(
            constraints,
            0,
            &profile_2,
            (0.0, 0.0),
            (0.0, 0.0),
        )
        .build_with_linearization()?;
        let (a_1, _, c_1, max_1) = first.get_jerk_linear_constraints(2)?;
        let (a_2, _, c_2, max_2) = second.get_jerk_linear_constraints(2)?;
        assert_eq!((a_1[(0, 0)], max_1[(0, 0)]), (4.0, 3.0));
        assert_eq!((a_2[(0, 0)], max_2[(0, 0)]), (0.5, 1.5));
        assert_eq!((c_1[(0, 0)], c_2[(0, 0)]), (1.0, 1.0));

        // A problem covers only its own stations.
        let later =
            Topp3ProblemBuilder::with_constraint(constraints, 1, &tail, (0.0, 0.0), (0.0, 0.0))
                .build_with_linearization()?;
        assert!(later.get_jerk_linear_constraints(1).is_ok());
        assert!(matches!(
            later.get_jerk_linear_constraints(0),
            Err(ConstraintError::LinearJerkNotAvailable {
                idx_s: 0,
                valid_range: (1, 5)
            })
        ));
        assert!(matches!(
            first.get_jerk_linear_constraints(5),
            Err(ConstraintError::OutOfSBounds { .. })
        ));
        Ok(())
    }
}
