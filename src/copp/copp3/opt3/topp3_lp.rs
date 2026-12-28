//! 3rd-order Time-Optimal Path Parameterization (TOPP3) based on linear programming (LP).
//!
//! # Method identity
//! This module implements the **optimization backend** for TOPP3-LP by transforming
//! third-order path-parameterization constraints/objective into Clarabel-compatible
//! conic form and solving with LP.
//!
//! # Discrete variables (local notation)
//! On a path grid `s[0..=n]`:
//! - `a[k]` denotes $\dot{s}_k^2$;
//! - `b[k]` denotes $\ddot{s}_k$;
//! - decision vector is organized as `x = [a[0..=n], b[0..=n]]`.
//!
//! # High-level pipeline
//! 1. Validate boundary/index contracts.
//! 2. Assemble standard TOPP3 conic constraints.
//! 3. Build sparse matrices `A`, `P`, vector `q`, and solve by Clarabel.
//! 4. Check the Clarabel solution with [`ClarabelOptions::is_allow_solution`](crate::solver::topp3_lp::ClarabelOptions::is_allow_solution)
//!    and extract a [`Topp3Profile`](crate::solver::topp3_lp::Topp3Profile) only if the solution is accepted.
//!
//! # API layering
//! - [`topp3_lp`](crate::solver::topp3_lp::topp3_lp): strict/normal API, returns only accepted [`Topp3Profile`](crate::solver::topp3_lp::Topp3Profile).
//! - [`topp3_lp_expert`](crate::solver::topp3_lp::topp3_lp_expert): expert API returning `(Option<Topp3Profile>, DefaultSolution<f64>)`.
//! - [`topp3_lp_expert_with_info`](crate::solver::topp3_lp::topp3_lp_expert_with_info): expert API plus Clarabel linear-solver
//!   metadata for wrappers that need solver-side diagnostics.

use crate::copp::copp3::Topp3Profile;
use crate::copp::copp3::formulation::{Topp3Problem, get_weight_a_topp3};
use crate::copp::copp3::opt3::ClarabelExpertInfor3rd;
use crate::copp::copp3::opt3::clarabel_constraints::{
    clarabel_standard_capacity_topp3, clarabel_standard_constraint_topp3,
};
use crate::copp::{ClarabelOptions, clarabel_to_copp3_solution};
use crate::diag::{
    CoppError, NonSilentVerboser, SilentVerboser, Verboser, Verbosity,
    check_boundary_state_copp3_valid, check_s_interval_valid, format_duration_human,
};
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSolution, DefaultSolver, IPSolver, SupportedConeT};

/// Strict TOPP3-LP API for production use.
///
/// # Purpose
/// Use this entry point to obtain [`Topp3Profile`](crate::solver::topp3_lp::Topp3Profile).
/// The function returns an error if the solution is rejected.
///
/// # Contract
/// - Uses the same acceptance policy as [`topp3_lp_expert`](crate::solver::topp3_lp::topp3_lp_expert).
/// - If [`options.is_allow_solution(&solution)`](crate::solver::topp3_lp::ClarabelOptions::is_allow_solution)
///   returns `true`, the result is `Ok(Topp3Profile { .. })`.
/// - If the solution is rejected, the result is `Err(CoppError::ClarabelSolverStatus(...))`.
///
/// # Returns
/// Returns accepted TOPP3 profile.
///
/// # Errors
/// Returns [`CoppError`](crate::diag::CoppError) if model construction or solving fails, or if the solution is rejected.
///
/// More details are provided in the documentation of [`topp3_lp_expert`](crate::solver::topp3_lp::topp3_lp_expert).
pub fn topp3_lp(
    problem: &Topp3Problem,
    options: &ClarabelOptions,
) -> Result<Topp3Profile, CoppError> {
    Ok(topp3_lp_dispatch(problem, options, true)?
        .result
        .expect("strict Clarabel dispatch guarantees accepted result"))
}

/// Expert TOPP3-LP API with full Clarabel solution exposure.
///
/// # Return contract
/// - `Ok((Some(result), solution))` means that
///   [`options.is_allow_solution(&solution)`](crate::solver::topp3_lp::ClarabelOptions::is_allow_solution)
///   returned `true`.
/// - `Ok((None, solution))` means that the solver finished but the solution was rejected.
/// - `Err(...)`: input/model/solver-construction runtime failures.
///
/// # Returns
/// Returns tuple `(Option<Topp3Profile>, DefaultSolution<f64>)` for diagnostics.
///
/// # Errors
/// Returns [`CoppError`](crate::diag::CoppError) only for real build/runtime failures.
///
/// # Contract
/// Check the returned `Option` to determine whether a profile is available.
/// For an example, see [`ClarabelOptions::is_allow_solution`](crate::solver::topp3_lp::ClarabelOptions::is_allow_solution).
///
/// # Verbosity behavior
/// Logging is layered by [`options.verbosity()`](crate::solver::topp3_lp::ClarabelOptions::verbosity):
/// - [`Silent`](Verbosity::Silent): no algorithm logs;
/// - [`Summary`](Verbosity::Summary): lifecycle milestones and elapsed time;
/// - [`Debug`](Verbosity::Debug): assembly-level counters and stage summaries;
/// - [`Trace`](Verbosity::Trace): fine-grained stage deltas and solver snapshot diagnostics.
pub fn topp3_lp_expert(
    problem: &Topp3Problem,
    options: &ClarabelOptions,
) -> Result<(Option<Topp3Profile>, DefaultSolution<f64>), CoppError> {
    let info = topp3_lp_dispatch(problem, options, false)?;
    Ok((info.result, info.solution))
}

/// Expert TOPP3-LP API with Clarabel solution and linear-solver diagnostics.
///
/// Use this variant when callers need more than
/// [`DefaultSolution`](clarabel::solver::DefaultSolution), because Clarabel stores linear-solver metadata on the
/// solver `info` object rather than inside the returned solution.
///
/// The `result` field contains a profile if [`ClarabelOptions::is_allow_solution`](crate::solver::topp3_lp::ClarabelOptions::is_allow_solution)
/// accepts the solution. Otherwise it is `None`.
pub fn topp3_lp_expert_with_info(
    problem: &Topp3Problem,
    options: &ClarabelOptions,
) -> Result<ClarabelExpertInfor3rd, CoppError> {
    topp3_lp_dispatch(problem, options, false)
}

fn topp3_lp_dispatch(
    problem: &Topp3Problem,
    options: &ClarabelOptions,
    strict: bool,
) -> Result<ClarabelExpertInfor3rd, CoppError> {
    match options.verbosity() {
        Verbosity::Silent => topp3_lp_run(problem, options, SilentVerboser, strict),
        level => topp3_lp_run(problem, options, NonSilentVerboser::new(level), strict),
    }
}

fn topp3_lp_run(
    problem: &Topp3Problem,
    options: &ClarabelOptions,
    mut verboser: impl Verboser,
    strict: bool,
) -> Result<ClarabelExpertInfor3rd, CoppError> {
    verboser.record_start_time();
    crate::diag::log_solver_start(&verboser, "topp3_lp", problem.a_linearization.len());
    let res = topp3_lp_core(problem, options, &verboser);
    crate::copp::finish_clarabel_solve("topp3_lp", &verboser, strict, res, |info| {
        (
            info.result.is_some(),
            info.solution.status,
            info.solution.obj_val,
        )
    })
}

/// Core implementation for TOPP3-LP expert flow.
///
/// # Invariants
/// - decision-variable layout is always `x = [a[0..=n], b[0..=n]]`;
/// - extracted `(a,b)` is produced only through [`clarabel_to_copp3_solution`](crate::solver::copp3_socp::clarabel_to_copp3_solution) when the solution is accepted.
fn topp3_lp_core(
    problem: &Topp3Problem,
    options: &ClarabelOptions,
    verboser: &impl Verboser,
) -> Result<ClarabelExpertInfor3rd, CoppError> {
    let idx_s_start = problem.idx_s_start;
    let a_boundary = problem.a_boundary;
    let b_boundary = problem.b_boundary;
    let num_stationary = problem.num_stationary;
    if verboser.is_enabled(Verbosity::Trace) {
        let settings = options.clarabel_settings();
        crate::diag::copp_log!(
            crate::diag::Verbosity::Trace,
            "topp3_lp: options snapshot -> allow(almost={}, max_iter={}, max_time={}, callback_term={}, insufficient_progress={}), tol_gap_rel={}, tol_feas={}, max_iter={}, verbose={}",
            options.is_allow(clarabel::solver::SolverStatus::AlmostSolved),
            options.is_allow(clarabel::solver::SolverStatus::MaxIterations),
            options.is_allow(clarabel::solver::SolverStatus::MaxTime),
            options.is_allow(clarabel::solver::SolverStatus::CallbackTerminated),
            options.is_allow(clarabel::solver::SolverStatus::InsufficientProgress),
            settings.tol_gap_rel,
            settings.tol_feas,
            settings.max_iter,
            settings.verbose
        );
    }

    // Check input validity
    check_boundary_state_copp3_valid(a_boundary, b_boundary)?;
    let n = problem.a_linearization.len() - 1;
    let idx_s_final = idx_s_start + n;
    if verboser.is_enabled(Verbosity::Debug) {
        crate::diag::copp_log!(
            crate::diag::Verbosity::Debug,
            "topp3_lp: {} <= idx_s <= {}, s_len = {}, num_stationary={:?}.",
            idx_s_start,
            idx_s_final,
            problem.a_linearization.len(),
            num_stationary,
        );
    }
    check_s_interval_valid("topp3_lp", idx_s_start, idx_s_final)?;
    // Let x = [a[0,1,...,n], b[0,1,...,n]] \in R^{2*(n+1)}.
    // Step 1. Deal with constraints
    // s=b-A*x \in cone, where A[row[i],col[i]]=val[i], A \in R^{m*(n+1)}, b \in R^m, s \in R^m
    // -s=-b+A*x
    // Step 1.1 create constraints
    let (capacity_val, capacity_b, capacity_cones) =
        clarabel_standard_capacity_topp3(problem.rows(), (idx_s_start, idx_s_final));
    if verboser.is_enabled(Verbosity::Debug) {
        crate::diag::copp_log!(
            crate::diag::Verbosity::Debug,
            "topp3_lp: capacity estimate standard(val={capacity_val}, b={capacity_b}, cone={capacity_cones}), n_var={}",
            2 * (n + 1)
        );
    }
    let mut cones = Vec::<SupportedConeT<f64>>::with_capacity(capacity_cones);
    let mut row = Vec::<usize>::with_capacity(capacity_val);
    let mut col = Vec::<usize>::with_capacity(capacity_val);
    let mut val = Vec::<f64>::with_capacity(capacity_val);
    let mut b = Vec::<f64>::with_capacity(capacity_b);
    if verboser.is_enabled(Verbosity::Trace) {
        crate::diag::copp_log!(
            crate::diag::Verbosity::Trace,
            "topp3_lp: allocated capacities row/col/val/b/cones <= {capacity_val}/{capacity_val}/{capacity_val}/{capacity_b}/{capacity_cones}",
        );
    }

    // Step 1.2 deal with standard constraints
    let s = problem.rows().s_vec(idx_s_start, idx_s_final + 1)?;
    let row_before_std = row.len();
    let col_before_std = col.len();
    let val_before_std = val.len();
    let b_before_std = b.len();
    let cones_before_std = cones.len();
    clarabel_standard_constraint_topp3(
        problem,
        &s,
        (&mut row, &mut col, &mut val, &mut b, &mut cones),
        num_stationary,
        verboser,
    )?;
    if verboser.is_enabled(Verbosity::Trace) {
        crate::diag::copp_log!(
            crate::diag::Verbosity::Trace,
            "topp3_lp: standard-constraints delta row/col/val/b/cones = +{}/+{}/+{}/+{}/+{}",
            row.len() - row_before_std,
            col.len() - col_before_std,
            val.len() - val_before_std,
            b.len() - b_before_std,
            cones.len() - cones_before_std
        );
    }

    // Step 1.3 build the constraints
    let n_var = 2 * (n + 1);
    let row_len = row.len();
    let col_len = col.len();
    let val_len = val.len();
    let b_len = b.len();
    let cones_len = cones.len();
    let a_csc = CscMatrix::new_from_triplets(b.len(), n_var, row, col, val);
    // Step 2. objective function. max: \int a(s) ds
    let p_object = CscMatrix::<f64>::zeros((n_var, n_var));
    let q_object = clarabel_q_object_topp3_lp(&s, num_stationary, n_var);
    if verboser.is_enabled(Verbosity::Trace) {
        let (q_min, q_max) = q_object
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), &v| {
                (mn.min(v), mx.max(v))
            });
        crate::diag::copp_log!(
            crate::diag::Verbosity::Trace,
            "topp3_lp: matrix built with m={}, n={}, A.nnz={}, P.nnz={}, q_range=[{}, {}]",
            b_len,
            n_var,
            a_csc.nnz(),
            p_object.nnz(),
            q_min,
            q_max
        );
    }
    if verboser.is_enabled(Verbosity::Debug) {
        crate::diag::copp_log!(
            crate::diag::Verbosity::Debug,
            "topp3_lp: ready to solve with row/col/val/b/cones = {row_len}/{col_len}/{val_len}/{b_len}/{cones_len} and n_var = {n_var}.",
        );
    }
    // Step 3. solve the LP problem
    let settings = options.clarabel_settings().clone();
    let mut solver = DefaultSolver::<f64>::new(&p_object, &q_object, &a_csc, &b, &cones, settings)
        .map_err(|e| CoppError::ClarabelSolverError("topp3_lp".into(), e))?;
    solver.solve();
    let linsolver = solver.info.linsolver.clone();
    let solution = solver.solution;
    if verboser.is_enabled(Verbosity::Debug) {
        crate::diag::copp_log!(
            crate::diag::Verbosity::Debug,
            "topp3_lp: Clarabel status = {:?}, elapsed = {}.",
            solution.status,
            format_duration_human(verboser.elapsed())
        );
    }
    if verboser.is_enabled(Verbosity::Trace) {
        let show = solution.x.len().min(3);
        crate::diag::copp_log!(
            crate::diag::Verbosity::Trace,
            "topp3_lp: solution x_len={}, head={:?}",
            solution.x.len(),
            &solution.x[0..show]
        );
    }
    let result = if options.is_allow_solution(&solution) {
        Some(clarabel_to_copp3_solution(
            &solution.x.as_slice()[0..2 * (n + 1)],
            &s,
            num_stationary,
        ))
    } else {
        None
    };
    if verboser.is_enabled(Verbosity::Trace) {
        crate::diag::copp_log!(
            crate::diag::Verbosity::Trace,
            "topp3_lp: allow(status)={}, extracted_profile={}",
            options.is_allow_solution(&solution),
            if result.is_some() {
                "Some(Topp3Profile)"
            } else {
                "None"
            }
        );
    }
    Ok(ClarabelExpertInfor3rd {
        result,
        solution,
        linsolver,
    })
}

/// Build LP objective vector for TOPP3-LP in Clarabel form.
///
/// # Definition
/// The primal objective is `max \int a(s) ds`, converted to minimization as
/// `min \int -a(s) ds`.
///
/// # Layout
/// - first block (`a`) gets negated quadrature weights;
/// - second block (`b`) is zero-padded.
#[inline(always)]
fn clarabel_q_object_topp3_lp(s: &[f64], num_stationary: (usize, usize), n_var: usize) -> Vec<f64> {
    let mut q_object = get_weight_a_topp3(s, num_stationary);
    // max \int a(s) ds <=> min \int -a(s) ds
    for q_i in &mut q_object {
        *q_i = -*q_i;
    }
    q_object.resize(n_var, 0.0);
    q_object
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::copp::ClarabelOptionsBuilder;
    use crate::copp::InterpolationMode;
    use crate::copp::copp2::stable::basic::{Topp2ProblemBuilder, s_to_t_topp2};
    use crate::copp::copp2::stable::reach_set2::ReachSet2OptionsBuilder;
    use crate::copp::copp2::stable::topp2_ra::topp2_ra;
    use crate::copp::copp3::stable::basic::{Topp3ProblemBuilder, s_to_t_topp3, t_to_s_topp3};
    use crate::path::{lissajous_path_for_test, symmetric_limits_for_test};
    use crate::robot::Robot;
    use crate::robot::test_models::config_rows;
    use std::time::Instant;

    #[test]
    fn test_topp3_lp() -> Result<(), CoppError> {
        run_test_topp3_lp_repeated(1, false)
    }

    #[test]
    #[ignore = "slow"]
    fn test_topp3_lp_robust() -> Result<(), CoppError> {
        run_test_topp3_lp_repeated(100, true)
    }

    fn run_one_topp3_lp_case(
        options_lp: &ClarabelOptions,
    ) -> Result<(f64, f64, f64, f64, f64, usize), CoppError> {
        let n: usize = 1000;
        let dim = 7;
        let mut rng = rand::rng();
        let (s, path, _, _) =
            lissajous_path_for_test(dim, n, &mut rng).expect("random range is valid");

        let robot = Robot::new(dim)?;
        let instance = robot.track(robot.config(), path, s.as_slice())?;
        let constraints = config_rows(&instance, symmetric_limits_for_test(1.0, 1.0, Some(5.0)))?;

        let topp2_problem =
            Topp2ProblemBuilder::new((&instance, &constraints), (0, n - 1), (0.0, 0.0)).build()?;
        let start = Instant::now();
        let options_ra = ReachSet2OptionsBuilder::new()
            .lp_feas_tol(1E-9)
            .a_cmp_abs_tol(1E-9)
            .a_cmp_rel_tol(1E-9)
            .build()?;
        let a_profile_ra = topp2_ra(&topp2_problem, &options_ra)?;
        let time_topp_ra = start.elapsed().as_secs_f64() * 1E3;
        let (t_motion_ra, _) = s_to_t_topp2(s.as_slice(), &a_profile_ra, 0.0)?;

        let start = Instant::now();
        // The TOPP2-RA profile is the first-order upper bound of the third-order problem.
        let topp3_problem = Topp3ProblemBuilder::new(
            (&instance, &constraints),
            0,
            &a_profile_ra,
            (0.0, 0.0),
            (0.0, 0.0),
        )
        .with_num_stationary_max(2)
        .with_amax_substitute(&a_profile_ra)
        .build_with_linearization()?;
        let profile = topp3_lp(&topp3_problem, options_lp)?;
        let time_topp3_lp = start.elapsed().as_secs_f64() * 1E3;
        let start = Instant::now();
        let (t_motion_lp, t_s) = s_to_t_topp3(s.as_slice(), profile.as_parts(), 0.0)?;
        let s_t = t_to_s_topp3(
            s.as_slice(),
            profile.as_parts(),
            &t_s,
            InterpolationMode::UniformTimeGrid(0.0, 1E-3, true),
        )?;
        let time_interpolation = start.elapsed().as_secs_f64() * 1E3;
        Ok((
            time_topp_ra,
            time_topp3_lp,
            time_interpolation,
            t_motion_ra,
            t_motion_lp,
            s_t.len(),
        ))
    }

    fn run_test_topp3_lp_repeated(n_exp: usize, flag_print_step: bool) -> Result<(), CoppError> {
        let options_lp = ClarabelOptionsBuilder::new()
            .allow_almost_solved(true)
            .build()?;

        let mut tc_sum_ra = 0.0;
        let mut tc_sum_lp = 0.0;
        let mut tf_sum_ra = 0.0;
        let mut tf_sum_lp = 0.0;
        for i_exp in 0..n_exp {
            let (
                time_topp_ra,
                time_topp3_lp,
                time_interpolation,
                t_motion_ra,
                t_motion_lp,
                s_t_len,
            ) = run_one_topp3_lp_case(&options_lp)?;

            if flag_print_step {
                crate::diag::copp_log!(
                    crate::diag::Verbosity::Summary,
                    "Exp #{}: tc_ra = {:.4} ms, tc_lp = {:.4} ms, tc_interpolation = {:.4} ms, tf_ra = {:.6}, tf_lp = {:.6}, s_t.len() = {}",
                    i_exp + 1,
                    time_topp_ra,
                    time_topp3_lp,
                    time_interpolation,
                    t_motion_ra,
                    t_motion_lp,
                    s_t_len,
                );
            }

            tc_sum_ra += time_topp_ra;
            tc_sum_lp += time_topp3_lp;
            tf_sum_ra += t_motion_ra;
            tf_sum_lp += t_motion_lp;
        }

        crate::diag::copp_log!(
            crate::diag::Verbosity::Summary,
            "Average over {} experiments: tc_ra = {:.4} ms, tc_lp = {:.4} ms, tf_ra = {:.6}, tf_lp = {:.6}",
            n_exp,
            tc_sum_ra / n_exp as f64,
            tc_sum_lp / n_exp as f64,
            tf_sum_ra / n_exp as f64,
            tf_sum_lp / n_exp as f64,
        );

        Ok(())
    }
}
