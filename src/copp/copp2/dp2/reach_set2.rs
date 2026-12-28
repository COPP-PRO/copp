//! Reachable-set construction for second-order path parameterization.
//!
//! # Method identity
//! This module implements the reachable-set stage via **Reachability Analysis (RA)** in
//! a **Dynamic Programming (DP)** compatible form, which can be used by:
//! - **Time-Optimal Path Parameterization (TOPP2)**,
//! - **Convex-Objective Path Parameterization (COPP2)**.
//!
//! # Discrete variables (local notation)
//! On a path grid `s[0..=n]`:
//! - `a[k]` denotes $\dot{s}_k^2$ (nonnegative scalar state);
//! - reachable interval at station `k` is `[a_min[k], a_max[k]]`.
//!
//! # High-level pipeline
//! 1. Validate boundary feasibility at both interval ends.
//! 2. Backward pass from terminal boundary to construct feasible intervals.
//! 3. Optional forward clipping (when bidirectional mode is enabled) to enforce start boundary.
//! 4. Return interval arrays [`a_min`](ReachSet2::a_min) / [`a_max`](ReachSet2::a_max) for downstream solvers.

use crate::copp::constraints::{check_matrix_family_budget, try_alloc_vec_elem};
use crate::copp::copp2::formulation::Topp2Problem;
use crate::copp::{ApproxOrdering, approx_order};
use crate::diag::{
    CoppError, NonSilentVerboser, SilentVerboser, SolverSummaryOutcome, Verboser, Verbosity,
    check_abs_rel_tol, check_strictly_positive, log_solver_err, log_solver_ok, log_solver_start,
};
use crate::math::float::FloatMulAdd;
use crate::math::numerical::{
    EPS_ZERO, LP_BOUND, Lp2dNoWarmStart, Lp2dWarmStart, LpToleranceOptions, lp_1d,
    lp_2d_incre_max_y, normalize_lp2d,
};

/// Reachable intervals of $a(s)=\dot{s}^2$ for TOPP2/COPP2.
/// For each point `s[k]`, the reachable set is `a_min[k] <= a[k] <= a_max[k]`.
pub struct ReachSet2 {
    /// Upper reachable bound `a_max[k]` at each station.
    pub a_max: Vec<f64>,
    /// Lower reachable bound `a_min[k]` at each station.
    pub a_min: Vec<f64>,
}

// Buffers for up to `max_nodes` stations; a solve uses only the leading entries.
pub(crate) struct ReachSet2Workspace {
    pub(crate) a_max: Vec<f64>,
    pub(crate) a_min: Vec<f64>,
    pub(crate) rows: Vec<(f64, f64, f64)>,
}

impl ReachSet2Workspace {
    pub(crate) fn try_new(max_nodes: usize, acc_rows: usize) -> Result<Self, CoppError> {
        let caller = "reach_set2";
        check_matrix_family_budget(2, max_nodes, 1, std::mem::size_of::<f64>(), caller)?;
        let row_capacity = acc_rows
            .checked_mul(2)
            .and_then(|rows| rows.checked_add(3))
            .ok_or_else(|| {
                CoppError::InvalidInput(caller.into(), "constraint row capacity overflow".into())
            })?;
        check_matrix_family_budget(
            1,
            row_capacity,
            1,
            std::mem::size_of::<(f64, f64, f64)>(),
            caller,
        )?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(row_capacity).map_err(|_| {
            CoppError::InvalidInput(
                caller.into(),
                "failed to reserve solver workspace memory".into(),
            )
        })?;
        Ok(Self {
            a_max: try_alloc_vec_elem(max_nodes, f64::INFINITY, caller)?,
            a_min: try_alloc_vec_elem(max_nodes, 0.0, caller)?,
            rows,
        })
    }
}

/// Compute backward-only reachable intervals of $a(s)=\dot{s}^2$ using Reachability Analysis.
///
/// Performs a single backward pass from the terminal boundary; the start boundary
/// is **not** enforced.  Use this when only the terminal state is constrained, or
/// as an intermediate step before bidirectional analysis.
///
/// # Returns
/// [`ReachSet2`](crate::solver::reach_set2::ReachSet2) with `a_min[k] <= a[k] <= a_max[k]` for every station.
///
/// # Errors
/// Returns [`CoppError`](crate::diag::CoppError) when boundary states are infeasible, LP subproblems fail,
/// or numerical comparisons violate configured tolerances.
///
/// # Contract
/// - `problem` indices and boundaries must be consistent with the constraints domain.
/// - `options` tolerances must be positive and numerically meaningful.
#[inline]
pub fn reach_set2_backward(
    problem: &Topp2Problem,
    options: &ReachSet2Options,
) -> Result<ReachSet2, CoppError> {
    match options.verbosity {
        Verbosity::Silent => reach_set2_run::<false>(problem, options, SilentVerboser),
        level => reach_set2_run::<false>(problem, options, NonSilentVerboser::new(level)),
    }
}

/// Compute bidirectional reachable intervals of $a(s)=\dot{s}^2$.
///
/// Performs a backward pass then clips the result with a forward pass to enforce
/// **both** the start and terminal boundary constraints simultaneously.
///
/// # Returns
/// [`ReachSet2`](crate::solver::reach_set2::ReachSet2) with `a_min[k] <= a[k] <= a_max[k]` for every station.
///
/// # Errors
/// Returns [`CoppError`](crate::diag::CoppError) when boundary states are infeasible, LP subproblems fail,
/// or numerical comparisons violate configured tolerances.
///
/// # Contract
/// - `problem` indices and boundaries must be consistent with the constraints domain.
/// - `options` tolerances must be positive and numerically meaningful.
#[inline]
pub fn reach_set2_bidirectional(
    problem: &Topp2Problem,
    options: &ReachSet2Options,
) -> Result<ReachSet2, CoppError> {
    match options.verbosity {
        Verbosity::Silent => reach_set2_run::<true>(problem, options, SilentVerboser),
        level => reach_set2_run::<true>(problem, options, NonSilentVerboser::new(level)),
    }
}

fn reach_set2_run<const BIDIRECTION: bool>(
    problem: &Topp2Problem,
    options: &ReachSet2Options,
    verboser: impl Verboser,
) -> Result<ReachSet2, CoppError> {
    reach_set2_log_run(problem, verboser, |verboser| {
        let mut workspace =
            ReachSet2Workspace::try_new(problem.s_len(), problem.constraints.acc_rows())?;
        reach_set2_core::<BIDIRECTION>(problem, options, &mut workspace, verboser)?;
        Ok(ReachSet2 {
            a_max: workspace.a_max,
            a_min: workspace.a_min,
        })
    })
}

pub(crate) fn reach_set2_backward_into(
    problem: &Topp2Problem,
    options: &ReachSet2Options,
    workspace: &mut ReachSet2Workspace,
) -> Result<(), CoppError> {
    match options.verbosity {
        Verbosity::Silent => reach_set2_log_run(problem, SilentVerboser, |verboser| {
            reach_set2_core::<false>(problem, options, workspace, verboser)
        }),
        level => reach_set2_log_run(problem, NonSilentVerboser::new(level), |verboser| {
            reach_set2_core::<false>(problem, options, workspace, verboser)
        }),
    }
}

fn reach_set2_log_run<R, V: Verboser>(
    problem: &Topp2Problem,
    mut verboser: V,
    solve: impl FnOnce(&V) -> Result<R, CoppError>,
) -> Result<R, CoppError> {
    verboser.record_start_time();
    let len = problem
        .idx_s_interval
        .1
        .saturating_sub(problem.idx_s_interval.0)
        .saturating_add(1);
    log_solver_start(&verboser, "reach_set2", len);
    match solve(&verboser) {
        Ok(result) => {
            log_solver_ok(
                &verboser,
                "reach_set2",
                SolverSummaryOutcome::Completed,
                None,
            );
            Ok(result)
        }
        Err(err) => {
            log_solver_err(&verboser, "reach_set2", &err);
            Err(err)
        }
    }
}

/// Core RA implementation with layered verbosity.
fn reach_set2_core<const BIDIRECTION: bool>(
    problem: &Topp2Problem,
    options: &ReachSet2Options,
    workspace: &mut ReachSet2Workspace,
    verboser: &impl Verboser,
) -> Result<(), CoppError> {
    let len = problem.s_len();
    let row_capacity = problem
        .constraints
        .acc_rows()
        .checked_mul(2)
        .and_then(|rows| rows.checked_add(3));
    if workspace.a_max.len() < len
        || workspace.a_min.len() < len
        || row_capacity.is_none_or(|rows| workspace.rows.capacity() < rows)
    {
        return Err(CoppError::InvalidInput(
            "reach_set2".into(),
            "solver workspace capacity is insufficient".into(),
        ));
    }
    if verboser.is_enabled(Verbosity::Debug) {
        crate::diag::copp_log!(
            crate::diag::Verbosity::Debug,
            "reach_set2 ({}): {} <= idx_s <= {}, a_start = {}, a_final = {}.",
            if BIDIRECTION {
                "bidirectional"
            } else {
                "backward"
            },
            problem.idx_s_interval.0,
            problem.idx_s_interval.1,
            problem.a_boundary.0,
            problem.a_boundary.1,
        );
    }

    let (idx_s_start, idx_s_final) = problem.idx_s_interval;
    let a_max_0 = problem.constraints.amax_unchecked(problem.idx_s_interval.0);
    if matches!(
        approx_order(
            problem.a_boundary.0,
            a_max_0,
            options.a_cmp_abs_tol,
            options.a_cmp_rel_tol,
        ),
        ApproxOrdering::Greater
    ) {
        return Err(CoppError::Infeasible(
            "reach_set2".into(),
            crate::diag::copp_diag!(
                format!(
                    "Initial state {} exceeds the allowed maximum {a_max_0} at station index {idx_s_start}.",
                    problem.a_boundary.0
                ),
                format!(
                    "The initial state a_start = {} cannot be greater than the maximum feasible state a_max[0] = {a_max_0} at idx_s_start = {idx_s_start}",
                    problem.a_boundary.0,
                ),
            ),
        ));
    }
    let a_max_f = problem.constraints.amax_unchecked(problem.idx_s_interval.1);
    if matches!(
        approx_order(
            problem.a_boundary.1,
            a_max_f,
            options.a_cmp_abs_tol,
            options.a_cmp_rel_tol,
        ),
        ApproxOrdering::Greater
    ) {
        return Err(CoppError::Infeasible(
            "reach_set2".into(),
            crate::diag::copp_diag!(
                format!(
                    "Final state {} exceeds the allowed maximum {a_max_f} at station index {idx_s_final}.",
                    problem.a_boundary.1
                ),
                format!(
                    "The final state a_final = {} cannot be greater than the maximum feasible state a_max[n] = {a_max_f} at idx_s_final = {idx_s_final}",
                    problem.a_boundary.1,
                ),
            ),
        ));
    }

    // Step 1. Initialize a_max and a_min at s_final
    let n = idx_s_final - idx_s_start;
    let a_max = &mut workspace.a_max[..len];
    let a_min = &mut workspace.a_min[..len];
    // The backward skip checks read the initial lower bound at each station,
    // so every station starts from the widest interval.
    a_max.fill(f64::INFINITY);
    a_min.fill(0.0);
    *a_max.last_mut().unwrap() = problem.a_boundary.1;
    *a_min.last_mut().unwrap() = problem.a_boundary.1;
    // Step 2. Backward pass
    if verboser.is_enabled(Verbosity::Debug) {
        crate::diag::copp_log!(crate::diag::Verbosity::Debug, "Backward pass started.");
    }

    let a_b = &mut workspace.rows;
    let mut a_max_next = problem.a_boundary.1;
    let mut a_min_next = problem.a_boundary.1;
    for (k, (a_max_k, a_min_k)) in a_max
        .iter_mut()
        .zip(a_min.iter_mut())
        .take(n)
        .enumerate()
        .rev()
    {
        let idx_s = idx_s_start + k;
        if verboser.is_enabled(Verbosity::Trace) {
            crate::diag::copp_log!(
                crate::diag::Verbosity::Trace,
                "\tBackward pass at k = {k} (idx_s = {idx_s}) to compute a[k]: {a_min_next} <= a[k+1] <= {a_max_next}."
            );
        }

        a_b.clear();
        if a_max_next.is_finite() {
            a_b.push((1.0, 0.0, a_max_next));
        }
        if a_min_next.is_finite() {
            a_b.push((-1.0, 0.0, -a_min_next));
        }
        let other_box_rows = a_b.len();
        let amax_curr = problem.constraints.amax_unchecked(idx_s);
        if amax_curr.is_finite() {
            a_b.push((0.0, 1.0, amax_curr));
        }
        let prefix_skip = a_b.len();
        problem.constraints.fill_acc_topp2::<true>(a_b, idx_s);
        // a_b.0 * a[k+1] + a_b.1 * a[k] <= a_b.2
        normalize_lp2d(a_b);

        let a_next_mid = 0.5 * (a_max_next + a_min_next);
        let (a_max_curr, a_min_curr) = match approx_order(
            a_max_next,
            a_min_next,
            options.a_cmp_abs_tol,
            options.a_cmp_rel_tol,
        ) {
            ApproxOrdering::Equal => {
                if verboser.is_enabled(Verbosity::Trace) {
                    crate::diag::copp_log!(
                        crate::diag::Verbosity::Trace,
                        "\t\ta[k+1] = {a_next_mid}"
                    );
                }
                fixed_neighbor_bounds(a_b, other_box_rows, a_next_mid, (0.0, amax_curr), options)
            }
            ApproxOrdering::Greater => {
                if verboser.is_enabled(Verbosity::Trace) {
                    crate::diag::copp_log!(
                        crate::diag::Verbosity::Trace,
                        "\t\t{a_min_next} <= a[k+1] <= {a_max_next}"
                    );
                }
                // Check whether the forward pass of `amin_curr` can be skipped
                let (a_test_max, a_test_min) =
                    lp_1d::<true>(a_b.iter().skip(other_box_rows).map(|&coeffs| {
                        // coeffs.0 * a_next  + coeffs.1* a_curr <= coeffs.2
                        // coeffs.0 * a_next <= coeffs.2 - coeffs.1 * a_curr
                        (coeffs.0, eval_1d_rhs(coeffs.1, *a_min_k, coeffs.2))
                    }));
                let flag_need_min = a_test_max.is_nan()
                    || a_test_min.is_nan()
                    || a_test_max < a_min_next
                    || a_test_max > a_max_next;
                if verboser.is_enabled(Verbosity::Trace) {
                    crate::diag::copp_log!(
                        crate::diag::Verbosity::Trace,
                        "\t\tBackward skip checks at idx_s = {idx_s}: need_max = true, need_min = {flag_need_min}."
                    );
                }
                if flag_need_min {
                    backward_bound_a_next::<true, true>(
                        a_b,
                        a_min_next,
                        a_max_next,
                        other_box_rows,
                        prefix_skip,
                        amax_curr.is_finite(),
                        options.lp_feas_tol,
                    )
                } else {
                    (
                        backward_bound_a_next::<true, false>(
                            a_b,
                            a_min_next,
                            a_max_next,
                            other_box_rows,
                            prefix_skip,
                            amax_curr.is_finite(),
                            options.lp_feas_tol,
                        )
                        .0,
                        *a_min_k,
                    )
                }
            }
            ApproxOrdering::Less => {
                return Err(CoppError::Infeasible(
                    "reach_set2".into(),
                    crate::diag::copp_diag!(
                        format!("No feasible profile could be computed at station index {idx_s}."),
                        format!(
                            "The reachable set is empty at index {idx_s} during the backward pass where a_max_next = {a_max_next}, a_min_next = {a_min_next}"
                        ),
                    ),
                ));
            }
        };

        if a_max_curr.is_nan() || a_min_curr.is_nan() {
            return Err(CoppError::Infeasible(
                "reach_set2".into(),
                crate::diag::copp_diag!(
                    format!("No feasible profile could be computed at station index {idx_s}."),
                    format!(
                        "The reachable set is empty at index {idx_s} during the backward pass where a_max = {a_max_curr}, a_min = {a_min_curr}"
                    ),
                ),
            ));
        }
        if verboser.is_enabled(Verbosity::Trace) {
            crate::diag::copp_log!(
                crate::diag::Verbosity::Trace,
                "\t\tBackward LP result at k = {k}: {a_min_curr} <= a[k] <= {a_max_curr}."
            );
        }

        *a_max_k = a_max_curr.min(problem.constraints.amax_unchecked(idx_s));
        *a_min_k = a_min_curr.max(0.0);

        if verboser.is_enabled(Verbosity::Trace) {
            crate::diag::copp_log!(
                crate::diag::Verbosity::Trace,
                "\t\tAfter clipping with path constraints at k = {k}: {} <= a[k] <= {}.",
                *a_min_k,
                *a_max_k
            );
        }

        // The interval endpoints are computed from the next interval by subtraction, so
        // rounding is at the scale of `a_max_next`, not of the endpoints themselves.
        let a_next_scale = if a_max_next.is_finite() {
            a_max_next.abs()
        } else {
            0.0
        };
        match approx_order(
            *a_max_k,
            *a_min_k,
            options
                .a_cmp_abs_tol
                .max(options.a_cmp_rel_tol * a_next_scale),
            options.a_cmp_rel_tol,
        ) {
            ApproxOrdering::Less => {
                return Err(CoppError::Infeasible(
                    "reach_set2".into(),
                    crate::diag::copp_diag!(
                        format!("No feasible profile could be computed at station index {idx_s}."),
                        format!(
                            "The reachable set is empty at k = {k} (idx_s = {idx_s}) during the backward pass where a_max = {a_max_k}, a_min = {a_min_k}"
                        ),
                    ),
                ));
            }
            ApproxOrdering::Equal => {
                if verboser.is_enabled(Verbosity::Debug) && k < n - 1 {
                    crate::diag::copp_log!(
                        crate::diag::Verbosity::Debug,
                        "The backward reachable set at k = {k} (idx_s = {idx_s}) is degenerate since a_max = {a_max_k} and a_min = {a_min_k} are approximately equal."
                    );
                }
                *a_max_k = 0.5 * (*a_max_k + *a_min_k);
                *a_min_k = *a_max_k;
            }
            ApproxOrdering::Greater => {}
        }
        a_max_next = *a_max_k;
        a_min_next = *a_min_k;

        if verboser.is_enabled(Verbosity::Trace) {
            crate::diag::copp_log!(
                crate::diag::Verbosity::Trace,
                "\t\tBackward propagated interval to k-1: {a_min_next} <= a[k] <= {a_max_next}."
            );
        }
    }

    if BIDIRECTION {
        if verboser.is_enabled(Verbosity::Debug) {
            crate::diag::copp_log!(crate::diag::Verbosity::Debug, "Forward pass started.");
        }

        *a_max.first_mut().unwrap() = problem.a_boundary.0;
        *a_min.first_mut().unwrap() = problem.a_boundary.0;
        let mut a_max_prev = problem.a_boundary.0;
        let mut a_min_prev = problem.a_boundary.0;
        for (k, (a_max_k, a_min_k)) in a_max.iter_mut().zip(a_min.iter_mut()).enumerate().skip(1) {
            let idx_s = idx_s_start + k;
            if verboser.is_enabled(Verbosity::Trace) {
                crate::diag::copp_log!(
                    crate::diag::Verbosity::Trace,
                    "\tForward pass at k = {k} (idx_s = {idx_s}): prev interval {} <= a[k-1] <= {}, backward interval {} <= a[k] <= {}.",
                    a_min_prev,
                    a_max_prev,
                    *a_min_k,
                    *a_max_k
                );
            }

            a_b.clear();
            if a_max_prev.is_finite() {
                a_b.push((1.0, 0.0, a_max_prev));
            }
            if a_min_prev.is_finite() {
                a_b.push((-1.0, 0.0, -a_min_prev));
            }
            let other_box_rows = a_b.len();
            let amax_curr = problem.constraints.amax_unchecked(idx_s);
            if amax_curr.is_finite() {
                a_b.push((0.0, 1.0, amax_curr));
            }
            let prefix_skip = a_b.len();
            problem
                .constraints
                .fill_acc_topp2::<false>(a_b, idx_s_start + k - 1);
            // a_b.0 * a[k-1] + a_b.1 * a[k] <= a_b.2
            normalize_lp2d(a_b);

            let a_prev_mid = 0.5 * (a_max_prev + a_min_prev);
            let (a_max_curr, a_min_curr) = match approx_order(
                a_max_prev,
                a_min_prev,
                options.a_cmp_abs_tol,
                options.a_cmp_rel_tol,
            ) {
                ApproxOrdering::Equal => fixed_neighbor_bounds(
                    a_b,
                    other_box_rows,
                    a_prev_mid,
                    (*a_min_k, *a_max_k),
                    options,
                ),
                ApproxOrdering::Greater => {
                    // Check whether the forward pass of `amax_curr` can be skipped
                    let (a_test_max, a_test_min) =
                        lp_1d::<true>(a_b.iter().skip(other_box_rows).map(|&coeffs| {
                            // coeffs.0 * a_prev  + coeffs.1* a_curr <= coeffs.2
                            // coeffs.0 * a_prev <= coeffs.2 - coeffs.1 * a_curr
                            (coeffs.0, eval_1d_rhs(coeffs.1, *a_max_k, coeffs.2))
                        }));
                    let flag_need_max = a_test_max.is_nan()
                        || a_test_min.is_nan()
                        || a_test_max < a_min_prev
                        || a_test_max > a_max_prev;
                    // Check whether the forward pass of `amin_curr` can be skipped
                    let (a_test_max, a_test_min) =
                        lp_1d::<true>(a_b.iter().skip(other_box_rows).map(|&coeffs| {
                            // coeffs.0 * a_prev  + coeffs.1* a_curr <= coeffs.2
                            // coeffs.0 * a_prev <= coeffs.2 - coeffs.1 * a_curr
                            (coeffs.0, eval_1d_rhs(coeffs.1, *a_min_k, coeffs.2))
                        }));
                    let flag_need_min = a_test_max.is_nan()
                        || a_test_min.is_nan()
                        || a_test_max < a_min_prev
                        || a_test_max > a_max_prev;

                    if verboser.is_enabled(Verbosity::Trace) {
                        crate::diag::copp_log!(
                            crate::diag::Verbosity::Trace,
                            "\t\tForward skip checks at idx_s = {idx_s}: need_max = {flag_need_max}, need_min = {flag_need_min}."
                        );
                    }

                    // forward and backward is the same
                    match (flag_need_max, flag_need_min) {
                        (true, true) => backward_bound_a_next::<true, true>(
                            a_b,
                            a_min_prev,
                            a_max_prev,
                            other_box_rows,
                            prefix_skip,
                            amax_curr.is_finite(),
                            options.lp_feas_tol,
                        ),
                        (true, false) => (
                            backward_bound_a_next::<true, false>(
                                a_b,
                                a_min_prev,
                                a_max_prev,
                                other_box_rows,
                                prefix_skip,
                                amax_curr.is_finite(),
                                options.lp_feas_tol,
                            )
                            .0,
                            *a_min_k,
                        ),
                        (false, true) => (
                            *a_max_k,
                            backward_bound_a_next::<false, true>(
                                a_b,
                                a_min_prev,
                                a_max_prev,
                                other_box_rows,
                                prefix_skip,
                                amax_curr.is_finite(),
                                options.lp_feas_tol,
                            )
                            .1,
                        ),
                        (false, false) => (*a_max_k, *a_min_k),
                    }
                }
                ApproxOrdering::Less => {
                    return Err(CoppError::Infeasible(
                        "reach_set2".into(),
                        crate::diag::copp_diag!(
                            format!(
                                "No feasible profile could be computed at station index {idx_s}."
                            ),
                            format!(
                                "The reachable set is empty at index {idx_s} during the forward pass where a_max_prev = {a_max_prev}, a_min_prev = {a_min_prev}"
                            ),
                        ),
                    ));
                }
            };

            if verboser.is_enabled(Verbosity::Trace) {
                crate::diag::copp_log!(
                    crate::diag::Verbosity::Trace,
                    "\t\tForward LP result at idx_s = {idx_s}: {a_min_curr} <= a[k] <= {a_max_curr}."
                );
            }

            if a_max_curr.is_nan() || a_min_curr.is_nan() {
                return Err(CoppError::Infeasible(
                    "reach_set2".into(),
                    crate::diag::copp_diag!(
                        format!("No feasible profile could be computed at station index {idx_s}."),
                        format!(
                            "The reachable set is empty at index {idx_s} during the forward pass where a_max = {a_max_curr}, a_min = {a_min_curr}"
                        ),
                    ),
                ));
            }

            let a_prev_scale = if a_max_prev.is_finite() {
                a_max_prev.abs()
            } else {
                0.0
            };
            a_max_prev = a_max_curr.min(*a_max_k);
            a_min_prev = a_min_curr.max(*a_min_k);
            if verboser.is_enabled(Verbosity::Trace) {
                crate::diag::copp_log!(
                    crate::diag::Verbosity::Trace,
                    "\t\tAfter intersecting with backward interval at idx_s = {idx_s}: {a_min_prev} <= a[k] <= {a_max_prev}."
                );
            }
            match approx_order(
                a_max_prev,
                a_min_prev,
                options
                    .a_cmp_abs_tol
                    .max(options.a_cmp_rel_tol * a_prev_scale),
                options.a_cmp_rel_tol,
            ) {
                ApproxOrdering::Less => {
                    return Err(CoppError::Infeasible(
                        "reach_set2".into(),
                        crate::diag::copp_diag!(
                            format!(
                                "No feasible profile could be computed at station index {idx_s}."
                            ),
                            format!(
                                "The reachable set is empty at index {idx_s} during the forward pass where a_max = {a_max_prev}, a_min = {a_min_prev}"
                            ),
                        ),
                    ));
                }
                ApproxOrdering::Equal => {
                    if verboser.is_enabled(Verbosity::Debug) && k < n - 1 {
                        crate::diag::copp_log!(
                            crate::diag::Verbosity::Debug,
                            "The forward reachable set at idx_s = {idx_s} is degenerate since a_max_prev and a_min_prev are approximately equal at {a_prev_mid}."
                        );
                    }
                    a_max_prev = 0.5 * (a_max_prev + a_min_prev);
                    a_min_prev = a_max_prev;
                }
                ApproxOrdering::Greater => {}
            }
            if verboser.is_enabled(Verbosity::Trace) {
                crate::diag::copp_log!(
                    crate::diag::Verbosity::Trace,
                    "\t\tForward propagated interval to next step: {a_min_prev} <= a[k] <= {a_max_prev}."
                );
            }
            *a_max_k = a_max_prev;
            *a_min_k = a_min_prev;
        }
    }

    Ok(())
}

/// Evaluate `rhs - fixed_coeff * fixed_val` cleanly when `fixed_val` is `+Inf`/`-Inf`.
#[inline(always)]
fn eval_1d_rhs(fixed_coeff: f64, fixed_val: f64, rhs: f64) -> f64 {
    if fixed_val.is_finite() {
        (-fixed_coeff).madd(fixed_val, rhs)
    } else if fixed_coeff == 0.0 {
        rhs
    } else if (fixed_coeff < 0.0) == (fixed_val > 0.0) {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    }
}

/// Reduce unit-normalized rows at a fixed neighboring state without discarding
/// rounding-level crossed bounds before the caller can validate them.
fn fixed_neighbor_bounds(
    rows: &[(f64, f64, f64)],
    other_box_rows: usize,
    neighbor: f64,
    current_bounds: (f64, f64),
    options: &ReachSet2Options,
) -> (f64, f64) {
    let (upper, lower) = lp_1d::<false>(rows.iter().skip(other_box_rows).map(|&(a, b, rhs)| {
        // a * neighbor + b * current <= rhs
        let remaining = eval_1d_rhs(a, neighbor, rhs);
        // A tight row involving only the neighbor can round just below zero
        // during normalization. Apply the row allowance once at elimination.
        // Keep original constant rows and all variable bounds strict.
        if b == 0.0 && a != 0.0 && remaining < 0.0 && remaining >= -options.lp_feas_tol {
            (0.0, 0.0)
        } else {
            (b, remaining)
        }
    }));
    if upper >= lower {
        return (upper, lower);
    }
    if !upper.is_finite()
        || !lower.is_finite()
        || !matches!(
            approx_order(upper, lower, options.a_cmp_abs_tol, options.a_cmp_rel_tol),
            ApproxOrdering::Equal
        )
    {
        return (f64::NAN, f64::NAN);
    }
    // A comparison tolerance alone cannot certify a collapsed interval: a
    // small state discrepancy can be amplified by the original row geometry.
    // Keep the candidate inside the known backward/path bounds and recheck
    // every 2D row with the configured feasibility allowance, spent only once.
    let current = (0.5 * (upper + lower))
        .max(current_bounds.0)
        .min(current_bounds.1);
    if !current.is_finite()
        || !neighbor.is_finite()
        || current < current_bounds.0
        || current > current_bounds.1
        || !rows.iter().all(|&(a, b, rhs)| {
            if rhs == f64::INFINITY {
                return true;
            }
            let residual = a.madd(neighbor, b * current) - rhs;
            residual.is_finite() && residual <= options.lp_feas_tol
        })
    {
        return (f64::NAN, f64::NAN);
    }
    (current, current)
}

#[inline]
fn min_bound_from_neg_lp(a_curr_min_neg: f64) -> f64 {
    if a_curr_min_neg.is_nan() {
        f64::NAN
    } else {
        -(a_curr_min_neg.min(0.0))
    }
}

/// Backward propagation to compute feasible `a[k]` bounds at the current step given the next step's `a[k+1]=a_next` bounds.
/// a_b.0 * a[k+1] + a_b.1 * a[k] <= a_b.2
/// When all interval/path upper bounds are finite, rows are unit-normalized and start with
/// `a_next <= a_other_max`, `-a_next <= -a_other_min`, and `a[k] <= amax[k]`.
/// Returns (a_max_curr, a_min_curr)
#[allow(clippy::too_many_arguments)]
fn backward_bound_a_next<const MAX: bool, const MIN: bool>(
    a_b: &mut Vec<(f64, f64, f64)>,
    a_other_min: f64,
    a_other_max: f64,
    other_box_rows: usize,
    prefix_skip: usize,
    amax_is_finite: bool,
    lp_fea_tol: f64,
) -> (f64, f64) {
    if prefix_skip == 3 && a_other_max.is_finite() && a_other_min.is_finite() && amax_is_finite {
        let a_next_mid = 0.5 * (a_other_max + a_other_min);
        // The incremental LP only moves the initial point down along `a[k]`, so it must start
        // from a value no smaller than the true maximum. Bound `a[k]` from above using every
        // row with a positive `a[k]` coefficient over the `a_next` box; `LP_BOUND` is only a
        // fallback for the degenerate case where nothing bounds `a[k]`.
        let a_next_abs = a_b[0].2.abs().max(a_b[1].2.abs());
        let a_curr_upper = a_b
            .iter()
            .skip(other_box_rows)
            .filter(|&&(_, b, _)| b > EPS_ZERO)
            .map(|&(a, b, c)| (a.abs().madd(a_next_abs, c)) / b)
            .fold(f64::INFINITY, f64::min);
        let warm_start = Lp2dWarmStart {
            x0: (
                a_next_mid,
                if a_curr_upper.is_finite() {
                    a_curr_upper
                } else {
                    LP_BOUND
                },
            ),
            skip: prefix_skip,
        };

        let a_curr_max = if MAX {
            let (_, a_curr_max) = lp_2d_incre_max_y(
                a_b,
                &warm_start,
                &LpToleranceOptions::with_feas_tol(lp_fea_tol),
            );
            a_curr_max
        } else {
            f64::INFINITY
        };

        let a_curr_min = if MIN {
            // Better than transform the sign inside the LP kernel itself.
            for (_, b, _) in a_b.iter_mut() {
                *b = -*b;
            }
            let (_, a_curr_min_neg) = lp_2d_incre_max_y(
                a_b,
                &warm_start,
                &LpToleranceOptions::with_feas_tol(lp_fea_tol),
            );
            min_bound_from_neg_lp(a_curr_min_neg)
        } else {
            0.0
        };

        return (a_curr_max, a_curr_min);
    }

    if !amax_is_finite {
        a_b.push((0.0, -1.0, 0.0));
    }

    let a_curr_max = if MAX {
        let (_, a_curr_max) = lp_2d_incre_max_y(
            a_b,
            &Lp2dNoWarmStart,
            &LpToleranceOptions::with_feas_tol(lp_fea_tol),
        );
        a_curr_max
    } else {
        f64::INFINITY
    };

    let a_curr_min = if MIN {
        // Better than transform the sign inside the LP kernel itself.
        for (_, b, _) in a_b.iter_mut() {
            *b = -*b;
        }
        let (_, a_curr_min_neg) = lp_2d_incre_max_y(
            a_b,
            &Lp2dNoWarmStart,
            &LpToleranceOptions::with_feas_tol(lp_fea_tol),
        );
        min_bound_from_neg_lp(a_curr_min_neg)
    } else {
        0.0
    };

    (a_curr_max, a_curr_min)
}

/// Builder for [`ReachSet2Options`](crate::solver::reach_set2::ReachSet2Options).
pub struct ReachSet2OptionsBuilder {
    /// Feasibility tolerance used by LP subproblems in reachable-set computation.
    pub lp_feas_tol: f64,
    /// Absolute tolerance for comparing interval bounds [`a_max`](ReachSet2::a_max) and [`a_min`](ReachSet2::a_min).
    pub a_cmp_abs_tol: f64,
    /// Relative tolerance for comparing interval bounds [`a_max`](ReachSet2::a_max) and [`a_min`](ReachSet2::a_min).
    pub a_cmp_rel_tol: f64,
    /// Verbosity level for diagnostics during reachability analysis.
    pub verbosity: Verbosity,
}

impl Default for ReachSet2OptionsBuilder {
    #[inline]
    fn default() -> Self {
        Self {
            lp_feas_tol: 1e-8,
            a_cmp_abs_tol: 1e-8,
            a_cmp_rel_tol: 1e-8,
            verbosity: Verbosity::default(),
        }
    }
}

impl ReachSet2OptionsBuilder {
    /// Create a new [`ReachSet2OptionsBuilder`](crate::solver::reach_set2::ReachSet2OptionsBuilder) with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the tolerance for checking the feasibility of the linear program.
    /// The default value is 1E-8.
    pub fn lp_feas_tol(mut self, tol: f64) -> Self {
        self.lp_feas_tol = tol;
        self
    }

    /// Set the absolute tolerance for comparing [`a_max`](ReachSet2::a_max) and [`a_min`](ReachSet2::a_min) to determine whether the reachable set is empty (`a_max < a_min`) or degenerated (`a_max == a_min`).
    /// Let `tol = max(a_cmp_abs_tol, a_cmp_rel_tol * max(|a_max|, |a_min|, |a_nbr|))`, where `a_nbr` is the
    /// neighbouring state the interval was propagated from (its rounding is inherited by the endpoints).
    /// + If `a_max < a_min - tol`, then the reachable set is empty.
    /// + If `a_max > a_min + tol`, then the reachable set is non-degenerated.
    /// + Otherwise, the reachable set is degenerated into a single point.
    ///
    /// The default value is 1E-8.
    #[inline]
    pub fn a_cmp_abs_tol(mut self, tol: f64) -> Self {
        self.a_cmp_abs_tol = tol;
        self
    }

    /// Set the relative tolerance for comparing [`a_max`](ReachSet2::a_max) and [`a_min`](ReachSet2::a_min). More details refer to [`a_cmp_abs_tol`](Self::a_cmp_abs_tol).
    /// The default value is 1E-8.
    #[inline]
    pub fn a_cmp_rel_tol(mut self, tol: f64) -> Self {
        self.a_cmp_rel_tol = tol;
        self
    }

    /// Set the verbosity level for logging. More details refer to [`Verbosity`](crate::diag::Verbosity).
    /// The default value is [`Verbosity::Silent`](crate::diag::Verbosity::Silent).
    #[inline]
    pub fn verbosity(mut self, verbosity: Verbosity) -> Self {
        self.verbosity = verbosity;
        self
    }

    /// Build the [`ReachSet2Options`](crate::solver::reach_set2::ReachSet2Options) from the builder where the validity of the options is checked.
    #[inline]
    pub fn build(self) -> Result<ReachSet2Options, CoppError> {
        self.validate()?;
        Ok(ReachSet2Options {
            lp_feas_tol: self.lp_feas_tol,
            a_cmp_abs_tol: self.a_cmp_abs_tol,
            a_cmp_rel_tol: self.a_cmp_rel_tol,
            verbosity: self.verbosity,
        })
    }

    /// This function checks the validity of the options and returns an error if any option is invalid.
    #[inline]
    pub fn validate(&self) -> Result<(), CoppError> {
        check_strictly_positive("ReachSet2OptionsBuilder", "lp_feas_tol", self.lp_feas_tol)?;
        check_abs_rel_tol(
            "ReachSet2OptionsBuilder",
            "a_cmp_abs_tol",
            self.a_cmp_abs_tol,
            "a_cmp_rel_tol",
            self.a_cmp_rel_tol,
        )?;
        Ok(())
    }
}

/// The options for [`reach_set2`](crate::solver::reach_set2).
pub struct ReachSet2Options {
    pub(crate) lp_feas_tol: f64,
    pub(crate) a_cmp_abs_tol: f64,
    pub(crate) a_cmp_rel_tol: f64,
    pub(crate) verbosity: Verbosity,
}

impl ReachSet2Options {
    #[inline]
    /// Return the LP feasibility tolerance used by reachability subproblems.
    pub fn lp_feas_tol(&self) -> f64 {
        self.lp_feas_tol
    }
    #[inline]
    /// Return the absolute tolerance used for comparing `a` bounds.
    pub fn a_cmp_abs_tol(&self) -> f64 {
        self.a_cmp_abs_tol
    }
    #[inline]
    /// Return the relative tolerance used for comparing `a` bounds.
    pub fn a_cmp_rel_tol(&self) -> f64 {
        self.a_cmp_rel_tol
    }
    #[inline]
    /// Return the verbosity level used for reach-set diagnostics.
    pub fn verbosity(&self) -> Verbosity {
        self.verbosity
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::copp::copp2::stable::basic::Topp2ProblemBuilder;
    use crate::copp::copp2::stable::reach_set2::reach_set2_backward;
    use crate::copp::copp2::stable::topp2_ra::topp2_ra;
    use crate::path::{lissajous_path_for_test, symmetric_limits_for_test};
    use crate::robot::test_models::config_rows;

    #[test]
    fn test_reach_set2() -> Result<(), CoppError> {
        let dim = 7;
        let n: usize = 1000;

        let options = ReachSet2OptionsBuilder::new()
            .lp_feas_tol(1E-9)
            .a_cmp_abs_tol(1E-9)
            .a_cmp_rel_tol(1E-9)
            .verbosity(Verbosity::Summary)
            .build()?;

        let robot = crate::robot::Robot::new(dim)?;
        let mut rng = rand::rng();

        let (s, path, _, _) = lissajous_path_for_test(dim, n, &mut rng).map_err(|e| {
            CoppError::InvalidInput(
                "test_reach_set2_with_path_helper".into(),
                format!("failed to generate test path: {e}"),
            )
        })?;

        let instance = robot.track(robot.config(), path, s.as_slice())?;
        let constraints = config_rows(&instance, symmetric_limits_for_test(1.0, 1.0, Some(5.0)))?;

        let topp2_problem =
            Topp2ProblemBuilder::new((&instance, &constraints), (0, n - 1), (0.0, 0.0)).build()?;

        let reach_set_back = reach_set2_backward(&topp2_problem, &options)?;
        let reach_set_for = reach_set2_bidirectional(&topp2_problem, &options)?;
        let a_ra = topp2_ra(&topp2_problem, &options)?;

        crate::diag::copp_log!(
            crate::diag::Verbosity::Summary,
            "a_max_back.len() = {};",
            reach_set_back.a_max.len()
        );
        crate::diag::copp_log!(
            crate::diag::Verbosity::Summary,
            "a_max_for.len() = {};",
            reach_set_for.a_max.len()
        );
        crate::diag::copp_log!(
            crate::diag::Verbosity::Summary,
            "a_ra.len() = {};",
            a_ra.len()
        );

        Ok(())
    }

    #[test]
    fn test_reach_set2_infinite_amax_finite_acc_and_unconstrained() -> Result<(), CoppError> {
        let options = ReachSet2OptionsBuilder::new().build()?;
        let n = 4;
        let s = [0.0, 0.5, 1.0, 1.5];
        let inf_1order = [f64::INFINITY; 4];

        // Case 1: amax = +Inf with finite acceleration bounds.
        let mut c1 = crate::copp::constraints::Constraints::with_capacity(n).unwrap();
        c1.with_s(s.as_slice())?;
        c1.with_constraint_1order(inf_1order.as_slice(), 0)?;
        let acc_a = nalgebra::DMatrix::zeros(2, n);
        let acc_b = nalgebra::DMatrix::from_fn(2, n, |r, _| if r == 0 { 1.0 } else { -1.0 });
        let acc_max = nalgebra::DMatrix::from_element(2, n, 2.0);
        c1.with_constraint_2order(
            &acc_a.as_view(),
            &acc_b.as_view(),
            &acc_max.as_view(),
            0,
            false,
        )?;

        let problem = crate::copp::copp2::stable::basic::Topp2ProblemBuilder::with_constraint(
            &c1,
            (0, n - 1),
            (0.0, 0.0),
        )
        .with_path_regularity_tol(f64::INFINITY)
        .build()?;
        let rs = reach_set2_bidirectional(&problem, &options)?;
        assert_eq!(rs.a_max.len(), n);
        assert!(rs.a_max.iter().all(|v| v.is_finite()));
        assert!((rs.a_max[1] - 2.0).abs() < 1e-9);
        assert!((rs.a_max[2] - 2.0).abs() < 1e-9);
        let prof = topp2_ra(&problem, &options)?;
        assert_eq!(prof, rs.a_max);

        // Case 2: amax = +Inf and unconstrained intermediate acc_max = +Inf.
        let mut c2 = crate::copp::constraints::Constraints::with_capacity(n).unwrap();
        c2.with_s(s.as_slice())?;
        c2.with_constraint_1order(inf_1order.as_slice(), 0)?;
        let inf_max = nalgebra::DMatrix::from_element(2, n, f64::INFINITY);
        c2.with_constraint_2order(
            &acc_a.as_view(),
            &acc_b.as_view(),
            &inf_max.as_view(),
            0,
            false,
        )?;

        let problem_unbounded =
            crate::copp::copp2::stable::basic::Topp2ProblemBuilder::with_constraint(
                &c2,
                (0, n - 1),
                (0.0, 0.0),
            )
            .with_path_regularity_tol(f64::INFINITY)
            .build()?;
        let rs_unbounded = reach_set2_bidirectional(&problem_unbounded, &options)?;
        assert_eq!(rs_unbounded.a_max[0], 0.0);
        assert_eq!(rs_unbounded.a_max[n - 1], 0.0);
        assert_eq!(rs_unbounded.a_max[1], f64::INFINITY);
        assert_eq!(rs_unbounded.a_min[1], 0.0);
        assert_eq!(rs_unbounded.a_max[2], f64::INFINITY);
        assert_eq!(rs_unbounded.a_min[2], 0.0);
        assert!(matches!(
            topp2_ra(&problem_unbounded, &options),
            Err(CoppError::Unbounded(..))
        ));

        Ok(())
    }

    #[test]
    fn backward_bound_a_next_min_only_preserves_nan_when_infeasible() {
        // Conflicting y bounds on a_curr (`a_curr <= 1` and `a_curr >= 3`) make the LP infeasible.
        let mut fast_path_rows = vec![
            (1.0, 0.0, 1.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 1.0),
            (0.0, -1.0, -3.0),
        ];
        let (max_fast, min_fast) = backward_bound_a_next::<false, true>(
            &mut fast_path_rows,
            0.0,
            1.0,
            2,
            3,
            true,
            1e-9,
        );
        assert!(max_fast.is_infinite() && max_fast.is_sign_positive());
        assert!(min_fast.is_nan());

        let mut fallback_rows = vec![
            (1.0, 0.0, 1.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 1.0),
            (0.0, -1.0, -3.0),
        ];
        let (max_fallback, min_fallback) = backward_bound_a_next::<false, true>(
            &mut fallback_rows,
            0.0,
            1.0,
            2,
            0,
            false,
            1e-9,
        );
        assert!(max_fallback.is_infinite() && max_fallback.is_sign_positive());
        assert!(min_fallback.is_nan());
    }
}
