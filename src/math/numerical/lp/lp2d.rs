//! Incremental LP2D with a dedicated engineering-tolerance reduction.
//!
//! Coefficients/objectives and active rows must be scaled so their norms and
//! elimination intermediates are finite and representable. A positive infinite
//! RHS denotes an absent constraint. This kernel does not validate arbitrary
//! binary64 data on every row. Working cancellation/interval allowances retain
//! the existing engineering convention; no exact-arithmetic refinement is used.

use super::{
    CCW_ERRBOUND_A, EPS_ROUNDING, EPS_ZERO, IndexLpIncCollector, LP_BOUND, LP_BOX_GROWTH,
    LP_BOX_SATURATION, Lp1dIncCollector, Lp1dKey, Lp2dIncCollector, LpToleranceOptions,
    SilentLpIncCollector,
};
use crate::math::float::FloatMulAdd;

/// Whether a two-dimensional answer sits on the current artificial box.
#[inline(always)]
fn lp_2d_saturated(x: f64, y: f64, bound: f64) -> bool {
    let edge = LP_BOX_SATURATION * bound;
    !(x.abs() < edge && y.abs() < edge)
}

/// Normalize engineering rows; preserve constant RHS values so the
/// solver applies its existing feasibility tolerance to zero rows.
pub(crate) fn normalize_lp2d(a_b: &mut [(f64, f64, f64)]) {
    for w in a_b.iter_mut() {
        let norm = (w.0.madd(w.0, w.1 * w.1)).sqrt();
        *w = if norm > 0.0 && norm.is_finite() {
            let norm_inv = 1.0 / norm;
            (w.0 * norm_inv, w.1 * norm_inv, w.2 * norm_inv)
        } else {
            normalize_lp2d_extreme(*w)
        };
    }
}

/// Preserve an exceptional finite row when squaring its normal overflowed
/// or underflowed. Only the existing exceptional branch calls this helper;
/// ordinary normalization retains its original arithmetic and predicates.
/// Unit-normal RHS values must fit the caller's floating-point input range.
#[cold]
#[inline(never)]
fn normalize_lp2d_extreme((a, b, rhs): (f64, f64, f64)) -> (f64, f64, f64) {
    if !a.is_finite() || !b.is_finite() || rhs.is_nan() || rhs == f64::NEG_INFINITY {
        return (0.0, 0.0, -f64::MAX);
    }
    let scale = a.abs().max(b.abs());
    if scale == 0.0 {
        // A true constant row keeps its original absolute feasibility budget.
        return (0.0, 0.0, rhs);
    }
    if rhs == f64::INFINITY {
        return (0.0, 0.0, 0.0); // Existing absent-upper-row convention.
    }
    let (x, y) = (a / scale, b / scale);
    let norm = x.hypot(y);
    let rhs_ratio = rhs / scale;
    let normalized_rhs = if rhs_ratio.is_finite() {
        rhs_ratio / norm
    } else {
        // A premature rhs/scale overflow can disappear after division by norm.
        (rhs / norm) / scale
    };
    if normalized_rhs == f64::INFINITY {
        // Clamp an overflowing positive normalized RHS to the largest finite value.
        (x / norm, y / norm, f64::MAX)
    } else if !normalized_rhs.is_finite() {
        (0.0, 0.0, -f64::MAX)
    } else {
        let normalized_rhs = if normalized_rhs == 0.0 && rhs < 0.0 {
            -f64::from_bits(1)
        } else {
            normalized_rhs
        };
        (x / norm, y / norm, normalized_rhs)
    }
}

/// Relative tolerance for calling a cancelled coefficient zero.
///
/// The coefficient reaching [`lp_1d_reduced_core`] from [`incre_step_2d`] is a
/// difference of two products, so this is the same question [`solve_2x2`](crate::math::numerical::solve_2x2) asks of
/// its determinant and takes the same bound.
const LP1D_CANCEL_EPS: f64 = CCW_ERRBOUND_A;

/// How many times a row found violated after the incremental pass may be
/// reprocessed. Exact arithmetic needs one; the rest is room for rounding to
/// bounce a pair of rows against each other.
const MAX_DEFERRED_ROUNDS: usize = 4;

/// Target a smaller residual than the public feasibility tolerance when the
/// rare degeneracy recovery path has already paid for a full prefix scan.  The
/// remaining margin lets later reductions accumulate some rounding without
/// immediately turning the repaired row into another violation.
const LP2D_REPAIR_TOL_SCALE: f64 = 0.25;

/// One incremental step: pin row `row` as an equality and optimize along it
/// subject to rows `0..upto`, moving `(x, y)` onto the result.
///
/// Returns `false` when that reveals the system to be infeasible.
///
/// `upto` is separate from `row` so the same step serves both phases: during
/// the forward pass a row is optimized against the rows already seen, and
/// during the deferred correction against all of them.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
fn incre_step_2d<C: Lp2dIncCollector>(
    a_b: &[(f64, f64, f64)],
    row: usize,
    upto: usize,
    x: &mut f64,
    y: &mut f64,
    epsilon: f64,
    tol_1d: &LpToleranceOptions,
    collector: &mut C,
    bound: f64,
) -> bool {
    let (a, b, c) = a_b[row];
    let i = row;
    if a == 0.0 && b == 0.0 {
        // 0 <= c
        return c >= -epsilon;
    }
    if a.abs() > b.abs() {
        // a*x + b*y == c
        // x == c/a - (b/a)*y == p*y - q
        let a_inv = 1.0 / a;
        let p = -b * a_inv;
        let q = -c * a_inv;
        // a_*x + b_*y <= c_
        // a_ * (p*y - q) + b_*y <= c_
        // (a_*p + b_)*y <= c_ + a_*q
        let (ymax, _) = lp_1d_reduced_core::<_, true>(
            a_b.iter().take(upto).map(|&(a_, b_, c_)| {
                let term = a_ * p;
                (a_.madd(p, b_), a_.madd(q, c_), term.abs() + b_.abs())
            }),
            tol_1d,
            &mut *collector,
        );
        if ymax.is_nan() {
            return false;
        }
        *y = ymax.min(*y);
        *x = p.madd(*y, -q);
        collector.collect_2d_id1(i);
        return true;
    }
    // a*x + b*y == c
    // y == c/b - (a/b)*x == p*x - q
    let b_inv = 1.0 / b;
    let p = -a * b_inv;
    let q = -c * b_inv;
    // a_*x + b_*y <= c_
    // a_ * x + b_ * (p*x - q) <= c_
    // (a_ + b_*p)*x <= c_ + b_*q
    let (mut xmax, mut xmin) = lp_1d_reduced_core::<_, false>(
        a_b.iter().take(upto).map(|(a_, b_, c_)| {
            let term = b_ * p;
            (b_.madd(p, *a_), b_.madd(q, *c_), a_.abs() + term.abs())
        }),
        tol_1d,
        &mut *collector,
    );
    // Unordered bounds enter the existing exceptional branch too, without
    // adding separate NaN checks to every ordinary pivot.
    if !(xmin <= xmax) {
        if xmax.is_nan() || xmin.is_nan() {
            collector.clear();
            return false;
        }
        // `xmax`/`xmin` bound the same variable `x`, so the inconsistency
        // `xmin - xmax` lives in `x` units and the tolerance must be applied there.
        if xmin - xmax > epsilon.max(EPS_ROUNDING * (xmin.abs() + xmax.abs())) {
            collector.clear();
            collector.collect_2d_id0(i);
            return false;
        }
        xmax = 0.5_f64.madd(xmax, 0.5 * xmin);
        xmin = xmax;
    }
    *x = if p > 0.0 {
        collector.collect_2d_id1(i);
        if xmax.is_finite() {
            xmax
        } else {
            xmin.max(bound)
        }
    } else if p < 0.0 {
        collector.collect_2d_id0(i);
        if xmin.is_finite() {
            xmin
        } else {
            xmax.min(-bound)
        }
    } else if xmin > 0.0 {
        collector.collect_2d_id0(i);
        xmin
    } else if xmax < 0.0 {
        collector.collect_2d_id1(i);
        xmax
    } else {
        collector.clear();
        collector.collect_2d_id0(i);
        0.0
    };
    *y = p.madd(*x, -q);
    true
}

/// Project only the non-objective coordinate while keeping the current objective
/// value.  The returned point satisfies `rows[..upto]` within `epsilon`.
///
/// In exact arithmetic, if `(x, y)` is optimal for the old prefix, any feasible
/// `(x_new, y)` is also optimal after adding rows: the feasible set only shrank,
/// while its old upper bound `y` is still attained.  Here the same argument is
/// used with the solver's advertised residual tolerance, so the projection adds
/// no objective loss and restores the corresponding numerical invariant.
#[cold]
#[inline(never)]
fn project_x_at_fixed_y(
    a_b: &[(f64, f64, f64)],
    upto: usize,
    x: f64,
    y: f64,
    epsilon: f64,
) -> Option<f64> {
    // The common degeneracy needs no coordinate change at all.  Check this
    // before constructing the interval so a rounded `c + epsilon` cannot lose
    // a tolerance that the solver's own residual test can still see.
    if x.is_finite()
        && a_b
            .iter()
            .take(upto)
            .all(|&(a, b, c)| a.madd(x, b * y) - c <= epsilon)
    {
        return Some(x);
    }

    let mut xmin = f64::NEG_INFINITY;
    let mut xmax = f64::INFINITY;

    for &(a, b, c) in a_b.iter().take(upto) {
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return None;
        }
        // At fixed y, a*x + b*y <= c + epsilon is a one-dimensional
        // interval. Evaluate its residual with the selected multiply-add policy.
        let rhs = (-b).madd(y, c + epsilon);
        if !rhs.is_finite() {
            return None;
        }
        if a > 0.0 {
            xmax = xmax.min(rhs / a);
        } else if a < 0.0 {
            xmin = xmin.max(rhs / a);
        } else if rhs < 0.0 {
            return None;
        }
    }
    if xmin > xmax {
        return None;
    }

    let is_prefix_feasible = |x_test: f64| {
        x_test.is_finite()
            && a_b
                .iter()
                .take(upto)
                .all(|&(a, b, c)| a.madd(x_test, b * y) - c <= epsilon)
    };

    // Usually the old x is already in the interval (the motivating case is a
    // one-ulp disagreement between equivalent evaluation orders).  Trying the
    // projection and then interior/end-point alternatives also covers a bound
    // rounded by one operation in the opposite direction from the final check.
    let projected = x.max(xmin).min(xmax);
    if is_prefix_feasible(projected) {
        return Some(projected);
    }
    if xmin.is_finite() && xmax.is_finite() {
        let midpoint = 0.5_f64.madd(xmin, 0.5 * xmax);
        if is_prefix_feasible(midpoint) {
            return Some(midpoint);
        }
    }
    if is_prefix_feasible(xmin) {
        return Some(xmin);
    }
    if is_prefix_feasible(xmax) {
        return Some(xmax);
    }
    None
}

/// Check that a trial collector describes active rows whose normal cone
/// supports the `+y` objective.  A lone row is also valid when its positive
/// y-normal combines with the solver's implicit x box; `y == LP_BOUND` is the
/// corresponding implicit objective-bound case.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn active_basis_supports_max_y(
    a_b: &[(f64, f64, f64)],
    upto: usize,
    selected_row: usize,
    x: f64,
    y: f64,
    epsilon: f64,
    ids: (usize, usize),
    bound: f64,
) -> bool {
    let valid0 = ids.0 < upto;
    let valid1 = ids.1 < upto;
    if (!valid0 && !valid1)
        || (selected_row != ids.0 && selected_row != ids.1)
        || (valid0 && (a_b[ids.0].0.madd(x, a_b[ids.0].1 * y) - a_b[ids.0].2).abs() > epsilon)
        || (valid1 && (a_b[ids.1].0.madd(x, a_b[ids.1].1 * y) - a_b[ids.1].2).abs() > epsilon)
    {
        return false;
    }

    if !valid0 || !valid1 || ids.0 == ids.1 {
        let id = if valid0 { ids.0 } else { ids.1 };
        let (a, b, _) = a_b[id];
        return y == bound
            || (b > 0.0 && (a == 0.0 || (a > 0.0 && x == -bound) || (a < 0.0 && x == bound)));
    }

    let (n0, n1) = (a_b[ids.0], a_b[ids.1]);
    let (p, q) = (n0.0 * n1.1, n0.1 * n1.0);
    let det = p - q;
    if !det.is_finite() || det.abs() <= CCW_ERRBOUND_A * (p.abs() + q.abs()) {
        return false;
    }
    // [n0 n1] * lambda = (0, 1).  Nonnegative multipliers are the
    // two-dimensional KKT/normal-cone certificate for maximizing y.
    let (lambda0, lambda1) = (-n1.0 / det, n0.0 / det);
    lambda0.is_finite() && lambda1.is_finite() && lambda0 >= 0.0 && lambda1 >= 0.0
}

/// Deterministically search a prefix by trying every possible active boundary.
/// This is quadratic in the slow path, but each returned candidate has passed
/// the full residual check and an active-basis certificate.  Numerical failure
/// of every candidate is still reported to the caller rather than described as
/// a proof that the mathematical LP is infeasible.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rebuild_2d_prefix(
    a_b: &[(f64, f64, f64)],
    upto: usize,
    x_upper: f64,
    y_upper: f64,
    y_floor: f64,
    epsilon: f64,
    tol_1d: &LpToleranceOptions,
    bound: f64,
) -> Option<(f64, f64, (usize, usize))> {
    let mut best: Option<(f64, f64, (usize, usize))> = None;
    for row in 0..upto {
        let (a_row, b_row, c_row) = a_b[row];
        if a_row == 0.0 && b_row == 0.0 {
            // This row has no boundary that could support an optimum.
            continue;
        }
        let (mut x_trial, mut y_trial) = (x_upper, y_upper);
        let mut trial_collector = IndexLpIncCollector::new();
        if !incre_step_2d(
            a_b,
            row,
            upto,
            &mut x_trial,
            &mut y_trial,
            epsilon,
            tol_1d,
            &mut trial_collector,
            bound,
        ) || !x_trial.is_finite()
            || !y_trial.is_finite()
            || y_trial < y_floor
            || y_trial > y_upper
            || (a_row.madd(x_trial, b_row * y_trial) - c_row).abs() > epsilon
            || a_b
                .iter()
                .take(upto)
                .any(|&(a, b, c)| a.madd(x_trial, b * y_trial) - c > epsilon)
        {
            continue;
        }
        // Downstream indexed callers require the first id to be the real row
        // in a one-row basis; preserve both positions for a two-row basis.
        let ids = if trial_collector.id.0 >= upto && trial_collector.id.1 < upto {
            (trial_collector.id.1, trial_collector.id.0)
        } else {
            (trial_collector.id.0, trial_collector.id.1)
        };
        if !active_basis_supports_max_y(a_b, upto, row, x_trial, y_trial, epsilon, ids, bound) {
            continue;
        }
        // `y_upper` came from the optimum of the previous prefix.  Adding a
        // row cannot improve it, so attaining the same value proves that no
        // later candidate can win and avoids the quadratic tail in the common
        // redundant-row recovery.
        if y_trial == y_upper {
            return Some((x_trial, y_trial, ids));
        }
        if best.is_none_or(|(_, y_best, _)| y_trial > y_best) {
            best = Some((x_trial, y_trial, ids));
        }
    }
    best
}

/// Recover a tolerance-verified optimum/basis candidate for `a_b[..upto]` after
/// the usual pivot failed.  An arbitrary feasible projection is never returned:
/// either the old objective level remains attainable, or the active-boundary
/// scan supplies a verified basis that can be committed to the real collector.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn recover_2d_prefix<C: Lp2dIncCollector>(
    a_b: &[(f64, f64, f64)],
    upto: usize,
    x: f64,
    y: f64,
    epsilon: f64,
    tol_1d: &LpToleranceOptions,
    collector: &mut C,
    bound: f64,
) -> Option<(f64, f64)> {
    let fixed_y_repair = project_x_at_fixed_y(a_b, upto, x, y, epsilon);
    let x_seed = fixed_y_repair.unwrap_or(x);
    let y_floor = if fixed_y_repair.is_some() {
        // The old y is still both an upper bound and an attainable lower
        // bound. Permit only the recovery tolerance of reconstruction drift.
        y - epsilon
    } else {
        f64::NEG_INFINITY
    };

    if let Some((x_rebuilt, y_rebuilt, ids)) =
        rebuild_2d_prefix(a_b, upto, x_seed, y, y_floor, epsilon, tol_1d, bound)
    {
        // All numeric work above used a private collector. Commit the verified
        // basis only after a winner exists, so failed recovery is transactional
        // with respect to the caller's active-set state.
        collector.clear();
        if ids.0 < upto {
            collector.collect_2d_id0(ids.0);
        }
        if ids.1 < upto {
            collector.collect_2d_id1(ids.1);
        }
        return Some((x_rebuilt, y_rebuilt));
    }

    // If no alternate boundary survived numerically but the unchanged point
    // itself passed the complete prefix check, retaining it is still a valid
    // tolerance-level certificate and leaves the old collector untouched.
    if fixed_y_repair == Some(x) {
        return Some((x, y));
    }
    None
}

/// Linear programming in 2D plane based on incremental method (only maximize Y).
/// max Y, s.t. Ab[i].0*X+Ab[i].1*Y<=Ab[i].2
/// return (X,Y)
///
/// `bound` is only an initial numerical scale. A successful interior answer
/// keeps the established fast path; saturation or failure enters the box-free
/// recovery. No finite cap can be published as an unbounded objective.
#[inline(always)]
fn lp_2d_incre_max_y_core<
    C: Lp2dIncCollector,
    W: WarmStartLp2d,
>(
    a_b: &mut [(f64, f64, f64)],
    warm_start: &W,
    tol: &LpToleranceOptions,
    mut collector: C,
    bound: f64,
) -> (f64, f64) {
    let mut saturated = true;
    collector.clear();
    let (x, y) = lp_2d_incre_max_y_once(
        a_b,
        warm_start,
        tol,
        &mut collector,
        bound,
        &mut saturated,
    );
    if !saturated {
        return (x, y);
    }
    lp_2d_incre_max_y_state(a_b, warm_start, tol, collector).point_or_status()
}

/// One solve of [`lp_2d_incre_max_y_core`] over a fixed box; `saturated`
/// reports whether the answer sits on that box.
#[inline(always)]
fn lp_2d_incre_max_y_once<
    C: Lp2dIncCollector,
    W: WarmStartLp2d,
>(
    a_b: &mut [(f64, f64, f64)],
    warm_start: &W,
    tol: &LpToleranceOptions,
    mut collector: C,
    bound: f64,
    saturated: &mut bool,
) -> (f64, f64) {
    // An early failure must reach the outer box-free recovery too.
    *saturated = true;
    let epsilon = tol.feas_tol;
    if a_b.len() <= 1 && warm_start.finite_prefix().is_none() {
        if a_b.len() == 1 {
            let a_b_0 = a_b.first().unwrap();
            if a_b_0.0.abs() < EPS_ZERO && a_b_0.1 > EPS_ZERO {
                // Unbounded
                return (f64::NAN, a_b_0.2 / a_b_0.1);
            }
        }
        // Infeasible
        return (f64::NAN, f64::NAN);
    }

    let mut bound = bound;
    let (mut x, mut y) = warm_start.get_initial_point();
    if x.is_finite() && y.is_finite() && (x.abs() > bound || y.abs() > bound) {
        // A warm start is the optimum of its prefix over the box that solve
        // was posed over; this solve must not pose a smaller one.
        bound = LP_BOX_GROWTH * x.abs().max(y.abs());
    }
    if warm_start.uses_bound_sentinel() && y == LP_BOUND && bound > LP_BOUND {
        // The sentinel "start beyond the set" has to sit on the box edge that
        // is actually in use, or it is below the optimum and the solver, which
        // only ever moves down, returns the sentinel itself.
        y = bound;
    }
    warm_start.seed_collector(&mut collector);
    let tol_1d = LpToleranceOptions::with_feas_tol(epsilon * tol.reduce_dim_scale);
    let mut feasible = true;
    for (i, &(a, b, c)) in warm_start.iter_skip(a_b.iter().enumerate()) {
        // a*x + b*y <= c, up to the rounding level of the terms.
        let ax = a * x;
        let by = b * y;
        let residual = ax + by - c;
        if residual > EPS_ROUNDING * (ax.abs() + by.abs() + c.abs()) {
            // Keep the strict incremental pivot for every genuine violation:
            // even a small normal residual can move the objective appreciably
            // when this row is nearly parallel to the objective.  The tolerance
            // is used only to adjudicate a failed reduction.  In that case the
            // current point already satisfies the new row to the solver's
            // advertised accuracy, whereas declaring the whole prefix
            // infeasible would amplify roundoff between almost coincident rows.
            //
            // Keep the gray trial private so a rejected step is transactional;
            // `lp_1d_reduced_core` may update active indices before discovering that its
            // interval is empty.
            if residual <= epsilon {
                let (mut x_trial, mut y_trial) = (x, y);
                let mut trial_collector = IndexLpIncCollector::new();
                let trial_succeeded = incre_step_2d(
                    a_b,
                    i,
                    i,
                    &mut x_trial,
                    &mut y_trial,
                    epsilon,
                    &tol_1d,
                    &mut trial_collector,
                    bound,
                );
                // Two real normals with strictly same-sign x components cannot
                // support +y without an implicit box face. Reject only this
                // definite false basis; leave other successful trial semantics
                // and the real collector's second pivot unchanged.
                let same_side_basis = if trial_succeeded
                    && trial_collector.id.0 <= i
                    && trial_collector.id.1 <= i
                    && !lp_2d_saturated(x_trial, y_trial, bound)
                {
                    let a0 = a_b[trial_collector.id.0].0;
                    let a1 = a_b[trial_collector.id.1].0;
                    (a0 > 0.0 && a1 > 0.0) || (a0 < 0.0 && a1 < 0.0)
                } else {
                    false
                };
                if !trial_succeeded || same_side_basis {
                    let upto = i + 1;
                    let repair_epsilon = epsilon * LP2D_REPAIR_TOL_SCALE;
                    let repair_tol_1d =
                        LpToleranceOptions::with_feas_tol(repair_epsilon * tol.reduce_dim_scale);
                    if let Some(recovered) = recover_2d_prefix(
                        a_b,
                        upto,
                        x,
                        y,
                        repair_epsilon,
                        &repair_tol_1d,
                        &mut collector,
                        bound,
                    ) {
                        (x, y) = recovered;
                        continue;
                    }

                    // A narrow feasible slice need not have enough floating-
                    // point room for the smaller repair tolerance.  Retrying
                    // with the public tolerance preserves the solver's existing
                    // contract without charging the normal path for recovery.
                    if repair_epsilon != epsilon
                        && let Some(recovered) = recover_2d_prefix(
                            a_b,
                            upto,
                            x,
                            y,
                            epsilon,
                            &tol_1d,
                            &mut collector,
                            bound,
                        )
                    {
                        (x, y) = recovered;
                        continue;
                    }

                    feasible = false;
                    break;
                }
            }
            if !incre_step_2d(
                a_b,
                i,
                i,
                &mut x,
                &mut y,
                epsilon,
                &tol_1d,
                &mut collector,
                bound,
            ) {
                feasible = false;
                break;
            }
        }
    }
    if !feasible {
        collector.clear();
        return (f64::NAN, f64::NAN); // Infeasible
    }

    // Deferred correction. The pass above is optimal for the rows in the order
    // it happened to see them, and a row it processed early can be left
    // violated by a later one when the arithmetic that combined them lost
    // digits. Rather than tightening a tolerance to prevent that, look at the
    // answer and ask which row it violates: that is a comparison between two
    // quantities of the same size, needing no tolerance to interpret, and it is
    // only available once there is an answer to look at.
    //
    // Reprocessing such a row is exact rather than a repair. Seidel's step
    // pins one row as an equality and optimizes along it subject to the rest,
    // which yields the optimum of the whole system whenever the optimum lies on
    // that row -- and it does, precisely because the row is violated at the
    // current point. Taking `a_b.len()` as the horizon rather than the row's
    // own index is what makes "the rest" mean every row.
    //
    // One round suffices in exact arithmetic; the cap is there because rounding
    // can send two rows back and forth.
    // Only a solve that uses all correction rounds reaches the additional
    // final verification; the usual first successful scan still exits here.
    for correction in 0..=MAX_DEFERRED_ROUNDS {
        let mut worst = 0.0;
        let mut worst_row = usize::MAX;
        for (i, &(a, b, c)) in a_b.iter().enumerate() {
            let ax = a * x;
            let by = b * y;
            let excess = ax + by - c - epsilon.max(EPS_ROUNDING * (ax.abs() + by.abs() + c.abs()));
            if excess > worst {
                worst = excess;
                worst_row = i;
            }
        }
        if worst_row == usize::MAX {
            break;
        }
        if correction == MAX_DEFERRED_ROUNDS {
            collector.clear();
            return (f64::NAN, f64::NAN);
        }
        if !incre_step_2d(
            a_b,
            worst_row,
            a_b.len(),
            &mut x,
            &mut y,
            epsilon,
            &tol_1d,
            &mut collector,
            bound,
        ) {
            collector.clear();
            return (f64::NAN, f64::NAN); // Infeasible
        }
    }

    *saturated = lp_2d_saturated(x, y, bound);
    (x, y)
}

/// Linear programming in 2D plane based on incremental method (only maximize Y).
/// max Y, s.t. Ab[i].0*X+Ab[i].1*Y<=Ab[i].2
/// return (X,Y)
pub(crate) fn lp_2d_incre_max_y<W: WarmStartLp2d>(
    a_b: &mut [(f64, f64, f64)],
    warm_start: &W,
    tol: &LpToleranceOptions,
) -> (f64, f64) {
    lp_2d_incre_max_y_core(
        a_b,
        warm_start,
        tol,
        SilentLpIncCollector,
        LP_BOUND,
    )
}

/// Internal state of a box-free 2D solve. The legacy tuple entry points map
/// unbounded objectives to `(NaN, +Inf)` and failures to `(NaN, NaN)`.
/// A finite optimum is allowed to have an unbounded optimal face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::math::numerical) enum Lp2dSolution {
    Optimal((f64, f64)),
    Unbounded {
        point: (f64, f64),
        ray: (f64, f64),
    },
    Infeasible,
    Uncertain,
}

impl Lp2dSolution {
    #[inline]
    fn point_or_status(self) -> (f64, f64) {
        match self {
            Self::Optimal(point) => point,
            Self::Unbounded { .. } => (f64::NAN, f64::INFINITY),
            Self::Infeasible | Self::Uncertain => (f64::NAN, f64::NAN),
        }
    }
}

#[inline]
fn bin_exp_nonzero(v: f64) -> Option<i32> {
    if v == 0.0 || !v.is_finite() {
        return None;
    }
    let biased = ((v.abs().to_bits() >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let norm = v.abs() * f64::from_bits(0x43f0_0000_0000_0000); // 2^64
        Some((((norm.to_bits() >> 52) & 0x7ff) as i32) - 1023 - 64)
    } else {
        Some(biased - 1023)
    }
}

#[cold]
fn prefix_product_difference_scaled(a: f64, b: f64, c: f64, d: f64) -> f64 {
    use crate::math::numerical::ldexp_f64;
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
        let product = c * d;
        return a.fused_madd(b, -product) - c.fused_madd(d, -product);
    }
    let ab = match (bin_exp_nonzero(a), bin_exp_nonzero(b)) {
        (Some(ea), Some(eb)) => Some((ea, eb)),
        _ => None,
    };
    let cd = match (bin_exp_nonzero(c), bin_exp_nonzero(d)) {
        (Some(ec), Some(ed)) => Some((ec, ed)),
        _ => None,
    };
    match (ab, cd) {
        (None, None) => 0.0,
        (Some((ea, eb)), None) => {
            let ma = ldexp_f64(a, -ea);
            let mb = ldexp_f64(b, -eb);
            ldexp_f64(ma * mb, ea + eb)
        }
        (None, Some((ec, ed))) => {
            let mc = ldexp_f64(c, -ec);
            let md = ldexp_f64(d, -ed);
            -ldexp_f64(mc * md, ec + ed)
        }
        (Some((ea, eb)), Some((ec, ed))) => {
            let e_ab = ea + eb;
            let e_cd = ec + ed;
            let e_top = e_ab.max(e_cd);
            let ma = ldexp_f64(a, -ea);
            let mb = ldexp_f64(b, -eb);
            let mc = ldexp_f64(c, -ec);
            let md = ldexp_f64(d, -ed);
            let shift_ab = e_ab - e_top; // <= 0
            let shift_cd = e_cd - e_top; // <= 0
            let (sa, sb) = (ldexp_f64(ma, shift_ab / 2), ldexp_f64(mb, shift_ab - shift_ab / 2));
            let (sc, sd) = (ldexp_f64(mc, shift_cd / 2), ldexp_f64(md, shift_cd - shift_cd / 2));
            let product = sc * sd;
            let diff = sa.fused_madd(sb, -product) - sc.fused_madd(sd, -product);
            ldexp_f64(diff, e_top)
        }
    }
}

/// Difference of original-coefficient products used by original-coordinate
/// LP solves, boundary reductions, and vertex recovery. Forming the products
/// before division preserves parallel rows and lets compensation retain a
/// tiny determinant even when the two rounded products happen to agree.
/// The default-target filter below permits a rounding-scale local value error;
/// reconstructed solutions still require acceptance against original row budgets.
#[inline]
pub(in crate::math::numerical) fn prefix_product_difference(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let product = c * d;
    // Hardware-FMA builds keep the compensated expression without a filter.
    // Other builds avoid two library calls away from cancellation. Under the
    // admitted finite binary64 range, 64u (u = EPSILON/2) conservatively bounds
    // the local relative error. Coordinate reconstruction can amplify it, so
    // this is not a substitute for the caller's original-row acceptance check.
    // No near-zero coefficient or determinant is discarded by this filter.
    #[cfg(not(all(feature = "fma", target_feature = "fma")))]
    {
        let left = a * b;
        let difference = left - product;
        let magnitude = left.abs() + product.abs();
        if left.is_finite()
            && product.is_finite()
            && difference.is_finite()
            && difference.abs() > 0.125 * magnitude
            && magnitude >= f64::MIN_POSITIVE
        {
            return difference;
        }
    }
    let res = a.fused_madd(b, -product) - c.fused_madd(d, -product);
    if (!res.is_finite() || !product.is_finite())
        && a.is_finite()
        && b.is_finite()
        && c.is_finite()
        && d.is_finite()
    {
        return prefix_product_difference_scaled(a, b, c, d);
    }
    res
}

/// Solve the entire old prefix restricted to the new row's boundary. A ray
/// in that one-dimensional section is mapped as a direction, without the
/// boundary's affine offset.
fn boundary_prefix_2d<C: Lp2dIncCollector>(
    rows: &[(f64, f64, f64)],
    row: usize,
    tol: &LpToleranceOptions,
    collector: &mut C,
) -> Lp2dSolution {
    let (a, b, rhs) = rows[row];
    let eliminate_x = a.abs() > b.abs();
    let (pivot, other) = if eliminate_x { (a, b) } else { (b, a) };
    if pivot == 0.0 {
        return if rhs >= -tol.feas_tol {
            Lp2dSolution::Uncertain
        } else {
            Lp2dSolution::Infeasible
        };
    }
    let inverse = 1.0 / pivot;
    if !inverse.is_finite() {
        return Lp2dSolution::Uncertain;
    }
    collector.clear();
    let (upper, lower) = lp_1d_reduced_core::<_, true>(
        rows[..row].iter().map(|&(a, b, c)| {
            let (dependent, free) = if eliminate_x { (a, b) } else { (b, a) };
            // Multiply the original rows before dividing by the pivot. Using
            // a rounded slope here would make proportional rows look like a
            // narrow wedge. The pivot division restores the previous row's
            // units, including its existing scalar feasibility allowance.
            (
                prefix_product_difference(pivot, free, dependent, other) * inverse,
                prefix_product_difference(pivot, c, dependent, rhs) * inverse,
                0.0,
            )
        }),
        tol,
        &mut *collector,
    );
    if lower.is_nan() || upper.is_nan() {
        collector.clear();
        // A failed floating reduction does not certify mathematical emptiness.
        return Lp2dSolution::Uncertain;
    }
    let objective = if eliminate_x {
        1
    } else if a == 0.0 {
        0
    } else if (a > 0.0) == (b > 0.0) {
        -1
    } else {
        1
    };
    #[allow(clippy::comparison_chain)]
    let (parameter, direction) = if objective > 0 {
        collector.collect_2d_id1(row);
        if upper.is_finite() {
            (upper, 0.0)
        } else {
            (0.0_f64.max(lower).min(upper), 1.0)
        }
    } else if objective < 0 {
        collector.collect_2d_id0(row);
        if lower.is_finite() {
            (lower, 0.0)
        } else {
            (0.0_f64.max(lower).min(upper), -1.0)
        }
    } else {
        // The boundary fixes y. Any finite point in the interval
        // suffices; no artificial endpoint exists.
        collector.clear();
        collector.collect_2d_id0(row);
        (0.0_f64.max(lower).min(upper), 0.0)
    };
    let dependent = (-other).madd(parameter, rhs) * inverse;
    let point = if eliminate_x {
        (dependent, parameter)
    } else {
        (parameter, dependent)
    };
    if !point.0.is_finite() || !point.1.is_finite() {
        collector.clear();
        return Lp2dSolution::Uncertain;
    }
    if direction == 0.0 {
        Lp2dSolution::Optimal(point)
    } else {
        collector.clear();
        // A ray has no required length. Keep the original normal's tangent
        // instead of dividing it by the pivot, so parallel-row derivatives
        // remain determinants of their original coefficients.
        let ray = if a > 0.0 { (-b, a) } else { (b, -a) };
        Lp2dSolution::Unbounded {
            point,
            ray,
        }
    }
}

/// Process only the initially unbounded part of `max y`. Once a finite
/// optimum exists it can never become unbounded after adding constraints,
/// so the ordinary finite-point loop takes over at the returned row index.
/// The point and ray occupy fixed stack storage; rows are never reordered.
fn initialize_max_y_2d<C: Lp2dIncCollector>(
    rows: &[(f64, f64, f64)],
    tol: &LpToleranceOptions,
    collector: &mut C,
) -> (Lp2dSolution, usize) {
    let mut point = (0.0, 0.0);
    let mut ray = (0.0, 1.0);
    for (index, &(a, b, rhs)) in rows.iter().enumerate() {
        // The production input contract already requires finite coefficients.
        // A positive infinite RHS is the existing absent-row convention.
        if rhs == f64::INFINITY {
            continue;
        }
        if a == 0.0 && b == 0.0 {
            if rhs < -tol.feas_tol {
                return (Lp2dSolution::Infeasible, index + 1);
            }
            continue;
        }
        // A small positive derivative can close a very large finite set.
        // Keep its represented sign; no geometric zero threshold is used.
        // The initial ray is vertical. Its derivative is one product, with
        // no subtraction or cancellation to compensate.
        let derivative = if ray.0 == 0.0 {
            b * ray.1
        } else {
            prefix_product_difference(a, ray.0, -b, ray.1)
        };
        // A positive derivative always requires the boundary solve below;
        // evaluating the current point and its allowance cannot change that.
        if derivative <= 0.0 {
            let (ax, by) = (a * point.0, b * point.1);
            let residual = ax + by - rhs;
            let allowance = tol
                .feas_tol
                .max(EPS_ROUNDING * (ax.abs() + by.abs() + rhs.abs()));
            if derivative < 0.0 {
                if residual > allowance {
                    let step = -residual / derivative;
                    point = (step.madd(ray.0, point.0), step.madd(ray.1, point.1));
                    if !point.0.is_finite() || !point.1.is_finite() {
                        return (Lp2dSolution::Uncertain, index + 1);
                    }
                }
                continue;
            }
            if residual <= allowance {
                continue;
            }
        }
        // Merely truncating this ray would be wrong: the whole old prefix can
        // contain another improving direction. Solve its complete section.
        match boundary_prefix_2d(rows, index, tol, collector) {
            Lp2dSolution::Unbounded {
                point: next_point,
                ray: next_ray,
            } => {
                point = next_point;
                ray = next_ray;
            }
            result => return (result, index + 1),
        }
    }
    let result = verify_unbounded_2d(rows, tol, point, ray);
    (result, rows.len())
}

/// Only a final unbounded result reaches this check. Ordinary compact LPs
/// enter the finite loop earlier and pay no additional complete traversal.
/// A direction with a positive represented derivative is not a recession
/// witness, even when its violation would fit a physical row allowance.
#[cold]
#[inline(never)]
fn verify_unbounded_2d(
    rows: &[(f64, f64, f64)],
    tol: &LpToleranceOptions,
    point: (f64, f64),
    ray: (f64, f64),
) -> Lp2dSolution {
    if !point.0.is_finite()
        || !point.1.is_finite()
        || !ray.0.is_finite()
        || !ray.1.is_finite()
        || ray.1 <= 0.0
    {
        return Lp2dSolution::Uncertain;
    }
    for &(a, b, rhs) in rows {
        if rhs == f64::INFINITY {
            continue;
        }
        let (ax, by) = (a * point.0, b * point.1);
        let allowance = tol
            .feas_tol
            .max(EPS_ROUNDING * (ax.abs() + by.abs() + rhs.abs()));
        let derivative = prefix_product_difference(a, ray.0, -b, ray.1);
        if !derivative.is_finite() || derivative > 0.0 || ax + by - rhs > allowance {
            return Lp2dSolution::Uncertain;
        }
    }
    Lp2dSolution::Unbounded {
        point,
        ray,
    }
}

/// Cold box-free initialization. A real finite prefix reuses the normal
/// finite loop with an infinite internal bound; no second finite kernel exists.
#[cold]
#[inline(never)]
fn lp_2d_incre_max_y_state<
    C: Lp2dIncCollector,
    W: WarmStartLp2d,
>(
    rows: &mut [(f64, f64, f64)],
    warm_start: &W,
    tol: &LpToleranceOptions,
    mut collector: C,
) -> Lp2dSolution {
    collector.clear();
    let (initial, processed) = if let Some((point, skip, _)) = warm_start.finite_prefix() {
        warm_start.seed_collector(&mut collector);
        (Lp2dSolution::Optimal(point), skip)
    } else {
        initialize_max_y_2d(rows, tol, &mut collector)
    };
    match initial {
        Lp2dSolution::Optimal(point) => {
            // The initializer has already supplied the real active sources.
            // Unused slots leave those collector entries untouched.
            let prefix = Lp2dFinitePrefix {
                x0: point,
                skip: processed,
                active: (usize::MAX, usize::MAX),
            };
            let mut ignored_saturation = false;
            let (x, y) = lp_2d_incre_max_y_once(
                rows,
                &prefix,
                tol,
                &mut collector,
                f64::INFINITY,
                &mut ignored_saturation,
            );
            if x.is_finite() && y.is_finite() {
                Lp2dSolution::Optimal((x, y))
            } else {
                collector.clear();
                Lp2dSolution::Uncertain
            }
        }
        other => {
            collector.clear();
            other
        }
    }
}

/// Linear programming in 1D line.
/// a_b[i].0 * x <= a_b[i].1
/// Return (xmax, xmin) if feasible; otherwise (NaN, NaN).
///
/// Dedicated path for already-rounded 2D elimination expressions. The existing
/// cancellation and interval allowances implement the engineering convention;
/// direct LP1D uses its separate floating-point endpoint kernel.
#[inline(always)]
fn lp_1d_reduced_core<C: Lp1dIncCollector, const AUTONAN: bool>(
    a_b: impl Iterator<Item = (f64, f64, f64)>,
    tol: &LpToleranceOptions,
    mut collector: C,
) -> (f64, f64) {
    let epsilon = tol.feas_tol;
    // Find the maximum y such that a*x <= b
    let mut xmax = f64::INFINITY;
    let mut xmin = -f64::INFINITY;
    // Use the tighter cancellation bound on native rows to preserve narrow wedges.
    let cancel_epsilon = LP1D_CANCEL_EPS;

    for (k, (a, b, cancel_scale)) in C::enumerate(a_b) {
        let coefficient_is_zero = a.abs() <= cancel_epsilon * cancel_scale;
        if coefficient_is_zero {
            // 0 <= b
            if b < -epsilon {
                collector.clear();
                return (f64::NAN, f64::NAN); // Infeasible
            }
        } else if a > 0.0 {
            // x <= x_
            if b < xmax * a {
                xmax = b / a;
                collector.collect_1d_id_max(k.get_key());
            }
        } else {
            // x >= x_
            if b < xmin * a {
                xmin = b / a;
                collector.collect_1d_id_min(k.get_key());
            }
        }
    }
    if AUTONAN {
        if xmin <= xmax + epsilon.max(EPS_ROUNDING * (xmin.abs() + xmax.abs())) {
            if xmin <= xmax {
                (xmax, xmin)
            } else {
                let x = 0.5_f64.madd(xmax, 0.5 * xmin);
                (x, x)
            }
        } else {
            collector.clear();
            (f64::NAN, f64::NAN)
        }
    } else {
        (xmax, xmin)
    }
}

/// Point, processed-row count and active row pair of a real finite prefix.
type Lp2dPrefixState = ((f64, f64), usize, (usize, usize));

/// Warm-start interface for 2D incremental LP.
pub(crate) trait WarmStartLp2d {
    /// Only an explicit real optimum authorizes skipping in box-free recovery.
    #[inline(always)]
    fn finite_prefix(&self) -> Option<Lp2dPrefixState> {
        None
    }
    #[inline(always)]
    fn uses_bound_sentinel(&self) -> bool {
        true
    }
    #[inline(always)]
    fn seed_collector<C: Lp2dIncCollector>(&self, _collector: &mut C) {}
    /// Initial feasible guess.
    fn get_initial_point(&self) -> (f64, f64);
    /// Iterate constraints while skipping known-prefix constraints if desired.
    fn iter_skip<I>(&self, a_b: I) -> impl Iterator<Item = I::Item>
    where
        I: Iterator;
}

/// 2D warm-start policy: always start from default point without skipping.
pub(crate) struct Lp2dNoWarmStart;
impl WarmStartLp2d for Lp2dNoWarmStart {
    #[inline(always)]
    fn get_initial_point(&self) -> (f64, f64) {
        (0.0, LP_BOUND)
    }
    #[inline(always)]
    fn iter_skip<I>(&self, a_b: I) -> impl Iterator<Item = I::Item>
    where
        I: Iterator,
    {
        a_b
    }
}
/// 2D warm-start policy with explicit initial point and skip length.
pub(crate) struct Lp2dWarmStart {
    /// Initial point in transformed 2D LP coordinates.
    pub x0: (f64, f64),
    /// Number of leading constraints to skip.
    pub skip: usize,
}
impl WarmStartLp2d for Lp2dWarmStart {
    #[inline(always)]
    fn get_initial_point(&self) -> (f64, f64) {
        self.x0
    }
    #[inline(always)]
    fn iter_skip<I>(&self, a_b: I) -> impl Iterator<Item = I::Item>
    where
        I: Iterator,
    {
        a_b.skip(self.skip)
    }
}

/// Explicit finite optimum of a real constraint prefix. The builder/caller
/// must prove the point solves `rows[..skip]` for the requested objective.
/// A legacy artificial upper-bound sentinel is not a finite prefix optimum.
/// [`active`](Self::active) contains real row indices, or an out-of-range value for an unused
/// slot; indexed callers must supply the basis they want returned if no pivot
/// is necessary. All fields remain internal to the crate.
pub(crate) struct Lp2dFinitePrefix {
    pub x0: (f64, f64),
    pub skip: usize,
    pub active: (usize, usize),
}

impl WarmStartLp2d for Lp2dFinitePrefix {
    #[inline(always)]
    fn get_initial_point(&self) -> (f64, f64) {
        self.x0
    }
    #[inline(always)]
    fn iter_skip<I>(&self, rows: I) -> impl Iterator<Item = I::Item>
    where
        I: Iterator,
    {
        rows.skip(self.skip)
    }
    #[inline(always)]
    fn uses_bound_sentinel(&self) -> bool {
        false
    }
    #[inline(always)]
    fn seed_collector<C: Lp2dIncCollector>(&self, collector: &mut C) {
        if self.active.0 < self.skip {
            collector.collect_2d_id0(self.active.0);
        }
        if self.active.1 < self.skip {
            collector.collect_2d_id1(self.active.1);
        }
    }
    #[inline(always)]
    fn finite_prefix(&self) -> Option<Lp2dPrefixState> {
        Some((self.x0, self.skip, self.active))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearly_parallel_row_keeps_triangle_optimum() {
        // The first two rows imply y <= 3. The point (1, 3) attains it and
        // satisfies the slightly tilted copy of the first row.
        let mut rows = [
            (1.0, 1.0, 4.0),
            (-1.0, 1.0, 2.0),
            (1.0, 1.0 - f64::EPSILON, 4.0),
        ];
        let tol = LpToleranceOptions::with_feas_tol(1e-12);
        normalize_lp2d(&mut rows);
        let (x, y) = lp_2d_incre_max_y(&mut rows, &Lp2dNoWarmStart, &tol);
        assert!((x - 1.0).abs() <= tol.feas_tol && (y - 3.0).abs() <= tol.feas_tol);
    }

    #[test]
    fn warm_start_recovers_basis_with_nearly_coincident_rows() {
        // Both upper bounds on y meet at (2, 3), the right end of the x interval.
        let delta = 2.0_f64.powi(-40);
        let mut rows = [
            (1.0, 0.0, 2.0),
            (-1.0, 0.0, 0.0),
            (-1.0, 1.0, 1.0),
            (1.0, -1.0, 1.0),
            (-1.0 + delta, 1.0, 1.0 + 2.0 * delta),
            (1.0 - delta, -1.0, 1.0 + 2.0 * delta),
        ];
        normalize_lp2d(&mut rows);
        let tol = LpToleranceOptions::with_feas_tol(1e-8);
        check_warm_start_and_recovery(&mut rows, (2.0, 3.0), &tol);
    }

    #[test]
    fn test_hybrid_finite_prefix_at_old_scale_keeps_its_real_objective() {
        let mut rows = [
            (1.0, 0.0, 1.0),
            (-1.0, 0.0, 1.0),
            (0.0, 1.0, LP_BOUND),
            (0.0, -1.0, 0.0),
        ];
        let prefix = Lp2dFinitePrefix {
            x0: (0.0, LP_BOUND),
            skip: 3,
            active: (2, usize::MAX - 1),
        };
        let point = lp_2d_incre_max_y(
            &mut rows,
            &prefix,
            &LpToleranceOptions::with_feas_tol(0.0),
        );
        assert_eq!(point, (0.0, LP_BOUND));
    }

    #[test]
    fn test_prefix_product_filter_keeps_cancellation_and_extreme_products() {
        let e = f64::EPSILON;
        for (a, b, c, d) in [
            (3.0, 2.0, 6.0, 1.0),
            (1.0 + e, 1.0 - e, 1.0, 1.0),
            (1.0 + e, 1.0, 1.0, 1.0 - e),
            (1.0e-150, 1.0e-150, 1.0e-150, 1.0e-150),
            (0.4, f64::from_bits(1), 0.6, f64::from_bits(1)),
            (1.0e308, 2.0, 1.0e308, 1.5),
        ] {
            let product = c * d;
            let expected = a.mul_add(b, -product) - c.mul_add(d, -product);
            let actual = prefix_product_difference(a, b, c, d);
            assert_eq!(actual.to_bits(), expected.to_bits(), "{a}*{b}-{c}*{d}");
        }
        assert_eq!(
            prefix_product_difference(1.0 + e, 1.0 - e, 1.0, 1.0),
            -e * e
        );
    }

    #[test]
    fn test_prefix_product_filter_well_conditioned_values_remain_machine_close() {
        for (a, b, c, d) in [
            (3.0_f64, 7.0, 2.0_f64, 3.0),
            (3.0, 7.0, 2.0, -3.0),
            (0.1234, 8.213, 0.214, -6.31),
            (1.0e-200, 1.0e-100, 4.0e-200, 1.0e-100),
            (1.0e100, 1.0e100, 3.0e100, -1.0e100),
        ] {
            let product = c * d;
            let expected = a.mul_add(b, -product) - c.mul_add(d, -product);
            let actual = prefix_product_difference(a, b, c, d);
            assert_eq!(actual.is_sign_positive(), expected.is_sign_positive());
            assert!((actual - expected).abs() <= 6.0 * f64::EPSILON * expected.abs());
        }

        let eps = f64::EPSILON;
        let ov = prefix_product_difference(1.0e308, 3.0, 1.0e308, 2.5);
        assert!(ov.is_finite() && (ov - 0.5e308).abs() <= 1e-14 * 0.5e308);
        let ov_cancel = prefix_product_difference(1.0e308, 2.0 + 2.0 * eps, 1.0e308, 2.0);
        let expected = 1.0e308 * (2.0 * eps);
        assert!(
            ov_cancel.is_finite() && (ov_cancel - expected).abs() <= 1e-13 * expected
        );
    }

    #[test]
    fn test_no_box_large_finite_optimum_and_unbounded_optimal_face() {
        let tol = LpToleranceOptions::with_feas_tol(0.0);
        for mut rows in [
            vec![
                (1.0, 0.0, 1.0),
                (-1.0, 0.0, 1.0),
                (0.0, 1.0, 1.0e30),
                (0.0, -1.0, 0.0),
            ],
            vec![(0.0, 1.0, 1.0e30)],
        ] {
            let (x, y) = lp_2d_incre_max_y(&mut rows, &Lp2dNoWarmStart, &tol);
            assert!(x.is_finite());
            assert_eq!(y, 1.0e30);
            assert!(rows.iter().all(|&(a, b, c)| a * x + b * y <= c));
        }
    }

    #[test]
    fn test_no_box_ray_truncation_can_leave_another_improving_ray() {
        let tol = LpToleranceOptions::with_feas_tol(0.0);
        let rows = [(0.0, -1.0, 0.0), (-1.0, 1.0, 0.0)];
        let (result, processed) = initialize_max_y_2d(&rows, &tol, &mut SilentLpIncCollector);
        assert_eq!(processed, 2);
        let Lp2dSolution::Unbounded { point, ray } = result else {
            panic!("{result:?}");
        };
        assert!(ray.1 > 0.0);
        for &(a, b, c) in &rows {
            assert!(a * point.0 + b * point.1 <= c);
            assert!(a * ray.0 + b * ray.1 <= 0.0);
        }
        let mut bounded = [rows[0], rows[1], (1.0, 1.0, 1.0)];
        assert_eq!(
            lp_2d_incre_max_y(&mut bounded, &Lp2dNoWarmStart, &tol),
            (0.5, 0.5)
        );
    }

    #[test]
    fn test_no_box_degenerate_point() {
        let tol = LpToleranceOptions::with_feas_tol(0.0);
        let rows = [
            (1.0, 0.0, 2.0),
            (-1.0, 0.0, -2.0),
            (0.0, 1.0, 3.0),
            (0.0, -1.0, -3.0),
        ];
        let mut rows_copy = rows;
        assert_eq!(
            lp_2d_incre_max_y(&mut rows_copy, &Lp2dNoWarmStart, &tol),
            (2.0, 3.0)
        );
    }

    #[test]
    fn test_no_box_explicit_finite_prefix_keeps_optimum() {
        let tol = LpToleranceOptions::with_feas_tol(0.0);
        let mut rows = [(1.0, 0.0, 1.0), (-1.0, 0.0, 1.0), (2.0, 1.0, 5.0)];
        let seed = Lp2dFinitePrefix {
            x0: (-1.0, 7.0),
            skip: 3,
            active: (1, 2),
        };
        let point = lp_2d_incre_max_y(&mut rows, &seed, &tol);
        assert_eq!(point, (-1.0, 7.0));
    }

    #[test]
    fn test_no_box_parallel_infeasible_and_empty_objective_status() {
        let tol = LpToleranceOptions::with_feas_tol(0.0);
        let mut rows = [(1.0, 0.0, 0.0), (-1.0, 0.0, -1.0)];
        let (x, y) = lp_2d_incre_max_y(&mut rows, &Lp2dNoWarmStart, &tol);
        assert!(x.is_nan() && y.is_nan());
        let mut empty = [];
        let (x, y) = lp_2d_incre_max_y(&mut empty, &Lp2dNoWarmStart, &tol);
        assert!(x.is_nan());
        assert_eq!(y, f64::INFINITY);
    }

    #[test]
    fn test_no_box_proportional_rows_do_not_create_a_finite_prefix() {
        let tol = LpToleranceOptions::with_feas_tol(0.0);
        let prefix = [(3.0, 1.0, 0.0), (6.0, 2.0, 1.0)];
        let (state, processed) = initialize_max_y_2d(&prefix, &tol, &mut SilentLpIncCollector);
        assert_eq!(processed, 2);
        assert!(matches!(state, Lp2dSolution::Unbounded { .. }), "{state:?}");
        let mut rows = [
            prefix[0],
            prefix[1],
            (1.0, 0.0, 1.0),
            (-1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
            (0.0, -1.0, 1.0),
        ];
        let point = lp_2d_incre_max_y(&mut rows, &Lp2dNoWarmStart, &tol);
        assert_eq!(point.1, 1.0, "{point:?}");
        assert!(
            rows.iter()
                .all(|&(a, b, c)| a * point.0 + b * point.1 - c <= 1e-14)
        );
    }

    #[test]
    fn test_no_box_parallel_tightening_keeps_real_sections() {
        let tol = LpToleranceOptions::with_feas_tol(0.0);
        let prefix = [(3.0, 1.0, 2.0), (6.0, 2.0, 1.0)];
        let (state, _) = initialize_max_y_2d(&prefix, &tol, &mut SilentLpIncCollector);
        assert!(matches!(state, Lp2dSolution::Unbounded { .. }), "{state:?}");
        let mut rows = [
            prefix[0],
            prefix[1],
            (1.0, 0.0, 2e16),
            (-1.0, 0.0, 2e16),
            (0.0, 1.0, 4e16),
            (0.0, -1.0, 0.0),
        ];
        assert_eq!(
            lp_2d_incre_max_y(&mut rows, &Lp2dNoWarmStart, &tol).1,
            4e16
        );
    }

    #[test]
    fn test_no_box_true_sub_ulp_product_determinant_keeps_large_finite_optimum() {
        let tol = LpToleranceOptions::with_feas_tol(0.0);
        let epsilon = f64::EPSILON;
        // The two rounded products agree, but their exact difference is eps^2.
        // Calling it zero would turn this bounded wedge into an unbounded set.
        let mut rows = [
            (1.0 + epsilon, 1.0, 0.0),
            (-1.0, -1.0 + epsilon, 1.0),
            (1.0, 0.0, 1e32),
            (-1.0, 0.0, 1e32),
            (0.0, 1.0, 1e32),
            (0.0, -1.0, 0.0),
        ];
        let expected = (1.0 + epsilon) / (epsilon * epsilon);
        let point = lp_2d_incre_max_y(&mut rows, &Lp2dNoWarmStart, &tol);
        assert!(
            (point.1 / expected - 1.0).abs() < 8.0 * f64::EPSILON,
            "{point:?} != {expected}"
        );
        assert!(rows.iter().all(|&(a, b, c)| {
            let ax = a * point.0;
            let by = b * point.1;
            ax + by - c <= EPS_ROUNDING * (ax.abs() + by.abs() + c.abs())
        }));
    }

    #[test]
    fn test_no_box_native_narrow_wedge_keeps_real_coefficient() {
        let delta = 2.0_f64.powi(-44);
        let q = 2.0_f64.powi(18);
        let bound = 2.0 * q;
        let mut rows = [
            (1.0, 0.0, bound),
            (-1.0, 0.0, bound),
            (0.0, 1.0, bound),
            (0.0, -1.0, bound),
            (-1.0, -1.0, 0.0),
            (1.0, 1.0 + delta, -delta * q),
        ];
        let (x, y) = lp_2d_incre_max_y(
            &mut rows,
            &Lp2dNoWarmStart,
            &LpToleranceOptions::with_feas_tol(1e-9),
        );
        assert!((x - q).abs() < 1e-6 && (y + q).abs() < 1e-6, "{x} {y}");
    }

    #[test]
    fn test_single_active_basis_requires_a_real_objective_normal() {
        let missing = IndexLpIncCollector::new().id.1;
        assert!(!active_basis_supports_max_y(
            &[(1.0, 1.0, 0.0)],
            1,
            0,
            0.0,
            0.0,
            0.0,
            (0, missing),
            f64::INFINITY,
        ));
        assert!(!active_basis_supports_max_y(
            &[(1.0, 1.0, -LP_BOUND)],
            1,
            0,
            -LP_BOUND,
            0.0,
            0.0,
            (0, missing),
            f64::INFINITY,
        ));
    }

    #[test]
    fn test_native_narrow_wedge_keeps_real_coefficient() {
        let delta = 2.0_f64.powi(-44);
        let q = 2.0_f64.powi(18);
        let bound = 2.0 * q;
        let mut rows = [
            (1.0, 0.0, bound),
            (-1.0, 0.0, bound),
            (0.0, 1.0, bound),
            (0.0, -1.0, bound),
            (-1.0, -1.0, 0.0),
            (1.0, 1.0 + delta, -delta * q),
        ];
        // A wider cancellation allowance would erase delta from these
        // pre-scaled rows and declare this compact set empty.
        let (x, y) = lp_2d_incre_max_y(
            &mut rows,
            &Lp2dNoWarmStart,
            &LpToleranceOptions::with_feas_tol(EPS_ZERO),
        );
        assert!((x - q).abs() < 1e-6 && (y + q).abs() < 1e-6);
    }

    #[test]
    fn test_constant_rows_use_the_engineering_feasibility_budget() {
        let tol = LpToleranceOptions::with_feas_tol(1.0e-8);
        for rhs in [-1.0e-16, -1.0] {
            let mut rows = [
                (0.0, 0.0, rhs),
                (0.0, 1.0, 1.0),
                (0.0, -1.0, 0.0),
                (1.0, 0.0, 1.0),
                (-1.0, 0.0, 0.0),
            ];
            normalize_lp2d(&mut rows);
            let point = lp_2d_incre_max_y(&mut rows, &Lp2dNoWarmStart, &tol);
            assert_eq!(
                point.0.is_finite() && point.1.is_finite(),
                rhs >= -tol.feas_tol
            );
            assert_eq!(rows[0].2, rhs);
        }
    }

    #[test]
    fn test_failed_reduction_is_not_hidden_by_box_min_max() {
        let rows = [(0.0, 0.0, -1.0), (0.0, 1.0, 1.0)];
        let tol = LpToleranceOptions::with_feas_tol(1.0e-8);
        let (mut x, mut y) = (0.0, 1.0);
        let mut collector = IndexLpIncCollector::new();
        collector.collect_2d_id0(0);
        assert!(!incre_step_2d(
            &rows,
            1,
            1,
            &mut x,
            &mut y,
            tol.feas_tol,
            &tol,
            &mut collector,
            LP_BOUND,
        ));
        assert_eq!(collector.id, IndexLpIncCollector::new().id);
    }

    #[test]
    fn test_last_correction_still_obeys_the_parent_budget() {
        let mut rows = [
            (1.0, 0.0, -5.0e-9),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 1.0),
            (0.0, -1.0, 0.0),
        ];
        let tol = LpToleranceOptions::with_feas_tol(1.0e-9);
        let point = lp_2d_incre_max_y(&mut rows, &Lp2dNoWarmStart, &tol);
        assert!(point.0.is_nan() && point.1.is_nan());
    }

    #[test]
    fn test_representable_small_normal_is_not_a_zero_row() {
        let mut rows = [
            (0.0, 1.0e-12, 1.0e-12),
            (1.0, 0.0, 2.0),
            (-1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
        ];
        let tol = LpToleranceOptions::with_feas_tol(1.0e-16);
        let point = lp_2d_incre_max_y(&mut rows, &Lp2dNoWarmStart, &tol);
        assert!(point.0.is_finite());
        assert!((point.1 - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn test_project_x_at_fixed_y_keeps_optimal_value() {
        let rows = [
            (0.0, 1.0, 1.0),    // y <= 1
            (-1.0, 0.0, -0.25), // x >= 0.25
            (1.0, 0.0, 1.0),    // x <= 1
        ];
        let x = project_x_at_fixed_y(&rows, rows.len(), 0.0, 1.0, 0.0).unwrap();
        assert_eq!(x, 0.25);
        assert!(rows.iter().all(|&(a, b, c)| a * x + b * 1.0 <= c));
    }

    #[test]
    fn test_single_active_basis_requires_matching_box_support() {
        let missing = IndexLpIncCollector::new().id.1;
        assert!(!active_basis_supports_max_y(
            &[(1.0, 1.0, 0.0)],
            1,
            0,
            0.0,
            0.0,
            0.0,
            (0, missing),
            LP_BOUND,
        ));
        assert!(active_basis_supports_max_y(
            &[(1.0, 1.0, -LP_BOUND)],
            1,
            0,
            -LP_BOUND,
            0.0,
            0.0,
            (0, missing),
            LP_BOUND,
        ));
    }

    #[test]
    fn test_rebuild_2d_prefix_finds_verified_optimum() {
        let rows = [
            (0.0, 1.0, 1.0),  // y <= 1
            (-1.0, 0.0, 0.0), // x >= 0
            (1.0, 0.0, 1.0),  // x <= 1
            (1.0, 1.0, 0.75), // x + y <= 0.75
        ];
        let tol = LpToleranceOptions::with_feas_tol(1.0e-9);
        let (x, y, _) = rebuild_2d_prefix(
            &rows,
            rows.len(),
            0.0,
            1.0,
            f64::NEG_INFINITY,
            tol.feas_tol,
            &tol,
            LP_BOUND,
        )
        .unwrap();
        assert!(x.abs() <= tol.feas_tol);
        assert!((y - 0.75).abs() <= tol.feas_tol);
        assert!(
            rows.iter()
                .all(|&(a, b, c)| a * x + b * y - c <= tol.feas_tol)
        );
    }


    fn check_warm_start_and_recovery(
        a_b: &mut [(f64, f64, f64)],
        expected: (f64, f64),
        tol: &LpToleranceOptions,
    ) {
        // The first two normalized rows bound x to [0, upper].
        let warm_start = Lp2dWarmStart {
            x0: (0.5 * a_b[0].2, LP_BOUND),
            skip: 2,
        };
        let (x_incre, y_incre) = lp_2d_incre_max_y(a_b, &warm_start, tol);
        assert!(
            x_incre.is_finite() && y_incre.is_finite(),
            "the incremental solver reported a feasible problem as infeasible"
        );
        assert!(
            (x_incre - expected.0).abs() < 1.0e-9 && (y_incre - expected.1).abs() < 1.0e-9,
            "incremental ({x_incre}, {y_incre}) should match {expected:?}"
        );
        assert!(
            a_b.iter()
                .all(|&(a, b, c)| a * x_incre + b * y_incre - c <= tol.feas_tol),
            "the returned point must satisfy every normalized row within feas_tol"
        );

        // The slow recovery must also reconstruct a real supporting basis.
        let repair_epsilon = tol.feas_tol * LP2D_REPAIR_TOL_SCALE;
        let repair_tol_1d =
            LpToleranceOptions::with_feas_tol(repair_epsilon * tol.reduce_dim_scale);
        let mut active = IndexLpIncCollector::new();
        let (x_recovered, y_recovered) = recover_2d_prefix(
            a_b,
            a_b.len(),
            x_incre,
            y_incre,
            repair_epsilon,
            &repair_tol_1d,
            &mut active,
            LP_BOUND,
        )
        .expect("the alternate active-boundary scan should recover this prefix");
        assert!((x_recovered - x_incre).abs() <= repair_epsilon);
        assert!((y_recovered - y_incre).abs() <= repair_epsilon);
        let (id0, id1) = (active.id.0, active.id.1);
        assert!(id0 < a_b.len() && id1 < a_b.len());
        let (n0, n1) = (a_b[id0], a_b[id1]);
        assert!((n0.0 * x_recovered + n0.1 * y_recovered - n0.2).abs() <= repair_epsilon);
        assert!((n1.0 * x_recovered + n1.1 * y_recovered - n1.2).abs() <= repair_epsilon);
        let det = n0.0 * n1.1 - n0.1 * n1.0;
        let (lambda0, lambda1) = (-n1.0 / det, n0.0 / det);
        assert!(
            det.abs() > CCW_ERRBOUND_A && lambda0 >= -repair_epsilon && lambda1 >= -repair_epsilon,
            "the recovered active normals must support the +y objective"
        );
    }

    #[test]
    fn normalize_extreme2d_preserves_ordinary_branch_bits() {
        for row in [
            (3.0_f64, -4.0, 5.0),
            (1.0e-150, -2.0e-150, 3.0e-150),
            (1.0e150, -2.0e150, -3.0e150),
            (1.0, -0.0, -f64::from_bits(1)),
            (2.0, 3.0, f64::INFINITY),
        ] {
            let norm = (row.0 * row.0 + row.1 * row.1).sqrt();
            assert!(norm > 0.0 && norm.is_finite());
            let inverse = 1.0 / norm;
            let expected = (row.0 * inverse, row.1 * inverse, row.2 * inverse);
            let mut actual = [row];
            normalize_lp2d(&mut actual);
            assert_eq!(
                (
                    actual[0].0.to_bits(),
                    actual[0].1.to_bits(),
                    actual[0].2.to_bits()
                ),
                (
                    expected.0.to_bits(),
                    expected.1.to_bits(),
                    expected.2.to_bits()
                )
            );
        }
    }

    #[test]
    fn normalize_extreme2d_keeps_the_real_warm_prefix() {
        let tol = LpToleranceOptions::with_feas_tol(1.0e-8);
        for scale in [1.0e-200, 1.0e200, f64::from_bits(1)] {
            let mut rows = [
                (-scale, 0.0, 0.0),
                (scale, 0.0, 2.0 * scale),
                (0.0, -scale, 0.0),
                (0.0, scale, 2.0 * scale),
                (0.0, scale, scale),
            ];
            normalize_lp2d(&mut rows);
            assert_eq!(
                rows,
                [
                    (-1.0, 0.0, 0.0),
                    (1.0, 0.0, 2.0),
                    (0.0, -1.0, 0.0),
                    (0.0, 1.0, 2.0),
                    (0.0, 1.0, 1.0)
                ]
            );
            let warm = Lp2dWarmStart {
                x0: (0.0, 2.0),
                skip: 4,
            };
            let point = lp_2d_incre_max_y(&mut rows, &warm, &tol);
            assert_eq!(point.1, 1.0, "{scale:e}: {point:?}");
            assert!(
                rows.iter()
                    .all(|&(a, b, rhs)| a * point.0 + b * point.1 <= rhs + tol.feas_tol)
            );
        }
    }

    #[test]
    fn normalize_extreme2d_keeps_constant_absolute_budgets_and_rejects_invalids() {
        let tiny = f64::from_bits(1);
        for rhs in [-1.0, -1.0e-12, -tiny, -0.0, 0.0, tiny, 1.0, f64::INFINITY] {
            let mut row = [(0.0, -0.0, rhs)];
            normalize_lp2d(&mut row);
            assert_eq!(row[0].2.to_bits(), rhs.to_bits());
        }
        for row in [
            (f64::NAN, 0.0, 1.0),
            (f64::INFINITY, 0.0, 1.0),
            (0.0, f64::NEG_INFINITY, 1.0),
            (1.0e200, 0.0, f64::NAN),
            (1.0e-200, 0.0, f64::NEG_INFINITY),
            (0.0, 0.0, f64::NAN),
        ] {
            let mut actual = [row];
            normalize_lp2d(&mut actual);
            assert_eq!(actual[0], (0.0, 0.0, -f64::MAX));
        }
    }
}
