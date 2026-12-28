//! Single-pass floating-point interval solver for already budgeted rows.
//!
//! Only an exactly zero coefficient is a constant row. Physical allowances
//! belong in the supplied RHS; this kernel does not spend them a second time.
//! FMA resolves ordinary rounded-product ties and adjusts quotient endpoints
//! inward when its residual has a sign. There is no integer refinement: a
//! residual that underflows to zero does not certify exact real feasibility.
//! Callers must validate transformed states against their original row budget.
//! COPP's physical LP feasible sets are theoretically compact; the generic
//! kernel also supports unbounded intermediate intervals and very large bounds.
//!
//! Every entry point returns the interval as `(upper, lower)`, not
//! `(min, max)`; source-row indices follow the same order.

use super::{IndexLpIncCollector, Lp1dIncCollector, Lp1dKey, SilentLpIncCollector};
use crate::math::float::FloatMulAdd;

/// Return (upper, lower) for the supplied rows `a*x <= b`.
///
/// Callers must include any physical allowance in the RHS. The kernel keeps
/// tiny coefficients. With `AUTONAN = false`, it returns crossed bounds so
/// the caller can attempt recovery.
/// Failure is reported with NaNs, without claiming a proof of infeasibility.
#[inline(always)]
pub(crate) fn lp_1d<const AUTONAN: bool>(rows: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    solve::<_, AUTONAN>(rows, SilentLpIncCollector)
}

/// Return `((upper, lower), (upper_source_row, lower_source_row))`.
/// Crossed bounds retain their values so the caller can handle rounding inversions.
///
/// Indices identify the rows that produced the selected floating endpoints.
/// Equal endpoints retain their first source; they do not identify the exact
/// tightest real ratio. Downstream derivatives must use this same floating
/// active-row convention. Failure clears both indices. Signed zeros are equal.
#[inline(always)]
pub(crate) fn lp_1d_with_index_raw(
    rows: impl Iterator<Item = (f64, f64)>,
) -> ((f64, f64), (usize, usize)) {
    let mut collector = IndexLpIncCollector::new();
    let bounds = solve::<_, false>(rows, &mut collector);
    (bounds, (collector.id.0, collector.id.1))
}

/// Refine a rounded-product tie using one FMA. A quotient fallback for an
/// underflow-sized RHS prevents a nonzero control from being accepted merely
/// because both `a*x` and its residual rounded to zero. No cross products are
/// formed, so huge finite coefficients cannot create an `Inf == Inf` tie.
/// Callers provide finite nonzero `a`, finite or positive infinite `b`, and
/// a non-NaN endpoint. A +Inf product/RHS tie has an unordered FMA residual;
/// its positive-sign comparison is false, preserving the absent-row rule.
#[inline(always)]
fn point_violates(a: f64, b: f64, x: f64) -> bool {
    let lhs = a * x;
    if lhs != b {
        return lhs > b;
    }
    let residual = a.fused_madd(x, -b);
    if residual != 0.0 {
        return residual > 0.0;
    }
    if b.abs() < f64::MIN_POSITIVE && x != 0.0 {
        let q = b / a;
        return if a > 0.0 { x > q } else { x < q };
    }
    false
}

/// Materialize a bound with a positive denominator. An overflowing quotient
/// is clamped only toward the finite domain; the opposite direction remains
/// an infinity and is rejected if no finite interval can be returned.
#[inline(always)]
fn inward_quotient<const UPPER: bool>(numerator: f64, denominator: f64) -> f64 {
    if numerator == 0.0 {
        return numerator;
    }
    let q = numerator / denominator;
    if q.is_infinite() {
        return match (UPPER, q.is_sign_positive()) {
            (true, true) => f64::MAX,
            (false, false) => -f64::MAX,
            _ => q,
        };
    }
    let residual = q.fused_madd(denominator, -numerator);
    let outward = if UPPER {
        residual > 0.0
    } else {
        residual < 0.0
    };
    step_inward::<UPPER>(q, outward)
}

/// Return `q.next_down()` for an upper bound or `q.next_up()` for a lower
/// bound if `outward` holds, and `q` otherwise.
///
/// The rounding direction of a quotient is close to random, so a branch on
/// `outward` is often mispredicted. For nonzero `q`, one ulp is one unit of
/// the bit pattern, which needs no branch.
#[inline(always)]
fn step_inward<const UPPER: bool>(q: f64, outward: bool) -> f64 {
    if q == 0.0 {
        return match (outward, UPPER) {
            (true, true) => q.next_down(),
            (true, false) => q.next_up(),
            (false, _) => q,
        };
    }
    let step = u64::from(outward);
    let toward_zero = (q > 0.0) == UPPER;
    f64::from_bits(if toward_zero {
        q.to_bits() - step
    } else {
        q.to_bits() + step
    })
}

/// Both public entries share the same interval and tie convention. The silent
/// collector removes index bookkeeping at monomorphization. Ordinary rows
/// need a division only when tightening an endpoint; no allocation or rescan.
#[inline(always)]
// This negated ordered comparison rejects NaN as well as negative infinity.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn solve<C: Lp1dIncCollector, const AUTONAN: bool>(
    rows: impl Iterator<Item = (f64, f64)>,
    mut collector: C,
) -> (f64, f64) {
    let mut upper = f64::INFINITY;
    let mut lower = f64::NEG_INFINITY;
    for (key, (a, b)) in C::enumerate(rows) {
        // A positive infinite RHS is absent. The ordered comparison also
        // rejects NaN and negative infinity without classifying b twice.
        if !a.is_finite() || !(b > f64::NEG_INFINITY) {
            collector.clear();
            return (f64::NAN, f64::NAN);
        }
        if a > 0.0 {
            if point_violates(a, b, upper) {
                upper = inward_quotient::<true>(b, a);
                collector.collect_1d_id_max(key.get_key());
            }
        } else if a < 0.0 {
            if point_violates(a, b, lower) {
                lower = inward_quotient::<false>(-b, -a);
                collector.collect_1d_id_min(key.get_key());
            }
        } else if b < 0.0 {
            collector.clear();
            return (f64::NAN, f64::NAN);
        }
    }
    if upper >= lower && upper != f64::NEG_INFINITY && lower != f64::INFINITY {
        (upper, lower)
    } else {
        collector.clear();
        if !AUTONAN && upper < lower {
            (upper, lower)
        } else {
            (f64::NAN, f64::NAN)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_sources_use_the_same_ties_as_plain_bounds() {
        let third = 1.0_f64 / 3.0;
        // The raw second ratio is tighter, but both rows yield the same
        // floating endpoint. The contract deliberately retains the first row.
        let rows = [(3.0, 1.0), (1.0, third), (-1.0, 0.0)];
        let plain = lp_1d::<true>(rows.into_iter());
        let (indexed, ids) = lp_1d_with_index_raw(rows.into_iter());
        assert_eq!(plain, (third, 0.0));
        assert_eq!(indexed, plain);
        assert_eq!(ids, (0, 2));
        assert!(rows[ids.0].0 > 0.0 && rows[ids.1].0 < 0.0);
        assert!(3.0_f64.mul_add(plain.0, -1.0) <= 0.0);

        let zero = [(2.0, f64::from_bits(1)), (1.0, -0.0), (-1.0, 0.0)];
        let (bounds, ids) = lp_1d_with_index_raw(zero.into_iter());
        assert_eq!(bounds, (0.0, 0.0));
        assert_eq!(ids, (0, 2));
        assert_eq!(lp_1d::<true>(zero.into_iter()), bounds);
    }

    #[test]
    fn ordinary_rounded_product_tie_checks_the_original_row() {
        let rows = [(1.0, 0.1), (10.0, 1.0), (-1.0, 0.0)];
        let (bounds, ids) = lp_1d_with_index_raw(rows.into_iter());
        assert_eq!(bounds, (0.1_f64.next_down(), 0.0));
        assert_eq!(ids, (1, 2));
        assert_eq!(lp_1d::<true>(rows.into_iter()), bounds);
        assert!(10.0_f64.mul_add(bounds.0, -1.0) <= 0.0);
        assert!(10.0_f64.mul_add(bounds.0.next_up(), -1.0) > 0.0);
    }

    #[test]
    fn huge_finite_rows_do_not_confuse_overflowed_cross_products() {
        let h = 2.0_f64.powi(600);
        let rows = [(h, h), (h, 0.5 * h), (-1.0, 0.0)];
        let (bounds, ids) = lp_1d_with_index_raw(rows.into_iter());
        assert_eq!(bounds, (0.5, 0.0));
        assert_eq!(ids, (1, 2));
        assert_eq!(lp_1d::<true>(rows.into_iter()), bounds);
        assert!(h.mul_add(bounds.0, -0.5 * h) <= 0.0);
    }

    #[test]
    fn nonzero_coefficients_survive_row_scaling() {
        for scale in [f64::from_bits(1), 1.0e-200, 1.0, 1.0e200, f64::MAX] {
            let rows = [(scale, scale), (-scale, 0.0), (1.0, 2.0)];
            let plain = lp_1d::<true>(rows.into_iter());
            let (indexed, ids) = lp_1d_with_index_raw(rows.into_iter());
            assert_eq!(plain, (1.0, 0.0));
            assert_eq!(indexed, plain);
            assert_eq!(ids, (0, 1));
        }
    }

    #[test]
    fn product_underflow_does_not_erase_a_control_bound() {
        let tiny = f64::from_bits(1);
        for (rows, expected) in [
            ([(1.0, 0.5), (tiny, 0.0), (-1.0, 0.0)], (0.0, 0.0)),
            ([(1.0, 1.25), (tiny, tiny), (-1.0, 0.0)], (1.0, 0.0)),
            ([(1.0, 1.0), (-1.0, 0.5), (-tiny, 0.0)], (1.0, 0.0)),
        ] {
            assert_eq!(lp_1d::<true>(rows.into_iter()), expected);
            assert_eq!(lp_1d_with_index_raw(rows.into_iter()).0, expected);
        }
    }

    #[test]
    fn inward_steps_match_the_adjacent_representable_values() {
        let tiny = f64::from_bits(1);
        for magnitude in [
            0.0,
            tiny,
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            1.0_f64.next_down(),
            1.0,
            1.0 / 3.0,
            f64::MAX,
        ] {
            for q in [magnitude, -magnitude] {
                let same = |x: f64, y: f64| assert_eq!(x.to_bits(), y.to_bits(), "{q:e}");
                same(step_inward::<true>(q, true), q.next_down());
                same(step_inward::<false>(q, true), q.next_up());
                same(step_inward::<true>(q, false), q);
                same(step_inward::<false>(q, false), q);
            }
        }
    }

    #[test]
    fn quotient_endpoints_follow_the_representable_fma_direction() {
        let third = 1.0_f64 / 3.0;
        let tiny = f64::from_bits(1);
        for (a, b, hi, lo) in [
            (3.0, 1.0, third, third.next_up()),
            (3.0, -1.0, -third.next_up(), -third),
            (2.0, tiny, 0.0, tiny),
            (2.0, -tiny, -tiny, -0.0),
        ] {
            assert_eq!(lp_1d::<true>([(a, b)].into_iter()).0, hi);
            assert_eq!(lp_1d::<true>([(-a, -b)].into_iter()).1, lo);
            assert!(a.mul_add(hi, -b) <= 0.0);
            assert!(a.mul_add(lo, -b) >= 0.0);
        }
        // The true residual is smaller than the least subnormal: this is
        // explicitly a floating result, not an exact-real certificate.
        let a = 1.0_f64.next_up();
        let hi = lp_1d::<true>([(a, tiny)].into_iter()).0;
        assert_eq!(hi, tiny);
        assert_eq!(a.mul_add(hi, -tiny), 0.0);
    }

    #[test]
    fn crossed_bounds_are_preserved_for_caller_owned_recovery() {
        let crossed = [(1.0, 0.0), (-1.0, -2.0), (1.0, -3.0), (-1.0, -4.0)];
        let (raw, ids) = lp_1d_with_index_raw(crossed.into_iter());
        assert_eq!(raw, (-3.0, 4.0));
        assert_eq!(lp_1d::<false>(crossed.into_iter()), raw);
        let sentinel = IndexLpIncCollector::new().id;
        assert_eq!(ids, (sentinel.0, sentinel.1));
        let failed = lp_1d::<true>(crossed.into_iter());
        assert!(failed.0.is_nan() && failed.1.is_nan());

        let singleton = [(3.0, 1.0), (-3.0, -1.0)];
        let third = 1.0_f64 / 3.0;
        assert_eq!(
            lp_1d::<false>(singleton.into_iter()),
            (third, third.next_up())
        );
        let failed = lp_1d::<true>(singleton.into_iter());
        assert!(failed.0.is_nan() && failed.1.is_nan());
    }

    #[test]
    fn finite_ratio_overflow_keeps_its_direction() {
        let large = [(f64::MIN_POSITIVE, f64::MAX), (-1.0, -f64::MAX)];
        assert_eq!(lp_1d::<true>(large.into_iter()), (f64::MAX, f64::MAX));
        assert_eq!(
            lp_1d_with_index_raw(large.into_iter()).0,
            (f64::MAX, f64::MAX)
        );
        for row in [
            (-f64::MIN_POSITIVE, -f64::MAX),
            (f64::MIN_POSITIVE, -f64::MAX),
        ] {
            let failed = lp_1d::<true>([row].into_iter());
            assert!(failed.0.is_nan() && failed.1.is_nan());
            let (failed, ids) = lp_1d_with_index_raw([row].into_iter());
            assert!(failed.0.is_nan() && failed.1.is_nan());
            let sentinel = IndexLpIncCollector::new().id;
            assert_eq!(ids, (sentinel.0, sentinel.1));
        }
        assert_eq!(
            lp_1d::<true>(core::iter::empty()),
            (f64::INFINITY, f64::NEG_INFINITY)
        );
    }

    #[test]
    fn invalid_rows_fail_without_spending_an_extra_tolerance() {
        for row in [
            (f64::NAN, 1.0),
            (f64::INFINITY, 1.0),
            (1.0, f64::NAN),
            (0.0, -f64::from_bits(1)),
            (-0.0, -1.0),
            (0.0, f64::NEG_INFINITY),
        ] {
            let failed = lp_1d::<true>([row].into_iter());
            assert!(failed.0.is_nan() && failed.1.is_nan());
            let (failed, ids) = lp_1d_with_index_raw([row].into_iter());
            assert!(failed.0.is_nan() && failed.1.is_nan());
            let sentinel = IndexLpIncCollector::new().id;
            assert_eq!(ids, (sentinel.0, sentinel.1));
        }
        let crossed = [(1.0, 1.0), (-1.0, -1.0_f64.next_up())];
        let failed = lp_1d::<true>(crossed.into_iter());
        assert!(failed.0.is_nan() && failed.1.is_nan());
        assert_eq!(
            lp_1d::<true>([(0.0, f64::INFINITY), (1.0, 2.0)].into_iter()),
            (2.0, f64::NEG_INFINITY)
        );
        // A caller may supply its already budgeted RHS, but the solver adds
        // neither tolerance nor another physical allowance to that bound.
        let budgeted = [(1.0, 1.0 + 1e-8), (-1.0, 0.0)];
        assert_eq!(lp_1d::<true>(budgeted.into_iter()), (budgeted[0].1, 0.0));
    }
}
