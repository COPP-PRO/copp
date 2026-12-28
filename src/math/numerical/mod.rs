//! Numerical kernels: LP and scalar helper utilities.
//!
//! # Method identity
//! Shared primitives here provide vector products and a 2x2 linear-system
//! solve. Specialized kernels live in:
//! - [`lp`]: 1D/2D LP kernels, warm starts, and shared tolerances.

mod lp;

use lp::CCW_ERRBOUND_A;

pub(crate) use lp::*;

/// 2D cross product under right-hand rule.
/// If result>0, x2 is **anticlockwise** to x1.
#[inline]
pub(crate) fn cross_product_2d(x1: (f64, f64), x2: (f64, f64)) -> f64 {
    lp::prefix_product_difference(x1.0, x2.1, x1.1, x2.0)
}

#[inline]
fn max_bin_exp_pair(x: f64, y: f64) -> Option<i32> {
    let m = x.abs().max(y.abs());
    if m == 0.0 || !m.is_finite() {
        return None;
    }
    let biased = ((m.to_bits() >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let norm = m * f64::from_bits(0x43f0_0000_0000_0000); // 2^64
        Some((((norm.to_bits() >> 52) & 0x7ff) as i32) - 1023 - 64)
    } else {
        Some(biased - 1023)
    }
}

#[inline]
pub(super) fn ldexp_f64(mut x: f64, mut exp: i32) -> f64 {
    const TWO_1023: f64 = f64::from_bits(0x7fe0_0000_0000_0000);
    const TWO_NEG_1022: f64 = f64::from_bits(0x0010_0000_0000_0000);
    while exp > 1023 {
        x *= TWO_1023;
        exp -= 1023;
    }
    while exp < -1022 {
        x *= TWO_NEG_1022;
        exp += 1022;
    }
    x * f64::from_bits(((exp + 1023) as u64) << 52)
}

#[inline]
fn solve_2x2_normalized(a: ((f64, f64), (f64, f64)), b: (f64, f64)) -> Option<(f64, f64)> {
    let (p, q) = (a.0.0 * a.1.1, a.0.1 * a.1.0);
    let det = p - q;
    if !det.is_finite() || det.abs() <= CCW_ERRBOUND_A * (p.abs() + q.abs()) {
        return None;
    }
    let det_inv = 1.0 / det;
    let x1 = cross_product_2d((b.0, a.0.1), (b.1, a.1.1)) * det_inv;
    let x2 = cross_product_2d((a.0.0, b.0), (a.1.0, b.1)) * det_inv;
    (x1.is_finite() && x2.is_finite()).then_some((x1, x2))
}

/// Solve 2*2 linear equations: a*x=b.
pub(crate) fn solve_2x2(a: ((f64, f64), (f64, f64)), b: (f64, f64)) -> Option<(f64, f64)> {
    if !a.0.0.is_finite()
        || !a.0.1.is_finite()
        || !a.1.0.is_finite()
        || !a.1.1.is_finite()
        || !b.0.is_finite()
        || !b.1.is_finite()
    {
        return None;
    }
    let (p, q) = (a.0.0 * a.1.1, a.0.1 * a.1.0);
    let det = p - q;
    // Fast path preserves 0-ulp behavior in normal floating-point range;
    // extreme exponents fall back to exact power-of-two row equilibration.
    if det.is_finite() && (det.abs() > CCW_ERRBOUND_A * (p.abs() + q.abs())) {
        let det_inv = 1.0 / det;
        if det_inv.is_finite() {
            let x1 = cross_product_2d((b.0, a.0.1), (b.1, a.1.1)) * det_inv;
            let x2 = cross_product_2d((a.0.0, b.0), (a.1.0, b.1)) * det_inv;
            if x1.is_finite() && x2.is_finite() {
                return Some((x1, x2));
            }
        }
    }
    let e0 = max_bin_exp_pair(a.0.0, a.0.1)?;
    let e1 = max_bin_exp_pair(a.1.0, a.1.1)?;
    let a_scaled = (
        (ldexp_f64(a.0.0, -e0), ldexp_f64(a.0.1, -e0)),
        (ldexp_f64(a.1.0, -e1), ldexp_f64(a.1.1, -e1)),
    );
    let b_scaled = (ldexp_f64(b.0, -e0), ldexp_f64(b.1, -e1));
    if !b_scaled.0.is_finite() || !b_scaled.1.is_finite() {
        return None;
    }
    // Note: if column magnitudes are also extreme relative to each other, divide columns by c0, c1 too.
    let c0 = max_bin_exp_pair(a_scaled.0.0, a_scaled.1.0)?;
    let c1 = max_bin_exp_pair(a_scaled.0.1, a_scaled.1.1)?;
    let a_eq = (
        (ldexp_f64(a_scaled.0.0, -c0), ldexp_f64(a_scaled.0.1, -c1)),
        (ldexp_f64(a_scaled.1.0, -c0), ldexp_f64(a_scaled.1.1, -c1)),
    );
    let (u1, u2) = solve_2x2_normalized(a_eq, b_scaled)?;
    let x1 = ldexp_f64(u1, -c0);
    let x2 = ldexp_f64(u2, -c1);
    (x1.is_finite() && x2.is_finite()).then_some((x1, x2))
}

#[cfg(test)]
mod tests {
    use super::solve_2x2;

    #[test]
    fn solve_2x2_handles_extreme_scales_and_rejects_non_finite() {
        let sol_big = solve_2x2(((1e200, 0.0), (0.0, 1e200)), (2e200, -3e200)).unwrap();
        assert_eq!(sol_big, (2.0, -3.0));

        let sol_tiny = solve_2x2(((1e-200, 1e-200), (2e-200, 3e-200)), (3e-200, 8e-200)).unwrap();
        assert!((sol_tiny.0 - 1.0).abs() < 1e-12 && (sol_tiny.1 - 2.0).abs() < 1e-12);

        assert!(solve_2x2(((1e-300, 0.0), (0.0, 1.0)), (1e300, 1.0)).is_none());
        assert!(solve_2x2(((f64::NAN, 1.0), (1.0, 2.0)), (1.0, 1.0)).is_none());
    }
}
