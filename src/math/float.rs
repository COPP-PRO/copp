//! Feature-controlled binary64 multiply/add operations.
//!
//! Ordinary arithmetic uses [`FloatMulAdd::madd`]. Algorithms whose error
//! bounds require a single rounding use [`FloatMulAdd::fused_madd`]; without
//! `fma`, these retain their contract through the exact dyadic accumulator.

pub(crate) trait FloatMulAdd {
    /// Compute `self * multiplier + addend` in the fastest way.
    ///
    /// The result is fused only when `fma` is enabled and the compile target
    /// has the instruction, so its last bits depend on the target. Use
    /// [`fused_madd`](Self::fused_madd) where the result relies on a single
    /// rounding.
    fn madd(self, multiplier: f64, addend: f64) -> f64;

    /// Compute a single-rounded result even when native FMA is disabled.
    fn fused_madd(self, multiplier: f64, addend: f64) -> f64;
}

// Whether `f64::mul_add` is an instruction on the compile target. Without it,
// as on baseline x86-64, every `mul_add` calls a library function, which is
// several times slower than a multiplication and an addition.
const FMA_INSTRUCTION: bool = cfg!(any(target_feature = "fma", target_arch = "aarch64"));

impl FloatMulAdd for f64 {
    #[inline(always)]
    fn madd(self, multiplier: f64, addend: f64) -> f64 {
        if cfg!(feature = "fma") && FMA_INSTRUCTION {
            self.mul_add(multiplier, addend)
        } else {
            self * multiplier + addend
        }
    }

    #[inline(always)]
    fn fused_madd(self, multiplier: f64, addend: f64) -> f64 {
        #[cfg(feature = "fma")]
        {
            self.mul_add(multiplier, addend)
        }
        #[cfg(not(feature = "fma"))]
        {
            software_fused_madd(self, multiplier, addend)
        }
    }
}

/// Preserve the single-rounding contract of compensated predicates without
/// issuing an FMA. Reuse the library's binary64 exact-product accumulator,
/// including its ties-to-even, subnormal and overflow rounding rules.
#[cfg(not(feature = "fma"))]
#[inline(never)]
fn software_fused_madd(lhs: f64, rhs: f64, addend: f64) -> f64 {
    use crate::copp::copp3::exact_interval::{ORIENT2D_DYADIC_EXPONENT, Orient2dAccumulator};

    if !lhs.is_finite() || !rhs.is_finite() {
        return lhs * rhs + addend;
    }
    if !addend.is_finite() {
        // A finite product cannot cancel an infinite addend, even if forming
        // that product separately would overflow to the opposite infinity.
        return addend;
    }
    if lhs == 0.0 || rhs == 0.0 {
        // IEEE addition supplies the sign for sums of signed exact zeros.
        return lhs * rhs + addend;
    }
    if addend == 0.0 {
        // A nonzero exact product may round to a signed zero. Adding a zero
        // after rounding could lose that sign, so round the product alone.
        return lhs * rhs;
    }

    let mut exact = Orient2dAccumulator::new();
    let product_added = exact.add_product(lhs, rhs, false);
    let addend_added = exact.add_product(addend, 1.0, false);
    debug_assert!(product_added && addend_added);
    exact.rounded_f64(ORIENT2D_DYADIC_EXPONENT)
}

#[cfg(test)]
mod tests {
    use super::{FMA_INSTRUCTION, FloatMulAdd};

    #[test]
    fn ordinary_multiply_add_fuses_only_with_an_instruction() {
        let epsilon = f64::EPSILON;
        let result = (1.0 + epsilon).madd(1.0 - epsilon, -1.0);
        let fused = cfg!(feature = "fma") && FMA_INSTRUCTION;
        assert_eq!(result, if fused { -epsilon * epsilon } else { 0.0 });
    }

    #[test]
    fn compensated_multiply_add_retains_single_rounding() {
        let tiny = f64::from_bits(1);
        for (a, b, c) in [
            (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0),
            (f64::MAX, 2.0, -f64::MAX),
            (f64::MAX, 2.0, f64::NEG_INFINITY),
            (1.5, tiny, -tiny),
            (-0.5, tiny, 0.0),
            (0.5, tiny, -tiny),
            (-0.0, 1.0, -0.0),
            (-0.0, 1.0, 0.0),
            (1.0, 1.0, -1.0),
            (f64::INFINITY, 2.0, 1.0),
        ] {
            assert_eq!(a.fused_madd(b, c).to_bits(), a.mul_add(b, c).to_bits());
        }
        assert!(0.0_f64.fused_madd(f64::INFINITY, 1.0).is_nan());
        assert!(f64::INFINITY.fused_madd(1.0, f64::NEG_INFINITY).is_nan());
        assert!(1.0_f64.fused_madd(1.0, f64::NAN).is_nan());
    }
}
