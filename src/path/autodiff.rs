//! Third-order forward-mode automatic differentiation primitives.
//!
//! [`Jet3`] carries value and derivatives up to the 3rd order with respect
//! to a single scalar seed variable, and supports common arithmetic plus
//! elementary functions ([`sin`], [`cos`], [`exp`], [`ln`], [`sqrt`], [`powi`]).

use crate::math::float::FloatMulAdd;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Third-order forward-mode automatic differentiation scalar.
#[derive(Clone, Copy, Debug, Default)]
pub struct Jet3 {
    /// Function value.
    pub v: f64,
    /// First derivative with respect to the seed variable.
    pub d1: f64,
    /// Second derivative with respect to the seed variable.
    pub d2: f64,
    /// Third derivative with respect to the seed variable.
    pub d3: f64,
}

impl Jet3 {
    /// Construct a constant scalar with zero derivatives.
    #[inline(always)]
    pub fn constant(v: f64) -> Self {
        Self {
            v,
            d1: 0.0,
            d2: 0.0,
            d3: 0.0,
        }
    }

    /// Construct an independent variable seed (`d/ds = 1`).
    #[inline(always)]
    pub fn seed(v: f64) -> Self {
        Self {
            v,
            d1: 1.0,
            d2: 0.0,
            d3: 0.0,
        }
    }

    /// Apply sine and propagate derivatives up to third order.
    #[inline(always)]
    pub fn sin(self) -> Self {
        let sv = self.v.sin();
        let cv = self.v.cos();
        let d1sq = self.d1 * self.d1;
        let d1 = cv * self.d1;
        let d2 = (-sv).madd(d1sq, cv * self.d2);
        let d3 = cv.madd(
            self.d3,
            (-3.0 * sv * self.d1).madd(self.d2, -cv * d1sq * self.d1),
        );
        Self { v: sv, d1, d2, d3 }
    }

    /// Apply cosine and propagate derivatives up to third order.
    #[inline(always)]
    pub fn cos(self) -> Self {
        let sv = self.v.sin();
        let cv = self.v.cos();
        let d1sq = self.d1 * self.d1;
        let d1 = -sv * self.d1;
        let d2 = (-cv).madd(d1sq, -sv * self.d2);
        let d3 = (-sv).madd(
            self.d3,
            (-3.0 * cv * self.d1).madd(self.d2, sv * d1sq * self.d1),
        );
        Self { v: cv, d1, d2, d3 }
    }

    /// Apply exponential and propagate derivatives up to third order.
    #[inline(always)]
    pub fn exp(self) -> Self {
        let ev = self.v.exp();
        let d1sq = self.d1 * self.d1;
        let d1 = ev * self.d1;
        let d2 = ev * (d1sq + self.d2);
        let d3 = ev * ((3.0 * self.d1).madd(self.d2, d1sq * self.d1) + self.d3);
        Self { v: ev, d1, d2, d3 }
    }

    /// Apply natural logarithm and propagate derivatives up to third order.
    #[inline(always)]
    pub fn ln(self) -> Self {
        let v = self.v.ln();
        let inv_x = 1.0 / self.v;
        let inv_x2 = inv_x * inv_x;
        let inv_x3 = inv_x2 * inv_x;
        let d1sq = self.d1 * self.d1;
        let d1 = inv_x * self.d1;
        let d2 = (-inv_x2).madd(d1sq, inv_x * self.d2);
        let d3 = inv_x.madd(
            self.d3,
            (-3.0 * inv_x2 * self.d1).madd(self.d2, 2.0 * inv_x3 * d1sq * self.d1),
        );
        Self { v, d1, d2, d3 }
    }

    /// Apply square root and propagate derivatives up to third order.
    ///
    /// The value component should be positive for finite real derivatives.
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        let sqrtv = self.v.sqrt();
        let inv_sqrt = 1.0 / sqrtv;
        let inv_v_sqrt = inv_sqrt / self.v;
        let inv_v2_sqrt = inv_v_sqrt / self.v;
        let d1sq = self.d1 * self.d1;
        let d1 = 0.5 * inv_sqrt * self.d1;
        let d2 = (-0.25 * inv_v_sqrt).madd(d1sq, 0.5 * inv_sqrt * self.d2);
        let d3 = (0.5 * inv_sqrt).madd(
            self.d3,
            (-0.75 * inv_v_sqrt * self.d1).madd(self.d2, 0.375 * inv_v2_sqrt * d1sq * self.d1),
        );
        Self {
            v: sqrtv,
            d1,
            d2,
            d3,
        }
    }

    /// Raise the value to an integer power and propagate derivatives.
    #[inline(always)]
    pub fn powi(self, n: i32) -> Self {
        if n >= 0 {
            self.powi_pos(n as u32)
        } else {
            self.inv().powi_pos(n.unsigned_abs())
        }
    }

    #[inline(always)]
    fn powi_pos(self, n: u32) -> Self {
        let d1sq = self.d1 * self.d1;
        match n {
            0 => Self::constant(1.0),
            1 => self,
            2 => {
                let two_v = 2.0 * self.v;
                Self {
                    v: self.v * self.v,
                    d1: two_v * self.d1,
                    d2: 2.0_f64.madd(d1sq, two_v * self.d2),
                    d3: two_v.madd(self.d3, 6.0 * self.d1 * self.d2),
                }
            }
            3 => {
                let v2 = self.v * self.v;
                let three_v2 = 3.0 * v2;
                let six_v = 6.0 * self.v;
                Self {
                    v: v2 * self.v,
                    d1: three_v2 * self.d1,
                    d2: six_v.madd(d1sq, three_v2 * self.d2),
                    d3: three_v2.madd(
                        self.d3,
                        (3.0 * six_v * self.d1).madd(self.d2, 6.0 * d1sq * self.d1),
                    ),
                }
            }
            _ => {
                let nf = f64::from(n);
                let exp_m3 = n - 3;
                // Compute v^(n-3) once; derive v^(n-2), v^(n-1), v^n by repeated multiplication.
                // This replaces 4 independent `f64::powi` calls with 1 call + 3 multiplications,
                // avoiding redundant repeated-squaring work for the same base.
                let vn3 = if exp_m3 <= i32::MAX as u32 {
                    self.v.powi(exp_m3 as i32)
                } else {
                    self.v.powi(i32::MAX) * self.v.powi((exp_m3 - i32::MAX as u32) as i32)
                };
                let vn2 = vn3 * self.v;
                let vn1 = vn2 * self.v;
                let vn = vn1 * self.v;
                let dv = nf * vn1;
                let ddv = nf * (nf - 1.0) * vn2;
                let dddv = nf * (nf - 1.0) * (nf - 2.0) * vn3;
                let d1 = dv * self.d1;
                let d2 = ddv.madd(d1sq, dv * self.d2);
                let d3 = dv.madd(
                    self.d3,
                    (3.0 * ddv * self.d1).madd(self.d2, dddv * d1sq * self.d1),
                );
                Self { v: vn, d1, d2, d3 }
            }
        }
    }

    #[inline(always)]
    fn inv(self) -> Self {
        let v = 1.0 / self.v;
        let inv_x2 = v * v;
        let inv_x3 = inv_x2 * v;
        let inv_x4 = inv_x3 * v;
        let d1sq = self.d1 * self.d1;
        let d1 = -inv_x2 * self.d1;
        let d2 = (2.0 * inv_x3).madd(d1sq, -inv_x2 * self.d2);
        let d3 = (-inv_x2).madd(
            self.d3,
            (6.0 * inv_x3 * self.d1).madd(self.d2, -6.0 * inv_x4 * d1sq * self.d1),
        );
        Self { v, d1, d2, d3 }
    }
}

/// Function-style wrapper for [`Jet3::sin`].
#[inline(always)]
pub fn sin(x: Jet3) -> Jet3 {
    x.sin()
}

/// Function-style wrapper for [`Jet3::cos`].
#[inline(always)]
pub fn cos(x: Jet3) -> Jet3 {
    x.cos()
}

/// Function-style wrapper for [`Jet3::exp`].
#[inline(always)]
pub fn exp(x: Jet3) -> Jet3 {
    x.exp()
}

/// Function-style wrapper for [`Jet3::ln`].
#[inline(always)]
pub fn ln(x: Jet3) -> Jet3 {
    x.ln()
}

/// Function-style wrapper for [`Jet3::sqrt`].
#[inline(always)]
pub fn sqrt(x: Jet3) -> Jet3 {
    x.sqrt()
}

/// Function-style wrapper for [`Jet3::powi`].
#[inline(always)]
pub fn powi(x: Jet3, n: i32) -> Jet3 {
    x.powi(n)
}

impl From<f64> for Jet3 {
    #[inline(always)]
    fn from(value: f64) -> Self {
        Self::constant(value)
    }
}

impl Add for Jet3 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            v: self.v + rhs.v,
            d1: self.d1 + rhs.d1,
            d2: self.d2 + rhs.d2,
            d3: self.d3 + rhs.d3,
        }
    }
}

impl Add<f64> for Jet3 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: f64) -> Self::Output {
        Self {
            v: self.v + rhs,
            ..self
        }
    }
}

impl Add<Jet3> for f64 {
    type Output = Jet3;

    #[inline(always)]
    fn add(self, rhs: Jet3) -> Self::Output {
        rhs + self
    }
}

impl Sub for Jet3 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            v: self.v - rhs.v,
            d1: self.d1 - rhs.d1,
            d2: self.d2 - rhs.d2,
            d3: self.d3 - rhs.d3,
        }
    }
}

impl Sub<f64> for Jet3 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: f64) -> Self::Output {
        Self {
            v: self.v - rhs,
            ..self
        }
    }
}

impl Sub<Jet3> for f64 {
    type Output = Jet3;

    #[inline(always)]
    fn sub(self, rhs: Jet3) -> Self::Output {
        Jet3::constant(self) - rhs
    }
}

impl Mul for Jet3 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        Self {
            v: self.v * rhs.v,
            d1: self.d1.madd(rhs.v, self.v * rhs.d1),
            d2: self
                .v
                .madd(rhs.d2, (2.0 * self.d1).madd(rhs.d1, self.d2 * rhs.v)),
            d3: self.v.madd(
                rhs.d3,
                3.0_f64.madd(self.d2.madd(rhs.d1, self.d1 * rhs.d2), self.d3 * rhs.v),
            ),
        }
    }
}

impl Mul<f64> for Jet3 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: f64) -> Self::Output {
        Self {
            v: self.v * rhs,
            d1: self.d1 * rhs,
            d2: self.d2 * rhs,
            d3: self.d3 * rhs,
        }
    }
}

impl Mul<Jet3> for f64 {
    type Output = Jet3;

    #[inline(always)]
    fn mul(self, rhs: Jet3) -> Self::Output {
        rhs * self
    }
}

impl Div for Jet3 {
    type Output = Self;

    #[allow(clippy::suspicious_arithmetic_impl)]
    #[inline(always)]
    fn div(self, rhs: Self) -> Self::Output {
        self * rhs.inv()
    }
}

impl Div<f64> for Jet3 {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: f64) -> Self::Output {
        self * (1.0 / rhs)
    }
}

impl Div<Jet3> for f64 {
    type Output = Jet3;

    #[inline(always)]
    fn div(self, rhs: Jet3) -> Self::Output {
        Jet3::constant(self) / rhs
    }
}

impl Neg for Jet3 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        Self {
            v: -self.v,
            d1: -self.d1,
            d2: -self.d2,
            d3: -self.d3,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jet3_powi_handles_zero_negative_and_min_exponent() {
        let x0 = Jet3::seed(0.0);
        for (n, expected) in [
            (0, (1.0, 0.0, 0.0, 0.0)),
            (1, (0.0, 1.0, 0.0, 0.0)),
            (2, (0.0, 0.0, 2.0, 0.0)),
            (3, (0.0, 0.0, 0.0, 6.0)),
            (4, (0.0, 0.0, 0.0, 0.0)),
        ] {
            let p = x0.powi(n);
            assert!(p.v.is_finite() && p.d1.is_finite() && p.d2.is_finite() && p.d3.is_finite());
            assert_eq!((p.v, p.d1, p.d2, p.d3), expected);
        }

        let xm2 = Jet3::seed(2.0).powi(-2);
        assert!((xm2.v - 0.25).abs() < 1e-15);
        assert!((xm2.d1 - (-0.25)).abs() < 1e-15);
        assert!((xm2.d2 - 0.375).abs() < 1e-15);
        assert!((xm2.d3 - (-0.75)).abs() < 1e-14);

        let min_pow = Jet3::constant(1.0).powi(i32::MIN);
        assert!(min_pow.v.is_finite());
        assert_eq!(min_pow.v, 1.0);
    }
}
