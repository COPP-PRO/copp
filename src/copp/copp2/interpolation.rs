//! Interpolation and profile-conversion utilities for second-order path parameterization.
//!
//! # Method identity
//! This module serves both:
//! - **Time-Optimal Path Parameterization (TOPP2)** workflows,
//! - **Convex-Objective Path Parameterization (COPP2)** workflows.
//!
//! # Scope
//! This module provides deterministic conversions among:
//! - path-parameter profile `a(s) = \dot{s}^2`,
//! - derivative-like profile `b(s) = \frac{1}{2}\frac{da}{ds}` on segments,
//! - time mapping `t(s)` and inverse sampling `s(t)`.
//!
//! # Conventions
//! - Path grid uses station samples `s[0..=n]`.
//! - State profile `a` is node-based (`a.len() == s.len()`).
//! - Profile `b` is segment-based (`b.len() == s.len() - 1`).
//!
//! # Example
//! The example below converts a second-order profile from station samples to
//! cumulative time and then samples the inverse map `s(t)`.
//!
//! ```rust
//! # fn main() -> Result<(), copp::diag::CoppError> {
//! use copp::InterpolationMode;
//! use copp::solver::topp2_ra::{s_to_t_topp2, t_to_s_topp2};
//!
//! let s = [0.0, 0.5, 1.0];
//! let a = [1.0, 1.0, 1.0];
//!
//! let (_t_final, t_s) = s_to_t_topp2(&s, &a, 0.0)?;
//! let s_t = t_to_s_topp2(
//!     &s,
//!     &a,
//!     &t_s,
//!     InterpolationMode::UniformTimeGrid(0.0, 0.25, true),
//! )?;
//!
//! assert_eq!(s_t.first().copied(), Some(0.0));
//! assert_eq!(s_t.last().copied(), Some(1.0));
//! # Ok(())
//! # }
//! ```

use crate::copp::InterpolationMode;
use crate::diag::{
    CoppError, check_input_len_at_least, check_input_len_equal, check_input_not_empty,
    check_input_not_nan_infinite, check_input_slice_non_negative,
    check_input_slice_not_nan_infinite, check_input_strictly_increasing,
};
use crate::math::float::FloatMulAdd;
use itertools::izip;

/// Compute segment profile `b` from node profile `a`.
///
/// # Definition
/// For each segment `[s_k, s_{k+1}]`, this function computes:
/// $b_k = \frac{1}{2}\frac{a_{k+1}-a_k}{s_{k+1}-s_k}$.
///
/// # Input contract
/// - valid when `s.len() >= 2` and `a.len() == s.len()`;
/// - `s` must be finite and strictly increasing;
/// - `a` must contain only finite values.
///
/// # Returns
/// Returns `b` with `b.len() == s.len() - 1`.
///
/// # Errors
/// Returns [`CoppError::InvalidInput`](crate::diag::CoppError::InvalidInput) when dimensions, monotonicity, or numeric
/// finiteness requirements are violated.
///
/// # Contract
/// - Output ordering is consistent with segment ordering on `s.windows(2)`.
/// - No allocation beyond returned vector and iterator temporaries.
pub fn a_to_b_topp2(s: &[f64], a: &[f64]) -> Result<Vec<f64>, CoppError> {
    check_topp2_sa("a_to_b_topp2", s, a)?;
    let mut out = Vec::new();
    out.try_reserve_exact(s.len() - 1).map_err(|_| {
        CoppError::InvalidInput("a_to_b_topp2".into(), "output allocation failed".to_owned())
    })?;
    for (idx, (s_pair, a_pair)) in s.windows(2).zip(a.windows(2)).enumerate() {
        let raw_ds = s_pair[1] - s_pair[0];
        let raw_da = a_pair[1] - a_pair[0];
        let b = if raw_ds.is_finite() && raw_da.is_finite() {
            let ratio = raw_da / raw_ds;
            if ratio.is_finite() {
                0.5 * ratio
            } else {
                0.5 * raw_da / raw_ds
            }
        } else {
            let scaled_ds = 0.5 * s_pair[1] - 0.5 * s_pair[0];
            let scaled_da = 0.5 * a_pair[1] - 0.5 * a_pair[0];
            let ratio = scaled_da / scaled_ds;
            if ratio.is_finite() {
                0.5 * ratio
            } else {
                0.5 * scaled_da / scaled_ds
            }
        };
        if !b.is_finite() {
            return Err(CoppError::InvalidInput(
                "a_to_b_topp2".into(),
                format!("segment {idx} derivative overflowed"),
            ));
        }
        out.push(b);
    }
    Ok(out)
}

/// Compute cumulative time profile `t(s)` from `a(s)`.
///
/// # Semantics
/// - `t_s[i]` is the time at station `s[i]`.
/// - initial condition is `t_s[0] = t0`.
/// - returns `(t_final, t_s)` where `t_final == *t_s.last().unwrap()`.
///
/// # Input contract
/// - valid when `s.len() >= 2` and `a.len() == s.len()`;
/// - `s`, `a`, and `t0` must contain only finite values;
/// - `s` must be strictly increasing;
/// - each interval must have finite positive parameter-speed denominator.
///
/// # Returns
/// Returns `(t_final, t_s)` with `t_s.len() == s.len()` on valid input.
///
/// # Errors
/// Returns [`CoppError::InvalidInput`](crate::diag::CoppError::InvalidInput) when dimensions, monotonicity, positivity,
/// or numeric finiteness requirements are violated.
///
/// # Contract
/// - `t_s` is monotonically increasing when `a` is nonnegative and `s` is increasing.
/// - `t_s[0] == t0` always holds on valid input.
pub fn s_to_t_topp2(s: &[f64], a: &[f64], t0: f64) -> Result<(f64, Vec<f64>), CoppError> {
    check_topp2_sa("s_to_t_topp2", s, a)?;
    check_input_not_nan_infinite("s_to_t_topp2", "t0", t0)?;
    check_topp2_time_denominator("s_to_t_topp2", a)?;
    // Map s to t
    let mut t_s = Vec::<f64>::with_capacity(s.len()); // t_s[i] = t(s[i]), begin from t0
    let mut t_prev = t0;
    let mut speed = a[0].sqrt();
    t_s.push(t_prev);
    for (s_pair, &a_next) in s.windows(2).zip(&a[1..]) {
        let next_speed = a_next.sqrt();
        let speed_sum = speed + next_speed;
        let ds = s_pair[1] - s_pair[0];
        let dt = if ds <= f64::MAX / 2.0 {
            2.0 * ds / speed_sum
        } else {
            // Halve both endpoints before subtraction if even the span can overflow.
            (0.5 * s_pair[1] - 0.5 * s_pair[0]) / (0.25 * speed_sum)
        };
        let t_next = t_prev + dt;
        if !t_next.is_finite() || t_next <= t_prev {
            return Err(CoppError::InvalidInput(
                "s_to_t_topp2".into(),
                "time increment lost floating-point precision or overflowed".into(),
            ));
        }
        t_prev = t_next;
        speed = next_speed;
        t_s.push(t_prev);
    }
    Ok((t_prev, t_s))
}

/// Interpolate inverse mapping `s(t)` from `a(s)` and sampled `t(s)`.
///
/// # Modes
/// - [`UniformTimeGrid`](crate::InterpolationMode::UniformTimeGrid)`(t0, dt, include_final)`: generate uniform time samples;
/// - [`NonUniformTimeGrid(t_sample)`](crate::InterpolationMode::NonUniformTimeGrid): use caller-provided increasing samples.
///
/// # Input contract
/// - requires `s.len() >= 2`, `a.len() == s.len()`, `t_s.len() == s.len()`;
/// - requires `t_s` strictly increasing.
/// - all profile and time-grid values must be finite.
///
/// # Output semantics
/// - output length matches requested sample count in each mode;
/// - for out-of-range time samples, output entries are `NaN`.
///
/// # Returns
/// Returns sampled `s(t)` values according to `mode`.
///
/// # Errors
/// Returns [`CoppError::InvalidInput`](crate::diag::CoppError::InvalidInput) when dimensions, monotonicity, positivity,
/// or numeric finiteness requirements are violated.
///
/// # Contract
/// - preserves requested sample order;
/// - malformed input is reported as [`CoppError::InvalidInput`](crate::diag::CoppError::InvalidInput).
pub fn t_to_s_topp2(
    s: &[f64],
    a: &[f64],
    t_s: &[f64],
    mode: InterpolationMode<'_>,
) -> Result<Vec<f64>, CoppError> {
    check_topp2_sa("t_to_s_topp2", s, a)?;
    check_topp2_time_denominator("t_to_s_topp2", a)?;
    check_input_len_equal(
        "t_to_s_topp2",
        "`t_s.len()`",
        t_s.len(),
        "`s.len()`",
        s.len(),
    )?;
    check_input_slice_not_nan_infinite("t_to_s_topp2", "t_s", t_s)?;
    check_input_strictly_increasing("t_to_s_topp2", "t_s", t_s)?;
    match mode {
        InterpolationMode::UniformTimeGrid(t0, dt, include_final) => {
            let times = uniform_time_grid(
                t_s[0],
                *t_s.last().unwrap(),
                t0,
                dt,
                include_final,
                t_s.len().saturating_sub(1),
                "t_to_s_topp2",
            )?;
            t_to_s_topp2_core(s, a, t_s, times)
        }
        InterpolationMode::NonUniformTimeGrid(t_sample) => {
            check_input_not_empty("t_to_s_topp2", "`t_sample`", t_sample.len())?;
            check_input_slice_not_nan_infinite("t_to_s_topp2", "t_sample", t_sample)?;
            check_input_strictly_increasing("t_to_s_topp2", "t_sample", t_sample)?;
            t_to_s_topp2_core(
                s,
                a,
                t_s,
                t_sample.iter().copied(),
            )
        }
    }
}

/// Check the shared TOPP2 profile shape and station-ordering contract.
///
/// The second-order interpolation routines all require a node-based `a(s)`
/// profile sampled on the same strictly increasing station grid `s`.
fn check_topp2_sa(function_name: &str, s: &[f64], a: &[f64]) -> Result<(), CoppError> {
    check_input_len_at_least(function_name, "`s.len()`", s.len(), 2)?;
    check_input_len_equal(function_name, "`a.len()`", a.len(), "`s.len()`", s.len())?;
    check_input_slice_not_nan_infinite(function_name, "s", s)?;
    check_input_slice_not_nan_infinite(function_name, "a", a)?;
    check_input_strictly_increasing(function_name, "s", s)
}

/// Check the TOPP2 time-integration denominator.
///
/// The mapping from `s` to `t` divides by
/// `sqrt(a[i]) + sqrt(a[i + 1])`; this helper rejects negative `a` values and
/// zero-parameter-speed intervals before the integration loop.
fn check_topp2_time_denominator(function_name: &str, a: &[f64]) -> Result<(), CoppError> {
    check_input_slice_non_negative(function_name, "a", a)?;
    // Finite nonnegative inputs have a finite sum of square roots.
    if let Some(index) = a.windows(2).position(|pair| pair[0] == 0.0 && pair[1] == 0.0) {
        return Err(CoppError::InvalidInput(
            function_name.into(),
            format!(
                "`sqrt(a[{index}]) + sqrt(a[{}])` must be finite and positive",
                index + 1
            ),
        ));
    }
    Ok(())
}

/// Core inverse interpolation kernel for [`t_to_s_topp2`](crate::solver::topp2_ra::t_to_s_topp2).
///
/// It consumes increasing `t_sample` values and emits corresponding `s(t)` by
/// segment-wise inversion with quadratic-in-`a` local model.
fn t_to_s_topp2_core(
    s: &[f64],
    a: &[f64],
    t_s: &[f64],
    mut t_sample: impl ExactSizeIterator<Item = f64>,
) -> Result<Vec<f64>, CoppError> {
    let &t_start = t_s.first().unwrap();
    // Map t to s
    let mut s_t = Vec::<f64>::new();
    s_t.try_reserve_exact(t_sample.len())
        .map_err(|_| {
            CoppError::InvalidInput(
                "t_to_s_topp2".into(),
                "failed to allocate output sample buffer".into(),
            )
        })?; // s_t[i] = s(t[i])
    let Some(mut t_curr) = t_sample.next() else {
        return Ok(s_t);
    };
    while t_curr < t_start {
        s_t.push(f64::NAN);
        let Some(t) = t_sample.next() else {
            return Ok(s_t);
        };
        t_curr = t;
    }

    for (s_pair, a_pair, t_pair) in izip!(s.windows(2), a.windows(2), t_s.windows(2)) {
        while t_curr <= t_pair[1] {
            let pos = if t_curr <= t_pair[0] {
                s_pair[0]
            } else if t_curr >= t_pair[1] {
                s_pair[1]
            } else {
                inverse_2order(
                    (s_pair[0], s_pair[1]),
                    (a_pair[0], a_pair[1]),
                    (t_pair[0], t_pair[1]),
                    (a_pair[1] - a_pair[0]) / (s_pair[1] - s_pair[0]),
                    t_curr,
                )
            };
            s_t.push(pos);
            let Some(t) = t_sample.next() else {
                return Ok(s_t);
            };
            t_curr = t;
        }
    }

    s_t.push(f64::NAN);
    while t_sample.next().is_some() {
        s_t.push(f64::NAN);
    }
    Ok(s_t)
}

/// Invert the elapsed time in a constant-acceleration interval.
#[inline(always)]
fn inverse_2order(
    (s0, s1): (f64, f64),
    (a0, a1): (f64, f64),
    (t0, t1): (f64, f64),
    slope: f64,
    t_curr: f64,
) -> f64 {
    let v0 = a0.sqrt();
    let dt = t_curr - t0;
    let duration = t1 - t0;
    let position = if (s1 - s0).is_finite()
        && dt.is_finite()
        && duration.is_finite()
        && (slope.is_normal() || (a0 == a1 && slope == 0.0))
    {
        s0 + dt * slope.madd(0.25 * dt, v0)
    } else {
        // The span, duration, or slope need not be normal/finite even when the
        // time and position are finite. Evaluate monotonically from the slower
        // endpoint so there is no midpoint branch switch or cancellation near
        // a zero-velocity endpoint.
        let v1 = a1.sqrt();
        let dt_end = t1 - t_curr;
        let scaled =
            !(dt.is_finite() && dt_end.is_finite() && duration.is_finite() && (s1 - s0).is_finite());
        let dur_s = if scaled { 0.5 * t1 - 0.5 * t0 } else { duration };
        if v1 >= v0 {
            let half_dv = 0.5 * (v1 - v0);
            if !scaled {
                let u = dt / dur_s;
                s0 + (dt * v0 + u * (dt * half_dv))
            } else {
                let dt0_s = 0.5 * t_curr - 0.5 * t0;
                let u = dt0_s / dur_s;
                let half_step = dt0_s * v0 + u * (dt0_s * half_dv);
                (s0 + half_step) + half_step
            }
        } else {
            let half_dv = 0.5 * (v0 - v1);
            let eval_back = |t_eval: f64| -> f64 {
                if !scaled {
                    let d1 = t1 - t_eval;
                    let w = d1 / dur_s;
                    s1 - (d1 * v1 + w * (d1 * half_dv))
                } else {
                    let d1_s = 0.5 * t1 - 0.5 * t_eval;
                    let w = d1_s / dur_s;
                    let half_back = d1_s * v1 + w * (d1_s * half_dv);
                    (s1 - half_back) - half_back
                }
            };
            // Very near `t0` (`u <= 2^-50`), `t1 - t_curr` loses low bits and
            // `eval_back` can carry a large positive residual from `s1 - s1`.
            // Use `pos_lin.min(eval_back(t_q))` directly so near-`t0` queries
            // stay exact to < 2 ULP while preserving monotonicity at `t_q`.
            let t_q = t0 + dur_s * if scaled { 2.0_f64.powi(-49) } else { 2.0_f64.powi(-50) };
            if t_curr <= t_q {
                let pos_lin = if !scaled {
                    s0 + dt * v0
                } else {
                    let half_step = (0.5 * t_curr - 0.5 * t0) * v0;
                    (s0 + half_step) + half_step
                };
                pos_lin.min(eval_back(t_q))
            } else {
                eval_back(t_curr)
            }
        }
    };
    position.clamp(s0, s1)
}

/// Use the same rounded timestamps for counting, endpoint selection and sampling.
/// A large time origin can make floor((end - origin) / dt) miss the last tick.
///
/// `epoch_additions` bounds how many sequential time additions at the global epoch
/// scale could have contributed to `t_final` (e.g. `t_s.len() - 1` for the times of
/// one profile).
pub(crate) fn uniform_time_grid(
    t_start: f64,
    t_final: f64,
    t0: f64,
    dt: f64,
    include_final: bool,
    epoch_additions: usize,
    caller: &'static str,
) -> Result<impl ExactSizeIterator<Item = f64>, CoppError> {
    const MAX_UNIFORM_GRID_SAMPLES: usize = 67_108_864;
    check_input_not_nan_infinite(caller, "t0", t0)?;
    check_input_not_nan_infinite(caller, "dt", dt)?;
    if dt <= 0.0 {
        return Err(CoppError::InvalidInput(
            caller.into(),
            format!("`dt` = {dt} must be positive"),
        ));
    }
    let too_many = || CoppError::InvalidInput(
        caller.into(),
        format!("uniform time grid exceeds maximum {MAX_UNIFORM_GRID_SAMPLES} samples"),
    );
    // A grid crossing zero can have a finite step count even when its span
    // overflows. Use exact single-rounding `fused_madd` so default `fma` and
    // `--no-default-features` always agree on tick placement and sample count.
    let span = t_final - t0;
    let tick = move |k: usize| {
        if span.is_finite() {
            (k as f64).fused_madd(dt, t0)
        } else {
            2.0 * (k as f64).fused_madd(0.5 * dt, 0.5 * t0)
        }
    };
    let mut count = 0;
    if t0 <= t_final {
        let steps = if span.is_finite() {
            span / dt
        } else {
            (0.5 * t_final - 0.5 * t0) / (0.5 * dt)
        }
        .floor();
        if !steps.is_finite() || steps >= MAX_UNIFORM_GRID_SAMPLES as f64 {
            return Err(too_many());
        }
        let mut last = steps as usize;
        if tick(last) > t_final {
            last -= 1;
        } else if tick(last) < t_final && tick(last + 1) <= t_final {
            last += 1;
        }

        // Only inspect adjacent ticks when rounding can collapse a time step.
        if dt <= f64::EPSILON * t0.abs().max(t_final.abs())
            && (0..last).any(|k| tick(k + 1) <= tick(k))
        {
            return Err(CoppError::InvalidInput(
                caller.into(),
                "uniform time grid loses floating-point resolution".into(),
            ));
        }
        count = last + 1;
        let last_time = tick(last);
        // Scale before subtracting: the full trajectory span can overflow even
        // when the requested grid fits. Allow half a timestamp ULP per actual
        // epoch-scale addition plus one for the tick, capped at 1e-5 * dt.
        let scale = 4.0 * f64::EPSILON;
        let duration_tol = scale * t_final - scale * t_start;
        let magnitude = t_start.abs().max(t_final.abs());
        let origin_tol =
            (1.0 + 0.5 * epoch_additions as f64) * (magnitude - magnitude.next_down());
        let snap_tol = duration_tol.max(origin_tol).min(1e-5 * dt);
        if include_final
            && last_time < t_final
            && (last == 0 || last_time <= t_start || t_final - last_time > snap_tol)
        {
            count += 1;
        }
        if count > MAX_UNIFORM_GRID_SAMPLES {
            return Err(too_many());
        }
    }
    Ok((0..count).map(move |k| {
        if include_final && k + 1 == count {
            t_final
        } else {
            tick(k)
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Timestamps of `uniform_time_grid` alone, without a profile.
    fn grid_times(
        (t_start, t_final): (f64, f64),
        (t0, dt, include_final): (f64, f64, bool),
        epoch_additions: usize,
    ) -> Result<Vec<f64>, CoppError> {
        let times =
            uniform_time_grid(t_start, t_final, t0, dt, include_final, epoch_additions, "test")?;
        Ok(times.collect())
    }

    /// A node profile that is constant up to 1-ulp rounding noise must sample to a
    /// uniformly spaced `s(t)`: the tiny slope `(a[i+1] - a[i]) / ds` must not
    /// amplify floating-point cancellation into visible position error.
    #[test]
    fn t_to_s_topp2_is_stable_for_nearly_constant_profile() {
        let n = 20_000_usize;
        let ds = 0.01;
        let sdot: f64 = 400.0 / 3.0;
        let a_base = sdot * sdot;
        let s: Vec<f64> = (0..n).map(|i| i as f64 * ds).collect();
        let a: Vec<f64> = (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    a_base
                } else {
                    f64::from_bits(a_base.to_bits() + 1)
                }
            })
            .collect();

        let (_t_final, t_s) = s_to_t_topp2(&s, &a, 0.0).unwrap();
        let dt = 0.002;
        let s_t = t_to_s_topp2(
            &s,
            &a,
            &t_s,
            InterpolationMode::UniformTimeGrid(0.0, dt, false),
        )
        .unwrap();

        assert!(s_t.len() > 100);
        let expected_step = sdot * dt;
        let mut worst = 0.0_f64;
        for pair in s_t.windows(2) {
            worst = worst.max((pair[1] - pair[0] - expected_step).abs());
        }
        assert!(
            worst < 1.0e-9,
            "sampled s(t) spacing deviates from {expected_step} by up to {worst}"
        );
    }

    /// A genuinely accelerating profile must still match the closed-form
    /// constant-acceleration solution.
    #[test]
    fn t_to_s_topp2_matches_constant_acceleration_solution() {
        let b = 3.0;
        let s0 = 1.0;
        let n = 501_usize;
        let s: Vec<f64> = (0..n).map(|i| s0 + i as f64 * 0.01).collect();
        let a: Vec<f64> = s.iter().map(|&x| 2.0 * b * x).collect();

        let (_t_final, t_s) = s_to_t_topp2(&s, &a, 0.0).unwrap();
        let dt = 1.0e-3;
        let s_t = t_to_s_topp2(
            &s,
            &a,
            &t_s,
            InterpolationMode::UniformTimeGrid(0.0, dt, false),
        )
        .unwrap();

        let v0 = (2.0 * b * s0).sqrt();
        for (i, &value) in s_t.iter().enumerate() {
            let t = i as f64 * dt;
            let exact = s0 + v0 * t + 0.5 * b * t * t;
        assert!(
            (value - exact).abs() < 1.0e-9,
            "i={i} value={value} exact={exact}"
        );
        }
    }

    #[test]
    fn t_to_s_topp2_clamps_endpoints_strictly_within_s_range() -> Result<(), CoppError> {
        let s = [0.0, 0.25, 0.5, 0.75, 1.0];
        let a = [0.0, 1.0, 2.0, 1.0, 0.0];
        let (tf, t_s) = s_to_t_topp2(&s, &a, 0.0)?;
        let query = [0.0, t_s[1], 0.5 * tf, t_s[3], tf];
        let sampled = t_to_s_topp2(&s, &a, &t_s, InterpolationMode::NonUniformTimeGrid(&query))?;
        assert_eq!(sampled[0], 0.0);
        assert_eq!(sampled[4], 1.0);
        assert!(sampled.windows(2).all(|w| w[0] <= w[1]));
        Ok(())
    }

    #[test]
    fn topp2_finite_duration_survives_overflow_in_twice_the_span() -> Result<(), CoppError> {
        let (tf, _) = s_to_t_topp2(&[0.0, 1e308], &[1.0; 2], 0.0)?;
        assert_eq!(tf, 1e308);
        let (tf, _) = s_to_t_topp2(&[-1e308, 1e308], &[4.0; 2], 0.0)?;
        assert_eq!(tf, 1e308);
        let s = [-1e308, 1e308];
        let mode = InterpolationMode::NonUniformTimeGrid(&[5e307, 7.5e307, 9.5e307]);
        let samples = t_to_s_topp2(&s, &[4.0; 2], &[0.0, tf], mode)?;
        for (&sample, expected) in samples.iter().zip([0.0, 0.5, 0.9]) {
            assert!((sample / 1e308 - expected).abs() < 1e-15);
        }
        let mode = InterpolationMode::NonUniformTimeGrid(&[2.5e-155]);
        let sample = t_to_s_topp2(&[0.0, 0.25], &[0.0, 1e308], &[0.0, 5e-155], mode)?;
        assert_eq!(sample, [0.0625]);
        assert!(s_to_t_topp2(&[-1e308, 1e308], &[1.0; 2], 0.0).is_err());
        Ok(())
    }

    #[test]
    fn uniform_grid_recovers_rounded_last_step() -> Result<(), CoppError> {
        let start = 1e8;
        let s = [0.0, 0.1];
        let a = [1.0; 2];
        let (end, times) = s_to_t_topp2(&s, &a, start)?;
        assert!(end - start < 0.1);
        for include_final in [false, true] {
            let mode = InterpolationMode::UniformTimeGrid(start, 0.1, include_final);
            assert_eq!(t_to_s_topp2(&s, &a, &times, mode)?, s);
            assert_eq!(grid_times((start, end), (start, 0.1, include_final), 1)?, times);
        }
        Ok(())
    }

    #[test]
    fn uniform_grid_snaps_accumulated_time_at_large_origins() -> Result<(), CoppError> {
        for (start, dt) in [(1000.0, 0.1), (1e8, 0.1), (1e8, 0.15)] {
            for n in [3, 10, 30, 100] {
                let s: Vec<_> = (0..=n).map(|k| k as f64 * dt).collect();
                let a = vec![1.0; n + 1];
                let (end, times) = s_to_t_topp2(&s, &a, start)?;
                let grid = grid_times((start, end), (start, dt, true), n)?;
                assert_eq!(grid.len(), n + 1, "start={start}, dt={dt}, n={n}");
                assert_eq!(grid[n], end);
                assert!(grid.windows(2).all(|pair| pair[1] - pair[0] > 0.99 * dt));
                let mode = InterpolationMode::UniformTimeGrid(start, dt, true);
                let samples = t_to_s_topp2(&s, &a, &times, mode)?;
                assert_eq!(samples.len(), n + 1);
                assert_eq!(samples[n], s[n]);
            }
        }
        Ok(())
    }

    #[test]
    fn uniform_grid_preserves_real_remainders_at_large_origins() -> Result<(), CoppError> {
        for (start, n, dt, remainder) in [
            (1000.0, 10, 0.1, 1e-9),
            (1e8, 10, 0.1, 1e-7),
            (1e8, 100, 0.1, 1e-6),
            (1e8, 10, 1e-6, 1e-7),
        ] {
            let last = start + n as f64 * dt;
            let end = last + remainder;
            let grid = grid_times((start, end), (start, dt, true), 1)?;
            assert_eq!(grid.len(), n + 2, "start={start}, n={n}, tail={remainder}");
            assert_eq!(&grid[n..], &[last, end]);
        }
        // Two-node profile at t0 = 2^30 with 32-ULP remainder must not swallow the 1000th step.
        let t0 = (1_u64 << 30) as f64;
        let end = t0 + 1000.0 + 2.0_f64.powi(-17);
        let grid = grid_times((t0, end), (t0, 1.0, true), 1)?;
        assert_eq!(grid.len(), 1002);
        assert_eq!(grid[1000], t0 + 1000.0);
        assert_eq!(grid[1001], end);
        Ok(())
    }

    #[test]
    fn uniform_grid_is_fma_invariant_and_inverse_2order_handles_extreme_scales() -> Result<(), CoppError> {
        // FMA vs non-FMA consistency: 12 * 0.1 + 0.1 must agree on sample count in both configs.
        let s_unit = [0.0, 1.2];
        let a_unit = [1.0, 1.0];
        let out = t_to_s_topp2(
            &s_unit,
            &a_unit,
            &[0.1, 1.3],
            InterpolationMode::UniformTimeGrid(0.1, 0.1, false),
        )?;
        assert_eq!(out.len(), 13);
        assert_eq!(out[12], 1.2);

        // Overflowing duration (t_s = [-1e308, 1e308]) must recover exact interior positions.
        let big = [-1e308, 1e308];
        let samples = t_to_s_topp2(
            &big,
            &[1.0, 1.0],
            &big,
            InterpolationMode::NonUniformTimeGrid(&[0.0, 9e307]),
        )?;
        assert_eq!(samples[0], 0.0);
        assert!((samples[1] / 1e308 - 0.9).abs() < 1e-15);

        // Subnormal slope must use normalized linear-speed integration for both position and speed.
        let s_sub = [0.0, 1e200];
        let a_sub = [0.0, 4e-124];
        let (tf_sub, ts_sub) = s_to_t_topp2(&s_sub, &a_sub, 0.0)?;
        let mid_t = 0.5 * tf_sub;
        let mid_s = t_to_s_topp2(
            &s_sub,
            &a_sub,
            &ts_sub,
            InterpolationMode::NonUniformTimeGrid(&[mid_t]),
        )?;
        assert!((mid_s[0] / 1e200 - 0.25).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn uniform_grid_handles_overflowing_time_span() -> Result<(), CoppError> {
        // The trajectory spans more than f64::MAX, but the requested grid fits.
        let grid = grid_times((-1e308, 1e308), (0.0, 4e307, true), 1)?;
        assert_eq!(grid, [0.0, 4e307, 8e307, 1e308]);
        for include_final in [false, true] {
            let grid = grid_times((-1e308, 1e308), (-1e308, 1e308, include_final), 1)?;
            assert_eq!(grid, [-1e308, 0.0, 1e308]);
        }
        Ok(())
    }

    #[test]
    fn uniform_grid_uses_time_for_final_sample() -> Result<(), CoppError> {
        // Two different query times can round to the same position.
        let s = [1e16, 1e16 + 2.0];
        let mode = InterpolationMode::UniformTimeGrid(0.0, 1.5, true);
        let out = t_to_s_topp2(&s, &[1.0; 2], &[0.0, 2.0], mode)?;
        assert_eq!(out, [s[0], s[1], s[1]]);

        // A step smaller than the resolution of the time axis loses samples.
        let mode = InterpolationMode::UniformTimeGrid(1e16, 0.5, false);
        assert!(t_to_s_topp2(&[0.0, 2.0], &[1.0; 2], &s, mode).is_err());
        let grid = grid_times((0.0, 1e-16), (0.0, 4e-17, true), 1)?;
        assert_eq!(grid, [0.0, 4e-17, 8e-17, 1e-16]);
        Ok(())
    }

    #[test]
    fn uniform_time_grid_includes_final_floor_step() -> Result<(), CoppError> {
        // With a = 1, t(s) = s in [0, 0.35]. At dt = 0.1, k = 0, 1, 2, 3 all satisfy k*dt <= 0.35.
        let s = [0.0, 0.175, 0.35];
        let a = [1.0, 1.0, 1.0];
        let (tf, t_s) = s_to_t_topp2(&s, &a, 0.0)?;
        assert!((tf - 0.35).abs() < 1e-12);

        let no_final = t_to_s_topp2(&s, &a, &t_s, InterpolationMode::UniformTimeGrid(0.0, 0.1, false))?;
        assert_eq!(no_final.len(), 4);
        assert!((no_final[3] - 0.3).abs() < 1e-12);

        let with_final = t_to_s_topp2(&s, &a, &t_s, InterpolationMode::UniformTimeGrid(0.0, 0.1, true))?;
        assert_eq!(with_final.len(), 5);
        assert!((with_final[3] - 0.3).abs() < 1e-12);
        assert_eq!(with_final[4], 0.35);

        // Exact integer multiple (t_final = 0.5, dt = 0.25): include_final=false keeps 0.5;
        // include_final=true snaps 0.5 without duplicating it.
        let s_exact = [0.0, 0.25, 0.5];
        let (_tf_ex, ts_exact) = s_to_t_topp2(&s_exact, &a, 0.0)?;
        let exact_no_final = t_to_s_topp2(
            &s_exact,
            &a,
            &ts_exact,
            InterpolationMode::UniformTimeGrid(0.0, 0.25, false),
        )?;
        assert_eq!(exact_no_final, vec![0.0, 0.25, 0.5]);
        let exact_with_final = t_to_s_topp2(
            &s_exact,
            &a,
            &ts_exact,
            InterpolationMode::UniformTimeGrid(0.0, 0.25, true),
        )?;
        assert_eq!(exact_with_final, vec![0.0, 0.25, 0.5]);

        // Pre-motion NaN samples must stay NaN while include_final still appends s_final.
        let s_pre = [0.0, 0.5, 1.0];
        let a_pre = [1.0, 1.0, 1.0];
        let (_tf, t_pre) = s_to_t_topp2(&s_pre, &a_pre, 10.0)?;
        let out_pre = t_to_s_topp2(
            &s_pre,
            &a_pre,
            &t_pre,
            InterpolationMode::UniformTimeGrid(9.0, 0.8, true),
        )?;
        assert_eq!(out_pre.len(), 4);
        assert!(out_pre[0].is_nan() && out_pre[1].is_nan());
        assert_eq!(*out_pre.last().unwrap(), 1.0);

        // Keep both endpoints when dt exceeds the entire duration, even at a large origin.
        let (_tf_big, t_big) = s_to_t_topp2(&s_pre, &a_pre, 1e8)?;
        let span_big = (t_big[0], *t_big.last().unwrap());
        let grid_big = grid_times(span_big, (t_big[0], 1.5, true), t_big.len() - 1)?;
        assert_eq!(grid_big.len(), 2);

        // s_to_t_topp2 rejects precision collapse where t_next == t_prev.
        assert!(s_to_t_topp2(&[0.0, 1e-18], &[1.0, 1.0], 1e8).is_err());

        // Extreme wide and subnormal intervals must avoid overflow and premature underflow,
        // while true derivative overflow returns an explicit error instead of `Inf`/`NaN`.
        let scaled = a_to_b_topp2(&[-1e308, 1e308], &[0.0, 1e308])?;
        assert_eq!(scaled, vec![0.25]);
        let min_sub = f64::from_bits(1);
        assert_eq!(a_to_b_topp2(&[0.0, min_sub], &[0.0, min_sub])?, vec![0.5]);
        assert!(a_to_b_topp2(&[0.0, 1e-308], &[0.0, 1e308]).is_err());

        // Near-end queries on subnormal-slope intervals must stay accurate and monotone.
        let s_end = [-(2.0_f64.powi(104)), 0.0];
        let a_end = [2.0_f64.powi(-970), 0.0];
        let (tf_end, t_end) = s_to_t_topp2(&s_end, &a_end, 0.0)?;
        let t_prev1 = tf_end.next_down();
        let t_prev2 = t_prev1.next_down();
        let s_near = t_to_s_topp2(
            &s_end,
            &a_end,
            &t_end,
            InterpolationMode::NonUniformTimeGrid(&[t_prev2, t_prev1, tf_end]),
        )?;
        assert_eq!(s_near, vec![-1.0, -0.25, 0.0]);

        // Adjacent float monotonicity across midpoint on subnormal-a interval.
        let a_sub_accel = [min_sub, 16.0 * min_sub];
        let (tf_sub, t_sub) = s_to_t_topp2(&[0.0, 1.0], &a_sub_accel, 0.0)?;
        let mut mid_grid = vec![tf_sub * 0.5];
        for _ in 0..8 {
            mid_grid.push(mid_grid.last().unwrap().next_up());
        }
        let s_mid = t_to_s_topp2(
            &[0.0, 1.0],
            &a_sub_accel,
            &t_sub,
            InterpolationMode::NonUniformTimeGrid(&mid_grid),
        )?;
        assert!(s_mid.windows(2).all(|w| w[1] >= w[0]));

        // Early query where `dt / dur` underflows to 0 must still recover `dt * v0`,
        // including non-power-of-two velocities where `eval_back` has positive rounding residual.
        let s_wide = [0.0, 2.0_f64.powi(1000)];
        let a_wide = [2.0_f64.powi(-44), 0.0];
        let (_tf_wide, t_wide) = s_to_t_topp2(&s_wide, &a_wide, 0.0)?;
        let s_early = t_to_s_topp2(
            &s_wide,
            &a_wide,
            &t_wide,
            InterpolationMode::NonUniformTimeGrid(&[2.0_f64.powi(-52)]),
        )?;
        assert_eq!(s_early, vec![2.0_f64.powi(-74)]);

        let a_wide_np2 = [15.0 * 2.0_f64.powi(-44), 0.0];
        let (_tf_np2, t_np2) = s_to_t_topp2(&s_wide, &a_wide_np2, 0.0)?;
        let s_np2 = t_to_s_topp2(
            &s_wide,
            &a_wide_np2,
            &t_np2,
            InterpolationMode::NonUniformTimeGrid(&[2.0_f64.powi(-55)]),
        )?;
        let expected_np2 = 2.0_f64.powi(-55) * a_wide_np2[0].sqrt();
        assert!((s_np2[0] - expected_np2).abs() <= 2.0 * f64::EPSILON * expected_np2);

        // Subnormal time step must not underflow when scaling `0.5 * dv` first.
        let s_tiny_dt = [0.0, 2.0_f64.powi(-563)];
        let a_tiny_dt = [0.0, 2.0_f64.powi(1022)];
        let (_tf_tiny, t_tiny) = s_to_t_topp2(&s_tiny_dt, &a_tiny_dt, 0.0)?;
        let s_tiny = t_to_s_topp2(
            &s_tiny_dt,
            &a_tiny_dt,
            &t_tiny,
            InterpolationMode::NonUniformTimeGrid(&[min_sub]),
        )?;
        assert_eq!(s_tiny, vec![2.0_f64.powi(-565)]);
        Ok(())
    }
}
