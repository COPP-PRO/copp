//! Test-only planar 2-DoF robot with closed-form dynamics.
//!
//! # Method identity
//! This module provides a compact analytic robot model used to validate
//! `inverse_dynamics()` consistency against explicit
//! `M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q)` assembly.
//!
//! # Scope
//! The module is compiled only for tests (`#[cfg(test)]` in parent module).

use crate::constraints::Constraints;
use crate::diag::{CoppError, RobotDynamicsError};
use crate::path::{Jet3, Path, cos, sin};
use crate::robot::{Dynamics, KinematicLimits, LimitSet, PathInstance};
use nalgebra::DMatrix;
use std::f64::consts::PI;
use std::sync::Arc;

/// Planar 2-link revolute robot with endpoint lumped masses.
///
/// # Assumptions
/// - Link inertias are neglected.
/// - Masses `m1`, `m2` are concentrated at link endpoints.
/// - Joint state is `q = [theta1, theta2]`,
///   velocity is `dq = [dtheta1, dtheta2]`.
pub(crate) struct Plannar2LinkEnd {
    /// Mass associated with first link endpoint.
    pub m1: f64,
    /// Mass associated with second link endpoint.
    pub m2: f64,
    /// Length of first link.
    pub l1: f64,
    /// Length of second link.
    pub l2: f64,
    /// Gravity acceleration magnitude.
    pub g: f64,
}

impl Plannar2LinkEnd {
    /// Construct the 2-link model with default gravity `g = 9.81`.
    ///
    /// # Parameters
    /// - `m1`, `m2`: endpoint masses.
    /// - `l1`, `l2`: link lengths.
    pub fn new(m1: f64, m2: f64, l1: f64, l2: f64) -> Self {
        Self {
            m1,
            m2,
            l1,
            l2,
            g: 9.81,
        }
    }

    /// Fill the joint-space mass matrix `M(q)`.
    ///
    /// # Parameters
    /// - `q`: joint positions (`[theta1, theta2]`).
    /// - `mass`: writable `2x2` matrix buffer.
    fn fill_mass_matrix(&self, q: &[f64], mass: &mut DMatrix<f64>) {
        let q2 = q[1];
        let (_s2, c2) = q2.sin_cos();

        // M11 = m1*l1^2 + m2*(l1^2 + l2^2 + 2*l1*l2*cos(q2))
        // M12 = M21 = m2*(l2^2 + l1*l2*cos(q2))
        // M22 = m2*l2^2
        let m11 = (self.m1 + self.m2) * self.l1.powi(2)
            + self.m2 * self.l2.powi(2)
            + 2.0 * self.m2 * self.l1 * self.l2 * c2;
        let m12 = self.m2 * self.l2.powi(2) + self.m2 * self.l1 * self.l2 * c2;
        let m22 = self.m2 * self.l2.powi(2);

        mass[(0, 0)] = m11;
        mass[(0, 1)] = m12;
        mass[(1, 0)] = m12;
        mass[(1, 1)] = m22;
    }

    /// Fill Coriolis matrix `C(q, dq)`.
    ///
    /// # Parameters
    /// - `q`: joint positions.
    /// - `dq`: joint velocities.
    /// - `coriolis`: writable `2x2` matrix buffer.
    fn fill_coriolis_matrix(&self, q: &[f64], dq: &[f64], coriolis: &mut DMatrix<f64>) {
        let q2 = q[1];
        let dq1 = dq[0];
        let dq2 = dq[1];
        let s2 = q2.sin();

        // C11 = -m2*l1*l2*sin(q2)*dq2
        // C12 = -m2*l1*l2*sin(q2)*(dq1 + dq2)
        // C21 = m2*l1*l2*sin(q2)*dq1
        // C22 = 0
        let h = self.m2 * self.l1 * self.l2 * s2;

        coriolis[(0, 0)] = -h * dq2;
        coriolis[(0, 1)] = -h * (dq1 + dq2);
        coriolis[(1, 0)] = h * dq1;
        coriolis[(1, 1)] = 0.0;
    }

    /// Fill gravity vector `g(q)`.
    ///
    /// # Parameters
    /// - `q`: joint positions.
    /// - `gravity`: writable vector buffer of length `2`.
    fn fill_gravity_vector(&self, q: &[f64], gravity: &mut [f64]) {
        let q1 = q[0];
        let q2 = q[1];
        let (_s1, c1) = q1.sin_cos();
        let (_s12, c12) = (q1 + q2).sin_cos();
        // y-axis is up, gravity is along -y
        let g = [
            (self.m1 + self.m2) * self.g * self.l1 * c1 + self.m2 * self.g * self.l2 * c12,
            self.m2 * self.g * self.l2 * c12,
        ];
        gravity.copy_from_slice(&g);
    }
}

impl Dynamics for Plannar2LinkEnd {
    /// Return fixed DoF = 2.
    #[inline(always)]
    fn dim(&self) -> usize {
        2
    }

    /// Evaluate inverse dynamics in closed form.
    ///
    /// Implements
    /// `tau = M(q) * ddq + C(q, dq) * dq + g(q)`
    /// with explicit scalar expressions for this 2-link model.
    fn inverse_dynamics(
        &self,
        q: &[f64],
        dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError> {
        let q2 = q[1];
        let q1 = q[0];
        let dq2 = dq[1];
        let dq1 = dq[0];
        let ddq2 = ddq[1];
        let ddq1 = ddq[0];

        let c1 = q1.cos();
        let (s2, c2) = q2.sin_cos();
        let c12 = (q1 + q2).cos();

        // Common factors
        let l1_sq = self.l1 * self.l1;
        let l2_sq = self.l2 * self.l2;
        let m2_l2_sq = self.m2 * l2_sq;
        let m2_l1_l2 = self.m2 * self.l1 * self.l2;
        let h_cos = m2_l1_l2 * c2;
        let h_sin = m2_l1_l2 * s2;

        // Inertia part (only terms needed by tau)
        let i11 = ((self.m1 + self.m2) * l1_sq + m2_l2_sq + 2.0 * h_cos) * ddq1;
        let i12 = (m2_l2_sq + h_cos) * ddq2;
        let i21 = (m2_l2_sq + h_cos) * ddq1;
        let i22 = m2_l2_sq * ddq2;

        // Coriolis/centrifugal part: C(q, dq) * dq
        let c_tau1 = -h_sin * (2.0 * dq1 * dq2 + dq2 * dq2);
        let c_tau2 = h_sin * dq1 * dq1;

        // Gravity part
        let g2 = self.m2 * self.g * self.l2 * c12;
        let g1 = (self.m1 + self.m2) * self.g * self.l1 * c1 + g2;

        // tau = M(q) * ddq + C(q, dq) * dq + g(q)
        tau[0] = i11 + i12 + c_tau1 + g1;
        tau[1] = i21 + i22 + c_tau2 + g2;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;

    /// Monte-Carlo consistency test:
    /// compares closed-form `inverse_dynamics()` against explicit
    /// `M*ddq + C*dq + g` assembly over random states.
    #[test]
    #[ignore = "slow"]
    fn test_inverse_dynamics_consistency_random() {
        let n_exp = 1000000;
        let tol = 1e-10;

        let robot = Plannar2LinkEnd::new(2.0, 1.5, 0.8, 0.6);
        let mut rng = rand::rng();

        let mut m = DMatrix::<f64>::zeros(2, 2);
        let mut c = DMatrix::<f64>::zeros(2, 2);
        let mut g = [0.0_f64; 2];
        let mut tau_id = [0.0_f64; 2];

        for i_exp in 0..n_exp {
            let q = [
                rng.random_range(-std::f64::consts::PI..std::f64::consts::PI),
                rng.random_range(-std::f64::consts::PI..std::f64::consts::PI),
            ];
            let dq = [rng.random_range(-10.0..10.0), rng.random_range(-10.0..10.0)];
            let ddq = [rng.random_range(-50.0..50.0), rng.random_range(-50.0..50.0)];

            <Plannar2LinkEnd as Dynamics>::inverse_dynamics(&robot, &q, &dq, &ddq, &mut tau_id)
                .unwrap();

            Plannar2LinkEnd::fill_mass_matrix(&robot, &q, &mut m);
            Plannar2LinkEnd::fill_coriolis_matrix(&robot, &q, &dq, &mut c);
            Plannar2LinkEnd::fill_gravity_vector(&robot, &q, &mut g);

            let tau_ref0 = m[(0, 0)] * ddq[0]
                + m[(0, 1)] * ddq[1]
                + c[(0, 0)] * dq[0]
                + c[(0, 1)] * dq[1]
                + g[0];
            let tau_ref1 = m[(1, 0)] * ddq[0]
                + m[(1, 1)] * ddq[1]
                + c[(1, 0)] * dq[0]
                + c[(1, 1)] * dq[1]
                + g[1];
            let tau_ref = [tau_ref0, tau_ref1];

            let e0 = (tau_id[0] - tau_ref0).abs();
            let e1 = (tau_id[1] - tau_ref1).abs();
            assert!(
                e0 <= tol && e1 <= tol,
                "Mismatch at sample {i_exp}: e0={e0:.3e}, e1={e1:.3e}, q={q:?}, dq={dq:?}, ddq={ddq:?}, tau_id={tau_id:?}, tau_ref={tau_ref:?}"
            );

            if (i_exp + 1) % 10000 == 0 {
                crate::diag::copp_log!(
                    crate::diag::Verbosity::Summary,
                    "Exp {}: e0={e0:.6e}, e1={e1:.6e}",
                    i_exp + 1
                );
            }
        }
    }
}

// A two-joint arm with inertia, Coriolis, gravity, and dry friction. Where
// `q[0]` exceeds `nan_above`, joint 1 gets a NaN torque.
#[derive(Clone, Copy)]
pub(crate) struct FrictionArm {
    pub nan_above: f64,
}

impl FrictionArm {
    pub(crate) fn new() -> Self {
        Self {
            nan_above: f64::INFINITY,
        }
    }

    pub(crate) fn tau(&self, q: &[f64], dq: &[f64], ddq: &[f64], tau: &mut [f64]) {
        let sign = |v: f64| if v.abs() <= 1e-16 { 0.0 } else { v.signum() };
        let c = q[1].cos();
        tau[0] = (3.0 + c) * ddq[0] + (1.0 + 0.5 * c) * ddq[1]
            - 0.5 * q[1].sin() * dq[1] * (2.0 * dq[0] + dq[1])
            + 9.81 * q[0].cos()
            + 0.2 * sign(dq[0]);
        tau[1] = (1.0 + 0.5 * c) * ddq[0]
            + ddq[1]
            + 0.5 * q[1].sin() * dq[0] * dq[0]
            + 2.0 * (q[0] + q[1]).cos()
            + 0.1 * sign(dq[1]);
        if q[0] > self.nan_above {
            tau[1] = f64::NAN;
        }
    }
}

impl Dynamics for FrictionArm {
    fn dim(&self) -> usize {
        2
    }

    fn inverse_dynamics(
        &self,
        q: &[f64],
        dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError> {
        self.tau(q, dq, ddq, tau);
        Ok(())
    }
}

// A path of the arm on `[0, 1]`.
pub(crate) fn arm_path() -> Result<Arc<Path>, CoppError> {
    Ok(Arc::new(Path::from_parametric(
        |s: Jet3| vec![sin(2.0 * PI * s) + 0.3 * s, cos(3.0 * PI * s + 0.2)],
        0.0,
        1.0,
    )?))
}

// Component and torque limits of the arm.
pub(crate) mod arm_limits {
    pub(crate) const VEL: ([f64; 2], [f64; 2]) = ([2.0, 3.0], [-2.5, -3.0]);
    pub(crate) const ACC: ([f64; 2], [f64; 2]) = ([10.0, 12.0], [-11.0, -12.0]);
    pub(crate) const JERK: ([f64; 2], [f64; 2]) = ([100.0, 90.0], [-100.0, -80.0]);
    pub(crate) const TORQUE: ([f64; 2], [f64; 2]) = ([40.0, 20.0], [-35.0, -20.0]);

    use crate::diag::CoppError;
    use crate::robot::{KinematicLimits, LimitSet, Robot, TorqueLimits};

    pub(crate) fn kinematic() -> KinematicLimits {
        KinematicLimits::new()
            .with_component_velocity(VEL.0, VEL.1)
            .with_component_acceleration(ACC.0, ACC.1)
            .with_component_jerk(JERK.0, JERK.1)
    }

    pub(crate) fn torque() -> TorqueLimits {
        TorqueLimits::new().with_torque(TORQUE.0, TORQUE.1)
    }

    pub(crate) fn all(robot: &Robot) -> Result<LimitSet, CoppError> {
        let mut limits = LimitSet::new(robot);
        limits
            .add_kinematic(robot.config(), kinematic())?
            .add_dynamic(torque())?;
        Ok(limits)
    }
}

// The rows of `limits` in the configuration space, on the stations of `path`.
pub(crate) fn config_rows(
    path: &PathInstance<'_>,
    limits: KinematicLimits,
) -> Result<Constraints, CoppError> {
    let robot = path.robot();
    path.generate_constraints(LimitSet::new(robot).add_kinematic(robot.config(), limits)?)
}

// `n` stations on `[0, 1]`.
pub(crate) fn grid(n: usize) -> Vec<f64> {
    (0..n).map(|j| j as f64 / (n - 1) as f64).collect()
}

pub(crate) fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

// The two constraint sets hold the same stations and the same rows, bit for
// bit.
pub(crate) fn assert_same_rows(new: &Constraints, old: &Constraints) -> Result<(), CoppError> {
    assert_rows_with_acc_cmp(new, old, |_, x, y| x.to_bits() == y.to_bits())
}

// Only second-order entries use the supplied comparison, indexed by row.
pub(crate) fn assert_rows_with_acc_cmp(
    new: &Constraints,
    old: &Constraints,
    same: impl Fn(usize, f64, f64) -> bool,
) -> Result<(), CoppError> {
    let (start, end) = (new.idx_s_start(), new.idx_s_end());
    assert_eq!((start, end), (old.idx_s_start(), old.idx_s_end()));
    assert_eq!(bits(new.s_vec(start, end)?), bits(old.s_vec(start, end)?));
    assert_eq!(
        bits(new.amax_vec(start, end)?),
        bits(old.amax_vec(start, end)?)
    );
    for idx in start..end {
        let (a, b) = (new.get_acc_constraints(idx)?, old.get_acc_constraints(idx)?);
        for (name, x, y) in [("a", &a.0, &b.0), ("b", &a.1, &b.1), ("max", &a.2, &b.2)] {
            assert_eq!(x.shape(), y.shape(), "acceleration rows at idx_s = {idx}");
            for (row, (&got, &want)) in x.iter().zip(y.iter()).enumerate() {
                assert!(
                    same(row, got, want),
                    "acceleration {name} at idx_s = {idx}, row {row}: got {got}, expected {want}"
                );
            }
        }
        let (a, b) = (
            new.get_jerk_constraints(idx)?,
            old.get_jerk_constraints(idx)?,
        );
        for (x, y) in [
            (&a.0, &b.0),
            (&a.1, &b.1),
            (&a.2, &b.2),
            (&a.3, &b.3),
            (&a.4, &b.4),
        ] {
            assert_eq!(x.shape(), y.shape(), "jerk rows at idx_s = {idx}");
            assert_eq!(bits(x.iter().copied()), bits(y.iter().copied()));
        }
    }
    Ok(())
}
