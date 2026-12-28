//! This example uses [`copp2_socp`] to convert an analytic path into a
//! second-order convex-objective trajectory whose axial velocity and acceleration
//! both stay within `[-1, 1]`.

use copp::InterpolationMode;
use copp::diag::CoppError;
use copp::path::{Jet3, Path, sin};
use copp::robot::{KinematicLimits, LimitSet, PointMass, Robot};
use copp::solver::copp2_socp::{
    ClarabelOptionsBuilder, Copp2ProblemBuilder, CoppObjective, copp2_socp, s_to_t_topp2,
    t_to_s_topp2,
};
use std::f64::consts::PI;

fn main() -> Result<(), CoppError> {
    // 1) Deterministic 3-axis Lissajous path q(s), s in [0, 1]
    let path = Path::from_parametric(
        |s: Jet3| {
            vec![
                sin(2.0 * PI * s + 0.0),
                sin(3.0 * PI * s + 0.3),
                sin(5.0 * PI * s + 0.7),
            ]
        },
        0.0,
        1.0,
    )?;

    // `n` is the number of stations s_i at which the constraints hold.
    let n = 1001;
    let s: Vec<f64> = (0..n).map(|j| j as f64 / (n - 1) as f64).collect();

    // 2) A 3-axis robot, a point mass per axis, and the path on its stations.
    const DIM: usize = 3;
    let robot = Robot::new(DIM)?.with_dynamics(PointMass::new(DIM))?;
    let instance = robot.track(robot.config(), path, &s)?;

    // 3) Every axis keeps -1 <= velocity, acceleration <= 1. On the stations of
    // the path, the limits become constraint rows.
    let mut limits = LimitSet::new(&robot);
    limits.add_kinematic(
        robot.config(),
        KinematicLimits::new()
            .with_component_velocity(1.0, -1.0)
            .with_component_acceleration(1.0, -1.0),
    )?;
    let constraints = instance.generate_constraints(&limits)?;

    // 4) Build COPP2 problem and solve COPP2-SOCP (Clarabel backend)
    // Here we use a hybrid objective: 1.0 * time + 0.1 * thermal energy.
    // The thermal energy uses the torque of the robot, and with it the
    // dynamics: the point mass of step 2, tau = ddq. A real robot attaches its
    // own inverse dynamics with `Robot::with_dynamics`.
    let objectives = [
        CoppObjective::Time(1.0),
        CoppObjective::ThermalEnergy(0.1, &[1.0; DIM]),
    ];
    let idx_s_interval = (0, n - 1); // 0 <= k <= n-1
    let a_boundary = (0.0, 0.0); // a(0) = 0, a(1) = 0
    let problem = Copp2ProblemBuilder::new(
        (&instance, &constraints),
        idx_s_interval,
        a_boundary,
        &objectives,
    )
    .build()?;
    let options = ClarabelOptionsBuilder::new()
        .allow_almost_solved(true)
        .build()?;

    let a_socp = copp2_socp(&problem, &options)?;

    // 5) Post-process COPP2-SOCP results: a(s) -> t(s) -> s(t)
    // t_final is the traversal time of the path.
    // t_s[i] is the time at which the path parameter s_i is reached.
    let (t_final, t_s) = s_to_t_topp2(&s, &a_socp, 0.0)?;
    // s_t is a uniform time grid of s(t) with dt = 1e-3s. This is useful for plotting and downstream control.
    let dt = 1e-3;
    let s_t = t_to_s_topp2(
        &s,
        &a_socp,
        &t_s,
        InterpolationMode::UniformTimeGrid(0.0, dt, true),
    )?;

    // 6) Print some results. More detailed results and plots can be achieved by the user.
    println!("COPP2-SOCP done.");
    println!("dim = {DIM}, N = {n}");
    println!("t_final = {t_final:.6} s");
    println!("a_profile.len() = {}", a_socp.len());
    println!("s(t) samples = {}", s_t.len());

    Ok(())
}
