//! This example uses [`ScpSolver`](copp::solver::scp::ScpSolver) with the
//! COPP3-SOCP backend to convert an analytic path into a third-order
//! convex-objective trajectory whose axial velocity, acceleration, and jerk all
//! stay within `[-1, 1]`.

use copp::InterpolationMode;
use copp::diag::CoppError;
use copp::path::{Jet3, Path, sin};
use copp::robot::{KinematicLimits, LimitSet, PointMass, Robot};
use copp::solver::copp3_socp::{
    ClarabelOptionsBuilder, CoppObjective, ScpOptionsBuilder, s_to_t_topp3, t_to_s_topp3,
};
use copp::solver::scp::{Copp3Boundary, ScpSolverBuilder};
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

    // 3) Every axis keeps -1 <= velocity, acceleration, jerk <= 1. On the stations
    // of the path, the limits become constraint rows.
    let mut limits = LimitSet::new(&robot);
    limits.add_kinematic(
        robot.config(),
        KinematicLimits::new()
            .with_component_velocity(1.0, -1.0)
            .with_component_acceleration(1.0, -1.0)
            .with_component_jerk(1.0, -1.0),
    )?;
    let constraints = instance.generate_constraints(&limits)?;

    // 4) Configure the seed, backend and outer SCP solve.
    // Here we use a hybrid objective: 1.0 * time + 0.1 * thermal energy.
    // The thermal energy uses the torque of the robot, and with it the
    // dynamics: the point mass of step 2, tau = ddq. A real robot attaches its
    // own inverse dynamics with `Robot::with_dynamics`.
    let objectives = [
        CoppObjective::Time(1.0),
        CoppObjective::ThermalEnergy(0.1, &[1.0; DIM]),
    ];

    // With the thermal energy, the cone problem is ill-conditioned near its
    // optimum, and Clarabel can stall before its default tolerances of 1e-8.
    // Tolerances of 1e-6 avoid this and change t_final by about 1e-6 s.
    let mut clarabel_settings = ClarabelOptionsBuilder::new()
        .build()?
        .clarabel_settings()
        .clone();
    clarabel_settings.tol_gap_abs = 1e-6;
    clarabel_settings.tol_gap_rel = 1e-6;
    clarabel_settings.tol_feas = 1e-6;
    let options_socp = ClarabelOptionsBuilder::with_clarabel_setting(clarabel_settings)
        .allow_almost_solved(true)
        .build()?;
    // The default is one third-order solve; add .max_iterations(5) for refinement.
    // Use the initial TOPP2-RA reference as a fixed upper bound on a(s).
    // Only the problem's own copy of the bounds changes; the constraints do not.
    // Set .amax_substitute(false) to keep the original bounds.
    let options_scp = ScpOptionsBuilder::new().amax_substitute(true).build()?;

    // 5) Solve COPP3-SOCP with ScpSolver. The closed interval (0, n - 1) contains
    // all n stations. Both endpoints have a = b = 0, allowing at most one
    // stationary interval at each end. Without .with_a_ref(..) on the
    // builder, the first solve computes a TOPP2-RA seed.
    let boundary = Copp3Boundary {
        a_boundary: (0.0, 0.0),
        b_boundary: (0.0, 0.0),
        num_stationary_max: (1, 1),
    };
    let mut solver = ScpSolverBuilder::new((&instance, &constraints), (0, n - 1), boundary)
        .with_objectives(&objectives)
        .build()?;
    // Passing true as update_reference would make this profile the next reference.
    // None uses the builder's objectives; Some(..) replaces them for this call.
    let result = solver.copp3_socp(&options_socp, &options_scp, false, None)?;
    let profile = &result.profile;

    // 6) Post-process the final profile: (profile,s) -> t(s) -> s(t).
    // t_final is the traversal time; t_s[i] is the time at which s_i is reached.
    let (t_final, t_s) = s_to_t_topp3(&s, profile.as_parts(), 0.0)?;
    // Sample s(t) every 1e-3 seconds for plotting or downstream control.
    let dt = 1e-3;
    let s_t = t_to_s_topp3(
        &s,
        profile.as_parts(),
        &t_s,
        InterpolationMode::UniformTimeGrid(0.0, dt, true),
    )?;

    // 7) Report the final trajectory and outer iteration outcome.
    println!("COPP3-SOCP done.");
    println!("dim = {DIM}, N = {n}");
    println!(
        "iterations = {}, stop_reason = {:?}",
        result.iterations, result.stop_reason
    );
    println!("t_final = {t_final:.6} s");
    println!("a_profile.len() = {}", profile.a.len());
    println!("b_profile.len() = {}", profile.b.len());
    println!("s(t) samples = {}", s_t.len());

    Ok(())
}
