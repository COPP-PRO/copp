//! Regression tests for TOPP2-RA numerical robustness: squared parameter speeds
//! `a = sdot^2` far above/below unity (units of mm, um, nm), and fine station
//! grids on large-radius arcs where adjacent LP rows are nearly parallel.

use copp::constraints::Constraints;
use copp::diag::CoppError;
use copp::path::{Jet3, Path, cos, sin};
use copp::robot::{KinematicLimits, LimitSet, Robot};
use copp::solver::reach_set2::{reach_set2_backward, reach_set2_bidirectional};
use copp::solver::topp2_ra::{
    ReachSet2OptionsBuilder, Topp2ProblemBuilder, s_to_t_topp2, topp2_ra,
};
use nalgebra::DMatrix;

const ACC: f64 = 3000.0;

fn solve(
    path: &Path,
    dim: usize,
    n: usize,
    v_max: f64,
    feed: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>), CoppError> {
    solve_with_acc(path, dim, n, v_max, ACC, feed)
}

fn solve_with_acc(
    path: &Path,
    dim: usize,
    n: usize,
    v_max: f64,
    acc: f64,
    feed: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>), CoppError> {
    let s_max = path.s_range().1;
    let s: Vec<f64> = (0..n).map(|k| s_max * k as f64 / (n - 1) as f64).collect();
    let robot = Robot::new(dim)?;
    let instance = robot.track(robot.config(), path.evaluate_up_to_2nd(&s)?, &s)?;
    let mut limits = LimitSet::new(&robot);
    limits.add_kinematic(
        robot.config(),
        KinematicLimits::new()
            .with_component_velocity(v_max, -v_max)
            .with_component_acceleration(acc, -acc),
    )?;
    let mut constraints = instance.generate_constraints(&limits)?;
    // The feed bound is added to the rows by hand.
    if let Some(feed) = feed {
        constraints.with_constraint_1order(vec![feed * feed; n].as_slice(), 0)?;
    }
    let problem = Topp2ProblemBuilder::new(&constraints, (0, n - 1), (0.0, 0.0)).build()?;
    let a = topp2_ra(&problem, &ReachSet2OptionsBuilder::new().build()?)?;
    Ok((s, a))
}

/// A 1-D line with a constant velocity/acceleration box must give the textbook
/// bang-bang profile, whose traversal time is `2 v/A + (L - v^2/A)/v`, for parameter speeds
/// well above 1000 (i.e. `a = sdot^2` well above `1e6`).
#[test]
fn line_reaches_velocity_limit_above_lp_bound() -> Result<(), CoppError> {
    let length = 1000.0;
    let path = Path::from_parametric(|s: Jet3| vec![s], 0.0, length)?;
    for v_max in [1300.0, 1420.0, 1666.667] {
        let (s, a) = solve(&path, 1, 1001, v_max, None)?;
        let peak = a.iter().cloned().fold(0.0, f64::max);
        let (t_final, _) = s_to_t_topp2(&s, &a, 0.0)?;
        let t_theory = 2.0 * v_max / ACC + (length - v_max * v_max / ACC) / v_max;
        assert!(
            (peak - v_max * v_max).abs() <= 1e-6 * v_max * v_max,
            "v_max = {v_max}: peak a = {peak}"
        );
        assert!(
            (t_final - t_theory).abs() <= 1e-6 * t_theory,
            "v_max = {v_max}: t = {t_final}, theory = {t_theory}"
        );
    }
    Ok(())
}

/// A half circle of radius 1000 driven at 1333.33 mm/s (F80000) with a first-order
/// feed constraint must cruise at the feed; no node may collapse to `a = 1e6`.
#[test]
fn arc_has_no_dip_at_lp_bound() -> Result<(), CoppError> {
    let radius = 1000.0;
    let feed = 4000.0 / 3.0;
    let path = Path::from_parametric(
        move |s: Jet3| vec![radius * cos(s / radius), radius * sin(s / radius)],
        0.0,
        std::f64::consts::PI * radius,
    )?;
    let (s, a) = solve(&path, 2, 1001, feed, Some(feed))?;
    let cruise = a
        .iter()
        .filter(|&&x| x >= feed * feed * (1.0 - 1e-6))
        .count();
    let dips = a.iter().filter(|&&x| (x - 1e6).abs() < 1.0).count();
    let (t_final, _) = s_to_t_topp2(&s, &a, 0.0)?;
    // Centripetal load is below the axis limit, so the profile is accelerate / cruise / decelerate.
    let t_theory = 2.0 * feed / ACC + (std::f64::consts::PI * radius - feed * feed / ACC) / feed;
    assert_eq!(dips, 0, "nodes stuck at a = 1e6");
    assert!(
        cruise > a.len() * 3 / 4,
        "cruise nodes = {cruise} of {}",
        a.len()
    );
    assert!(
        (t_final - t_theory).abs() <= 5e-3 * t_theory,
        "t = {t_final}, theory = {t_theory}"
    );
    Ok(())
}

fn half_circle(radius: f64) -> Result<Path, CoppError> {
    Ok(Path::from_parametric(
        move |s: Jet3| vec![radius * cos(s / radius), radius * sin(s / radius)],
        0.0,
        std::f64::consts::PI * radius,
    )?)
}

/// The same line-and-box problem expressed in m, mm, um and nm (`a` spanning 24
/// orders of magnitude) must give the same traversal time: no internal constant
/// may depend on the unit of the path parameter.
#[test]
fn line_is_unit_invariant() -> Result<(), CoppError> {
    let mut times = Vec::new();
    for unit in [1e-3, 1.0, 1e3, 1e6] {
        let length = 1000.0 * unit;
        let v_max = 1666.667 * unit;
        let path = Path::from_parametric(|s: Jet3| vec![s], 0.0, length)?;
        let (s, a) = solve_with_acc(&path, 1, 1001, v_max, ACC * unit, None)?;
        times.push(s_to_t_topp2(&s, &a, 0.0)?.0);
    }
    for &t in &times[1..] {
        assert!((t - times[0]).abs() <= 1e-9 * times[0], "times = {times:?}");
    }
    Ok(())
}

/// A half circle expressed in nm (`a ~ 2e18`) on a 10 000-station grid: the rows of
/// the reachability LP have tiny norms and must still be normalized exactly.
#[test]
fn arc_is_unit_invariant_at_nm_scale() -> Result<(), CoppError> {
    let unit = 1e6;
    let feed = 4000.0 / 3.0 * unit;
    let path = half_circle(1000.0 * unit)?;
    let (s, a) = solve_with_acc(&path, 2, 10001, feed, ACC * unit, Some(feed))?;
    let (t_final, _) = s_to_t_topp2(&s, &a, 0.0)?;
    let t_theory = 2.0 * feed / (ACC * unit)
        + (std::f64::consts::PI * 1000.0 * unit - feed * feed / (ACC * unit)) / feed;
    assert!(
        (t_final - t_theory).abs() <= 5e-3 * t_theory,
        "t = {t_final}, theory = {t_theory}"
    );
    Ok(())
}

/// A fixed neighboring state can leave the reduced 1D bounds crossed by a few
/// ulps on a curved path. The original 2D rows still admit the collapsed state
/// within the configured feasibility tolerance.
#[test]
fn bidirectional_fixed_state_survives_rounding_crossed_bounds() -> Result<(), CoppError> {
    let pi = std::f64::consts::PI;
    let path = Path::from_parametric(
        move |s: Jet3| {
            vec![
                sin(2.0 * pi * s),
                sin(3.0 * pi * s + 0.3),
                sin(5.0 * pi * s + 0.7),
            ]
        },
        0.0,
        1.0,
    )?;
    let n = 1001;
    let s: Vec<f64> = (0..n).map(|k| k as f64 / 1000.0).collect();
    let robot = Robot::new(3)?;
    let instance = robot.track(robot.config(), path, &s)?;
    let mut limits = LimitSet::new(&robot);
    limits.add_kinematic(
        robot.config(),
        KinematicLimits::new()
            .with_component_velocity(1.0, -1.0)
            .with_component_acceleration(1.0, -1.0),
    )?;
    let constraints = instance.generate_constraints(&limits)?;
    let start = 0.004921922803484709;
    let options = ReachSet2OptionsBuilder::new().build()?;
    let problem =
        Topp2ProblemBuilder::new((&instance, &constraints), (600, 850), (start, 0.0)).build()?;
    let reach = reach_set2_bidirectional(&problem, &options)?;
    assert_eq!(reach.a_min.len(), 251);
    assert_eq!(reach.a_max.len(), 251);
    for (&min, &max) in reach.a_min.iter().zip(&reach.a_max) {
        assert!(min.is_finite() && max.is_finite() && 0.0 <= min && min <= max);
    }
    assert_eq!(reach.a_min[0], start);
    assert_eq!(reach.a_max[0], start);
    assert!(reach.a_max[54] > 0.004);
    assert!(reach.a_max[250].abs() <= options.a_cmp_abs_tol());

    // A genuinely incompatible initial state must still be rejected.
    let impossible =
        Topp2ProblemBuilder::new((&instance, &constraints), (600, 850), (start * 1.01, 0.0))
            .build()?;
    assert!(matches!(
        reach_set2_bidirectional(&impossible, &options),
        Err(CoppError::Infeasible(_, _))
    ));
    Ok(())
}

fn three_stations_with_row(
    amax: [f64; 3],
    station: usize,
    (a, b, rhs): (f64, f64, f64),
) -> Result<Constraints, CoppError> {
    let mut constraints = Constraints::with_capacity(3)?;
    constraints.with_s([0.0, 0.5, 1.0].as_slice())?;
    constraints.with_constraint_1order(amax.as_slice(), 0)?;
    let scalar = |value| DMatrix::from_element(1, 1, value);
    constraints.with_constraint_2order(
        &scalar(a).as_view(),
        &scalar(b).as_view(),
        &scalar(rhs).as_view(),
        station,
        false,
    )?;
    Ok(constraints)
}

#[test]
fn fixed_neighbor_accepts_equivalent_scaled_rows() -> Result<(), CoppError> {
    let options = ReachSet2OptionsBuilder::new().build()?;
    // At a[2] = 7 the constraint is tight. Multiplying by 75 introduces a
    // one-ulp discrepancy when the row is normalized before eliminating a[2].
    for scale in [1.0, 75.0] {
        let constraints = three_stations_with_row([10.0; 3], 2, (-scale, 0.0, -7.0 * scale))?;
        let problem =
            Topp2ProblemBuilder::with_constraint(&constraints, (0, 2), (1.0, 7.0)).build()?;
        assert_eq!(reach_set2_backward(&problem, &options)?.a_max[1], 10.0);
        assert_eq!(topp2_ra(&problem, &options)?, [1.0, 10.0, 7.0]);
    }
    let constraints = three_stations_with_row([10.0; 3], 2, (-75.0, 0.0, -525.001))?;
    let problem = Topp2ProblemBuilder::with_constraint(&constraints, (0, 2), (1.0, 7.0)).build()?;
    assert!(matches!(
        reach_set2_backward(&problem, &options),
        Err(CoppError::Infeasible(_, _))
    ));
    Ok(())
}

#[test]
fn forward_step_rejects_uncertified_negative_speed_squared() -> Result<(), CoppError> {
    let options = ReachSet2OptionsBuilder::new().build()?;
    // With ds = 0.5 the first row means a[0] + a[1] <= rhs. At a[0] = 100
    // the two bounds can compare equal even when no nonnegative a[1] fits.
    for rhs in [100.0, 99.9999999] {
        let constraints = three_stations_with_row([200.0, 1e-9, 200.0], 0, (2.0, 1.0, rhs))?;
        let problem =
            Topp2ProblemBuilder::with_constraint(&constraints, (0, 2), (100.0, 1.0)).build()?;
        let result = topp2_ra(&problem, &options);
        if rhs == 100.0 {
            let a = result?;
            assert!((0.0..=1e-9).contains(&a[1]));
            s_to_t_topp2(&[0.0, 0.5, 1.0], &a, 0.0)?;
        } else {
            assert!(matches!(result, Err(CoppError::Infeasible(_, _))));
        }
    }
    Ok(())
}

#[test]
fn forward_roundoff_still_respects_the_physical_row_limit() -> Result<(), CoppError> {
    // a[0] - a[1] <= -2^-10 misses the cap by just eight ulps at this scale,
    // but the original acceleration row violates its physical tolerance.
    let cap = 1e12;
    let constraints = three_stations_with_row([cap; 3], 0, (0.0, -1.0, -1.0 / 1024.0))?;
    let problem = Topp2ProblemBuilder::with_constraint(&constraints, (0, 2), (cap, 1.0)).build()?;
    let options = ReachSet2OptionsBuilder::new().build()?;
    assert!(matches!(
        topp2_ra(&problem, &options),
        Err(CoppError::Infeasible(_, _))
    ));
    Ok(())
}

