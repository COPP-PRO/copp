"""Sequential convex programming: ``ScpOptions``, ``ScpResult``, and ``ScpSolver``."""

import numpy as np
import pytest

import copp_py as copp

SCP = copp.solver.scp
LP = copp.solver.topp3_lp
SOCP = copp.solver.topp3_socp
COPP3 = copp.solver.copp3_socp


def _build_input(n_samples=11, dim=2):
    s = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    path = copp.Path.from_line_segment(np.zeros(dim), np.arange(1.0, dim + 1.0))
    # Torque objectives need dynamics: a point mass per joint, tau = ddq.
    robot = copp.Robot(dim, inverse_dynamics=copp.PointMass(dim))
    instance = robot.track(robot.config(), path, s)
    upper = np.ones(dim, dtype=np.float64)
    limits = copp.LimitSet(robot)
    limits.add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(upper, -upper),
            component_acceleration=(upper, -upper),
            component_jerk=(100.0 * upper, -100.0 * upper),
        ),
    )
    return s, (instance, instance.generate_constraints(limits))


def _build_curved_input(n_samples=21):
    """A curved planar path with velocity, acceleration, and jerk limits."""
    s = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    path = copp.Path.from_waypoints(
        np.array([[0.0, 0.0], [0.6, 0.4], [1.2, 0.1], [1.6, 0.8]]), order=5
    )
    robot = copp.Robot(2)
    instance = robot.track(robot.config(), path, s)
    upper = np.ones(2, dtype=np.float64)
    limits = copp.LimitSet(robot)
    limits.add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(upper, -upper),
            component_acceleration=(2.0 * upper, -2.0 * upper),
            component_jerk=(20.0 * upper, -20.0 * upper),
        ),
    )
    return s, (instance, instance.generate_constraints(limits))


def _assert_profile(profile, n_samples):
    assert isinstance(profile, copp.Profile3rd)
    assert profile.a.shape == (n_samples,)
    assert profile.b.shape == (n_samples,)
    assert np.all(np.isfinite(profile.a))
    assert np.all(np.isfinite(profile.b))
    assert np.all(profile.a >= -1e-12)


def _assert_feasible(constraints, profile):
    exceed = constraints.exceed_topp3(profile)
    assert max(exceed) <= 1e-6, exceed


def test_scp_names():
    assert set(SCP.__all__) == {"ScpOptions", "ScpResult", "ScpSolver", "ScpStopReason"}
    assert SCP.ScpOptions is copp._native.ScpOptions
    assert SCP.ScpResult is copp._native.ScpResult
    assert SCP.ScpStopReason is copp._native.ScpStopReason
    assert SCP.ScpSolver is copp._native.ScpSolver
    assert "scp" in copp.solver.__all__

    # The third-order solver modules have no SCP entry of their own.
    for module in (LP, SOCP, COPP3):
        for name in ("ScpOptions", "ScpResult", "ScpStopReason", "solve_with_scp"):
            assert name not in module.__all__
            assert not hasattr(module, name)
    for name in ("topp3_lp_with_scp", "topp3_socp_with_scp", "copp3_socp_with_scp"):
        assert not hasattr(copp._native, name)


def test_scp_options_defaults_and_validation():
    options = SCP.ScpOptions()

    assert options.max_iterations == 1
    assert options.objective_rel_tol == 1.0e-4
    assert options.consecutive_hits == 1
    assert options.amax_substitute is False
    assert repr(options) == (
        "ScpOptions(max_iterations=1, objective_rel_tol=0.0001, "
        "consecutive_hits=1, amax_substitute=False)"
    )

    options.max_iterations = 8
    options.objective_rel_tol = None
    options.consecutive_hits = 2
    options.amax_substitute = True
    assert options.max_iterations == 8
    assert options.objective_rel_tol is None
    assert options.consecutive_hits == 2
    assert options.amax_substitute is True

    for keywords in (
        {"max_iterations": 0},
        {"consecutive_hits": 0},
        {"objective_rel_tol": -1.0},
        {"objective_rel_tol": float("nan")},
        {"objective_rel_tol": float("inf")},
    ):
        with pytest.raises(copp.CoppError):
            SCP.ScpOptions(**keywords)

    # A rejected value leaves the options unchanged.
    with pytest.raises(copp.CoppError):
        options.max_iterations = 0
    assert options.max_iterations == 8
    with pytest.raises(copp.CoppError):
        options.objective_rel_tol = -1.0
    assert options.objective_rel_tol is None

    with pytest.raises(TypeError):
        SCP.ScpOptions(5)  # keyword-only


def test_scp_solver_on_constraints_alone_rejects_torque_objectives():
    s, (_, constraints) = _build_input()
    objectives = [
        copp.objective.Time(1.0),
        copp.objective.ThermalEnergy(0.1, np.ones(2, dtype=np.float64)),
    ]
    with pytest.raises(copp.CoppError, match="torque"):
        SCP.ScpSolver(constraints, (0, s.size - 1), objectives=objectives)


@pytest.mark.parametrize("name", ["topp3_lp", "topp3_socp"])
def test_scp_solver_runs_and_stops(name):
    s, problem_input = _build_input()
    solver = SCP.ScpSolver(problem_input, (0, s.size - 1))
    solve = getattr(solver, name)

    single = solve()
    assert isinstance(single, SCP.ScpResult)
    assert single.iterations == 1
    assert single.stop_reason == SCP.ScpStopReason.ITERATION_LIMIT
    assert repr(single.stop_reason) == "ScpStopReason.ITERATION_LIMIT"
    _assert_profile(single.profile, s.size)
    assert single.profile.num_stationary == (1, 1)

    iterated = solve(options_scp=SCP.ScpOptions(max_iterations=20))
    assert 2 <= iterated.iterations <= 20
    if iterated.iterations < 20:
        assert iterated.stop_reason == SCP.ScpStopReason.OBJECTIVE_TOLERANCE
    _assert_profile(iterated.profile, s.size)

    # Without the objective rule, the run does every iteration.
    fixed = solve(options_scp=SCP.ScpOptions(max_iterations=3, objective_rel_tol=None))
    assert fixed.iterations == 3
    assert fixed.stop_reason == SCP.ScpStopReason.ITERATION_LIMIT


@pytest.mark.parametrize("name", ["topp3_lp", "topp3_socp"])
@pytest.mark.parametrize("amax_substitute", [False, True])
def test_one_scp_solve_equals_the_manual_solve_around_the_topp2_reference(name, amax_substitute):
    s, problem_input = _build_input(n_samples=41)
    module = getattr(copp.solver, name)

    a_ref = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem(problem_input, (0, s.size - 1)))
    manual = module.solve(
        module.Problem(
            problem_input, a_ref, amax_substitute=a_ref if amax_substitute else None
        )
    )
    solver = SCP.ScpSolver(problem_input, (0, s.size - 1))
    result = getattr(solver, name)(options_scp=SCP.ScpOptions(amax_substitute=amax_substitute))

    np.testing.assert_array_equal(result.profile.a, manual.a)
    np.testing.assert_array_equal(result.profile.b, manual.b)


def test_scp_solver_takes_its_options():
    s, problem_input = _build_input()
    solver = SCP.ScpSolver(problem_input, (0, s.size - 1))

    result = solver.topp3_socp(
        SOCP.Options(),
        options_scp=SCP.ScpOptions(max_iterations=2, amax_substitute=True),
    )
    _assert_profile(result.profile, s.size)

    with pytest.raises(TypeError):
        solver.topp3_socp(None, SCP.ScpOptions())  # keyword-only
    with pytest.raises(TypeError):
        solver.topp3_lp(options_scp=SOCP.Options())
    with pytest.raises(TypeError):
        solver.copp3_socp(SCP.ScpOptions())


def test_scp_solver_state():
    s, (instance, constraints) = _build_curved_input()
    interval = (0, len(s) - 1)
    solver = SCP.ScpSolver((instance, constraints), interval)
    assert solver.result is None
    assert solver.profile is None
    assert solver.idx_s_interval == interval
    assert solver.a_boundary == (0.0, 0.0)
    assert solver.b_boundary == (0.0, 0.0)
    assert solver.num_stationary_max == (1, 1)
    assert solver.a_linearization_floor == 1e-10
    assert solver.path_regularity_tol is None
    assert [type(o).__name__ for o in solver.objectives] == ["Time"]
    assert solver.input[1] is constraints
    assert repr(solver) == f"ScpSolver(idx_s_interval={interval}, objectives=1, solved=False)"

    result = solver.topp3_socp()
    _assert_feasible(constraints, result.profile)
    assert repr(solver).endswith("solved=True)")
    kept = solver.result
    assert isinstance(kept, SCP.ScpResult)
    assert kept.iterations == result.iterations
    assert kept.stop_reason == result.stop_reason
    np.testing.assert_array_equal(kept.profile.a, result.profile.a)
    np.testing.assert_array_equal(solver.profile.a, result.profile.a)

    assert repr(result) == (
        f"ScpResult(profile_len={len(s)}, iterations=1, "
        "stop_reason=ScpStopReason.ITERATION_LIMIT)"
    )
    with pytest.raises(AttributeError):
        result.iterations = 2


def test_scp_solver_matches_single_steps_by_hand():
    s, pair = _build_curved_input()
    interval = (0, len(s) - 1)
    solver = SCP.ScpSolver(pair, interval)
    a_ref = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem(pair, interval))

    expected = SOCP.solve(SOCP.Problem(pair, a_ref))
    np.testing.assert_array_equal(solver.topp3_socp().profile.a, expected.a)
    expected_lp = LP.solve(LP.Problem(pair, a_ref))
    np.testing.assert_array_equal(solver.topp3_lp().profile.a, expected_lp.a)

    expected_copp = COPP3.solve(COPP3.Problem(pair, [copp.objective.Time(1.0)], a_ref))
    np.testing.assert_array_equal(solver.copp3_socp().profile.a, expected_copp.a)


def test_scp_solver_keeps_or_updates_its_reference():
    s, pair = _build_curved_input()
    interval = (0, len(s) - 1)
    # Without update_reference, every solve starts from the TOPP2-RA reference.
    solver = SCP.ScpSolver(pair, interval)
    first = solver.topp3_socp().profile
    second = solver.topp3_socp().profile
    np.testing.assert_array_equal(first.a, second.a)
    # With it, the next solve starts from the profile of the solve before.
    solver = SCP.ScpSolver(pair, interval)
    first = solver.topp3_socp(update_reference=True).profile
    second = solver.topp3_socp().profile
    expected = SOCP.solve(SOCP.Problem(pair, first.a))
    np.testing.assert_array_equal(second.a, expected.a)
    # A given reference is the start of the first solve.
    solver = SCP.ScpSolver(pair, interval, a_ref=first.a)
    np.testing.assert_array_equal(solver.topp3_socp().profile.a, expected.a)


def test_scp_solver_objectives():
    s, pair = _build_curved_input()
    interval = (0, len(s) - 1)
    alpha = np.linspace(0.0, 1.0, len(s))
    linear = copp.objective.Linear(0.5, alpha=alpha, beta=np.zeros(len(s)))
    objectives = [copp.objective.Time(1.0), linear]
    solver = SCP.ScpSolver(pair, interval, objectives=objectives)
    assert [type(o).__name__ for o in solver.objectives] == ["Time", "Linear"]
    a_ref = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem(pair, interval))
    np.testing.assert_array_equal(
        solver.copp3_socp().profile.a, COPP3.solve(COPP3.Problem(pair, objectives, a_ref)).a
    )
    # Objectives given to one solve replace those of the solver for it.
    time_only = COPP3.Problem(pair, [copp.objective.Time(1.0)], a_ref)
    np.testing.assert_array_equal(
        solver.copp3_socp(objectives=copp.objective.Time(1.0)).profile.a,
        COPP3.solve(time_only).a,
    )
    assert [type(o).__name__ for o in solver.objectives] == ["Time", "Linear"]

    iterated = solver.copp3_socp(options_scp=SCP.ScpOptions(max_iterations=5))
    assert 1 <= iterated.iterations <= 5
    _assert_profile(iterated.profile, len(s))


def test_scp_solver_keeps_its_result_after_a_failed_solve():
    s, pair = _build_curved_input()
    solver = SCP.ScpSolver(pair, (0, len(s) - 1))
    profile = solver.topp3_socp().profile
    wrong = copp.objective.Linear(1.0, alpha=np.ones(3), beta=np.zeros(2))
    with pytest.raises(copp.CoppError):
        solver.copp3_socp(objectives=wrong)
    with pytest.raises(ValueError):
        solver.copp3_socp(objectives="time")
    np.testing.assert_array_equal(solver.profile.a, profile.a)
    np.testing.assert_array_equal(solver.result.profile.a, profile.a)
    np.testing.assert_array_equal(solver.topp3_socp().profile.a, profile.a)


def test_scp_solver_rejects_invalid_arguments():
    s, (instance, constraints) = _build_curved_input()
    with pytest.raises(TypeError):
        SCP.ScpSolver(instance, (0, len(s) - 1))
    with pytest.raises(ValueError):
        SCP.ScpSolver((instance, constraints), (5, 2))
    with pytest.raises(copp.CoppError):
        SCP.ScpSolver((instance, constraints), (0, len(s) + 3))
    with pytest.raises(copp.CoppError):
        SCP.ScpSolver((instance, constraints), (0, len(s) - 1), a_ref=np.ones(3))
    with pytest.raises(copp.CoppError, match="a_ref"):
        SCP.ScpSolver((instance, constraints), (0, len(s) - 1), a_ref=-np.ones(len(s)))
    with pytest.raises(ValueError):
        SCP.ScpSolver((instance, constraints), (0, len(s) - 1), a_ref=np.ones((2, len(s))))
    with pytest.raises(copp.CoppError):
        SCP.ScpSolver((instance, constraints), (0, len(s) - 1), a_linearization_floor=0.0)
    with pytest.raises(TypeError):
        SCP.ScpSolver((instance, constraints), (0, len(s) - 1), 1)  # keywords only


def test_scp_solver_reads_the_rows_at_every_solve():
    s, (instance, constraints) = _build_curved_input()
    solver = SCP.ScpSolver(constraints, (0, len(s) - 1))
    del instance
    _assert_feasible(constraints, solver.topp3_socp().profile)
