import numpy as np
import pytest

import copp_py as copp


def _build_topp3_problem(n_samples=7, dim=2):
    s = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    # Derivatives with respect to s, one row per joint and one column per station.
    q = np.empty((dim, n_samples), dtype=np.float64)
    dq = np.empty_like(q)
    ddq = np.empty_like(q)
    dddq = np.empty_like(q)

    for row in range(dim):
        scale = float(row + 1)
        q[row] = scale * s
        dq[row] = scale
        ddq[row] = 0.0
        dddq[row] = 0.0

    robot = copp.Robot(dim)
    instance = robot.track(robot.config(), (q, dq, ddq, dddq), s)
    upper = np.full(dim, 100.0, dtype=np.float64)
    lower = -upper
    limits = copp.LimitSet(robot)
    limits.add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(upper, lower),
            component_acceleration=(upper, lower),
            component_jerk=(upper, lower),
        ),
    )
    constraints = instance.generate_constraints(limits)

    problem = copp.solver.topp3_socp.Problem(
        (instance, constraints),
        np.ones(n_samples, dtype=np.float64),
        idx_s_start=0,
        a_boundary=(0.0, 0.0),
        b_boundary=(0.0, 0.0),
        num_stationary_max=1,
    )
    return s, (instance, constraints), problem


def _assert_profile(profile, n_samples):
    assert isinstance(profile, copp.Profile3rd)
    assert profile.a.shape == (n_samples,)
    assert profile.b.shape == (n_samples,)
    assert profile.num_stationary == (1, 1)
    assert np.all(np.isfinite(profile.a))
    assert np.all(np.isfinite(profile.b))


def _assert_expert_result(result, n_samples):
    assert isinstance(result, copp.solver.topp3_socp.Result)
    assert result.profile is not None
    _assert_profile(result.profile, n_samples)
    assert result.x.ndim == 1
    assert result.z.ndim == 1
    assert result.s.ndim == 1
    assert result.x.size > 0
    assert result.objective_terms is None
    assert result.objective_value is None


def test_topp3_lp_and_expert_return_shared_result_type():
    s, _input, problem = _build_topp3_problem()

    profile = copp.solver.topp3_lp.solve(problem)
    _assert_profile(profile, s.size)

    result = copp.solver.topp3_lp.solve_expert(problem)
    _assert_expert_result(result, s.size)


def test_topp3_socp_and_expert_return_shared_result_type():
    s, _input, problem = _build_topp3_problem()

    profile = copp.solver.topp3_socp.solve(problem)
    _assert_profile(profile, s.size)

    result = copp.solver.topp3_socp.solve_expert(problem)
    _assert_expert_result(result, s.size)


def test_constraints_exceed_topp3_audits_post_processed_profile():
    s, (instance, constraints), problem = _build_topp3_problem(n_samples=21)
    profile = copp.solver.topp3_socp.solve(problem)
    profile.force_positive_a(s)
    num_stationary = profile.num_stationary

    exceed = constraints.exceed_topp3(profile)
    assert len(exceed) == 3
    assert max(exceed) <= 1.0e-6
    explicit = constraints.exceed_topp3(
        profile.a, profile.b, num_stationary=num_stationary
    )
    assert explicit == exceed

    too_fast = constraints.exceed_topp3(
        profile.a + 1.0e4, profile.b, num_stationary=num_stationary
    )
    assert too_fast[0] > 0.0
    too_hard = constraints.exceed_topp3(
        profile.a, 1.0e3 * profile.b, num_stationary=num_stationary
    )
    assert too_hard[1] > 0.0
    assert np.isnan(constraints.exceed_topp3(profile.a, profile.b[:-1])).all()

    with pytest.raises(ValueError, match="`b` is required"):
        constraints.exceed_topp3(profile.a)
    with pytest.raises(ValueError, match="not both"):
        constraints.exceed_topp3(profile, profile.b)
