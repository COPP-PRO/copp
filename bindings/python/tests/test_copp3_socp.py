import numpy as np

import copp_py as copp


def _build_copp3_problem(n_samples=7, dim=2):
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

    # Torque objectives need dynamics: a point mass per joint, tau = ddq.
    robot = copp.Robot(dim, inverse_dynamics=copp.PointMass(dim))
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

    objectives = [
        copp.objective.Time(1.0),
        copp.objective.ThermalEnergy(0.1, np.ones(dim, dtype=np.float64)),
    ]
    problem = copp.solver.copp3_socp.Problem(
        (instance, constraints),
        objectives,
        np.ones(n_samples, dtype=np.float64),
        idx_s_start=0,
        a_boundary=(0.0, 0.0),
        b_boundary=(0.0, 0.0),
        num_stationary_max=1,
    )
    return s, problem


def _assert_profile(profile, n_samples):
    assert isinstance(profile, copp.Profile3rd)
    assert profile.a.shape == (n_samples,)
    assert profile.b.shape == (n_samples,)
    assert profile.num_stationary == (1, 1)
    assert np.all(np.isfinite(profile.a))
    assert np.all(np.isfinite(profile.b))


def test_copp3_problem_constructs_with_objectives():
    s, problem = _build_copp3_problem()

    instance, constraints = problem.input
    assert isinstance(instance, copp.PathInstance)
    assert isinstance(constraints, copp.Constraints)
    assert problem.objective_count == 2
    assert problem.s_len == s.size
    assert problem.idx_s_start == 0
    assert problem.idx_s_final == s.size - 1
    assert problem.num_stationary_max == (1, 1)
    np.testing.assert_array_equal(problem.a_linearization, np.ones(s.size))


def test_copp3_socp_and_expert_report_objective_terms():
    s, problem = _build_copp3_problem()

    profile = copp.solver.copp3_socp.solve(problem)
    _assert_profile(profile, s.size)

    result = copp.solver.copp3_socp.solve_expert(problem)
    assert isinstance(result, copp.solver.copp3_socp.Result)
    assert result.profile is not None
    _assert_profile(result.profile, s.size)
    assert result.objective_terms is not None
    assert result.objective_terms.shape == (2,)
    assert result.objective_value is not None
    assert np.isfinite(result.objective_value)

    terms = result.objective_terms
    assert terms is not None
    terms[0] = -1.0
    assert result.objective_terms[0] != -1.0


def test_copp3_linear_objective_uses_node_length_beta():
    s, problem = _build_copp3_problem()
    instance, constraints = problem.input
    alpha = np.zeros(s.size, dtype=np.float64)
    beta = np.zeros(s.size, dtype=np.float64)
    objectives = [
        copp.objective.Time(1.0),
        copp.objective.Linear(0.01, alpha, beta),
    ]

    linear_problem = copp.solver.copp3_socp.Problem(
        (instance, constraints),
        objectives,
        np.ones(s.size, dtype=np.float64),
        idx_s_start=0,
        a_boundary=(0.0, 0.0),
        b_boundary=(0.0, 0.0),
        num_stationary_max=1,
    )
    result = copp.solver.copp3_socp.solve_expert(linear_problem)

    assert result.profile is not None
    assert result.objective_terms is not None
    assert result.objective_terms.shape == (2,)
