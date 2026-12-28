"""Torque coefficients of a path instance and torque objectives without one."""

import numpy as np
import pytest

import copp_py as copp


MASS = np.array([[2.0, 0.3], [0.3, 1.5]], dtype=np.float64)
GRAVITY = np.array([0.5, -0.2], dtype=np.float64)
START = np.array([0.0, 0.0], dtype=np.float64)
END = np.array([1.0, 2.0], dtype=np.float64)


def _inverse_dynamics(q, dq, ddq):
    # tau = M * ddq + G: on a path q(s), tau = (M q'') a + (M q') b + G.
    return MASS @ np.asarray(ddq, dtype=np.float64) + GRAVITY


def _build(n_samples=11, idx_s_start=0):
    s = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    robot = copp.Robot(2, inverse_dynamics=_inverse_dynamics)
    instance = robot.track(
        robot.config(),
        copp.Path.from_line_segment(START, END),
        s,
        idx_s_start=idx_s_start,
    )
    upper = np.ones(2, dtype=np.float64)
    limits = copp.LimitSet(robot)
    limits.add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(upper, -upper),
            component_acceleration=(upper, -upper),
            component_jerk=(100.0 * upper, -100.0 * upper),
        ),
    )
    return s, instance, instance.generate_constraints(limits)


def _objectives():
    return [
        copp.objective.Time(1.0),
        copp.objective.ThermalEnergy(0.1, np.ones(2, dtype=np.float64)),
    ]


def _assert_same_coefficients(actual, expected):
    """A problem returns its coefficients as a new object that shares the data."""
    assert isinstance(actual, copp.TorqueCoefficients)
    assert actual.idx_s_start == expected.idx_s_start
    np.testing.assert_array_equal(actual.a, expected.a)
    np.testing.assert_array_equal(actual.b, expected.b)
    np.testing.assert_array_equal(actual.g, expected.g)


def test_path_instance_returns_the_coefficients_of_the_dynamics():
    s, instance, _constraints = _build()

    coefficients = instance.torque_coefficients()

    assert isinstance(coefficients, copp.TorqueCoefficients)
    assert coefficients is not instance.torque_coefficients()
    assert coefficients.idx_s_start == 0
    assert coefficients.dim == 2
    assert coefficients.len == s.size
    assert len(coefficients) == s.size
    assert repr(coefficients) == f"TorqueCoefficients(idx_s_start=0, dim=2, len={s.size})"
    for array in (coefficients.a, coefficients.b, coefficients.g):
        assert array.shape == (2, s.size)
        assert array.dtype == np.float64
    # A straight line has q'' = 0 and the constant q' = END - START.
    np.testing.assert_allclose(coefficients.a, 0.0, atol=1e-12)
    np.testing.assert_allclose(
        coefficients.b, np.tile((MASS @ (END - START))[:, None], (1, s.size)), rtol=1e-12
    )
    np.testing.assert_allclose(
        coefficients.g, np.tile(GRAVITY[:, None], (1, s.size)), rtol=1e-12
    )

    # Each access returns a fresh array.
    block = coefficients.b
    block[:] = -1.0
    assert coefficients.b[0, 0] != -1.0


def test_station_range_uses_station_ids():
    _s, instance, _constraints = _build(idx_s_start=5)

    part = instance.torque_coefficients(8, 11)

    assert part.idx_s_start == 8
    assert part.len == 4
    full = instance.torque_coefficients()
    assert full.idx_s_start == 5
    np.testing.assert_array_equal(part.b, full.b[:, 3:7])

    with pytest.raises(ValueError, match="idx_s_final"):
        instance.torque_coefficients(8, 6)
    with pytest.raises(copp.CoppError):
        instance.torque_coefficients(0, 3)
    with pytest.raises(copp.CoppError):
        instance.torque_coefficients(5, 99)


def test_point_masses_give_the_acceleration_as_torque():
    s = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    path = copp.Path.from_line_segment(START, END)
    plain = copp.Robot(2)
    with pytest.raises(copp.CoppError, match="torque coefficients need dynamics"):
        plain.track(plain.config(), path, s).torque_coefficients()

    robot = copp.Robot(2, inverse_dynamics=copp.PointMass(2))
    instance = robot.track(robot.config(), path, s)
    coefficients = instance.torque_coefficients()

    np.testing.assert_allclose(coefficients.a, 0.0, atol=1e-12)
    np.testing.assert_allclose(coefficients.b, np.tile((END - START)[:, None], (1, 5)))
    np.testing.assert_allclose(coefficients.g, 0.0, atol=1e-12)


def test_constructor_checks_its_arrays():
    zeros = np.zeros((2, 3), dtype=np.float64)

    coefficients = copp.TorqueCoefficients(4, zeros, zeros + 1.0, zeros + 2.0)
    assert (coefficients.idx_s_start, coefficients.dim, coefficients.len) == (4, 2, 3)
    np.testing.assert_array_equal(coefficients.g, zeros + 2.0)

    with pytest.raises(ValueError, match="two-dimensional"):
        copp.TorqueCoefficients(0, np.zeros(3), np.zeros(3), np.zeros(3))
    with pytest.raises(copp.CoppError, match="shape"):
        copp.TorqueCoefficients(0, zeros, np.zeros((2, 4)), zeros)
    with pytest.raises(copp.CoppError, match="shape"):
        copp.TorqueCoefficients(0, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
    with pytest.raises(copp.CoppError, match="finite"):
        copp.TorqueCoefficients(0, np.full((2, 3), np.nan), zeros, zeros)


def test_copp2_torque_objective_on_constraints_alone_needs_coefficients():
    s, instance, constraints = _build()
    interval = (0, s.size - 1)

    with pytest.raises(copp.CoppError, match="torque"):
        copp.solver.copp2_socp.Problem(constraints, _objectives(), interval)

    coefficients = instance.torque_coefficients()
    alone = copp.solver.copp2_socp.Problem(
        constraints, _objectives(), interval, torque_coefficients=coefficients
    )
    paired = copp.solver.copp2_socp.Problem((instance, constraints), _objectives(), interval)

    assert alone.input is constraints
    _assert_same_coefficients(alone.torque_coefficients, coefficients)
    assert paired.torque_coefficients is None
    np.testing.assert_allclose(
        copp.solver.copp2_socp.solve(alone),
        copp.solver.copp2_socp.solve(paired),
        rtol=1e-9,
        atol=1e-12,
    )


def test_coefficients_of_two_path_instances_join_column_by_column():
    s, instance, constraints = _build()
    middle = s.size // 2
    first = instance.torque_coefficients(0, middle)
    second = instance.torque_coefficients(middle + 1, s.size - 1)

    joined = copp.TorqueCoefficients(
        first.idx_s_start,
        np.hstack([first.a, second.a]),
        np.hstack([first.b, second.b]),
        np.hstack([first.g, second.g]),
    )

    assert joined.len == s.size
    problem = copp.solver.copp2_socp.Problem(
        constraints, _objectives(), (0, s.size - 1), torque_coefficients=joined
    )
    profile = copp.solver.copp2_socp.solve(problem)
    assert profile.shape == (s.size,)


def test_coefficients_must_cover_the_stations_of_the_problem():
    s, instance, constraints = _build()
    part = instance.torque_coefficients(3, 6)

    with pytest.raises(copp.CoppError, match="cover"):
        copp.solver.copp2_socp.Problem(
            constraints, _objectives(), (0, s.size - 1), torque_coefficients=part
        )
    with pytest.raises(TypeError):
        copp.solver.copp2_socp.Problem(
            constraints, _objectives(), (0, s.size - 1), torque_coefficients=3
        )

    # A problem on the covered stations accepts them.
    inner = copp.solver.copp2_socp.Problem(
        constraints,
        _objectives(),
        (3, 6),
        a_boundary=(0.01, 0.01),
        torque_coefficients=part,
    )
    assert inner.s_len == 4


def test_copp3_torque_objective_on_constraints_alone():
    s, instance, constraints = _build(n_samples=15)
    a_ref = np.full(s.size, 0.05, dtype=np.float64)

    with pytest.raises(copp.CoppError, match="torque"):
        copp.solver.copp3_socp.Problem(constraints, _objectives(), a_ref)

    coefficients = instance.torque_coefficients()
    alone = copp.solver.copp3_socp.Problem(
        constraints, _objectives(), a_ref, torque_coefficients=coefficients
    )
    paired = copp.solver.copp3_socp.Problem((instance, constraints), _objectives(), a_ref)

    _assert_same_coefficients(alone.torque_coefficients, coefficients)
    assert paired.torque_coefficients is None
    profile_alone = copp.solver.copp3_socp.solve(alone)
    profile_paired = copp.solver.copp3_socp.solve(paired)
    np.testing.assert_allclose(profile_alone.a, profile_paired.a, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(profile_alone.b, profile_paired.b, rtol=1e-9, atol=1e-10)


def test_problems_return_their_objectives():
    s, instance, constraints = _build()
    alpha = np.linspace(0.0, 1.0, s.size)
    beta = np.zeros(s.size - 1, dtype=np.float64)
    given = [
        copp.objective.Time(2.0),
        {"kind": "thermal_energy", "weight": 0.5, "normalize": [1.0, 4.0]},
        copp.objective.Linear(0.25, alpha, beta),
    ]

    problem = copp.solver.copp2_socp.Problem((instance, constraints), given, (0, s.size - 1))
    objectives = problem.objectives

    assert isinstance(objectives, tuple)
    assert problem.objective_count == len(objectives) == 3
    assert isinstance(objectives[0], copp.objective.Time)
    assert objectives[0].weight == 2.0
    assert objectives[0] is not given[0]
    assert isinstance(objectives[1], copp.objective.ThermalEnergy)
    assert objectives[1].weight == 0.5
    np.testing.assert_array_equal(objectives[1].normalize, [1.0, 4.0])
    assert isinstance(objectives[2], copp.objective.Linear)
    np.testing.assert_array_equal(objectives[2].alpha, alpha)
    # A new tuple of new objects on each access.
    assert problem.objectives is not objectives
    assert problem.objectives[0] is not objectives[0]

    third = copp.solver.copp3_socp.Problem(
        (instance, constraints), copp.objective.Time(3.0), np.ones(s.size)
    )
    assert [type(item) for item in third.objectives] == [copp.objective.Time]
    assert third.objectives[0].weight == 3.0
