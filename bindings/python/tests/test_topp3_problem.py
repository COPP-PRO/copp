import numpy as np
import pytest

import copp_py as copp


def _build_pair_with_jerk_constraints(n_samples=5, dim=2):
    """A path instance and the constraint rows of its jerk limits."""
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
        ddq[row] = 0.25 * scale
        dddq[row] = 0.1 * scale

    robot = copp.Robot(dim)
    instance = robot.track(robot.config(), (q, dq, ddq, dddq), s)
    upper = np.full(dim, 10.0, dtype=np.float64)
    limits = copp.LimitSet(robot).add_kinematic(
        robot.config(), copp.KinematicLimits(component_jerk=(upper, -upper))
    )
    return instance, instance.generate_constraints(limits)


def test_topp3_problem_constructs_and_copies_linearization():
    pair = _build_pair_with_jerk_constraints()
    a_linearization = np.ones(len(pair[0]), dtype=np.float64)

    problem = copp.solver.topp3_lp.Problem(
        pair,
        a_linearization,
        idx_s_start=0,
        a_boundary=(0.0, 0.0),
        b_boundary=(0.0, 0.0),
        num_stationary_max=1,
    )

    assert problem.input is pair
    assert problem.input[1].len == len(pair[0])
    assert problem.path_regularity_tol is None
    assert problem.amax_substitute is None
    assert problem.idx_s_start == 0
    assert problem.idx_s_final == len(pair[0]) - 1
    assert problem.s_len == len(pair[0])
    assert problem.a_boundary == (0.0, 0.0)
    assert problem.b_boundary == (0.0, 0.0)
    assert problem.num_stationary_max == (1, 1)
    assert np.isclose(problem.a_linearization_floor, 1.0e-10)
    assert np.allclose(problem.a_linearization, 1.0)

    a_linearization[0] = 7.0
    copied = problem.a_linearization
    copied[1] = 9.0
    assert np.allclose(problem.a_linearization, 1.0)

    problem.validate()


def test_topp3_problem_accepts_stationary_pair():
    pair = _build_pair_with_jerk_constraints(n_samples=7)
    a_linearization = np.ones(len(pair[0]), dtype=np.float64)

    problem = copp.solver.topp3_lp.Problem(
        pair,
        a_linearization,
        num_stationary_max=(2, 3),
    )

    assert problem.num_stationary_max == (2, 3)


def test_topp3_problem_rejects_invalid_python_arguments():
    pair = _build_pair_with_jerk_constraints()
    a_linearization = np.ones(len(pair[0]), dtype=np.float64)

    with pytest.raises(ValueError, match="num_stationary_max"):
        copp.solver.topp3_lp.Problem(
            pair,
            a_linearization,
            num_stationary_max="bad",
        )

    with pytest.raises(ValueError, match="a_linearization"):
        copp.solver.topp3_lp.Problem(
            pair,
            [a_linearization.tolist()],
        )


def test_topp3_problem_rejects_invalid_core_arguments():
    pair = _build_pair_with_jerk_constraints()
    a_linearization = np.ones(len(pair[0]), dtype=np.float64)

    with pytest.raises(copp.CoppError, match="a_linearization_floor"):
        copp.solver.topp3_lp.Problem(
            pair,
            a_linearization,
            a_linearization_floor=0.0,
        )


def test_topp3_problem_b_linearization_is_copied_and_length_checked():
    pair = _build_pair_with_jerk_constraints()
    a_linearization = np.ones(len(pair[0]), dtype=np.float64)
    b_linearization = np.zeros(len(pair[0]), dtype=np.float64)

    problem = copp.solver.topp3_lp.Problem(
        pair,
        a_linearization,
        b_linearization=b_linearization,
    )
    assert np.allclose(problem.b_linearization, 0.0)
    b_linearization[0] = 5.0
    assert np.allclose(problem.b_linearization, 0.0)
    problem.validate()

    direct = copp.solver.topp3_lp.Problem(
        pair,
        a_linearization,
        b_linearization=np.array([], dtype=np.float64),
    )
    assert direct.b_linearization is None
    direct.validate()

    with pytest.raises(copp.CoppError, match="b_linearization"):
        copp.solver.topp3_lp.Problem(
            pair,
            a_linearization,
            b_linearization=np.zeros(len(pair[0]) - 1, dtype=np.float64),
        )


def test_topp3_problem_amax_substitute_is_copied_and_validated():
    pair = _build_pair_with_jerk_constraints()
    n = len(pair[0])
    a_linearization = np.ones(n, dtype=np.float64)
    amax = np.full(n, 2.0, dtype=np.float64)

    problem = copp.solver.topp3_lp.Problem(
        pair,
        a_linearization,
        amax_substitute=amax,
    )
    assert np.allclose(problem.amax_substitute, 2.0)
    amax[0] = 5.0
    copied = problem.amax_substitute
    copied[1] = 9.0
    assert np.allclose(problem.amax_substitute, 2.0)
    problem.validate()
    # The rows keep their own first-order bounds.
    assert np.all(np.isinf(pair[1].amax_values()))

    # One value per station of the problem.
    for wrong_length in (n - 1, n + 1, 0):
        with pytest.raises(copp.CoppError, match="amax substitute"):
            copp.solver.topp3_lp.Problem(
                pair,
                a_linearization,
                amax_substitute=np.full(wrong_length, 2.0, dtype=np.float64),
            )
    # NaN and negative values are rejected; infinity leaves a station unbounded.
    for bad in (float("nan"), -1.0):
        values = np.full(n, 2.0, dtype=np.float64)
        values[2] = bad
        with pytest.raises(copp.CoppError, match="amax substitute"):
            copp.solver.topp3_lp.Problem(pair, a_linearization, amax_substitute=values)
    unbounded = np.full(n, np.inf, dtype=np.float64)
    copp.solver.topp3_lp.Problem(pair, a_linearization, amax_substitute=unbounded)

    with pytest.raises(ValueError, match="amax_substitute"):
        copp.solver.topp3_lp.Problem(
            pair,
            a_linearization,
            amax_substitute=[amax.tolist()],
        )
    with pytest.raises(copp.CoppError, match="amax substitute has"):
        copp.solver.copp3_socp.Problem(
            pair,
            [copp.objective.Time(1.0)],
            a_linearization,
            amax_substitute=np.full(n + 1, 2.0, dtype=np.float64),
        )


def test_amax_substitute_tightens_third_order_solves():
    pair = _build_pair_with_jerk_constraints(n_samples=11)
    n = len(pair[0])
    a_linearization = np.ones(n, dtype=np.float64)
    cap = np.full(n, 0.5, dtype=np.float64)

    free = copp.solver.topp3_lp.solve(copp.solver.topp3_lp.Problem(pair, a_linearization))
    capped_problem = copp.solver.topp3_lp.Problem(
        pair,
        a_linearization,
        amax_substitute=cap,
    )
    capped = copp.solver.topp3_lp.solve(capped_problem)

    assert np.max(free.a) > 0.5 + 1.0e-6
    assert np.all(capped.a <= 0.5 + 1.0e-6)
    # The rows are unchanged: the free problem still reaches above the cap.
    again = copp.solver.topp3_lp.solve(copp.solver.topp3_lp.Problem(pair, a_linearization))
    np.testing.assert_array_equal(again.a, free.a)
