"""Exact straight-line paths: ``Path.from_line_segment`` and ``Path.from_polyline_legs``."""

import numpy as np
import pytest

import copp_py as copp


def test_line_segment_is_exact():
    start = np.array([0.0, 0.0, 1.0])
    end = np.array([1.0, 2.0, 1.0])

    path = copp.Path.from_line_segment(start, end, s_min=1.0, s_max=3.0)

    assert isinstance(path, copp.Path)
    assert path.dim == 3
    assert path.s_range == (1.0, 3.0)
    s = np.array([1.0, 1.5, 3.0])
    derivatives = path.evaluate_up_to_3rd(s)
    slope = (end - start) / 2.0
    np.testing.assert_allclose(
        derivatives.q, start[None, :] + (s - 1.0)[:, None] * slope[None, :], rtol=1e-15
    )
    np.testing.assert_array_equal(derivatives.q[0], start)
    np.testing.assert_array_equal(derivatives.q[-1], end)
    np.testing.assert_allclose(derivatives.dq, np.tile(slope, (3, 1)), rtol=1e-15)
    np.testing.assert_array_equal(derivatives.ddq, np.zeros((3, 3)))
    np.testing.assert_array_equal(derivatives.dddq, np.zeros((3, 3)))


def test_line_segment_defaults_and_options():
    path = copp.Path.from_line_segment([0.0], [2.0])
    assert path.s_range == (0.0, 1.0)
    np.testing.assert_allclose(path.evaluate_q(np.array([0.25])).q, [[0.5]])

    with pytest.raises(copp.PathError, match="out of range"):
        path.evaluate_q(np.array([1.5]))
    clamped = copp.Path.from_line_segment([0.0], [2.0], out_of_range="clamp")
    np.testing.assert_allclose(clamped.evaluate_q(np.array([1.5])).q, [[2.0]])

    by_dim = copp.Path.from_line_segment(
        [0.0, 0.0], [1.0, 2.0], layout=copp.MatrixLayout.DIM_MAJOR
    )
    assert by_dim.evaluate_q(np.array([0.0, 0.5, 1.0])).q.shape == (2, 3)


def test_line_segment_rejects_bad_points():
    with pytest.raises(ValueError, match="one-dimensional"):
        copp.Path.from_line_segment([[0.0, 1.0]], [[1.0, 2.0]])
    with pytest.raises(copp.PathError):
        copp.Path.from_line_segment([0.0, 0.0], [1.0])
    with pytest.raises(copp.PathError):
        copp.Path.from_line_segment([], [])
    with pytest.raises(copp.PathError, match="identical"):
        copp.Path.from_line_segment([1.0, 1.0], [1.0, 1.0])
    with pytest.raises(copp.PathError, match="finite"):
        copp.Path.from_line_segment([0.0, np.nan], [1.0, 1.0])
    with pytest.raises(copp.PathError, match="range"):
        copp.Path.from_line_segment([0.0], [1.0], s_min=1.0, s_max=1.0)
    with pytest.raises(ValueError):
        copp.Path.from_line_segment([0.0], [1.0], out_of_range="wrap")
    with pytest.raises(TypeError):
        copp.Path.from_line_segment([0.0], [1.0], 0.0, 2.0)  # the range is keyword-only


def test_polyline_legs_use_arc_length():
    waypoints = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 6.0], [0.0, 6.0]])

    legs = copp.Path.from_polyline_legs(waypoints)

    assert isinstance(legs, list)
    assert len(legs) == 3
    assert [leg.s_range for leg in legs] == [(0.0, 5.0), (5.0, 7.0), (7.0, 10.0)]
    for index, leg in enumerate(legs):
        assert leg.dim == 2
        derivatives = leg.evaluate_up_to_3rd(np.array(leg.s_range))
        np.testing.assert_allclose(derivatives.q[0], waypoints[index], atol=1e-14)
        np.testing.assert_allclose(derivatives.q[1], waypoints[index + 1], atol=1e-14)
        # Unit speed with respect to the arc length.
        np.testing.assert_allclose(np.linalg.norm(derivatives.dq, axis=1), 1.0, rtol=1e-14)
        np.testing.assert_array_equal(derivatives.ddq, 0.0)
        np.testing.assert_array_equal(derivatives.dddq, 0.0)


def test_polyline_legs_layout():
    waypoints = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 6.0]])

    legs = copp.Path.from_polyline_legs(waypoints.T, layout="dim_major")

    assert len(legs) == 2
    assert legs[0].dim == 2
    assert legs[0].evaluate_q(np.array([0.0, 2.5, 5.0])).q.shape == (2, 3)
    np.testing.assert_allclose(legs[1].evaluate_q(np.array([7.0])).q[:, 0], [3.0, 6.0])


def test_polyline_legs_reject_bad_waypoints():
    with pytest.raises(ValueError, match="two-dimensional"):
        copp.Path.from_polyline_legs([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        copp.Path.from_polyline_legs([[0.0, 0.0], [np.nan, 1.0]])
    with pytest.raises(ValueError, match="layout"):
        copp.Path.from_polyline_legs([[0.0, 0.0], [1.0, 1.0]], layout="rows")
    with pytest.raises(copp.PathError, match="waypoints"):
        copp.Path.from_polyline_legs([[0.0, 0.0]])
    with pytest.raises(copp.PathError, match="identical"):
        copp.Path.from_polyline_legs([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(copp.PathError):
        copp.Path.from_polyline_legs(np.zeros((3, 0)))


def test_a_leg_is_planned_as_its_own_path():
    legs = copp.Path.from_polyline_legs([[0.0, 0.0], [3.0, 4.0], [3.0, 6.0]])
    robot = copp.Robot(2)
    upper = np.ones(2, dtype=np.float64)
    limits = copp.LimitSet(robot)
    limits.add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(upper, -upper),
            component_acceleration=(upper, -upper),
        ),
    )

    for leg in legs:
        s = np.linspace(*leg.s_range, 21)
        instance = robot.track(robot.config(), leg, s)
        problem = copp.solver.topp2_ra.Problem(
            (instance, instance.generate_constraints(limits)), (0, s.size - 1)
        )
        a = copp.solver.topp2_ra.solve(problem)
        assert a.shape == (21,)
        assert a[0] == 0.0 and a[-1] == 0.0
        assert np.all(a[1:-1] > 0.0)
