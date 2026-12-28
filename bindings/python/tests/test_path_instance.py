"""Robots, limit sets, path instances, and constraints: bounds, sharing,
batches, atomic changes, callbacks, reentrancy, and the input of solver
problems."""

import copy
import gc
import weakref

import numpy as np
import pytest

import copp_py as copp

SLOPES = (1.0, 2.0)


def _linear(s, slopes=SLOPES):
    """Derivatives of ``q_i(s) = slopes[i] * s``, shaped ``(dim, len(s))``."""
    s = np.asarray(s, dtype=np.float64)
    k = np.asarray(slopes, dtype=np.float64)[:, None]
    q = k * s[None, :]
    dq = np.repeat(k, s.size, axis=1)
    zeros = np.zeros_like(q)
    return (q, dq, zeros, zeros.copy())


def _waypoint_path():
    t = np.linspace(0.0, 1.0, 6)
    waypoints = np.stack([np.sin(np.pi * t), np.cos(0.5 * np.pi * t)], axis=1)
    return copp.Path.from_waypoints_interpolating(waypoints, order=5)


def _velocity(robot, max_value, min_value=-10.0):
    """A limit set with one velocity limit on the configuration space."""
    return copp.LimitSet(robot).add_kinematic(
        robot.config(),
        copp.KinematicLimits(component_velocity=(max_value, min_value)),
    )


def _kinematic(robot):
    """Velocity, acceleration, and jerk limits on the configuration space."""
    return copp.LimitSet(robot).add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=copp.SignedBound.symmetric(1.0),
            component_acceleration=copp.SignedBound.symmetric(2.0),
            component_jerk=copp.SignedBound.symmetric(10.0),
        ),
    )


# ---------------------------------------------------------------------------
# Bounds and limit types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("velocity", "expected"),
    [
        # a <= min_i (max_i / dq_i)^2 with dq = (1, 2).
        ((1.0, -1.0), [0.25, 0.25, 0.25, 0.25, 0.25]),
        (([1.0, 4.0], -10.0), [1.0, 1.0, 1.0, 1.0, 1.0]),
        # One column per station.
        (
            (np.array([[1.0, 1.0, 2.0, 2.0, 2.0], [4.0, 4.0, 4.0, 4.0, 4.0]]), -10.0),
            [1.0, 1.0, 4.0, 4.0, 4.0],
        ),
        (
            (copp.Bound.per_station(np.full((2, 5), 2.0)), -10.0),
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ),
        # The stricter value holds at the break s = 0.5.
        (
            (copp.Bound.piecewise([0.0, 0.5, 1.0], [1.0, 2.0]), -10.0),
            [0.25, 0.25, 0.25, 1.0, 1.0],
        ),
        (
            (copp.Bound.function(lambda s: [1.0 + s, 1.0 + s]), -10.0),
            [((1.0 + s) / 2.0) ** 2 for s in np.linspace(0.0, 1.0, 5)],
        ),
        (copp.SignedBound(copp.Bound(np.array([2.0, 2.0])), copp.Bound(-2.0)), [1.0] * 5),
    ],
    ids=[
        "constant",
        "per_component",
        "array_per_station",
        "per_station",
        "piecewise",
        "function",
        "bound_objects",
    ],
)
def test_each_bound_kind_limits_the_velocity(velocity, expected):
    s = np.linspace(0.0, 1.0, 5)
    robot = copp.Robot(2)
    limits = copp.LimitSet(robot)
    limits.add_kinematic(robot.config(), copp.KinematicLimits(component_velocity=velocity))
    constraints = robot.track(robot.config(), _linear(s), s).generate_constraints(limits)

    np.testing.assert_allclose(constraints.amax_values(), expected, rtol=1.0e-12)


def test_bound_kinds_and_reprs():
    function = copp.Bound.function(lambda s: [1.0, 1.0])
    assert copp.Bound(2.0).kind == "constant"
    assert copp.Bound([1.0, 2.0]).kind == "per_component"
    assert copp.Bound(np.ones((2, 5))).kind == "per_station"
    assert copp.Bound.per_station(np.ones((2, 5))).kind == "per_station"
    assert copp.Bound.piecewise([0.0, 1.0], [3.0]).kind == "piecewise"
    assert function.kind == "function"
    assert repr(copp.Bound(2.0)) == "Bound(2.0)"
    assert repr(copp.Bound([1.0, 2.0])) == "Bound([1.0, 2.0])"
    assert repr(copp.Bound.per_station(np.ones((2, 5)))) == "Bound.per_station(shape=(2, 5))"
    assert repr(copp.SignedBound.symmetric(1.5)) == "SignedBound(max=Bound(1.5), min=Bound(-1.5))"

    with pytest.raises(TypeError, match="a bound must be"):
        copp.Bound("fast")
    with pytest.raises(TypeError, match="a bound must be"):
        copp.Bound(np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="two-dimensional"):
        copp.Bound.per_station([1.0, 2.0])
    with pytest.raises(TypeError, match="callable"):
        copp.Bound.function(3.0)
    with pytest.raises(copp.CoppError):
        copp.Bound.piecewise([0.0, 1.0], [1.0, 2.0])
    with pytest.raises(copp.CoppError):
        copp.Bound.piecewise([1.0, 0.0], [1.0])
    with pytest.raises(TypeError, match="SignedBound or a"):
        copp.KinematicLimits(component_velocity=1.0)


def test_limit_objects_are_immutable_values():
    base = copp.KinematicLimits()
    assert base.component_velocity is None
    velocity = base.with_component_velocity([1.0, 2.0], -1.0)
    assert base.component_velocity is None
    assert velocity.component_velocity.max.kind == "per_component"
    assert velocity.component_velocity.min.kind == "constant"
    both = velocity.with_component_acceleration(3.0, -3.0).with_component_jerk(4.0, -4.0)
    assert both.component_velocity is not None
    assert both.component_acceleration is not None
    assert both.component_jerk is not None
    assert "component_jerk=SignedBound(max=Bound(4.0), min=Bound(-4.0))" in repr(both)

    torque = copp.TorqueLimits()
    assert torque.torque is None
    assert torque.with_torque(5.0, -5.0).torque.max.kind == "constant"
    assert copp.TorqueLimits(torque=(5.0, -4.0)).torque.min.kind == "constant"


# ---------------------------------------------------------------------------
# Spaces and limit sets
# ---------------------------------------------------------------------------


def test_space_handles_compare_by_robot():
    robot = copp.Robot(2)
    other = copp.Robot(2)
    config = robot.config()

    assert config == robot.config()
    assert hash(config) == hash(robot.config())
    assert {config: "joints"}[robot.config()] == "joints"
    assert config != other.config()
    assert config != 0
    assert config.dim == 2
    assert repr(config) == "Space(index=0, dim=2)"
    with pytest.raises(TypeError):
        copp.robot.Space()
    with pytest.raises(AttributeError):
        config.dim = 3


def test_limit_set_checks_values_at_once():
    robot = copp.Robot(2)
    other = copp.Robot(2)
    limits = copp.LimitSet(robot)
    assert limits.is_empty
    assert limits.robot is robot
    assert repr(limits) == "LimitSet(limits=0)"

    velocity = copp.KinematicLimits(component_velocity=(1.0, -1.0))
    with pytest.raises(TypeError, match="Space"):
        limits.add_kinematic(0, velocity)
    with pytest.raises(copp.CoppError, match="belongs to another robot"):
        limits.add_kinematic(other.config(), velocity)
    with pytest.raises(copp.CoppError, match="expected 2 values"):
        limits.add_kinematic(
            robot.config(), copp.KinematicLimits(component_velocity=([1.0, 2.0, 3.0], -1.0))
        )
    with pytest.raises(copp.CoppError, match="expected 2 values"):
        limits.add_kinematic(
            robot.config(), copp.KinematicLimits(component_velocity=(np.ones((3, 5)), -1.0))
        )
    with pytest.raises(copp.CoppError, match="upper values > 0"):
        limits.add_kinematic(robot.config(), copp.KinematicLimits(component_velocity=(-1.0, -2.0)))
    with pytest.raises(copp.CoppError, match="NaN"):
        limits.add_kinematic(
            robot.config(), copp.KinematicLimits(component_velocity=(float("nan"), -1.0))
        )
    with pytest.raises(copp.CoppError, match="upper values > 0"):
        limits.add_dynamic(copp.TorqueLimits(torque=(1.0, 2.0)))
    with pytest.raises(TypeError, match="TorqueLimits"):
        limits.add_dynamic(velocity)
    with pytest.raises(TypeError, match="Robot"):
        copp.LimitSet(2)

    # Rejected limits leave the set as it was.
    assert limits.is_empty
    s = np.linspace(0.0, 1.0, 3)
    constraints = robot.track(robot.config(), _linear(s), s).generate_constraints(limits)
    assert np.all(np.isinf(constraints.amax_values()))

    # Each add returns the set, so that calls can be chained.
    assert limits.add_kinematic(robot.config(), velocity) is limits
    assert limits.add_dynamic(copp.TorqueLimits(torque=(5.0, -5.0))) is limits
    assert not limits.is_empty
    assert repr(limits) == "LimitSet(limits=2)"


def test_one_limit_set_serves_many_paths_and_later_limits_do_not_reach_old_rows():
    robot = copp.Robot(2)
    limits = _velocity(robot, 1.0)
    coarse = np.linspace(0.0, 1.0, 5)
    fine = np.linspace(0.0, 2.0, 21)
    first = robot.track(robot.config(), _linear(coarse), coarse).generate_constraints(limits)
    second = robot.track(robot.config(), _linear(fine, (2.0, 1.0)), fine)

    np.testing.assert_allclose(first.amax_values(), 0.25)
    np.testing.assert_allclose(second.generate_constraints(limits).amax_values(), 0.25)

    # The set can grow while instances and constraints exist. Rows that were
    # generated before keep their values.
    limits.add_kinematic(robot.config(), copp.KinematicLimits(component_velocity=(0.5, -0.5)))
    np.testing.assert_allclose(first.amax_values(), 0.25)
    np.testing.assert_allclose(second.generate_constraints(limits).amax_values(), 0.0625)


def test_limit_set_copy_is_independent():
    robot = copp.Robot(2)
    limits = _velocity(robot, 1.0)
    twins = [limits.copy(), copy.copy(limits)]
    for twin in twins:
        assert twin is not limits
        assert twin.robot is robot
        assert repr(twin) == "LimitSet(limits=1)"
    twins[0].add_kinematic(robot.config(), copp.KinematicLimits(component_velocity=(0.5, -0.5)))
    assert repr(twins[0]) == "LimitSet(limits=2)"
    assert repr(limits) == "LimitSet(limits=1)"
    assert repr(twins[1]) == "LimitSet(limits=1)"

    s = np.linspace(0.0, 1.0, 3)
    instance = robot.track(robot.config(), _linear(s), s)
    np.testing.assert_allclose(instance.generate_constraints(limits).amax_values(), 0.25)
    np.testing.assert_allclose(instance.generate_constraints(twins[0]).amax_values(), 0.0625)


# ---------------------------------------------------------------------------
# Path instances
# ---------------------------------------------------------------------------


def test_instance_reports_its_parts_and_cannot_change():
    s = np.linspace(0.0, 1.0, 5)
    robot = copp.Robot(2)
    instance = robot.track(robot.config(), _linear(s), s)

    assert instance.robot is robot
    assert instance.source == robot.config()
    assert instance.dim == 2
    assert instance.len == len(instance) == 5
    assert instance.idx_s_start == 0
    assert instance.path_regularity_tol == 0.2
    assert repr(instance) == "PathInstance(dim=2, len=5, idx_s_start=0)"
    np.testing.assert_array_equal(instance.s, s)
    # `s` is a copy: writing to it does not reach the instance.
    instance.s[0] = 9.0
    np.testing.assert_array_equal(instance.s, s)
    for name, value in (("path_regularity_tol", 0.5), ("idx_s_start", 3), ("s", s)):
        with pytest.raises(AttributeError):
            setattr(instance, name, value)

    numbered = robot.track(
        robot.config(), _linear(s), s, idx_s_start=10, path_regularity_tol=float("inf")
    )
    assert numbered.idx_s_start == 10
    assert numbered.path_regularity_tol == float("inf")
    assert repr(numbered) == "PathInstance(dim=2, len=5, idx_s_start=10)"


def test_track_rejects_invalid_input():
    s = np.linspace(0.0, 1.0, 3)
    robot = copp.Robot(2)
    other = copp.Robot(2)

    with pytest.raises(TypeError, match="Space"):
        robot.track(0, _linear(s), s)
    with pytest.raises(copp.CoppError, match="belongs to another robot"):
        robot.track(other.config(), _linear(s), s)
    with pytest.raises(ValueError, match=r"expected \(dim, len\(s\)\) = \(2, 3\)"):
        robot.track(robot.config(), tuple(x.T for x in _linear(s)), s)
    with pytest.raises(ValueError, match="got 2 arrays"):
        robot.track(robot.config(), _linear(s)[:2], s)
    with pytest.raises(TypeError, match="`source` must be a Path"):
        robot.track(robot.config(), [1.0, 2.0], [0.5])
    with pytest.raises(copp.ConstraintError):
        robot.track(robot.config(), _linear([0.5, 0.2]), [0.5, 0.2])
    with pytest.raises(copp.CoppError, match="at least one station"):
        robot.track(robot.config(), _linear([]), [])
    with pytest.raises(ValueError, match="finite"):
        robot.track(robot.config(), _linear([0.0, 1.0]), [0.0, float("nan")])
    with pytest.raises(copp.PathError, match="out of range"):
        robot.track(robot.config(), _waypoint_path(), [0.0, 2.0])
    with pytest.raises(copp.CoppError, match="nonnegative"):
        robot.track(robot.config(), _linear(s), s, path_regularity_tol=-1.0)
    with pytest.raises(copp.CoppError, match="nonnegative"):
        robot.track(robot.config(), _linear(s), s, path_regularity_tol=float("nan"))


def test_instance_and_limits_outlive_robot_and_path():
    calls = []

    class Dynamics:
        def __call__(self, q, dq, ddq):
            calls.append(1)
            return ddq

    dynamics = Dynamics()
    s = np.linspace(0.0, 1.0, 21)
    path = _waypoint_path()
    expected = path.evaluate_up_to_3rd(np.array([0.3, 0.6]))
    robot = copp.Robot(2, inverse_dynamics=dynamics)
    instance = robot.track(robot.config(), path, s)
    limits = _kinematic(robot).add_dynamic(
        copp.TorqueLimits(torque=copp.SignedBound.symmetric(3.0))
    )
    alive = weakref.ref(dynamics)

    del robot, path, dynamics
    gc.collect()
    assert alive() is not None

    q, dq, ddq, dddq = instance.eval(instance.source, [0.3, 0.6])
    np.testing.assert_allclose(q, expected.q.T)
    np.testing.assert_allclose(dq, expected.dq.T)
    np.testing.assert_allclose(ddq, expected.ddq.T)
    np.testing.assert_allclose(dddq, expected.dddq.T)

    # The dynamics of the robot still serve the instance and the limit set.
    constraints = instance.generate_constraints(limits)
    assert calls
    assert instance.robot is limits.robot
    a = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem((instance, constraints), (0, 20)))
    assert np.all(np.isfinite(a))

    del instance, limits, constraints
    gc.collect()
    assert alive() is None


def test_eval_of_derivatives_given_as_arrays():
    s = np.linspace(0.0, 1.0, 5)
    robot = copp.Robot(2)
    other = copp.Robot(2)
    config = robot.config()
    instance = robot.track(config, _linear(s), s)

    q, dq, ddq, dddq = instance.eval(config, [0.75, 0.25])
    np.testing.assert_allclose(q, [[0.75, 0.25], [1.5, 0.5]])
    np.testing.assert_allclose(dq, [[1.0, 1.0], [2.0, 2.0]])
    np.testing.assert_allclose(ddq, 0.0)
    np.testing.assert_allclose(dddq, 0.0)
    with pytest.raises(copp.CoppError, match="not a station"):
        instance.eval(config, [0.8])
    with pytest.raises(ValueError, match="finite"):
        instance.eval(config, [float("nan")])
    with pytest.raises(copp.CoppError, match="belongs to another robot"):
        instance.eval(other.config(), [0.75])
    with pytest.raises(TypeError, match="Space"):
        instance.eval(0, [0.75])

    # Derivatives without jerk round-trip through eval.
    limits = _velocity(robot, 1.0)
    second = robot.track(config, _linear(s)[:3], s)
    derivatives = second.eval(config, s)
    assert derivatives[3] is None
    third = robot.track(config, derivatives, s)
    np.testing.assert_array_equal(
        third.generate_constraints(limits).amax_values(),
        second.generate_constraints(limits).amax_values(),
    )


def test_path_sources_are_evaluated_anywhere_in_range():
    s = np.linspace(0.0, 1.0, 11)
    path = _waypoint_path()
    robot = copp.Robot(2)
    instance = robot.track(robot.config(), path, s)
    probe = np.array([0.05, 0.55, 0.95])

    q, dq, ddq, dddq = instance.eval(robot.config(), probe)
    expected = path.evaluate_up_to_3rd(probe)
    assert q.shape == (2, probe.size)
    np.testing.assert_allclose(q, expected.q.T)
    np.testing.assert_allclose(dddq, expected.dddq.T)
    with pytest.raises(copp.PathError, match="out of range"):
        instance.eval(robot.config(), [1.5])


def test_path_regularity_check():
    s = np.linspace(0.0, 1.0, 201)
    robot = copp.Robot(2)
    smooth = robot.track(robot.config(), _waypoint_path(), s)
    smooth.check_path_regularity()
    smooth.check_path_regularity(0, 200, 3, 0.1)
    smooth.check_path_regularity(50, 100, order=3)
    with pytest.raises(ValueError, match="idx_s_final"):
        smooth.check_path_regularity(3, 1)
    with pytest.raises(copp.CoppError, match="order = 5 must be 2 or 3"):
        smooth.check_path_regularity(order=5)
    with pytest.raises(copp.CoppError):
        smooth.check_path_regularity(0, 300)

    corner_s, corner = _corner()
    instance = robot.track(robot.config(), corner, corner_s)
    with pytest.raises(copp.CoppError, match="between idx_s = 100 and 101"):
        instance.check_path_regularity()
    instance.check_path_regularity(0, 90)
    instance.check_path_regularity(tol=float("inf"))


# ---------------------------------------------------------------------------
# Constraints from limits
# ---------------------------------------------------------------------------


class _BoundFailure(Exception):
    pass


def _corner(n=201):
    """Two straight legs that meet at a right angle at ``s = 1``."""
    s = np.linspace(0.0, 2.0, n)
    first = s <= 1.0
    q = np.vstack([np.where(first, s, 1.0), np.where(first, 0.0, s - 1.0)])
    dq = np.vstack([first.astype(np.float64), (~first).astype(np.float64)])
    zeros = np.zeros_like(q)
    return s, (q, dq, zeros, zeros.copy())


def test_batches_give_the_rows_of_the_whole_path():
    s = np.linspace(0.0, 1.0, 41)
    path = _waypoint_path()
    robot = copp.Robot(2)
    config = robot.config()
    limits = _kinematic(robot)
    whole = robot.track(config, path, s)
    expected = whole.generate_constraints(limits)

    first = robot.track(config, path, s[:15])
    constraints = first.generate_constraints(limits)
    assert (constraints.idx_s_start, constraints.idx_s_end) == (0, 15)
    for start, end in ((15, 30), (30, 41)):
        batch = robot.track(config, path, s[start:end], idx_s_start=constraints.idx_s_end)
        assert batch.idx_s_start == start
        assert constraints.add_limits(limits, batch) is constraints
        assert constraints.idx_s_range == (0, end)

    np.testing.assert_array_equal(constraints.s_values(), expected.s_values())
    np.testing.assert_array_equal(constraints.amax_values(), expected.amax_values())
    problems = [
        copp.solver.topp2_ra.Problem((whole, rows), (0, 40)) for rows in (expected, constraints)
    ]
    a_expected, a_batches = (copp.solver.topp2_ra.solve(problem) for problem in problems)
    np.testing.assert_array_equal(a_batches, a_expected)

    # Stations already solved are dropped from the front; the next batch still
    # continues at `idx_s_end`.
    constraints.pop_front_n(30)
    assert constraints.idx_s_range == (30, 41)
    more = np.array([1.25, 1.5])
    tail = robot.track(config, _linear(more), more, idx_s_start=constraints.idx_s_end)
    constraints.add_limits(_velocity(robot, 1.0), tail)
    assert constraints.idx_s_range == (30, 43)
    np.testing.assert_allclose(constraints.amax_values(41, 43), 0.25)


def test_add_limits_on_existing_stations_keeps_the_stricter_limit():
    s = np.linspace(0.0, 1.0, 5)
    robot = copp.Robot(2)
    config = robot.config()
    constraints = robot.track(config, _linear(s), s).generate_constraints(_velocity(robot, 1.0))

    # A short instance limits only the stations it names.
    part = robot.track(config, _linear(s[1:3]), s[1:3], idx_s_start=1)
    constraints.add_limits(_velocity(robot, 0.5), part)
    np.testing.assert_allclose(constraints.amax_values(), [0.25, 0.0625, 0.0625, 0.25, 0.25])
    assert constraints.idx_s_range == (0, 5)

    # A looser limit on the same stations changes nothing.
    constraints.add_limits(_velocity(robot, 4.0), part)
    np.testing.assert_allclose(constraints.amax_values(), [0.25, 0.0625, 0.0625, 0.25, 0.25])


def test_add_limits_is_atomic_on_error():
    s = np.linspace(0.0, 1.0, 5)
    robot = copp.Robot(2)
    other = copp.Robot(2)
    config = robot.config()
    instance = robot.track(config, _linear(s), s)
    constraints = instance.generate_constraints(_velocity(robot, 4.0))
    before = constraints.amax_values()

    def failing(s_value):
        if s_value > 0.6:
            raise _BoundFailure(f"no bound at s = {s_value}")
        return [0.1, 0.1]

    with pytest.raises(_BoundFailure, match="no bound at s = 0.75"):
        constraints.add_limits(_velocity(robot, copp.Bound.function(failing)), instance)
    with pytest.raises(copp.CoppError, match="has 4 columns, but the path instance has 5"):
        constraints.add_limits(_velocity(robot, np.ones((2, 4))), instance)
    with pytest.raises(copp.CoppError, match="limit set belongs to another robot"):
        constraints.add_limits(_velocity(other, 1.0), instance)

    gap = robot.track(config, _linear([2.0, 3.0]), [2.0, 3.0], idx_s_start=7)
    with pytest.raises(copp.CoppError, match=r"covers the station ids \[7, 9\)"):
        constraints.add_limits(_velocity(robot, 1.0), gap)
    moved = robot.track(config, _linear([0.3, 0.6]), [0.3, 0.6], idx_s_start=1)
    with pytest.raises(copp.CoppError, match="station id 1 is at s = 0.3"):
        constraints.add_limits(_velocity(robot, 1.0), moved)
    back = robot.track(config, _linear([0.9, 1.5]), [0.9, 1.5], idx_s_start=5)
    with pytest.raises(copp.ConstraintError, match="strictly increasing"):
        constraints.add_limits(_velocity(robot, 1.0), back)
    with pytest.raises(TypeError, match="PathInstance"):
        constraints.add_limits(_velocity(robot, 1.0), constraints)
    with pytest.raises(TypeError, match="LimitSet"):
        constraints.add_limits(copp.KinematicLimits(), instance)

    np.testing.assert_array_equal(constraints.amax_values(), before)
    np.testing.assert_array_equal(constraints.s_values(), s)
    assert constraints.idx_s_range == (0, 5)


def test_limits_need_what_the_path_gives():
    s = np.linspace(0.0, 1.0, 5)
    robot = copp.Robot(2)
    config = robot.config()
    jerk = copp.LimitSet(robot).add_kinematic(
        config, copp.KinematicLimits(component_jerk=(1.0, -1.0))
    )

    with pytest.raises(copp.CoppError, match="jerk limits need third derivatives"):
        robot.track(config, _linear(s)[:3], s).generate_constraints(jerk)
    assert len(robot.track(config, _linear(s), s).generate_constraints(jerk)) == 5
    with pytest.raises(TypeError, match="LimitSet"):
        robot.track(config, _linear(s), s).generate_constraints(copp.KinematicLimits())


def test_rows_written_by_hand_go_on_top_of_rows_from_limits():
    s = np.linspace(0.0, 1.0, 21)
    robot = copp.Robot(2)
    instance = robot.track(robot.config(), _waypoint_path(), s)
    constraints = instance.generate_constraints(_kinematic(robot))
    problem = copp.solver.topp2_ra.Problem((instance, constraints), (0, 20))
    a_free = copp.solver.topp2_ra.solve(problem)

    # a <= 0.05 on the stations 8, 9, and 10. The problem reads the rows as
    # they are at each solve.
    cap = 0.05
    assert a_free[9] > cap
    constraints.add_constraint_1st(np.full((3, 1), cap), 8)
    a_capped = copp.solver.topp2_ra.solve(problem)
    assert np.all(a_capped[8:11] <= cap + 1.0e-12)
    assert np.all(a_capped <= a_free + 1.0e-12)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


class _DynamicsFailure(Exception):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


def test_function_bounds_run_when_limits_become_rows():
    calls = []

    def bound(s_value):
        calls.append(s_value)
        return [1.0, 1.0]

    s = np.linspace(0.0, 1.0, 5)
    robot = copp.Robot(2)
    limits = _velocity(robot, copp.Bound.function(bound))
    instance = robot.track(robot.config(), _linear(s), s)
    assert calls == []

    constraints = instance.generate_constraints(limits)
    assert calls == list(s)
    constraints.add_limits(limits, robot.track(robot.config(), _linear([1.5]), [1.5], idx_s_start=5))
    assert calls == [*s, 1.5]


def test_function_bound_exception_reaches_the_caller_unchanged():
    error = _BoundFailure("bound failed")

    def bound(_s):
        raise error

    s = np.linspace(0.0, 1.0, 3)
    robot = copp.Robot(2)
    config = robot.config()
    instance = robot.track(config, _linear(s), s)
    acceleration = copp.LimitSet(robot).add_kinematic(
        config, copp.KinematicLimits(component_acceleration=(copp.Bound.function(bound), -1.0))
    )
    with pytest.raises(_BoundFailure) as info:
        instance.generate_constraints(acceleration)
    assert info.value is error

    constraints = instance.generate_constraints(copp.LimitSet(robot))
    jerk = copp.LimitSet(robot).add_kinematic(
        config, copp.KinematicLimits(component_jerk=(copp.Bound.function(bound), -1.0))
    )
    with pytest.raises(_BoundFailure) as info:
        constraints.add_limits(jerk, instance)
    assert info.value is error

    # Wrong results are reported as ValueError by the binding.
    with pytest.raises(ValueError, match="returned 3 values at s = 0"):
        instance.generate_constraints(
            _velocity(robot, copp.Bound.function(lambda s: [1.0, 1.0, 1.0]))
        )
    with pytest.raises(copp.CoppError, match="NaN"):
        instance.generate_constraints(
            _velocity(robot, copp.Bound.function(lambda s: [float("nan")] * 2))
        )


def test_inverse_dynamics_exception_reaches_the_caller_unchanged():
    error = _DynamicsFailure("dynamics failed", code=7)

    def dynamics(_q, _dq, _ddq):
        raise error

    s = np.linspace(0.0, 1.0, 5)
    robot = copp.Robot(2, inverse_dynamics=dynamics)
    # Tracking a path does not need the dynamics.
    instance = robot.track(robot.config(), _linear(s), s)
    torque = copp.LimitSet(robot).add_dynamic(
        copp.TorqueLimits(torque=copp.SignedBound.symmetric(1.0))
    )
    with pytest.raises(_DynamicsFailure) as info:
        instance.generate_constraints(torque)
    assert info.value is error
    assert info.value.code == 7

    constraints = instance.generate_constraints(copp.LimitSet(robot))
    with pytest.raises(_DynamicsFailure) as info:
        constraints.add_limits(torque, instance)
    assert info.value is error
    assert len(constraints) == 5

    # Torque objectives evaluate the dynamics when the problem is built.
    objectives = [copp.objective.Time(1.0), copp.objective.ThermalEnergy(0.1, np.ones(2))]
    with pytest.raises(_DynamicsFailure) as info:
        copp.solver.copp2_socp.Problem((instance, constraints), objectives, (0, 4))
    assert info.value is error


def test_path_evaluator_exception_reaches_the_caller_unchanged():
    error = _BoundFailure("evaluator failed")

    class Evaluator:
        dim = 2
        fail = False

        def evaluate_q(self, s):
            return self.evaluate_up_to_2nd(s)[0]

        def evaluate_up_to_2nd(self, s):
            if self.fail:
                raise error
            q = np.stack([s, 2.0 * s], axis=1)
            return q, np.ones_like(q), np.zeros_like(q)

    evaluator = Evaluator()
    path = copp.Path.from_evaluator_2nd(evaluator, 0.0, 1.0)
    evaluator.fail = True
    robot = copp.Robot(2)
    with pytest.raises(_BoundFailure) as info:
        robot.track(robot.config(), path, np.linspace(0.0, 1.0, 3))
    assert info.value is error


def test_reentrant_calls_from_callbacks_raise_instead_of_deadlocking():
    s = np.linspace(0.0, 1.0, 5)
    holder = {}

    def bound(_s_value):
        # Changing the constraints that are compiling this bound.
        holder["constraints"].pop_front_n(1)
        return [1.0, 1.0]

    robot = copp.Robot(2)
    config = robot.config()
    instance = robot.track(config, _linear(s), s)
    constraints = instance.generate_constraints(copp.LimitSet(robot))
    holder["constraints"] = constraints
    with pytest.raises(RuntimeError, match="the Constraints object is busy"):
        constraints.add_limits(_velocity(robot, copp.Bound.function(bound)), instance)
    assert constraints.idx_s_range == (0, 5)
    assert np.all(np.isinf(constraints.amax_values()))

    # A bound function may add to the limit set that is being compiled: the
    # call reads the set as it was when it started.
    def growing(_s_value):
        holder["limits"].add_kinematic(
            config, copp.KinematicLimits(component_velocity=(0.5, -0.5))
        )
        return [1.0, 1.0]

    limits = _velocity(robot, copp.Bound.function(growing))
    holder["limits"] = limits
    np.testing.assert_allclose(instance.generate_constraints(limits).amax_values(), 0.25)
    assert repr(limits) == "LimitSet(limits=6)"

    # During a solve the rows are shared: callbacks may read them but not change them.
    seen = []

    def dynamics(_q, _dq, ddq):
        target = holder.get("solving")
        if target is not None:
            seen.append(target.len)
            target.pop_front_n(1)
        return ddq

    dynamic = copp.Robot(2, inverse_dynamics=dynamics)
    tracked = dynamic.track(dynamic.config(), _linear(s), s)
    solving = tracked.generate_constraints(_velocity(dynamic, 1.0))
    holder["solving"] = solving
    objectives = [copp.objective.Time(1.0), copp.objective.ThermalEnergy(0.1, np.ones(2))]
    with pytest.raises(RuntimeError, match="in use by a solver"):
        copp.solver.copp2_socp.Problem((tracked, solving), objectives, (0, 4))
    assert seen and all(value == 5 for value in seen)
    assert len(solving) == 5


def test_reference_cycles_through_callbacks_are_collected():
    s = np.linspace(0.0, 1.0, 3)

    class Dynamics:
        def __call__(self, _q, _dq, ddq):
            return ddq

    class Function:
        def __call__(self, _s):
            return [1.0, 1.0]

    dynamics = Dynamics()
    function = Function()
    robot = copp.Robot(2, inverse_dynamics=dynamics)
    limits = _velocity(robot, copp.Bound.function(function))
    instance = robot.track(robot.config(), _linear(s), s)
    constraints = instance.generate_constraints(limits)
    problem = copp.solver.topp2_ra.Problem((instance, constraints), (0, 2))
    # robot -> dynamics -> problem -> instance -> robot, and
    # limits -> function -> limits -> robot.
    dynamics.problem = problem
    function.limits = limits
    function.copy = limits.copy()

    dynamics_ref = weakref.ref(dynamics)
    function_ref = weakref.ref(function)
    del dynamics, function, robot, limits, instance, constraints, problem
    gc.collect()
    assert dynamics_ref() is None
    assert function_ref() is None


# ---------------------------------------------------------------------------
# The input of solver problems
# ---------------------------------------------------------------------------


def _instance_and_constraints(n=41):
    s = np.linspace(0.0, 1.0, n)
    # Torque objectives need dynamics: a point mass per joint, tau = ddq.
    robot = copp.Robot(2, inverse_dynamics=copp.PointMass(2))
    instance = robot.track(robot.config(), _waypoint_path(), s)
    return instance, instance.generate_constraints(_kinematic(robot))


def test_solver_problems_accept_constraints_alone_or_with_their_instance():
    instance, constraints = _instance_and_constraints()
    n = len(instance)
    inputs = ((instance, constraints), constraints)

    topp2 = [copp.solver.topp2_ra.Problem(input, (0, n - 1)) for input in inputs]
    assert topp2[0].input[0] is instance and topp2[0].input[1] is constraints
    assert topp2[1].input is constraints
    a_seed, a_seed_c = (copp.solver.topp2_ra.solve(p) for p in topp2)
    np.testing.assert_array_equal(a_seed, a_seed_c)
    reach = [copp.solver.reach_set2.bidirectional(p) for p in topp2]
    np.testing.assert_array_equal(reach[0].a_max, reach[1].a_max)

    time = [copp.objective.Time(1.0)]
    copp2 = [
        copp.solver.copp2_socp.solve(copp.solver.copp2_socp.Problem(input, time, (0, n - 1)))
        for input in inputs
    ]
    np.testing.assert_array_equal(copp2[0], copp2[1])

    for module in (copp.solver.topp3_lp, copp.solver.topp3_socp):
        profiles = [
            module.solve(module.Problem(input, a_seed, amax_substitute=a_seed))
            for input in inputs
        ]
        np.testing.assert_array_equal(profiles[0].a, profiles[1].a)
        np.testing.assert_array_equal(profiles[0].b, profiles[1].b)

    copp3 = [
        copp.solver.copp3_socp.solve(
            copp.solver.copp3_socp.Problem(input, time, a_seed, amax_substitute=a_seed)
        )
        for input in inputs
    ]
    np.testing.assert_array_equal(copp3[0].a, copp3[1].a)


def test_problem_input_must_be_constraints_or_a_pair():
    instance, constraints = _instance_and_constraints(n=21)
    problem_types = (
        lambda input: copp.solver.topp2_ra.Problem(input, (0, 20)),
        lambda input: copp.solver.copp2_socp.Problem(input, [copp.objective.Time(1.0)], (0, 20)),
        lambda input: copp.solver.topp3_lp.Problem(input, np.ones(21)),
        lambda input: copp.solver.copp3_socp.Problem(input, [copp.objective.Time(1.0)], np.ones(21)),
    )
    for build in problem_types:
        with pytest.raises(TypeError, match="a PathInstance holds no constraint rows"):
            build(instance)
        for wrong in (
            constraints.s_values(),
            (constraints, instance),
            (instance, constraints, 1),
            [instance, constraints],
        ):
            with pytest.raises(TypeError, match="`input` must be a Constraints object or a"):
                build(wrong)

    # The instance of a pair must describe the stations of the constraints.
    robot = instance.robot
    s = constraints.s_values()
    moved = robot.track(robot.config(), _waypoint_path(), np.linspace(0.01, 1.0, 21))
    with pytest.raises(copp.CoppError, match="station id 0 is at s = 0.01"):
        copp.solver.topp2_ra.Problem((moved, constraints), (0, 20))
    short = robot.track(robot.config(), _waypoint_path(), s[:10])
    with pytest.raises(copp.CoppError, match=r"covers the station ids \[0, 10\)"):
        copp.solver.topp2_ra.Problem((short, constraints), (0, 20))
    copp.solver.topp2_ra.Problem((short, constraints), (0, 9))


def test_torque_objectives_need_a_path_instance():
    instance, constraints = _instance_and_constraints(n=21)
    pair = (instance, constraints)
    a_seed = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem(pair, (0, 20)))
    thermal = [copp.objective.Time(1.0), copp.objective.ThermalEnergy(0.1, np.ones(2))]
    variation = [copp.objective.Time(1.0), copp.objective.TotalVariationTorque(0.1, np.ones(2))]

    copp.solver.copp2_socp.Problem(pair, thermal, (0, 20))
    copp.solver.copp3_socp.Problem(pair, variation, a_seed, amax_substitute=a_seed)
    with pytest.raises(copp.CoppError, match="torque"):
        copp.solver.copp2_socp.Problem(constraints, thermal, (0, 20))
    with pytest.raises(copp.CoppError, match="torque"):
        copp.solver.copp3_socp.Problem(constraints, variation, a_seed, amax_substitute=a_seed)

    # A robot without inverse dynamics has no torques either.
    plain = copp.Robot(2)
    path = plain.track(plain.config(), _waypoint_path(), constraints.s_values())
    rows = path.generate_constraints(_kinematic(plain))
    with pytest.raises(copp.CoppError, match="a torque objective need dynamics"):
        copp.solver.copp2_socp.Problem((path, rows), thermal, (0, 20))
    with pytest.raises(copp.CoppError, match="a torque objective need dynamics"):
        copp.solver.copp3_socp.Problem((path, rows), variation, a_seed, amax_substitute=a_seed)


def test_problems_check_the_path_regularity_of_a_pair():
    s, corner = _corner()
    last = s.size - 1
    robot = copp.Robot(2)
    limits = copp.LimitSet(robot).add_kinematic(
        robot.config(),
        copp.KinematicLimits(
            component_velocity=(1.0, -1.0), component_acceleration=(1.0, -1.0)
        ),
    )
    instance = robot.track(robot.config(), corner, s)
    constraints = instance.generate_constraints(limits)
    problem_type = copp.solver.topp2_ra.Problem

    with pytest.raises(copp.CoppError, match="split the problem at idx_s = 101"):
        problem_type((instance, constraints), (0, last))
    # A problem on one leg passes, and constraints alone are not checked.
    assert problem_type((instance, constraints), (0, 90)).path_regularity_tol is None
    problem_type(constraints, (0, last))

    # The tolerance of the problem replaces the one of the instance.
    skipped = problem_type((instance, constraints), (0, last), path_regularity_tol=float("inf"))
    assert skipped.path_regularity_tol == float("inf")
    lenient = robot.track(robot.config(), corner, s, path_regularity_tol=float("inf"))
    assert problem_type((lenient, constraints), (0, last)).path_regularity_tol is None
    with pytest.raises(copp.CoppError, match="split the problem at idx_s = 101"):
        problem_type((lenient, constraints), (0, last), path_regularity_tol=0.1)
    with pytest.raises(copp.CoppError, match="nonnegative"):
        problem_type((instance, constraints), (0, 90), path_regularity_tol=-1.0)
    with pytest.raises(TypeError, match="positional"):
        problem_type((instance, constraints), (0, 90), (0.0, 0.0), 0.1)
