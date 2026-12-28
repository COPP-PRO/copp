import logging

import numpy as np
import pytest

import copp_py as copp


def _station_data(n_samples=4, dim=2):
    """Stations and derivatives with respect to s, shaped ``(dim, n_samples)``."""
    s = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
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

    return s, q, dq, ddq, dddq


def _kinematic_limits(upper, lower, *, jerk=True):
    return copp.KinematicLimits(
        component_velocity=(upper, lower),
        component_acceleration=(upper, lower),
        component_jerk=(upper, lower) if jerk else None,
    )


def _torque_limits(robot, limits):
    return copp.LimitSet(robot).add_dynamic(limits)


def test_robot_manual_data_and_limits():
    s, q, dq, ddq, dddq = _station_data()

    robot = copp.Robot(2, inverse_dynamics=copp.PointMass(2))
    instance = robot.track(robot.config(), (q.tolist(), dq.tolist(), ddq.tolist(), dddq.tolist()), s)
    upper = [2.0, 3.0]
    lower = [-2.0, -3.0]
    limits = copp.LimitSet(robot)
    limits.add_kinematic(robot.config(), _kinematic_limits(upper, lower))
    limits.add_dynamic(copp.TorqueLimits(torque=(upper, lower)))
    constraints = instance.generate_constraints(limits)

    assert len(instance) == s.size
    assert robot.dim == 2
    assert instance.dim == 2
    assert instance.idx_s_start == 0
    assert constraints.idx_s_range == (0, s.size)
    assert (constraints.idx_s_start, constraints.idx_s_end) == (0, s.size)
    assert robot.has_inverse_dynamics and not copp.Robot(2).has_inverse_dynamics
    assert np.allclose(instance.s, s)
    assert np.allclose(constraints.s_values(), s)
    assert np.all(np.isfinite(constraints.amax_values()))
    assert issubclass(copp.ConstraintError, copp.CoppError)


def test_rows_written_by_hand_tighten_the_rows_from_limits():
    s, q, dq, ddq, _ = _station_data(n_samples=3)
    robot = copp.Robot(2)
    instance = robot.track(robot.config(), (q, dq, ddq), s)
    limits = copp.LimitSet(robot).add_kinematic(
        robot.config(), _kinematic_limits([2.0, 3.0], [-2.0, -3.0], jerk=False)
    )
    constraints = instance.generate_constraints(limits)
    amax_from_limits = constraints.amax_values()
    assert np.allclose(constraints.s_values(), s)

    amax = np.full((3, 1), 0.5, dtype=np.float64)
    constraints.add_constraint_1st(amax, 0)
    assert np.allclose(constraints.amax_values(), np.minimum(amax_from_limits, 0.5))
    # The instance generates the rows of the limits again, without the rows
    # written by hand.
    assert np.allclose(instance.generate_constraints(limits).amax_values(), amax_from_limits)


def test_robot_raw_second_order_constraint():
    s, q, dq, ddq, _ = _station_data(n_samples=3)
    robot = copp.Robot(2)
    constraints = robot.track(robot.config(), (q, dq, ddq), s).generate_constraints(
        copp.LimitSet(robot)
    )

    zeros = np.zeros((3, 2), dtype=np.float64)
    ones = np.ones((3, 2), dtype=np.float64)
    constraints.add_constraint_2nd(zeros, ones, 10.0 * ones, 0)

    assert constraints.len == 3


def test_python_inverse_dynamics_callable_and_object_protocol():
    s, q, dq, ddq, _ = _station_data(n_samples=3, dim=2)
    calls = []

    def inverse_dynamics(q_curr, dq_curr, ddq_curr):
        calls.append(q_curr.shape)
        # Coulomb friction: 0.1 forward, 0.08 backward, zero at rest.
        friction = 0.1 * (dq_curr > 1e-16) - 0.08 * (dq_curr < -1e-16)
        return ddq_curr + friction + 0.01 * q_curr

    robot = copp.Robot(2, inverse_dynamics=inverse_dynamics)
    instance = robot.track(robot.config(), (q, dq, ddq), s)
    limits = _torque_limits(
        robot,
        copp.TorqueLimits(
            torque=(
                np.array([2.0, 2.5], dtype=np.float64),
                np.array([-2.0, -2.5], dtype=np.float64),
            )
        ),
    )
    assert robot.has_inverse_dynamics
    # The dynamics run when the torque limits become rows.
    assert not calls
    constraints = instance.generate_constraints(limits)
    assert calls and all(shape == (2,) for shape in calls)
    a = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem((instance, constraints), (0, 2)))
    assert np.all(np.isfinite(a))

    class DynamicsObject:
        def inverse_dynamics(self, q_curr, dq_curr, ddq_curr):
            return np.ascontiguousarray(ddq_curr, dtype=np.float64)

    robot_object = copp.Robot(2, inverse_dynamics=DynamicsObject())
    assert robot_object.has_inverse_dynamics
    limits_object = _torque_limits(
        robot_object, copp.TorqueLimits().with_torque([3.0, 3.5], [-3.0, -3.5])
    )
    tracked = robot_object.track(robot_object.config(), (q, dq, ddq), s)
    assert len(tracked.generate_constraints(limits_object)) == 3

    with pytest.raises(ValueError):
        copp.Robot(2, inverse_dynamics=42)


def test_python_inverse_dynamics_exception_is_preserved():
    s, q, dq, ddq, _ = _station_data(n_samples=2, dim=1)

    def broken(_q, _dq, _ddq):
        raise RuntimeError("dynamics failed")

    robot = copp.Robot(1, inverse_dynamics=broken)
    instance = robot.track(robot.config(), (q, dq, ddq), s)
    limits = _torque_limits(robot, copp.TorqueLimits(torque=([2.0], [-2.0])))

    with pytest.raises(RuntimeError, match="dynamics failed"):
        instance.generate_constraints(limits)


def test_torques_need_inverse_dynamics():
    s, q, dq, ddq, _ = _station_data(n_samples=5, dim=2)
    torque = copp.TorqueLimits(torque=([2.0, 2.5], [-2.0, -2.5]))
    objectives = [copp.objective.Time(1.0), copp.objective.ThermalEnergy(0.1, np.ones(2))]

    # A robot without inverse dynamics has no joint torques. A torque limit is
    # accepted by the limit set and fails when it becomes rows.
    plain = copp.Robot(2)
    instance = plain.track(plain.config(), (q, dq, ddq), s)
    limits = copp.LimitSet(plain).add_dynamic(torque)
    with pytest.raises(copp.CoppError, match="a torque limit need dynamics"):
        instance.generate_constraints(limits)
    constraints = instance.generate_constraints(
        copp.LimitSet(plain).add_kinematic(
            plain.config(), _kinematic_limits([2.0, 2.5], [-2.0, -2.5], jerk=False)
        )
    )
    with pytest.raises(copp.CoppError, match="a torque limit"):
        constraints.add_limits(limits, instance)
    assert len(constraints) == 5
    with pytest.raises(copp.CoppError, match="torque coefficients need dynamics"):
        instance.torque_coefficients()
    with pytest.raises(copp.CoppError, match="a torque objective need dynamics"):
        copp.solver.copp2_socp.Problem((instance, constraints), objectives, (0, 4))


def test_point_masses_give_the_acceleration_as_torque():
    s, q, dq, ddq, _ = _station_data(n_samples=5, dim=2)
    point = copp.PointMass(2)
    assert point.dim == 2 and repr(point) == "PointMass(dim=2)"
    robot = copp.Robot(2, inverse_dynamics=point)
    assert robot.has_inverse_dynamics
    assert repr(robot) == "Robot(dim=2, has_inverse_dynamics=True)"

    # The library computes tau = ddq itself, bit for bit what Python dynamics
    # returning ddq give.
    python = copp.Robot(2, inverse_dynamics=lambda _q, _dq, ddq_k: ddq_k.copy())
    got = robot.track(robot.config(), (q, dq, ddq), s)
    want = python.track(python.config(), (q, dq, ddq), s)
    for name in ("a", "b", "g"):
        np.testing.assert_array_equal(
            getattr(got.torque_coefficients(), name), getattr(want.torque_coefficients(), name)
        )
    torque = copp.TorqueLimits(torque=([2.0, 2.5], [-2.0, -2.5]))
    rows = got.generate_constraints(copp.LimitSet(robot).add_dynamic(torque))
    expected = want.generate_constraints(copp.LimitSet(python).add_dynamic(torque))
    np.testing.assert_array_equal(rows.amax_values(), expected.amax_values())

    with pytest.raises(ValueError, match="PointMass for 3 joints, but the robot has 2"):
        copp.Robot(2, inverse_dynamics=copp.PointMass(3))


def test_constraints_can_be_constructed_independently():
    constraints = copp.Constraints(capacity=4)
    constraints.append_s([0.0, 0.5, 1.0])

    amax = np.full((3, 1), 4.0, dtype=np.float64)
    constraints.add_constraint_1st(amax, 0)

    assert constraints.len == 3
    assert constraints.idx_s_range == (0, 3)
    assert (constraints.idx_s_start, constraints.idx_s_end) == (0, 3)
    assert np.allclose(constraints.s_values(), [0.0, 0.5, 1.0])
    assert np.allclose(constraints.amax_values(), 4.0)
    assert constraints.s_value(1) == 0.5
    assert constraints.amax_value(2) == 4.0
    with pytest.raises(copp.ConstraintError):
        constraints.s_value(3)

    constraints.pop_front_n(1)
    assert (constraints.idx_s_start, constraints.idx_s_end) == (1, 3)
    constraints.clear(keep_idx_s=True)
    assert (constraints.idx_s_start, constraints.idx_s_end) == (1, 1)
    constraints.clear()
    assert (constraints.idx_s_start, constraints.idx_s_end) == (0, 0)


def test_constraint_core_errors_use_constraint_error():
    constraints = copp.Constraints()

    with pytest.raises(copp.ConstraintError):
        constraints.append_s([0.0, 0.0])


def test_independent_constraints_work_with_topp2_problem():
    constraints = copp.Constraints()
    constraints.append_s(np.array([0.0, 0.5, 1.0], dtype=np.float64))

    amax = np.full((3, 1), 2.0, dtype=np.float64)
    acc_a = np.zeros((3, 1), dtype=np.float64)
    acc_b = np.ones((3, 1), dtype=np.float64)
    acc_max = np.full((3, 1), 10.0, dtype=np.float64)
    constraints.add_constraint_1st(amax, 0)
    constraints.add_constraint_2nd(acc_a, acc_b, acc_max, 0)

    problem = copp.solver.topp2_ra.Problem(
        constraints,
        idx_s_interval=(0, 2),
        a_boundary=(0.0, 0.0),
    )
    a = copp.solver.topp2_ra.solve(problem)

    assert problem.input is constraints
    assert problem.path_regularity_tol is None
    assert a.shape == (3,)
    assert np.all(np.isfinite(a))


def test_constraints_exceed_topp2_reports_violations():
    constraints = copp.Constraints()
    constraints.append_s(np.linspace(0.0, 1.0, 5, dtype=np.float64))
    constraints.add_constraint_1st(np.full((5, 1), 2.0, dtype=np.float64), 0)
    constraints.add_constraint_2nd(
        np.zeros((5, 1), dtype=np.float64),
        np.ones((5, 1), dtype=np.float64),
        np.full((5, 1), 10.0, dtype=np.float64),
        0,
    )
    problem = copp.solver.topp2_ra.Problem(
        constraints,
        idx_s_interval=(0, 4),
        a_boundary=(0.0, 0.0),
    )
    a = copp.solver.topp2_ra.solve(problem)

    exceed_1st, exceed_2nd = constraints.exceed_topp2(a)
    assert exceed_1st <= 1.0e-9
    assert exceed_2nd <= 1.0e-9

    too_fast = a.copy()
    too_fast[2] = 3.0
    assert constraints.exceed_topp2(too_fast)[0] > 0.5
    assert np.isnan(constraints.exceed_topp2(a, idx_s_start=3)).all()


def test_excessive_capacity_and_dimensions_raise_value_error_without_panic():
    huge = 1 << 50
    with pytest.raises(ValueError):
        copp.Constraints(capacity=huge)
    with pytest.raises(ValueError):
        copp.Constraints(capacity=0)
    with pytest.raises(ValueError):
        copp.Robot(huge)
    with pytest.raises(ValueError):
        copp.Robot(0)


def test_concurrent_changes_during_solves_do_not_deadlock():
    import threading

    n_samples = 101
    s, q, dq, ddq, _ = _station_data(n_samples=n_samples, dim=2)

    def dyn_cb(q_curr, dq_curr, ddq_curr):
        friction = 0.05 * (dq_curr > 1e-16) - 0.04 * (dq_curr < -1e-16)
        return np.ascontiguousarray(ddq_curr + friction + 0.01 * q_curr, dtype=np.float64)

    robot = copp.Robot(2, inverse_dynamics=dyn_cb)
    instance = robot.track(robot.config(), (q, dq, ddq), s)
    limits = copp.LimitSet(robot)
    limits.add_kinematic(robot.config(), _kinematic_limits([2.0, 2.0], [-2.0, -2.0], jerk=False))
    limits.add_dynamic(copp.TorqueLimits(torque=([50.0, 50.0], [-50.0, -50.0])))
    constraints = instance.generate_constraints(limits)
    problem = copp.solver.copp2_socp.Problem(
        (instance, constraints),
        [
            copp.objective.Time(1.0),
            copp.objective.ThermalEnergy(0.01, np.ones(2, dtype=np.float64)),
        ],
        idx_s_interval=(0, n_samples - 1),
        a_boundary=(0.0, 0.0),
    )

    stop_flag = threading.Event()
    errors = []
    loose = np.full((1, 1), 1.0e6, dtype=np.float64)

    def mutator():
        try:
            while not stop_flag.is_set():
                # A change is refused while a solver reads the rows.
                try:
                    constraints.add_constraint_1st(loose, 0)
                except RuntimeError as exc:
                    if "in use by a solver" not in str(exc):
                        raise
                # The limit set and the instance are never locked by a solve.
                limits.copy().add_dynamic(copp.TorqueLimits())
                _ = robot.has_inverse_dynamics
                _ = instance.len
                _ = constraints.len
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    worker = threading.Thread(target=mutator, daemon=True)
    worker.start()
    try:
        for _ in range(8):
            a = copp.solver.copp2_socp.solve(problem)
            assert a.shape == (n_samples,)
            assert np.all(np.isfinite(a))
    finally:
        stop_flag.set()
        worker.join(timeout=5.0)

    assert not worker.is_alive()
    assert not errors


def test_non_finite_inputs_eagerly_raise_value_error():
    robot = copp.Robot(2)
    path = copp.Path.from_waypoints(np.array([[0.0, 0.0], [0.5, 0.4], [1.0, 0.0]]), order=5)
    instance = robot.track(robot.config(), path, [0.0, 0.5])
    constraints = copp.Constraints()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            robot.track(robot.config(), path, [0.0, bad])
        with pytest.raises(ValueError):
            instance.eval(robot.config(), [bad])
        with pytest.raises(ValueError):
            constraints.append_s(bad)
        with pytest.raises(ValueError):
            copp.Path.from_waypoints(np.array([[0.0, 0.0], [bad, 1.0]], dtype=np.float64))
    assert len(instance) == 2


def test_path_regularity_tol_and_duplicate_waypoint_rejection():
    robot = copp.Robot(2)
    # One row per joint and one column per station.
    q = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    dq = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    ddq = np.zeros((2, 3))
    s = [0.0, 0.5, 1.0]
    instance = robot.track(robot.config(), (q, dq, ddq), s)

    # The tolerance is set when the path is tracked.
    assert abs(instance.path_regularity_tol - 0.2) < 1e-12
    with pytest.raises(AttributeError):
        instance.path_regularity_tol = 0.25
    relaxed = robot.track(robot.config(), (q, dq, ddq), s, path_regularity_tol=0.25)
    assert abs(relaxed.path_regularity_tol - 0.25) < 1e-12
    unchecked = robot.track(robot.config(), (q, dq, ddq), s, path_regularity_tol=float("inf"))
    assert unchecked.path_regularity_tol == float("inf")
    with pytest.raises(copp.CoppError):
        robot.track(robot.config(), (q, dq, ddq), s, path_regularity_tol=-1.0)

    with pytest.raises(copp.CoppError):
        copp.Path.from_waypoints(
            np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.5]], dtype=np.float64)
        )

    with pytest.raises(copp.CoppError):
        instance.check_path_regularity(0, idx_s_final=2, order=2, tol=0.1)
    instance.check_path_regularity(0, idx_s_final=2, order=2, tol=float("inf"))
    # Without a tolerance, the check uses the one of the instance.
    with pytest.raises(copp.CoppError):
        instance.check_path_regularity()
    unchecked.check_path_regularity()
    with pytest.raises(ValueError):
        instance.check_path_regularity(2, idx_s_final=1)


def test_constraints_len_and_bool():
    independent = copp.Constraints()
    assert len(independent) == 0
    assert bool(independent) is False
    assert independent.is_empty is True

    independent.append_s([0.0, 0.5, 1.0])
    assert len(independent) == 3
    assert bool(independent) is True
    assert independent.is_empty is False

    independent.clear()
    assert len(independent) == 0
    assert bool(independent) is False

    s, q, dq, ddq, _ = _station_data(n_samples=2)
    robot = copp.Robot(2)
    instance = robot.track(robot.config(), (q, dq, ddq), s)
    assert len(instance) == 2
    assert bool(instance) is True
    constraints = instance.generate_constraints(copp.LimitSet(robot))
    assert len(constraints) == 2
    constraints.pop_front_n(2)
    assert len(constraints) == 0
    assert bool(constraints) is False
    assert constraints.is_empty is True
    assert constraints.idx_s_range == (2, 2)


def test_python_inverse_dynamics_none_and_wrong_shape_raise_value_error():
    s, q, dq, ddq, _ = _station_data(n_samples=2, dim=2)
    torque = copp.TorqueLimits(torque=copp.SignedBound.symmetric(2.0))

    def rows(inverse_dynamics):
        robot = copp.Robot(2, inverse_dynamics=inverse_dynamics)
        instance = robot.track(robot.config(), (q, dq, ddq), s)
        return instance.generate_constraints(_torque_limits(robot, torque))

    with pytest.raises(ValueError, match="returned None"):
        rows(lambda _q, _dq, _ddq: None)
    with pytest.raises(ValueError, match=r"one-dimensional.*\(2, 1\)"):
        rows(lambda _q, _dq, _ddq: np.zeros((2, 1), dtype=np.float64))
    with pytest.raises(ValueError, match="returned 3 values; expected 2"):
        rows(lambda _q, _dq, _ddq: np.zeros(3, dtype=np.float64))


def test_constraints_reentrant_access_raises_clear_busy_message():
    s, q, dq, ddq, _ = _station_data(n_samples=2, dim=2)
    holder = {}
    seen = []

    def reentrant(_q, _dq, ddq_curr):
        # The instance never changes, so a callback may always read it.
        seen.append(holder["instance"].len)
        if "constraints" in holder:
            _ = holder["constraints"].len
        return np.ascontiguousarray(ddq_curr, dtype=np.float64)

    robot = copp.Robot(2, inverse_dynamics=reentrant)
    instance = robot.track(robot.config(), (q, dq, ddq), s)
    holder["instance"] = instance
    torque = _torque_limits(robot, copp.TorqueLimits(torque=copp.SignedBound.symmetric(2.0)))
    constraints = instance.generate_constraints(copp.LimitSet(robot))
    holder["constraints"] = constraints
    with pytest.raises(RuntimeError, match="the Constraints object is busy"):
        constraints.add_limits(torque, instance)
    assert seen == [2]

    # The failed call left the constraints usable and unchanged: no torque row
    # is there to violate.
    holder.pop("constraints")
    fast = np.array([0.0, 100.0])
    assert len(constraints) == 2
    assert np.all(np.isinf(constraints.amax_values()))
    assert not constraints.exceed_topp2(fast)[1] > 0.0
    constraints.add_limits(torque, instance)
    assert len(seen) > 1
    assert constraints.exceed_topp2(fast)[1] > 0.0


def test_array_conversions_reject_complex_scalars_and_preserve_interrupts():
    constraints = copp.Constraints(capacity=4)
    for bad in (
        np.array([0.0 + 1.0j, 1.0 + 2.0j]),
        np.array([np.complex128(1.0 + 2.0j)], dtype=object),
        np.array([1.0 + 2.0j], dtype=object),
    ):
        with pytest.raises(ValueError, match="complex"):
            constraints.append_s(bad)
    with pytest.raises(ValueError, match="complex"):
        copp.Path.from_waypoints(np.array([[0.0, 0.0], [np.complex128(1.0 + 2.0j), 1.0]], dtype=object))
    with pytest.raises(ValueError, match="0-D scalar"):
        constraints.append_s(0.5)
    assert len(constraints) == 0

    class InterruptArray:
        def __array__(self, *args, **kwargs):
            raise KeyboardInterrupt("interrupted")

    with pytest.raises(KeyboardInterrupt):
        constraints.append_s(InterruptArray())
    with pytest.raises(KeyboardInterrupt):
        copp.KinematicLimits(component_velocity=(InterruptArray(), -1.0))

    s, q, dq, ddq, _ = _station_data(n_samples=3, dim=1)
    limits = copp.TorqueLimits(torque=([5.0], [-5.0]))
    robot_complex = copp.Robot(1, inverse_dynamics=lambda _q, _dq, _ddq: np.array([1.0 + 2.0j]))
    instance = robot_complex.track(robot_complex.config(), (q, dq, ddq), s)
    with pytest.raises(ValueError, match="complex"):
        instance.generate_constraints(_torque_limits(robot_complex, limits))
    robot_scalar = copp.Robot(1, inverse_dynamics=lambda _q, _dq, _ddq: 5.0)
    instance = robot_scalar.track(robot_scalar.config(), (q, dq, ddq), s)
    with pytest.raises(ValueError, match=r"one-dimensional.*\(\)"):
        instance.generate_constraints(_torque_limits(robot_scalar, limits))


def test_non_finite_torque_is_an_error():
    s, q, dq, ddq, _ = _station_data(n_samples=3, dim=1)
    for bad in (float("nan"), float("inf")):
        robot = copp.Robot(1, inverse_dynamics=lambda _q, _dq, _ddq, value=bad: np.array([value]))
        instance = robot.track(robot.config(), (q, dq, ddq), s)
        limits = _torque_limits(robot, copp.TorqueLimits(torque=([5.0], [-5.0])))
        with pytest.raises(copp.CoppError, match="non-finite"):
            instance.generate_constraints(limits)


def test_a_callback_may_change_the_options_of_the_running_solve():
    # The dynamics run while the problem is built; during the solve the
    # callbacks are the handlers of the ``logging`` module.
    s, q, dq, ddq, _ = _station_data(n_samples=3, dim=1)
    options = copp.solver.copp2_socp.Options(verbosity="summary")
    changes = []

    def dynamics(_q, _dq, ddq_curr):
        options.verbosity = "summary"
        return ddq_curr

    class ChangeOptions(logging.Handler):
        def emit(self, record):
            try:
                options.verbosity = "silent"
            except Exception as error:  # reported as unraisable, so keep it
                changes.append(error)
            else:
                changes.append(None)

    robot = copp.Robot(1, inverse_dynamics=dynamics)
    instance = robot.track(robot.config(), (q, dq, ddq), s)
    limits = copp.LimitSet(robot).add_kinematic(
        robot.config(), _kinematic_limits([5.0], [-5.0], jerk=False)
    )
    problem = copp.solver.copp2_socp.Problem(
        (instance, instance.generate_constraints(limits)),
        [copp.objective.Time(1.0), copp.objective.ThermalEnergy(0.1, [1.0])],
        (0, 2),
    )
    logger = logging.getLogger("copp_py")
    handler = ChangeOptions(level=1)
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(1)
    logger.propagate = False
    copp.set_verbosity_output(copp.VerbosityOutput.LOG)
    try:
        assert len(copp.solver.copp2_socp.solve(problem, options)) == 3
    finally:
        copp.set_verbosity_output(copp.VerbosityOutput.PRINTLN)
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate
    assert changes and all(error is None for error in changes), changes
    assert options.verbosity == copp.Verbosity.SILENT
