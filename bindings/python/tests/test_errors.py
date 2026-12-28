"""Typed exceptions: every solver outcome has its own subclass of ``CoppError``."""

import numpy as np
import pytest

import copp_py as copp


def _line_problem_input(n_samples=21, dim=2, with_limits=True):
    s = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    path = copp.Path.from_line_segment(np.zeros(dim), np.arange(1.0, dim + 1.0))
    robot = copp.Robot(dim)
    instance = robot.track(robot.config(), path, s)
    limits = copp.LimitSet(robot)
    if with_limits:
        upper = np.ones(dim, dtype=np.float64)
        limits.add_kinematic(
            robot.config(),
            copp.KinematicLimits(
                component_velocity=(upper, -upper),
                component_acceleration=(upper, -upper),
            ),
        )
    return s, (instance, instance.generate_constraints(limits))


def test_solver_exceptions_are_copp_errors():
    for name in ("InfeasibleError", "UnboundedError", "SolverError"):
        error = getattr(copp, name)
        assert error is getattr(copp.core, name)
        assert issubclass(error, copp.CoppError)
        assert error is not copp.CoppError
        assert error.__doc__
    assert not issubclass(copp.InfeasibleError, copp.SolverError)
    assert not issubclass(copp.UnboundedError, copp.InfeasibleError)


def test_infeasible_boundary_raises_infeasible_error():
    s, problem_input = _line_problem_input()
    # The speed limit allows at most a = 0.25 at the first station.
    problem = copp.solver.topp2_ra.Problem(
        problem_input, idx_s_interval=(0, s.size - 1), a_boundary=(100.0, 0.0)
    )

    with pytest.raises(copp.InfeasibleError, match="infeasib"):
        copp.solver.topp2_ra.solve(problem)
    # The subclass is still caught as the base class.
    with pytest.raises(copp.CoppError):
        copp.solver.topp2_ra.solve(problem)


def test_missing_limits_raise_unbounded_error():
    s, problem_input = _line_problem_input(with_limits=False)
    problem = copp.solver.topp2_ra.Problem(problem_input, idx_s_interval=(0, s.size - 1))

    with pytest.raises(copp.UnboundedError, match="unbounded"):
        copp.solver.topp2_ra.solve(problem)


def test_rejected_clarabel_status_raises_solver_error():
    s, problem_input = _line_problem_input()
    problem = copp.solver.copp2_socp.Problem(
        problem_input, copp.objective.Time(1.0), idx_s_interval=(0, s.size - 1)
    )
    options = copp.solver.copp2_socp.Options(
        clarabel_settings=copp.clarabel.Settings(max_iter=1)
    )

    with pytest.raises(copp.SolverError, match="MaxIterations"):
        copp.solver.copp2_socp.solve(problem, options)


def test_clarabel_reports_an_infeasible_problem_as_solver_error():
    s, problem_input = _line_problem_input()
    problem = copp.solver.copp2_socp.Problem(
        problem_input,
        copp.objective.Time(1.0),
        idx_s_interval=(0, s.size - 1),
        a_boundary=(100.0, 0.0),
    )

    with pytest.raises(copp.SolverError, match="PrimalInfeasible") as excinfo:
        copp.solver.copp2_socp.solve(problem)
    assert not isinstance(excinfo.value, copp.InfeasibleError)


def test_invalid_input_stays_a_plain_copp_error():
    with pytest.raises(copp.CoppError) as excinfo:
        copp.solver.scp.ScpOptions(max_iterations=0)
    assert type(excinfo.value) is copp.CoppError
