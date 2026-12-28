"""Public namespace smoke tests for the Python package facade."""

import copp_py as copp


def test_public_modules_are_exported() -> None:
    """The package facade follows the Rust-like module layout."""
    for name in (
        "clarabel",
        "constraints",
        "core",
        "interpolation",
        "objective",
        "path",
        "robot",
        "solver",
    ):
        assert hasattr(copp, name)
        assert name in copp.__all__


def test_top_level_keeps_core_convenience_aliases() -> None:
    """Only common modeling types are re-exported at package root."""
    assert copp.Path is copp.path.Path
    assert copp.Robot is copp.robot.Robot
    assert copp.Space is copp.robot.Space
    assert copp.LimitSet is copp.robot.LimitSet
    assert copp.PathInstance is copp.robot.PathInstance
    assert copp.KinematicLimits is copp.robot.KinematicLimits
    assert copp.TorqueLimits is copp.robot.TorqueLimits
    assert copp.TorqueCoefficients is copp.robot.TorqueCoefficients
    assert copp.SignedBound is copp.robot.SignedBound
    assert copp.Bound is copp.robot.Bound
    assert copp.Constraints is copp.constraints.Constraints
    assert copp.Profile3rd is copp.interpolation.Profile3rd
    assert copp.SplineConfig is copp.path.SplineConfig
    assert copp.SmoothingConfig is copp.path.SmoothingConfig
    assert copp.SmoothingReport is copp.path.SmoothingReport
    assert copp.CoppError is copp.core.CoppError
    assert copp.PathError is copp.core.PathError
    assert copp.ConstraintError is copp.core.ConstraintError
    assert copp.InfeasibleError is copp.core.InfeasibleError
    assert copp.UnboundedError is copp.core.UnboundedError
    assert copp.SolverError is copp.core.SolverError
    assert copp.VerbosityOutput is copp.core.VerbosityOutput
    assert copp.set_verbosity_output is copp.core.set_verbosity_output
    assert copp.verbosity_output is copp.core.verbosity_output
    assert copp.set_verbosity_log_file is copp.core.set_verbosity_log_file
    assert copp.verbosity_log_file is copp.core.verbosity_log_file


def test_every_exported_name_exists() -> None:
    """Each module lists only names that it defines."""
    modules = [copp, copp.clarabel, copp.constraints, copp.core, copp.interpolation]
    modules += [copp.objective, copp.path, copp.robot, copp.solver]
    modules += [getattr(copp.solver, name) for name in copp.solver.__all__]
    for module in modules:
        assert len(set(module.__all__)) == len(module.__all__), module.__name__
        for name in module.__all__:
            assert hasattr(module, name), f"{module.__name__}.{name}"


def test_solver_modules_are_exported() -> None:
    """Solver algorithms live under copp.solver, one module per algorithm."""
    for name in (
        "reach_set2",
        "topp2_ra",
        "copp2_socp",
        "topp3_lp",
        "topp3_socp",
        "copp3_socp",
        "scp",
    ):
        assert hasattr(copp.solver, name)
        assert name in copp.solver.__all__


def test_solver_module_aliases_native_types() -> None:
    """Algorithm modules expose local Problem/Options/Result names."""
    assert copp.solver.topp2_ra.Problem is copp.solver.reach_set2.Problem
    assert copp.solver.topp2_ra.Options is copp.solver.reach_set2.Options
    assert copp.solver.copp2_socp.Options is copp.clarabel.Options
    assert copp.solver.topp3_lp.Problem is copp.solver.topp3_socp.Problem
    assert copp.solver.topp3_socp.Options is copp.clarabel.Options
    assert copp.solver.copp3_socp.Options is copp.clarabel.Options
    assert copp.solver.scp.ScpOptions is copp._native.ScpOptions


def test_old_solver_shortcuts_are_not_exported() -> None:
    """Root-level solver shortcuts were removed before API stabilization."""
    for name in (
        "topp2_ra",
        "copp2_socp",
        "topp3_lp",
        "topp3_socp",
        "copp3_socp",
        "Topp2Problem",
        "Copp2Problem",
        "Topp3Problem",
        "Copp3Problem",
    ):
        assert not hasattr(copp, name)
