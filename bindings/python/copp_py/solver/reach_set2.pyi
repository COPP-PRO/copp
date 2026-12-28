"""TOPP2 reachable-set construction."""

from .._native import (
    ReachSet2 as ReachSet,
    ReachSet2Options as Options,
    Topp2Problem as Problem,
)

def backward(problem: Problem, options: Options | None = None) -> ReachSet:
    """Compute backward-only TOPP2 reachable intervals.

    The backward pass enforces the end value in ``problem.a_boundary`` and
    checks the start value for basic feasibility, but it does not clip the
    intervals with a forward pass.

    Parameters
    ----------
    problem : Topp2Problem
        The problem, usually built on a path instance.
    options : ReachSet2Options | None, default=None
        Reachable-set options; ``None`` uses the defaults.

    Returns
    -------
    ReachSet2
        The reachable intervals ``a_min`` and ``a_max``.

    Raises
    ------
    CoppError
        If the problem or the options are invalid for the current rows, or the
        reachable set cannot be built.
    """
    ...

def bidirectional(problem: Problem, options: Options | None = None) -> ReachSet:
    """Compute bidirectional TOPP2 reachable intervals.

    The backward pass is followed by a forward pass that clips its intervals,
    so both boundary values in ``problem.a_boundary`` hold.

    Parameters
    ----------
    problem : Topp2Problem
        The problem, usually built on a path instance.
    options : ReachSet2Options | None, default=None
        Reachable-set options; ``None`` uses the defaults.

    Returns
    -------
    ReachSet2
        The reachable intervals ``a_min`` and ``a_max``.

    Raises
    ------
    CoppError
        If the problem or the options are invalid for the current rows, or the
        reachable set cannot be built.
    """
    ...

__all__: list[str]
