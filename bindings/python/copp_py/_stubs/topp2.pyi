from __future__ import annotations

from typing import Any, Callable, ClassVar, Literal, Protocol, TypedDict, overload

import numpy as np
from numpy.typing import NDArray

from .core import Verbosity, VerbosityLike
from .constraints import ProblemInputLike

class ReachSet2Options:
    """Options for TOPP2 reachable-set based solvers.

    Defaults:
    ``lp_feas_tol=1e-8``, ``a_cmp_abs_tol=1e-8``, ``a_cmp_rel_tol=1e-8``, and
    ``verbosity=Verbosity.SILENT``. One options object can serve TOPP2-RA and
    the reachable-set functions of ``copp_py.solver.reach_set2``.
    """

    lp_feas_tol: float
    """Return the LP feasibility tolerance."""

    a_cmp_abs_tol: float
    """Return the absolute comparison tolerance for ``a`` bounds."""

    a_cmp_rel_tol: float
    """Return the relative comparison tolerance for ``a`` bounds."""

    @property
    def verbosity(self) -> Verbosity:
        """Return the diagnostic verbosity level."""
        ...

    @verbosity.setter
    def verbosity(self, value: VerbosityLike) -> None:
        ...

    def __init__(
        self,
        *,
        lp_feas_tol: float = 1.0e-8,
        a_cmp_abs_tol: float = 1.0e-8,
        a_cmp_rel_tol: float = 1.0e-8,
        verbosity: VerbosityLike = Verbosity.SILENT,
    ) -> None:
        ...


class ReachSet2:
    """Reachable intervals of the stations of a TOPP2/COPP2 problem.

    For each station ``k`` of the problem interval, the reachable states are
    ``a_min[k] <= a[k] <= a_max[k]`` with ``a = (ds/dt)^2``. The result owns
    its data: ``a_min`` and ``a_max`` return copies, so changing them does
    not change the result.
    """

    @property
    def a_max(self) -> NDArray[np.float64]:
        """Return the upper reachable bound for each station.

        A fresh NumPy array is returned on each access. Mutating it does not
        modify this result object or any Rust-side solver state.
        """
        ...

    @property
    def a_min(self) -> NDArray[np.float64]:
        """Return the lower reachable bound for each station.

        A fresh NumPy array is returned on each access. Mutating it does not
        modify this result object or any Rust-side solver state.
        """
        ...

    @property
    def len(self) -> int:
        """Return the number of stations covered by this reachable set."""
        ...

    def __len__(self) -> int:
        ...

    def __bool__(self) -> bool:
        ...


class Topp2Problem:
    """Python descriptor for a TOPP2 problem.

    The descriptor keeps a reference to ``input`` and builds a validated
    problem on its current rows for each solver call, without copying them.

    Parameters
    ----------
    input : Constraints | tuple[PathInstance, Constraints]
        The constraint rows, alone or as the pair ``(instance, constraints)``
        with the path instance whose stations they describe. With the pair,
        the problem also checks that the path is regular enough to be
        time-parameterized. The instance must cover the stations of the
        problem, with equal station ids at equal path parameters.
    idx_s_interval : tuple[int, int]
        Station ids ``(idx_s_start, idx_s_final)`` of the first and the last
        station of the problem, both included.
    a_boundary : tuple[float, float], default=(0.0, 0.0)
        Values of ``a = (ds/dt)^2`` at the first and the last station.
    path_regularity_tol : float | None, default=None
        Tolerance of the path regularity check: finite and non-negative, or
        ``inf`` to skip the check. ``None`` uses the tolerance of the path
        instance. Without a path instance there is no check.

    Raises
    ------
    TypeError
        If ``input`` is neither a ``Constraints`` object nor a
        ``(PathInstance, Constraints)`` tuple.
    CoppError
        If the interval or the boundary values are invalid for the current
        rows, the path instance does not match the constraints, or the path
        is not regular.

    Examples
    --------
    Plan a path from rest to rest::

        instance = robot.track(robot.config(), path, s)
        constraints = instance.generate_constraints(limits)
        problem = copp.solver.topp2_ra.Problem(
            (instance, constraints),
            idx_s_interval=(0, len(instance) - 1),
            a_boundary=(0.0, 0.0),
        )
        a = copp.solver.topp2_ra.solve(problem)
    """

    @property
    def input(self) -> ProblemInputLike:
        """The ``Constraints`` object or the ``(PathInstance, Constraints)`` tuple
        that this problem reads, as given at construction."""
        ...

    @property
    def path_regularity_tol(self) -> float | None:
        """Tolerance of the path regularity check given at construction, or
        ``None`` when the problem uses the tolerance of the path instance."""
        ...

    @property
    def idx_s_interval(self) -> tuple[int, int]:
        """Closed station-id interval ``(idx_s_start, idx_s_final)``."""
        ...

    @property
    def a_boundary(self) -> tuple[float, float]:
        """Boundary values ``(a_start, a_final)``."""
        ...

    @property
    def s_len(self) -> int:
        """Number of stations in the closed interval."""
        ...

    def __init__(
        self,
        input: ProblemInputLike,
        idx_s_interval: tuple[int, int],
        a_boundary: tuple[float, float] = (0.0, 0.0),
        *,
        path_regularity_tol: float | None = None,
    ) -> None:
        ...

    def validate(self) -> None:
        """Validate the descriptor against the current rows."""
        ...


def reach_set2_backward(
    problem: Topp2Problem,
    options: ReachSet2Options | None = None,
) -> ReachSet2:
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


def reach_set2_bidirectional(
    problem: Topp2Problem,
    options: ReachSet2Options | None = None,
) -> ReachSet2:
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


def topp2_ra(
    problem: Topp2Problem,
    options: ReachSet2Options | None = None,
) -> NDArray[np.float64]:
    """Solve a TOPP2 problem with reachability analysis.

    Parameters
    ----------
    problem : Topp2Problem
        The problem, usually built on a path instance.
    options : ReachSet2Options | None, default=None
        Reachable-set options; ``None`` uses the defaults.

    Returns
    -------
    numpy.ndarray[numpy.float64]
        Node profile ``a = (ds/dt)^2`` with one value per station of the
        problem.

    Raises
    ------
    CoppError
        If the problem or the options are invalid for the current rows, or no
        profile reaches the end of the problem.
    """
    ...
