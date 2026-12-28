from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Callable, ClassVar, Literal, Protocol, TypedDict, overload

import numpy as np
from numpy.typing import NDArray

from .clarabel import ClarabelOptions, Copp2SocpResult
from .core import Verbosity, VerbosityLike
from .constraints import ProblemInputLike
from .objective import Objective, ObjectiveLike
from .robot import TorqueCoefficients

class Copp2Problem:
    """Python descriptor for a COPP2 problem.

    The descriptor keeps a reference to ``input`` and owned objective data,
    then rebuilds a validated problem on the current rows for each solver call.
    Torque objectives (``ThermalEnergy``, ``TotalVariationTorque``) need torque
    coefficients: those of a path instance, whose robot provides the inverse
    dynamics, or the ones given as ``torque_coefficients``.

    Parameters
    ----------
    input : Constraints | tuple[PathInstance, Constraints]
        The constraint rows, alone or as the pair ``(instance, constraints)``
        with the path instance whose stations they describe. With the pair,
        the problem also checks that the path is regular enough to be
        time-parameterized, and torque objectives take the torque
        coefficients from the instance. The instance must cover the stations
        of the problem, with equal station ids at equal path parameters.
    objectives : object | dict | Iterable
        One objective or an iterable of objectives; the problem minimizes
        their weighted sum. Each is a ``Time``, ``Linear``,
        ``ThermalEnergy``, or ``TotalVariationTorque`` from
        ``copp.objective``, or a dict such as
        ``{"kind": "time", "weight": 1.0}``. In a dict, ``kind`` is
        ``"time"``, ``"linear"``, ``"thermal_energy"``, or
        ``"total_variation_torque"``, and the other keys are the arguments of
        the class.
    idx_s_interval : tuple[int, int]
        Station ids ``(idx_s_start, idx_s_final)`` of the first and the last
        station of the problem, both included. The problem needs at least
        three stations.
    a_boundary : tuple[float, float], default=(0.0, 0.0)
        Values of ``a = (ds/dt)^2`` at the first and the last station.
    path_regularity_tol : float | None, default=None
        Tolerance of the path regularity check: finite and non-negative, or
        ``inf`` to skip the check. ``None`` uses the tolerance of the path
        instance. Without a path instance there is no check.
    torque_coefficients : TorqueCoefficients | None, default=None
        Torque coefficients that torque objectives use instead of the ones
        computed from the robot dynamics. They must cover the stations of the
        problem. Give them when ``input`` is a ``Constraints`` object alone
        and an objective uses torque; ``PathInstance.torque_coefficients``
        returns them for one path instance.

    Raises
    ------
    TypeError
        If ``input`` is neither a ``Constraints`` object nor a
        ``(PathInstance, Constraints)`` tuple.
    ValueError
        If ``objectives`` holds anything that is not an objective.
    CoppError
        If the interval, boundary values, or objectives are invalid for the
        current rows, including a torque objective with neither torque
        coefficients nor a path instance whose robot has inverse dynamics,
        the torque coefficients do not
        cover the stations of the problem, the path instance does not match
        the constraints, or the path is not regular.

    Examples
    --------
    Minimize the time together with a small share of thermal energy::

        objectives = [
            copp.objective.Time(1.0),
            copp.objective.ThermalEnergy(0.1, normalize),
        ]
        problem = copp.solver.copp2_socp.Problem(
            (instance, constraints),
            objectives,
            idx_s_interval=(0, len(instance) - 1),
        )

    Objective dicts use these formats::

        {"kind": "time", "weight": 1.0}
        {"kind": "thermal_energy", "weight": 0.1, "normalize": normalize}
        {"kind": "linear", "weight": 1.0, "alpha": alpha, "beta": beta}
        {"kind": "total_variation_torque", "weight": 1.0, "normalize": normalize}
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
    def objective_count(self) -> int:
        """Number of objectives."""
        ...

    @property
    def objectives(self) -> tuple[Objective, ...]:
        """The objectives as a tuple of new objects from ``copp.objective``, in
        the order given at construction."""
        ...

    @property
    def torque_coefficients(self) -> TorqueCoefficients | None:
        """Torque coefficients given at construction for the torque objectives,
        or ``None``."""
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
        objectives: ObjectiveLike | Iterable[ObjectiveLike],
        idx_s_interval: tuple[int, int],
        a_boundary: tuple[float, float] = (0.0, 0.0),
        *,
        path_regularity_tol: float | None = None,
        torque_coefficients: TorqueCoefficients | None = None,
    ) -> None:
        ...

    def validate(self) -> None:
        """Validate the descriptor against the current rows and objectives."""
        ...


def copp2_socp(
    problem: Copp2Problem,
    options: ClarabelOptions | None = None,
) -> NDArray[np.float64]:
    """Solve a COPP2 problem with the Clarabel SOCP backend.

    This solver supports ``TotalVariationTorque`` objectives. To inspect the
    raw Clarabel result, use ``solve_expert``.

    Parameters
    ----------
    problem : Copp2Problem
        The problem, usually built on a path instance with a list of
        objectives.
    options : ClarabelOptions | None, default=None
        Clarabel options; ``None`` uses the defaults.

    Returns
    -------
    numpy.ndarray[numpy.float64]
        Node profile ``a = (ds/dt)^2`` with one value per station of the
        problem.

    Raises
    ------
    CoppError
        If the problem or the options are invalid for the current rows, the
        solver setup fails, or the solver ends with a status that ``options``
        does not accept.
    """
    ...


def copp2_socp_expert(
    problem: Copp2Problem,
    options: ClarabelOptions | None = None,
) -> Copp2SocpResult:
    """Solve a COPP2 problem with Clarabel and return its diagnostics.

    Unlike ``solve``, ``solve_expert`` does not raise when the solver ends
    with a status that ``options`` does not accept: inspect
    ``result.solver_status``, and the profile is ``None``. Errors such as an
    invalid problem or a failed solver setup still raise ``CoppError``.

    Parameters
    ----------
    problem : Copp2Problem
        The problem, usually built on a path instance with a list of
        objectives.
    options : ClarabelOptions | None, default=None
        Clarabel options; ``None`` uses the defaults.

    Returns
    -------
    Copp2SocpResult
        The accepted profile ``a`` or ``None``, the objective values, and the
        raw Clarabel status, vectors, and residuals.
    """
    ...

