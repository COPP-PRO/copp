from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Callable, ClassVar, Literal, Protocol, TypedDict, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .clarabel import ClarabelOptions, Copp3ClarabelResult
from .constraints import ProblemInputLike
from .core import NumStationaryMaxLike
from .interpolation import Profile3rd
from .objective import Objective, ObjectiveLike
from .robot import TorqueCoefficients

class Copp3Problem:
    """Python descriptor for a COPP3 problem.

    The descriptor keeps a reference to ``input``, objective descriptors, and
    owned copies of the profiles. Construction builds and linearizes the problem
    once to check it. The rows are only read, and each solver call linearizes
    again. Torque objectives (``ThermalEnergy``, ``TotalVariationTorque``) need
    torque coefficients: those of a path instance, whose robot provides the
    inverse dynamics, or the ones given as ``torque_coefficients``.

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
    a_linearization : ArrayLike
        Reference profile of ``a = (ds/dt)^2``, one value per station, around
        which the third-order constraints are linearized, such as a TOPP2
        profile. Its length sets the last station of the problem,
        ``idx_s_start + len(a_linearization) - 1``.
    idx_s_start : int, default=0
        Station id of the first station of the problem.
    a_boundary : tuple[float, float], default=(0.0, 0.0)
        Values of ``a`` at the first and the last station.
    b_boundary : tuple[float, float], default=(0.0, 0.0)
        Values of ``b = d2s/dt2`` at the first and the last station.
    num_stationary_max : int | tuple[int, int], default=1
        Number of station intervals next to an end at rest, ``a = b = 0``,
        that are modeled with constant ``d3s/dt3``; an end in motion has none.
        One integer applies to both ends, a pair is ``(start, final)``. The
        default is recommended.
    a_linearization_floor : float, default=1e-10
        Positive lower limit of the denominators when linearizing near
        ``a = 0``.
    b_linearization : ArrayLike | None, default=None
        The ``b`` of the solved third-order profile whose ``a`` is
        ``a_linearization``, with the same length. Each third-order row is
        then anchored adaptively at ``(a_linearization, b_linearization)``.
        This is recommended when ``a`` spans a wide range, and above all when
        it comes close to zero; on profiles well away from zero, direct
        linearization is cheaper and gives nearly the same result. The ``b``
        of a TOPP2 profile is discretized differently and must not be used.
        ``None`` or an empty array keeps direct linearization.
    amax_substitute : ArrayLike | None, default=None
        First-order upper bounds that replace those of the rows, one value per
        station: ``a[k] <= amax_substitute[k]`` at station ``idx_s_start + k``.
        A common choice is a TOPP2-RA profile, which tightens the linearized
        third-order rows. The rows do not change, and
        ``Constraints.exceed_topp3`` keeps checking their own bounds. A value
        must not be ``NaN`` or negative.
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
        If ``objectives`` holds anything that is not an objective, a profile
        does not convert to a one-dimensional float64 array, or
        ``num_stationary_max`` is neither an integer nor a pair.
    CoppError
        If the problem is invalid for the current rows or cannot be
        linearized, including a torque objective with neither torque
        coefficients nor a path instance whose robot has inverse dynamics,
        the torque coefficients do not cover the
        stations of the problem, the path instance does not match the
        constraints, or the path is not regular.

    Examples
    --------
    The objectives are given as for COPP2. Linearize around a TOPP2 profile
    ``a_seed``, which also tightens the first-order bounds::

        objectives = [
            copp.objective.Time(1.0),
            copp.objective.ThermalEnergy(0.1, np.ones(instance.dim)),
        ]
        problem = copp.solver.copp3_socp.Problem(
            (instance, constraints),
            objectives,
            a_seed,
            amax_substitute=a_seed,
        )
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
    def a_linearization(self) -> NDArray[np.float64]:
        """Copy of the reference profile used to linearize the third-order
        constraints."""
        ...

    @property
    def idx_s_start(self) -> int:
        """Station id of the first station of the problem."""
        ...

    @property
    def idx_s_final(self) -> int:
        """Station id of the last station,
        ``idx_s_start + len(a_linearization) - 1``."""
        ...

    @property
    def a_boundary(self) -> tuple[float, float]:
        """Boundary values ``(a_start, a_final)``."""
        ...

    @property
    def b_boundary(self) -> tuple[float, float]:
        """Boundary values ``(b_start, b_final)``."""
        ...

    @property
    def num_stationary_max(self) -> tuple[int, int]:
        """Upper bounds on the stationary intervals as ``(start, final)``."""
        ...

    @property
    def a_linearization_floor(self) -> float:
        """Lower limit of the denominators of the third-order linearization."""
        ...

    @property
    def b_linearization(self) -> NDArray[np.float64] | None:
        """Copy of the ``b`` profile of the adaptive linearization, or ``None``."""
        ...

    @property
    def amax_substitute(self) -> NDArray[np.float64] | None:
        """Copy of the substitute first-order upper bounds, or ``None``."""
        ...

    @property
    def s_len(self) -> int:
        """Number of stations of the problem."""
        ...

    def __init__(
        self,
        input: ProblemInputLike,
        objectives: ObjectiveLike | Iterable[ObjectiveLike],
        a_linearization: ArrayLike,
        *,
        idx_s_start: int = 0,
        a_boundary: tuple[float, float] = (0.0, 0.0),
        b_boundary: tuple[float, float] = (0.0, 0.0),
        num_stationary_max: NumStationaryMaxLike = 1,
        a_linearization_floor: float = 1.0e-10,
        b_linearization: ArrayLike | None = None,
        amax_substitute: ArrayLike | None = None,
        path_regularity_tol: float | None = None,
        torque_coefficients: TorqueCoefficients | None = None,
    ) -> None:
        ...

    def validate(self) -> None:
        """Rebuild and linearize this COPP3 problem to check it; nothing is stored."""
        ...


def copp3_socp(
    problem: Copp3Problem,
    options: ClarabelOptions | None = None,
) -> Profile3rd:
    """Solve a COPP3 problem with the Clarabel SOCP backend.

    The result is the accepted profile. To inspect the raw Clarabel result,
    use ``solve_expert``.

    Parameters
    ----------
    problem : Copp3Problem
        The problem, usually built on a path instance with a list of
        objectives and a reference profile ``a_linearization``.
    options : ClarabelOptions | None, default=None
        Clarabel options; ``None`` uses the defaults.

    Returns
    -------
    Profile3rd
        The third-order profile ``(a, b)``.

    Raises
    ------
    CoppError
        If the problem or the options are invalid for the current rows, the
        solver setup fails, or the solver ends with a status that ``options``
        does not accept.
    """
    ...


def copp3_socp_expert(
    problem: Copp3Problem,
    options: ClarabelOptions | None = None,
) -> Copp3ClarabelResult:
    """Solve a COPP3 problem with Clarabel and return its diagnostics.

    Unlike ``solve``, ``solve_expert`` does not raise when the solver ends
    with a status that ``options`` does not accept: inspect
    ``result.solver_status``, and the profile is ``None``. Errors such as an
    invalid problem or a failed solver setup still raise ``CoppError``.
    ``objective_value`` is the weighted objective of the accepted profile,
    and ``objective_terms`` the unweighted value of each objective.

    Parameters
    ----------
    problem : Copp3Problem
        The problem.
    options : ClarabelOptions | None, default=None
        Clarabel options; ``None`` uses the defaults.

    Returns
    -------
    Copp3ClarabelResult
        The accepted profile or ``None``, the objective values, and the raw
        Clarabel status, vectors, and residuals.
    """
    ...

