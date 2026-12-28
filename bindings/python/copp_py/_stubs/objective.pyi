from __future__ import annotations

from typing import Any, Callable, ClassVar, Literal, Protocol, TypedDict, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import CoppError

class TimeObjectiveDict(TypedDict):
    """Dictionary form for ``Time`` objectives."""

    kind: Literal["time"]
    weight: float


class LinearObjectiveDict(TypedDict):
    """Dictionary form for ``Linear`` objectives."""

    kind: Literal["linear"]
    weight: float
    alpha: ArrayLike
    beta: ArrayLike


class ThermalEnergyObjectiveDict(TypedDict):
    """Dictionary form for ``ThermalEnergy`` objectives."""

    kind: Literal["thermal_energy", "thermal"]
    weight: float
    normalize: ArrayLike


class TotalVariationTorqueObjectiveDict(TypedDict):
    """Dictionary form for ``TotalVariationTorque`` objectives."""

    kind: Literal["total_variation_torque", "tv_torque"]
    weight: float
    normalize: ArrayLike


ObjectiveDict = (
    TimeObjectiveDict
    | LinearObjectiveDict
    | ThermalEnergyObjectiveDict
    | TotalVariationTorqueObjectiveDict
)


class Time:
    """Time objective ``weight * integral(dt)``, the traversal time.

    Parameters
    ----------
    weight : float
        Weight of the objective in the weighted sum.
    """

    @property
    def weight(self) -> float:
        """Return the objective weight."""
        ...

    def __init__(self, weight: float = 1.0) -> None:
        ...


class Linear:
    """Linear objective over profile variables.

    In COPP2, ``alpha`` is node-based with length ``s_len``, while ``beta`` is
    interval-based with length ``s_len - 1``. In COPP3, both arrays are
    node-based with length ``s_len``. The solver checks the lengths.

    Parameters
    ----------
    weight : float
        Weight of the objective in the weighted sum.
    alpha : ArrayLike
        Coefficients of ``a``.
    beta : ArrayLike
        Coefficients of ``b``.
    """

    @property
    def weight(self) -> float:
        """Return the objective weight."""
        ...

    @property
    def alpha(self) -> NDArray[np.float64]:
        """Return the coefficients of ``a``."""
        ...

    @property
    def beta(self) -> NDArray[np.float64]:
        """Return the coefficients of ``b``."""
        ...

    def __init__(
        self,
        weight: float,
        alpha: ArrayLike,
        beta: ArrayLike,
    ) -> None:
        ...


class ThermalEnergy:
    """Thermal-energy objective of the joint torques.

    The torques come from the inverse dynamics of the robot, so build the
    problem on a path instance whose robot has inverse dynamics, or pass
    ``torque_coefficients``. Each torque is multiplied by its entry of
    ``normalize`` before squaring.

    Parameters
    ----------
    weight : float
        Weight of the objective in the weighted sum.
    normalize : ArrayLike
        Per-axis torque normalization with length ``robot.dim``.
    """

    @property
    def weight(self) -> float:
        """Return the objective weight."""
        ...

    @property
    def normalize(self) -> NDArray[np.float64]:
        """Return the per-axis torque normalization, of length ``robot.dim``."""
        ...

    def __init__(self, weight: float, normalize: ArrayLike) -> None:
        ...


class TotalVariationTorque:
    """Total-variation torque objective.

    The sum over the axes and the stations of the absolute torque change
    between neighboring stations, each multiplied by its entry of
    ``normalize``. COPP2-SOCP and COPP3-SOCP minimize it exactly. Solvers that
    approximate it or do not support it say so in their own documentation.

    Parameters
    ----------
    weight : float
        Weight of the objective in the weighted sum.
    normalize : ArrayLike
        Per-axis torque normalization with length ``robot.dim``.
    """

    @property
    def weight(self) -> float:
        """Return the objective weight."""
        ...

    @property
    def normalize(self) -> NDArray[np.float64]:
        """Return the per-axis torque normalization, of length ``robot.dim``."""
        ...

    def __init__(self, weight: float, normalize: ArrayLike) -> None:
        ...


Objective = Time | Linear | ThermalEnergy | TotalVariationTorque
"""An objective object of ``copp.objective``."""

ObjectiveLike = (
    Time
    | Linear
    | ThermalEnergy
    | TotalVariationTorque
    | ObjectiveDict
)

