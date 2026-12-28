"""COPP2 SOCP solver backed by Clarabel."""

import numpy as np
from numpy.typing import NDArray

from .._native import (
    ClarabelOptions as Options,
    Copp2Problem as Problem,
    Copp2SocpResult as Result,
)

def solve(problem: Problem, options: Options | None = None) -> NDArray[np.float64]:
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

def solve_expert(problem: Problem, options: Options | None = None) -> Result:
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

__all__: list[str]
