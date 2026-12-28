"""TOPP2 reachability-analysis solver."""

import numpy as np
from numpy.typing import NDArray

from .._native import (
    ReachSet2 as ReachSet,
    ReachSet2Options as Options,
    Topp2Problem as Problem,
)

def solve(problem: Problem, options: Options | None = None) -> NDArray[np.float64]:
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

__all__: list[str]
