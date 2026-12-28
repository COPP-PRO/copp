from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .. import _native

# The docstring is written in the extension module, with its Chinese translation.
__doc__ = _native._doc_solver_copp2_socp.__doc__

Problem = _native.Copp2Problem
Options = _native.ClarabelOptions
Result = _native.Copp2SocpResult


def solve(problem: Problem, options: Options | None = None) -> NDArray[np.float64]:
    return _native.copp2_socp(problem, options)


def solve_expert(problem: Problem, options: Options | None = None) -> Result:
    return _native.copp2_socp_expert(problem, options)


# One text for both names: the function has the documentation of the native
# function that it calls.
solve.__doc__ = _native.copp2_socp.__doc__
solve_expert.__doc__ = _native.copp2_socp_expert.__doc__


__all__ = ["Problem", "Options", "Result", "solve", "solve_expert"]
