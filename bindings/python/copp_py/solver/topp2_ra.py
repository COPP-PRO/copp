from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .. import _native

# The docstring is written in the extension module, with its Chinese translation.
__doc__ = _native._doc_solver_topp2_ra.__doc__

Problem = _native.Topp2Problem
Options = _native.ReachSet2Options
ReachSet = _native.ReachSet2


def solve(problem: Problem, options: Options | None = None) -> NDArray[np.float64]:
    return _native.topp2_ra(problem, options)


# One text for both names: the function has the documentation of the native
# function that it calls.
solve.__doc__ = _native.topp2_ra.__doc__


__all__ = ["Problem", "Options", "ReachSet", "solve"]
