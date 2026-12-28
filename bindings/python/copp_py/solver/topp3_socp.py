from __future__ import annotations

from .. import _native

# The docstring is written in the extension module, with its Chinese translation.
__doc__ = _native._doc_solver_topp3_socp.__doc__

Problem = _native.Topp3Problem
Options = _native.ClarabelOptions
Profile = _native.Profile3rd
Result = _native.Copp3ClarabelResult


def solve(problem: Problem, options: Options | None = None) -> Profile:
    return _native.topp3_socp(problem, options)


def solve_expert(problem: Problem, options: Options | None = None) -> Result:
    return _native.topp3_socp_expert(problem, options)


# One text for both names: the function has the documentation of the native
# function that it calls.
solve.__doc__ = _native.topp3_socp.__doc__
solve_expert.__doc__ = _native.topp3_socp_expert.__doc__


__all__ = [
    "Options",
    "Problem",
    "Profile",
    "Result",
    "solve",
    "solve_expert",
]
