from __future__ import annotations

from .. import _native

# The docstring is written in the extension module, with its Chinese translation.
__doc__ = _native._doc_solver_reach_set2.__doc__

Problem = _native.Topp2Problem
Options = _native.ReachSet2Options
ReachSet = _native.ReachSet2


def backward(problem: Problem, options: Options | None = None) -> ReachSet:
    return _native.reach_set2_backward(problem, options)


def bidirectional(problem: Problem, options: Options | None = None) -> ReachSet:
    return _native.reach_set2_bidirectional(problem, options)


# One text for both names: the function has the documentation of the native
# function that it calls.
backward.__doc__ = _native.reach_set2_backward.__doc__
bidirectional.__doc__ = _native.reach_set2_bidirectional.__doc__


__all__ = ["Problem", "Options", "ReachSet", "backward", "bidirectional"]
