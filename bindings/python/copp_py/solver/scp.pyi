"""A third-order solver for a whole station interval that keeps its reference
profile and its last result between solves.

``ScpSolver`` is the recommended way to solve a third-order problem. It runs
sequential convex programming (SCP) on the same rows with the solver that
each method names, so that one solve can continue from another. The module
also exports the settings ``ScpOptions`` and the result ``ScpResult`` of
these runs, with its ``ScpStopReason``.
"""

from .._native import (
    ScpOptions as ScpOptions,
    ScpResult as ScpResult,
    ScpSolver as ScpSolver,
    ScpStopReason as ScpStopReason,
)

__all__: list[str]
