from __future__ import annotations

from .. import _native

# The docstring is written in the extension module, with its Chinese translation.
__doc__ = _native._doc_solver_scp.__doc__

ScpSolver = _native.ScpSolver
ScpOptions = _native.ScpOptions
ScpResult = _native.ScpResult
ScpStopReason = _native.ScpStopReason

__all__ = ["ScpOptions", "ScpResult", "ScpSolver", "ScpStopReason"]
