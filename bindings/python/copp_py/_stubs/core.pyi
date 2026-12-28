from __future__ import annotations

import os
from typing import Any, Callable, ClassVar, Literal, Protocol, TypedDict, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray


__version__: str


class CoppError(Exception):
    """Base exception for errors reported by the COPP core.

    Python wrapper argument errors, such as invalid dtype or mutually exclusive
    keyword arguments, use standard Python exceptions like ``ValueError``. This
    exception is reserved for errors returned by the underlying COPP library.
    """
    ...


class ConstraintError(CoppError):
    """Exception for errors reported by the constraint storage and query APIs of
    the COPP core.

    This is a subclass of ``CoppError``.
    """
    ...


class PathError(CoppError):
    """Exception for errors reported by the path construction and evaluation APIs
    of the COPP core.

    This is a subclass of ``CoppError``.
    """
    ...


class InfeasibleError(CoppError):
    """Exception raised when a solver reports that the problem is infeasible.

    The limits, the boundary values, and the path admit no motion together. A
    solver of the Clarabel backend reports an infeasible problem as a
    ``SolverError`` that names the Clarabel status. This is a subclass of
    ``CoppError``.
    """
    ...


class UnboundedError(CoppError):
    """Exception raised when a solver reports that the problem is unbounded.

    The motion has no upper limit at some station, for example because no limit
    bounds the speed there. A solver of the Clarabel backend reports an unbounded
    problem as a ``SolverError`` that names the Clarabel status. This is a
    subclass of ``CoppError``.
    """
    ...


class SolverError(CoppError):
    """Exception raised when a solver fails at run time.

    The Clarabel backend reported an error, or ended with a status that the
    options do not accept: for example an iteration limit, or a status that
    reports an infeasible or unbounded problem. A solver that cannot finish for
    another reason raises it too. The message names the solver and the cause.
    This is a subclass of ``CoppError``.
    """
    ...


class OutOfRangeMode:
    """Behavior when evaluating a path parameter outside ``[s_min, s_max]``."""

    ERROR: ClassVar[OutOfRangeMode]
    """Raise ``CoppError`` when a query value is outside ``[s_min, s_max]``."""

    CLAMP: ClassVar[OutOfRangeMode]
    """Clamp out-of-range query values into ``[s_min, s_max]``."""


class Parametrization:
    """Waypoint parameter assignment policy for spline construction."""

    UNIFORM: ClassVar[Parametrization]
    """Assign waypoints uniformly over the configured path-parameter range."""


class MatrixLayout:
    """Matrix layout contract used by Python path inputs and outputs."""

    SAMPLE_MAJOR: ClassVar[MatrixLayout]
    """Rows are samples or waypoints and columns are path dimensions."""

    DIM_MAJOR: ClassVar[MatrixLayout]
    """Rows are path dimensions and columns are samples or waypoints."""


class Verbosity:
    """Verbosity level used by Rust solver diagnostics."""

    SILENT: ClassVar[Verbosity]
    """Disable solver diagnostic logging."""

    SUMMARY: ClassVar[Verbosity]
    """Emit start/end and summary-level solver messages."""

    DEBUG: ClassVar[Verbosity]
    """Emit detailed solver messages."""

    TRACE: ClassVar[Verbosity]
    """Emit very detailed per-step solver messages."""


class VerbosityOutput:
    """Where solver messages go.

    ``set_verbosity_output`` and ``set_verbosity_log_file`` choose the output
    for the whole process; ``verbosity_output`` returns the current choice.
    """

    PRINTLN: ClassVar[VerbosityOutput]
    """Print to the standard output of the process. This is the default."""

    LOG: ClassVar[VerbosityOutput]
    """Send to the Python logger named ``copp_py``."""

    FILE: ClassVar[VerbosityOutput]
    """Append to the log file chosen with ``set_verbosity_log_file``."""



class ClarabelDirectSolveMethod:
    """Direct linear-solver method forwarded to Clarabel."""

    AUTO: ClassVar[ClarabelDirectSolveMethod]
    """Let Clarabel choose the direct solver."""

    QDLDL: ClassVar[ClarabelDirectSolveMethod]
    """Use Clarabel's QDLDL backend."""

    FAER: ClassVar[ClarabelDirectSolveMethod]
    """Use the optional FAER sparse backend when available."""

    MKL: ClassVar[ClarabelDirectSolveMethod]
    """Use the optional MKL Pardiso backend when available."""

    PANUA: ClassVar[ClarabelDirectSolveMethod]
    """Use the optional Panua Pardiso backend when available."""


class ClarabelSolverStatus:
    """Clarabel solver status returned by the expert APIs of the Clarabel solvers."""

    UNSOLVED: ClassVar[ClarabelSolverStatus]
    SOLVED: ClassVar[ClarabelSolverStatus]
    PRIMAL_INFEASIBLE: ClassVar[ClarabelSolverStatus]
    DUAL_INFEASIBLE: ClassVar[ClarabelSolverStatus]
    ALMOST_SOLVED: ClassVar[ClarabelSolverStatus]
    ALMOST_PRIMAL_INFEASIBLE: ClassVar[ClarabelSolverStatus]
    ALMOST_DUAL_INFEASIBLE: ClassVar[ClarabelSolverStatus]
    MAX_ITERATIONS: ClassVar[ClarabelSolverStatus]
    MAX_TIME: ClassVar[ClarabelSolverStatus]
    NUMERICAL_ERROR: ClassVar[ClarabelSolverStatus]
    INSUFFICIENT_PROGRESS: ClassVar[ClarabelSolverStatus]
    CALLBACK_TERMINATED: ClassVar[ClarabelSolverStatus]


OutOfRangeModeLike = OutOfRangeMode | Literal["error", "clamp"]
ParametrizationLike = Parametrization | Literal["uniform"]
MatrixLayoutLike = MatrixLayout | Literal["sample_major", "dim_major"]
VerbosityLike = Verbosity | Literal["silent", "summary", "debug", "trace"]
VerbosityOutputLike = VerbosityOutput | Literal["println", "log", "file"]
ClarabelDirectSolveMethodLike = ClarabelDirectSolveMethod | Literal[
    "auto", "qdldl", "faer", "mkl", "panua"
]
NumStationaryMaxLike = int | tuple[int, int]

def version() -> str:
    """Return the copp-py package version.

    Returns
    -------
    str
        The version compiled into the native extension.
    """
    ...


def set_verbosity_output(output: VerbosityOutputLike) -> None:
    """Choose where solver messages go.

    The choice holds for the whole process and for every solver. A solver
    writes messages only when its options ask for them through ``verbosity``.

    Parameters
    ----------
    output : VerbosityOutput | str
        ``VerbosityOutput.PRINTLN`` (``"println"``) prints to the standard
        output of the process; this is the default. ``VerbosityOutput.LOG``
        (``"log"``) sends the messages to the Python logger named
        ``copp_py``. To write to a file, call ``set_verbosity_log_file``.

    Raises
    ------
    ValueError
        If ``output`` is not one of these values, or is
        ``VerbosityOutput.FILE``.

    Notes
    -----
    ``VerbosityOutput.PRINTLN`` writes to the output stream of the operating
    system process, not to ``sys.stdout``. A Jupyter notebook, or a test
    runner that captures ``sys.stdout``, does not show these messages; use
    ``VerbosityOutput.LOG`` there.

    With ``VerbosityOutput.LOG``, messages of ``Verbosity.SUMMARY`` have the
    level ``logging.INFO``, messages of ``Verbosity.DEBUG`` the level
    ``logging.DEBUG``, and messages of ``Verbosity.TRACE`` the numeric level
    5. Set up the logger with the ``logging`` module as usual. An exception
    raised by a logging handler does not stop the solver; Python reports it
    as an unraisable exception.

    Examples
    --------
    >>> import logging
    >>> import copp_py as copp
    >>> logging.basicConfig(level=logging.INFO)
    >>> copp.set_verbosity_output(copp.VerbosityOutput.LOG)
    >>> copp.verbosity_output()
    VerbosityOutput.LOG
    """
    ...


def verbosity_output() -> VerbosityOutput:
    """Return where solver messages go.

    Returns
    -------
    VerbosityOutput
        The current output. For ``VerbosityOutput.FILE``,
        ``verbosity_log_file`` returns the path of the file.
    """
    ...


def set_verbosity_log_file(path: str | os.PathLike[str]) -> None:
    """Send solver messages to a log file.

    Opens the file for appending, creates its parent folders when they are
    missing, and switches the output to ``VerbosityOutput.FILE``. Every
    message becomes one line that starts with the local time and the level
    ``INFO``, ``DEBUG``, or ``TRACE``.

    Parameters
    ----------
    path : str | os.PathLike
        Path of the log file.

    Raises
    ------
    CoppError
        If a folder cannot be created or the file cannot be opened.
    """
    ...


def verbosity_log_file() -> str | None:
    """Return the path of the log file that receives solver messages.

    Returns
    -------
    str | None
        The path given to ``set_verbosity_log_file``, or ``None`` when the
        output is not ``VerbosityOutput.FILE``.
    """
    ...

