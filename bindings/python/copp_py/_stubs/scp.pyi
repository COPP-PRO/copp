from __future__ import annotations

from typing import ClassVar

from .interpolation import Profile3rd


class ScpOptions:
    """Settings of sequential convex programming (SCP), the outer iteration that
    the methods of ``ScpSolver`` run.

    A run solves the third-order problem up to ``max_iterations`` times. The
    first solve linearizes the third-order constraints around the initial
    reference profile; every later solve linearizes around the profile of the
    solve before it. The count includes the first solve and leaves out the
    TOPP2-RA solve that creates a missing reference. It does not depend on the
    iteration settings of the third-order solver.

    The run compares the objective values ``old`` and ``new`` of two
    consecutive solves. They are a hit when
    ``abs(new - old) <= objective_rel_tol * max(abs(old), abs(new))``; a miss
    sets the number of hits back to zero. The run stops after
    ``max_iterations`` solves or after ``consecutive_hits`` hits in a row.
    Neither proves that the profile is optimal. Each method of ``ScpSolver``
    says which objective it compares.

    Parameters
    ----------
    max_iterations : int, default=1
        Largest number of third-order solves, at least one. The default does a
        single solve.
    objective_rel_tol : float | None, default=1e-4
        Relative tolerance of the objective change, finite and non-negative.
        ``0.0`` asks for equal objective values. ``None`` turns this stopping
        rule off, and the run does ``max_iterations`` solves.
    consecutive_hits : int, default=1
        Number of hits in a row that stops the run, at least one. It has no
        effect when ``objective_rel_tol`` is ``None``.
    amax_substitute : bool, default=False
        If ``True``, every third-order solve of the run reads the initial
        reference as the first-order upper bounds on the stations of the
        solver, in place of the bounds of the constraint rows. The initial
        reference is the reference of the solver when the run starts: the
        given ``a_ref``, the TOPP2-RA profile when none was given, or the
        profile of an earlier solve with ``update_reference=True``. It
        replaces the bounds and is not combined with them, so a given
        ``a_ref`` must be suitable as an upper bound: otherwise it may loosen
        speed limits or exclude wanted states. Later solves change only the
        linearization. The constraint rows do not change, so other solves on
        them still see their original bounds.

    Raises
    ------
    CoppError
        If ``max_iterations`` or ``consecutive_hits`` is zero, or
        ``objective_rel_tol`` is negative or not finite.
    """

    def __init__(
        self,
        *,
        max_iterations: int = 1,
        objective_rel_tol: float | None = 1.0e-4,
        consecutive_hits: int = 1,
        amax_substitute: bool = False,
    ) -> None:
        ...

    @property
    def max_iterations(self) -> int:
        """Largest number of third-order solves, including the first one."""
        ...

    @max_iterations.setter
    def max_iterations(self, value: int) -> None:
        ...

    @property
    def objective_rel_tol(self) -> float | None:
        """Relative tolerance of the objective change, or ``None`` when this
        stopping rule is off."""
        ...

    @objective_rel_tol.setter
    def objective_rel_tol(self, value: float | None) -> None:
        ...

    @property
    def consecutive_hits(self) -> int:
        """Number of hits in a row that stops the run."""
        ...

    @consecutive_hits.setter
    def consecutive_hits(self, value: int) -> None:
        ...

    @property
    def amax_substitute(self) -> bool:
        """Whether the initial reference replaces the first-order upper bounds
        during the run."""
        ...

    @amax_substitute.setter
    def amax_substitute(self, value: bool) -> None:
        ...


class ScpStopReason:
    """Why a successful solve of ``ScpSolver`` stopped. Neither reason proves
    that the profile is optimal."""

    ITERATION_LIMIT: ClassVar[ScpStopReason]
    """The run did ``max_iterations`` third-order solves."""

    OBJECTIVE_TOLERANCE: ClassVar[ScpStopReason]
    """The objective change stayed within ``objective_rel_tol`` for
    ``consecutive_hits`` solves in a row."""


class ScpResult:
    """Result of a solve of ``ScpSolver``: the profile of the last third-order
    solve, and how the run ended.

    A solve that fails raises its exception, and no earlier profile is
    returned.
    """

    @property
    def profile(self) -> Profile3rd:
        """The profile of the last third-order solve, as a ``Profile3rd``."""
        ...

    @property
    def iterations(self) -> int:
        """Number of third-order solves of the run, without the TOPP2-RA solve
        that creates a missing reference."""
        ...

    @property
    def stop_reason(self) -> ScpStopReason:
        """The rule that stopped the run, a ``ScpStopReason``."""
        ...
