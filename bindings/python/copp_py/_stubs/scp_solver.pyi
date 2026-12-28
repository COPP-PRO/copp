from __future__ import annotations

from collections.abc import Iterable

from numpy.typing import ArrayLike

from .clarabel import ClarabelOptions
from .constraints import ProblemInputLike
from .core import NumStationaryMaxLike
from .interpolation import Profile3rd
from .objective import Objective, ObjectiveLike
from .scp import ScpOptions, ScpResult


class ScpSolver:
    """A third-order solver for a whole station interval that keeps its
    reference profile and its last result between solves.

    This is the recommended way to solve a third-order problem. Each method
    runs sequential convex programming (SCP) with the solver that it names:
    it linearizes the third-order constraints around the reference and solves
    the resulting problem. Each call performs one third-order solve by default
    (``max_iterations=1``). Pass ``options_scp=ScpOptions(max_iterations=5)``
    to allow up to five solves, each around the latest profile.

    Without ``a_ref``, the first solve creates the reference with TOPP2-RA and
    keeps it. A solve with ``update_reference=True`` replaces the reference by
    the ``a`` of its profile, so that the next solve starts from it; otherwise
    the reference stays. Use it to solve the same rows several times, for
    example with different solvers or objectives, or to continue a run.

    Each solve returns its ``ScpResult``: the profile of its last third-order
    solve, the number of third-order solves, and the rule that stopped the
    run; ``result`` returns it again later. To linearize around a reference of
    your own and solve a single step, pass it as ``a_linearization`` to the
    ``Problem`` of a third-order solver module instead.

    **Torque objectives need a path instance whose robot has inverse
    dynamics.** ``ThermalEnergy`` and ``TotalVariationTorque`` read the joint
    torques, so give ``input`` as the pair ``(instance, constraints)``, and
    construct the robot with ``inverse_dynamics``: ``PointMass`` for
    ``tau = ddq``. Each COPP3 solve computes the torque coefficients once from
    these dynamics. Otherwise ``CoppError`` is raised: by the constructor for
    such an objective in ``objectives``, or by a solve that names one. Time and
    linear objectives need no robot.

    The solver keeps a reference to ``input`` and reads its rows at every
    solve: rows changed between solves are used by the next one. One solve
    runs at a time.

    Parameters
    ----------
    input : Constraints | tuple[PathInstance, Constraints]
        The constraint rows, alone or as the pair ``(instance, constraints)``
        with the path instance whose stations they describe. Torque
        objectives need the pair, and inverse dynamics on its robot.
    idx_s_interval : tuple[int, int]
        Station ids ``(idx_s_start, idx_s_final)`` of the first and the last
        station, both included.
    objectives : object | dict | Iterable | None, default=None
        One objective or an iterable of objectives for the COPP3 solves; each
        solve minimizes their weighted sum. Each is a ``Time``, ``Linear``,
        ``ThermalEnergy``, or ``TotalVariationTorque`` from ``copp.objective``,
        or a dict such as ``{"kind": "time", "weight": 1.0}``. ``None`` means
        ``Time(1.0)``. Station-indexed values are local to the interval.
    a_ref : ArrayLike | None, default=None
        Initial reference profile of ``a = (ds/dt)^2``: one finite
        non-negative value per station; zeros are allowed. ``None`` lets the
        first solve create it with TOPP2-RA.
    a_boundary : tuple[float, float], default=(0.0, 0.0)
        Values of ``a`` at the first and the last station.
    b_boundary : tuple[float, float], default=(0.0, 0.0)
        Values of ``b = d2s/dt2`` at the first and the last station.
    num_stationary_max : int | tuple[int, int], default=1
        Number of station intervals next to an end at rest, ``a = b = 0``,
        that are modeled with constant ``d3s/dt3``; an end in motion has none.
        One integer applies to both ends, a pair is ``(start, final)``.
    a_linearization_floor : float, default=1e-10
        Positive lower limit of the denominators when linearizing near
        ``a = 0``.
    path_regularity_tol : float | None, default=None
        Tolerance of the path regularity check: finite and non-negative, or
        ``inf`` to skip the check. ``None`` uses the tolerance of the path
        instance. Without a path instance there is no check.

    Raises
    ------
    TypeError
        If ``input`` is neither a ``Constraints`` object nor a
        ``(PathInstance, Constraints)`` tuple.
    ValueError
        If ``idx_s_interval`` ends before it starts, an objective or
        ``a_ref`` cannot be read, or ``num_stationary_max`` is neither an
        integer nor a pair.
    CoppError
        If the stations are not in the rows, a boundary value or ``a_ref`` is
        invalid, ``a_linearization_floor`` is not positive and finite, an
        objective does not fit the interval, a torque objective meets
        constraints alone or a robot without inverse dynamics, the path
        instance does not match the constraints, or the path is not regular.

    Examples
    --------
    Solve with TOPP3-SOCP, then continue from its profile with COPP3-SOCP::

        solver = copp.solver.scp.ScpSolver(
            (instance, constraints),
            (0, len(instance) - 1),
            objectives=[copp.objective.Time(1.0)],
        )
        fast = solver.topp3_socp(update_reference=True)
        smooth = solver.copp3_socp(
            options_scp=copp.solver.scp.ScpOptions(max_iterations=5)
        )
        profile = smooth.profile
    """

    def __init__(
        self,
        input: ProblemInputLike,
        idx_s_interval: tuple[int, int],
        *,
        objectives: ObjectiveLike | Iterable[ObjectiveLike] | None = None,
        a_ref: ArrayLike | None = None,
        a_boundary: tuple[float, float] = (0.0, 0.0),
        b_boundary: tuple[float, float] = (0.0, 0.0),
        num_stationary_max: NumStationaryMaxLike = 1,
        a_linearization_floor: float = 1e-10,
        path_regularity_tol: float | None = None,
    ) -> None: ...

    def topp3_lp(
        self,
        options: ClarabelOptions | None = None,
        *,
        options_scp: ScpOptions | None = None,
        update_reference: bool = False,
    ) -> ScpResult:
        """Solve with TOPP3-LP and keep the result.

        To decide when to stop, the run compares the LP objective
        ``-sum_k w_k * a_k`` of consecutive solves, not the traversal time; the
        weights ``w_k`` depend only on the stations and on the stationary
        intervals.

        Parameters
        ----------
        options : ClarabelOptions | None, default=None
            Options of every third-order solve; ``None`` uses the defaults.
        options_scp : ScpOptions | None, default=None
            Settings of the outer iteration; ``None`` uses the defaults, a
            single third-order solve.
        update_reference : bool, default=False
            Whether the ``a`` of the profile becomes the reference of the next
            solve.

        Returns
        -------
        ScpResult
            The profile of the last third-order solve of the run, the number of
            third-order solves, and the rule that stopped the run.

        Raises
        ------
        CoppError
            If the rows no longer fit the solver, TOPP2-RA or a third-order
            solve fails, or the solver ends with a status that ``options`` does
            not accept. The solver then keeps its last result, and a reference
            that TOPP2-RA created.
        RuntimeError
            If another call is solving with this solver.
        """

    def topp3_socp(
        self,
        options: ClarabelOptions | None = None,
        *,
        options_scp: ScpOptions | None = None,
        update_reference: bool = False,
    ) -> ScpResult:
        """Minimize time with TOPP3-SOCP and keep the result.

        To decide when to stop, the run compares the discrete time objective
        ``sum_k w_k / sqrt(a_k)`` of consecutive solves, over the stations
        outside the stationary intervals; the weights ``w_k`` depend only on the
        stations.

        Parameters
        ----------
        options : ClarabelOptions | None, default=None
            Options of every third-order solve; ``None`` uses the defaults.
        options_scp : ScpOptions | None, default=None
            Settings of the outer iteration; ``None`` uses the defaults, a
            single third-order solve.
        update_reference : bool, default=False
            Whether the ``a`` of the profile becomes the reference of the next
            solve.

        Returns
        -------
        ScpResult
            The profile of the last third-order solve of the run, the number of
            third-order solves, and the rule that stopped the run.

        Raises
        ------
        CoppError
            If the rows no longer fit the solver, TOPP2-RA or a third-order
            solve fails, or the solver ends with a status that ``options`` does
            not accept. The solver then keeps its last result, and a reference
            that TOPP2-RA created.
        RuntimeError
            If another call is solving with this solver.
        """

    def copp3_socp(
        self,
        options: ClarabelOptions | None = None,
        *,
        options_scp: ScpOptions | None = None,
        update_reference: bool = False,
        objectives: ObjectiveLike | Iterable[ObjectiveLike] | None = None,
    ) -> ScpResult:
        """Solve with COPP3-SOCP and keep the result.

        To decide when to stop, the run evaluates the weighted sum of the
        objectives on the profile of each solve, and compares consecutive
        values.

        Parameters
        ----------
        options : ClarabelOptions | None, default=None
            Options of every third-order solve; ``None`` uses the defaults.
        options_scp : ScpOptions | None, default=None
            Settings of the outer iteration; ``None`` uses the defaults, a
            single third-order solve.
        update_reference : bool, default=False
            Whether the ``a`` of the profile becomes the reference of the next
            solve.
        objectives : object | dict | Iterable | None, default=None
            Objectives of this solve, in the same forms as at construction;
            ``None`` uses the objectives given at construction.

        Returns
        -------
        ScpResult
            The profile of the last third-order solve of the run, the number of
            third-order solves, and the rule that stopped the run.

        Raises
        ------
        ValueError
            If an objective cannot be read.
        CoppError
            If the rows no longer fit the solver, an objective is invalid, a
            torque objective meets constraints alone or a robot without inverse
            dynamics, TOPP2-RA or a third-order solve fails, or the solver ends
            with a status that ``options`` does not accept. The solver then keeps its
            last result, and a reference that TOPP2-RA created. An exception
            raised by the inverse dynamics is raised unchanged.
        RuntimeError
            If another call is solving with this solver.
        """


    @property
    def result(self) -> ScpResult | None:
        """The result of the last successful solve, or ``None`` before one."""

    @property
    def profile(self) -> Profile3rd | None:
        """The profile of the last successful solve, or ``None`` before one; the
        ``profile`` of ``result``."""
        ...

    @property
    def input(self) -> ProblemInputLike:
        """The ``Constraints`` object or the ``(PathInstance, Constraints)`` tuple
        that the solver reads, as given at construction."""
        ...

    @property
    def idx_s_interval(self) -> tuple[int, int]:
        """Closed station-id interval ``(idx_s_start, idx_s_final)``."""
        ...

    @property
    def objectives(self) -> tuple[Objective, ...]:
        """The objectives of the COPP3 solves as a tuple of new objects from
        ``copp.objective``, in the order given at construction."""
        ...

    @property
    def a_boundary(self) -> tuple[float, float]:
        """Boundary values ``(a_start, a_final)``."""
        ...

    @property
    def b_boundary(self) -> tuple[float, float]:
        """Boundary values ``(b_start, b_final)``."""
        ...

    @property
    def num_stationary_max(self) -> tuple[int, int]:
        """Upper bounds on the stationary intervals as ``(start, final)``."""
        ...

    @property
    def a_linearization_floor(self) -> float:
        """Lower limit of the denominators of the third-order linearization."""
        ...

    @property
    def path_regularity_tol(self) -> float | None:
        """Tolerance of the path regularity check given at construction, or
        ``None`` when the solver uses the tolerance of the path instance."""
        ...
