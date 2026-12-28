from __future__ import annotations

from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import MatrixLayout, MatrixLayoutLike
from .interpolation import Profile3rd
from .robot import LimitSet, PathInstance

ProblemInputLike = Constraints | tuple[PathInstance, Constraints]
"""The input of a problem: a ``Constraints`` object alone, or a
``(PathInstance, Constraints)`` pair of a path and its constraint rows."""


class Constraints:
    """Constraint rows on stations of the path parameter: the inequalities that
    solver problems read.

    ``PathInstance.generate_constraints`` creates the rows of one path from a
    ``LimitSet``, and ``add_limits`` adds rows to existing constraints: on new
    stations after the last one, as online planning does, or on stations that
    are there already. Rows can also be written by hand with ``append_s`` and
    the ``add_constraint_*`` methods, alone or on top of rows that come from
    limits.

    Pass the object as the ``input`` of a problem, alone or as the pair
    ``(instance, constraints)`` with the path instance whose stations it
    describes. Alone, the problem skips the path regularity check, and COPP
    objectives that use torque need the pair or the ``torque_coefficients``
    of the problem.

    Stations have ids. The first station has the id ``idx_s_start``, which
    grows as stations are dropped from the front, and ``idx_s_end`` is one
    past the last. Matrices of the ``add_constraint_*`` methods default to
    ``MatrixLayout.SAMPLE_MAJOR``: rows are stations and columns are
    constraint rows.

    Parameters
    ----------
    capacity : int | None, default=None
        Number of stations to allocate up front; ``None`` allocates 1000.
        The buffer grows as needed.

    Raises
    ------
    ValueError
        If ``capacity`` is zero or too large to allocate.
    """

    def __init__(self, capacity: int | None = None) -> None:
        ...

    @property
    def len(self) -> int:
        """Number of stations."""
        ...

    @property
    def is_empty(self) -> bool:
        """Whether the buffer has no station."""
        ...

    @property
    def idx_s_start(self) -> int:
        """Station id of the first station."""
        ...

    @property
    def idx_s_end(self) -> int:
        """Station id one past the last station, which is the id that the next
        station gets."""
        ...

    @property
    def idx_s_range(self) -> tuple[int, int]:
        """Station-id range ``(idx_s_start, idx_s_end)``, half-open."""
        ...

    def __len__(self) -> int:
        ...

    def __bool__(self) -> bool:
        ...

    def add_limits(self, limits: LimitSet, path: PathInstance) -> Constraints:
        """Add the rows of ``limits`` on the stations of ``path``.

        The station ids of ``path`` choose between two uses:

        - They start right after the last station: the stations are added,
          with their rows. Online planning grows one ``Constraints`` object in
          this way, batch by batch, and each batch brings its own limits.
          Number a batch with the ``idx_s_start`` argument of ``Robot.track``
          and ``idx_s_end``; new constraints start at station id 0.
        - They name stations that exist, at the same path parameters: these
          stations get more rows, and the stricter limit holds. Use a short
          path instance to limit only a part of a path.

        Parameters
        ----------
        limits : LimitSet
            The limits, of the robot of ``path``.
        path : PathInstance
            The path instance whose stations get the rows.

        Returns
        -------
        Constraints
            This object, so that calls can be chained.

        Raises
        ------
        RuntimeError
            If a solver or another call uses the constraints.
        CoppError
            If the station ids of ``path`` do neither, a path parameter of an
            existing station differs, the parameters of new stations do not
            increase from the last one, ``limits`` belongs to another robot, a
            piecewise bound does not cover the stations, a per-station bound
            does not have one column per station of ``path``, a bound function
            gives ``NaN`` or a value with the wrong sign, a jerk limit meets a
            path without third derivatives, a torque limit meets a robot
            without inverse dynamics, or the dynamics fail. The constraints are
            then unchanged. An exception raised by the inverse
            dynamics, a bound function, or a path evaluator is raised
            unchanged.
        """
        ...

    def append_s(self, s: ArrayLike) -> None:
        """Append strictly increasing station parameters.

        ``s`` may be any one-dimensional ArrayLike value convertible to
        float64. If the buffer already has stations, ``s[0]`` must be greater
        than the last one.

        Raises
        ------
        ValueError
            If ``s`` is not a one-dimensional float64 array or is not finite.
        ConstraintError
            If ``s`` is not strictly increasing after the stored stations.
        """
        ...

    def s_values(
        self,
        idx_s_from: int | None = None,
        idx_s_to: int | None = None,
    ) -> NDArray[np.float64]:
        """Return the station parameters ``s`` over ``[idx_s_from, idx_s_to)``.

        The interval defaults to every station.
        """
        ...

    def amax_values(
        self,
        idx_s_from: int | None = None,
        idx_s_to: int | None = None,
    ) -> NDArray[np.float64]:
        """Return the first-order upper bounds ``a <= amax`` over
        ``[idx_s_from, idx_s_to)``.

        ``a = (ds/dt)^2``; the interval defaults to every station.
        """
        ...

    def s_value(self, idx_s: int) -> float:
        """Return the parameter ``s`` of the station with the id ``idx_s``.

        Raises
        ------
        ConstraintError
            If the station is not in the buffer.
        """
        ...

    def amax_value(self, idx_s: int) -> float:
        """Return the first-order upper bound ``amax`` of the station with the id
        ``idx_s``.

        Raises
        ------
        ConstraintError
            If the station is not in the buffer.
        """
        ...

    def clear(self, *, keep_idx_s: bool = False) -> None:
        """Remove every station and row.

        With ``keep_idx_s=True`` the next station gets the id that the first
        station had, ``idx_s_start``; otherwise ids restart at ``0``.
        """
        ...

    def pop_front_n(self, n_cols: int) -> None:
        """Remove ``n_cols`` stations from the front.

        The other stations keep their ids.
        """
        ...

    def pop_back_n(self, n_cols: int) -> None:
        """Remove ``n_cols`` stations from the back."""
        ...

    def pop_front_until(self, idx_s_cut: int) -> None:
        """Remove front stations until the kept stations start at ``idx_s_cut``."""
        ...

    def pop_back_until(self, idx_s_cut: int) -> None:
        """Remove back stations until the kept stations end before ``idx_s_cut``."""
        ...

    def add_constraint_1st(
        self,
        amax: ArrayLike,
        idx_s: int,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> None:
        """Add or tighten first-order rows ``a <= amax``.

        ``amax`` holds the bounds of the stations starting at the id
        ``idx_s``; with ``SAMPLE_MAJOR`` layout each matrix row is a station
        and each column a constraint row. Each station keeps the smallest bound.
        """
        ...

    def add_constraint_2nd(
        self,
        acc_a: ArrayLike,
        acc_b: ArrayLike,
        acc_max: ArrayLike,
        idx_s: int,
        *,
        is_negative: bool = False,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> None:
        """Add second-order rows ``acc_a * a + acc_b * b <= acc_max``.

        ``a = (ds/dt)^2`` and ``b = d2s/dt2``. Each matrix holds the rows of the
        stations starting at the id ``idx_s``; with ``SAMPLE_MAJOR`` layout
        each matrix row is a station and each column a constraint row.

        ``is_negative=True`` flips the sign of every matrix, ``acc_max``
        included, so the rows read ``acc_a * a + acc_b * b >= acc_max``. Pass
        the lower values as ``acc_max`` to get the lower side of a two-sided
        bound from the same matrices.
        """
        ...

    def add_constraint_3rd(
        self,
        jerk_a: ArrayLike,
        jerk_b: ArrayLike,
        jerk_c: ArrayLike,
        jerk_d: ArrayLike,
        jerk_max: ArrayLike,
        idx_s: int,
        *,
        is_negative: bool = False,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> None:
        """Add third-order rows
        ``sqrt(a) * (jerk_a * a + jerk_b * b + jerk_c * c + jerk_d) <= jerk_max``.

        Each matrix holds the rows of the stations starting at the id
        ``idx_s``; with ``SAMPLE_MAJOR`` layout each matrix row is a station
        and each column a constraint row.

        ``is_negative=True`` flips the sign of every matrix, ``jerk_max``
        included, so the rows read
        ``sqrt(a) * (jerk_a * a + jerk_b * b + jerk_c * c + jerk_d) >= jerk_max``.
        """
        ...

    def exceed_topp2(
        self,
        a: ArrayLike,
        *,
        idx_s_start: int = 0,
    ) -> tuple[float, float]:
        """Evaluate maximum TOPP2 constraint violations of an ``a`` profile.

        The path acceleration of each interval is reconstructed by the TOPP2
        relation ``b[k] = (a[k+1] - a[k]) / (2 * ds[k])``, and the second-order
        rows of both endpoint stations are checked against that interval's
        ``b``.

        Parameters
        ----------
        a : ArrayLike
            One-dimensional node profile ``a = (ds/dt)^2`` convertible to
            float64, sampled on the stations starting at ``idx_s_start``.
        idx_s_start : int, default=0
            Station id of ``a[0]``.

        Returns
        -------
        tuple[float, float]
            ``(exceed_1st, exceed_2nd)``. Each value is ``<= 0`` when the
            profile is feasible and positive when violated. The first-order
            term covers ``0 <= a[k] <= amax[k]``. Both values are NaN if the
            station range is unavailable or ``b`` cannot be reconstructed,
            i.e. fewer than two stations are given, the station grid is not
            strictly increasing, or ``a`` contains non-finite values. A solver
            meets active limits only within its tolerance, so compare the
            values of a solved profile with a small positive tolerance rather
            than with zero.

        Raises
        ------
        ValueError
            If ``a`` cannot be converted to a one-dimensional float64 array.
        """
        ...

    @overload
    def exceed_topp3(
        self,
        a: Profile3rd,
        *,
        idx_s_start: int = 0,
    ) -> tuple[float, float, float]:
        """Evaluate maximum TOPP3 constraint violations of an ``(a, b)`` profile.

        The third-order term uses the original nonlinear ``sqrt(a)`` form, not
        the linearized rows, so it audits the profile that is actually
        delivered. Run it after post-processing such as
        ``Profile3rd.force_positive_a``. The third-order term skips the two
        stationary boundary blocks described by ``num_stationary``.

        Parameters
        ----------
        a : ArrayLike | Profile3rd
            One-dimensional node profile ``a = (ds/dt)^2`` convertible to
            float64, or a ``Profile3rd`` supplying ``a``, ``b``, and
            ``num_stationary`` together.
        b : ArrayLike | None, default=None
            Node profile ``b = d2s/dt2`` with the same length as ``a``.
            Required unless ``a`` is a ``Profile3rd``.
        num_stationary : tuple[int, int] | None, default=None
            Stationary boundary interval counts ``(start, end)``. ``None``
            means ``(0, 0)`` for array input. Must be omitted when ``a`` is a
            ``Profile3rd``, whose own counts are used.
        idx_s_start : int, default=0
            Station id of ``a[0]``.

        Returns
        -------
        tuple[float, float, float]
            ``(exceed_1st, exceed_2nd, exceed_3rd)``. Each value is ``<= 0``
            when the profile is feasible and positive when violated. All values
            are NaN if fewer than two stations are given, the station range is
            unavailable, the station grid is not strictly increasing, ``a``
            and ``b`` disagree in length, or ``a`` or ``b`` contains non-finite
            values. A solver meets active limits only within its tolerance, so
            compare the values of a solved profile with a small positive
            tolerance rather than with zero.

        Raises
        ------
        ValueError
            If an array cannot be converted to a one-dimensional float64 array,
            if ``b`` is missing for array input, or if ``b`` or
            ``num_stationary`` is combined with a ``Profile3rd``.
        """
        ...

    @overload
    def exceed_topp3(
        self,
        a: ArrayLike,
        b: ArrayLike,
        *,
        num_stationary: tuple[int, int] | None = None,
        idx_s_start: int = 0,
    ) -> tuple[float, float, float]:
        ...
