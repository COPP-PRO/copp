from __future__ import annotations

from typing import Any, Callable, ClassVar, Literal, Protocol, TypedDict, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import CoppError

class Profile3rd:
    """Node-based third-order TOPP/COPP profile.

    The object stores the node profiles ``a = (ds/dt)^2`` and ``b = dds/dt``
    and the numbers of stationary intervals at both ends. It owns copies of
    the input arrays, so later changes of the NumPy arrays passed in do not
    change it. Third-order interpolation and the TOPP3/COPP3 solvers use it.

    Parameters
    ----------
    a : ArrayLike
        One-dimensional profile ``a = (ds/dt)^2`` convertible to float64.
    b : ArrayLike
        One-dimensional profile ``b = dds/dt`` convertible to float64, with the
        same length as ``a``.
    num_stationary : tuple[int, int], default=(0, 0)
        Numbers of stationary intervals ``(start, end)`` at the two ends.

    Examples
    --------
    >>> import numpy as np
    >>> import copp_py as copp
    >>> profile = copp.Profile3rd(
    ...     np.array([1.0, 1.0, 1.0], dtype=np.float64),
    ...     np.array([0.0, 0.0, 0.0], dtype=np.float64),
    ... )
    >>> profile.num_stationary
    (0, 0)
    """

    def __init__(
        self,
        a: ArrayLike,
        b: ArrayLike,
        num_stationary: tuple[int, int] = (0, 0),
    ) -> None:
        ...

    @property
    def a(self) -> NDArray[np.float64]:
        """Return a copy of the node profile ``a = (ds/dt)^2``."""
        ...

    @property
    def b(self) -> NDArray[np.float64]:
        """Return a copy of the node profile ``b = dds/dt``."""
        ...

    @property
    def num_stationary(self) -> tuple[int, int]:
        """Return stationary boundary interval counts as ``(start, end)``."""
        ...

    @property
    def num_stationary_start(self) -> int:
        """Return the number of stationary intervals at the start boundary."""
        ...

    @property
    def num_stationary_end(self) -> int:
        """Return the number of stationary intervals at the end boundary."""
        ...

    def force_positive_a(self, s: ArrayLike, a_min: float = 1e-12) -> bool:
        """Adjust the stored ``a`` and ``b`` in place before time integration.

        Use this if rounding makes interpolated ``a(s)`` reach or cross zero
        inside a motion interval. Zero parameter speed at a start or end station is valid.
        Recheck the adjusted profile with ``Constraints.exceed_topp3``.

        Parameters
        ----------
        s : ArrayLike
            Strictly increasing station grid with the same length as the
            profile (at least 4 entries).
        a_min : float, default=1e-12
            Nonnegative value used with the interval's endpoint values to
            choose a local repair target for interpolated ``a(s)``.

        Returns
        -------
        bool
            ``True`` if no attempted local repair reported a failure. The first
            and last motion intervals are skipped, so ``s_to_t_topp3`` can still
            raise an error. On ``False``, other intervals may already have been adjusted.

        Raises
        ------
        ValueError
            If ``s`` cannot be converted to a one-dimensional float64 array.
        CoppError
            If the COPP core rejects the grid, the profile, or the stationary
            counts, for example because a value is not finite.
        """
        ...

    @property
    def len(self) -> int:
        """Return the number of station nodes in the profile."""
        ...

    def __len__(self) -> int:
        ...

    def __bool__(self) -> bool:
        ...



def a_to_b_topp2(
    s: ArrayLike,
    a: ArrayLike,
) -> NDArray[np.float64]:
    """Compute the segment acceleration-like profile ``b`` from a TOPP2/COPP2
    node profile ``a``.

    For each segment ``[s[k], s[k + 1]]``, this returns
    ``b[k] = 0.5 * (a[k + 1] - a[k]) / (s[k + 1] - s[k])``. In the TOPP2/COPP2
    convention, ``a`` stores ``ds/dt`` squared at station nodes, while ``b``
    stores ``dds/dt`` on path segments.

    Parameters
    ----------
    s : ArrayLike
        One-dimensional station grid convertible to float64. Must be strictly
        increasing and contain at least two entries.
    a : ArrayLike
        One-dimensional node profile convertible to float64 with
        ``len(a) == len(s)``. Values must be finite.

    Returns
    -------
    numpy.ndarray[numpy.float64]
        Segment profile with length ``len(s) - 1``.

    Raises
    ------
    ValueError
        If an input cannot be converted to a one-dimensional float64 array.
    CoppError
        If the COPP core rejects the grid or profile, for example because
        lengths differ, ``s`` is not strictly increasing, or values are not
        finite.

    Examples
    --------
    >>> import numpy as np
    >>> import copp_py as copp
    >>> s = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    >>> a = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    >>> copp.interpolation.a_to_b_topp2(s, a)
    array([0., 0.])
    """
    ...


def s_to_t_topp2(
    s: ArrayLike,
    a: ArrayLike,
    t0: float = 0.0,
) -> tuple[float, NDArray[np.float64]]:
    """Integrate a TOPP2/COPP2 node profile ``a(s)`` into cumulative arrival times
    ``t(s)``.

    The returned array ``t_s`` satisfies ``t_s[i] == t(s[i])`` and starts from
    ``t_s[0] == t0``. The scalar ``t_final`` is equal to ``t_s[-1]``.

    Parameters
    ----------
    s : ArrayLike
        One-dimensional station grid convertible to float64. Must be strictly
        increasing and contain at least two entries.
    a : ArrayLike
        One-dimensional node profile convertible to float64 with
        ``len(a) == len(s)``. Values must be finite and non-negative. Each interval must have a
        positive finite parameter-speed denominator.
    t0 : float, default=0.0
        Initial time assigned to ``s[0]``.

    Returns
    -------
    tuple[float, numpy.ndarray[numpy.float64]]
        ``(t_final, t_s)`` where ``t_s`` has the same length as ``s``.

    Raises
    ------
    ValueError
        If an input cannot be converted to a one-dimensional float64 array.
    CoppError
        If the COPP core rejects the grid, profile, or time initial condition.

    Notes
    -----
    This routine uses the same deterministic trapezoid-like TOPP2 timing model
    as the Rust API. It does not resample the trajectory; it only computes the
    arrival time at the provided station nodes.
    """
    ...


def t_to_s_topp2(
    s: ArrayLike,
    a: ArrayLike,
    t_s: ArrayLike,
    *,
    t0: float = 0.0,
    dt: float | None = None,
    include_final: bool = True,
    t_sample: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Compatibility wrapper for sampling inverse TOPP2/COPP2 mappings.

    New code should prefer ``t_to_s_topp2_uniform`` or
    ``t_to_s_topp2_samples``, which avoid mutually exclusive keyword modes.

    Exactly one sampling mode must be selected:

    - pass ``dt`` for a uniform time grid starting at ``t0``;
    - pass ``t_sample`` for an explicit strictly increasing nonuniform time
      grid.

    At query times outside the range of ``t_s``, the returned ``s(t)`` is
    ``NaN``.

    Parameters
    ----------
    s : ArrayLike
        One-dimensional station grid convertible to float64. Values must be
        strictly increasing.
    a : ArrayLike
        One-dimensional TOPP2/COPP2 node profile convertible to float64. Must
        have the same length as ``s``.
    t_s : ArrayLike
        One-dimensional arrival-time profile convertible to float64, usually
        returned by ``s_to_t_topp2``. Must have the same length as ``s`` and be
        strictly increasing.
    t0 : float, default=0.0
        Start time for uniform-grid sampling. Ignored when ``t_sample`` is
        provided.
    dt : float | None, default=None
        Positive uniform time step. Mutually exclusive with ``t_sample``.
    include_final : bool, default=True
        When using ``dt``, append ``s[-1]`` if the generated uniform grid does
        not already include the final station.
    t_sample : ArrayLike | None, default=None
        Explicit nonuniform query times. Must be one-dimensional, finite,
        non-empty, and strictly increasing. Mutually exclusive with ``dt``.

    Returns
    -------
    numpy.ndarray[numpy.float64]
        Sampled station values ``s(t)``.

    Raises
    ------
    ValueError
        If inputs cannot be converted to one-dimensional float64 arrays, if
        neither sampling mode is selected, or if both ``dt`` and ``t_sample``
        are provided.
    CoppError
        If the COPP core rejects the grid, profile, arrival times, or sampling
        parameters.

    Examples
    --------
    >>> import numpy as np
    >>> import copp_py as copp
    >>> s = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    >>> a = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    >>> _, t_s = copp.interpolation.s_to_t_topp2(s, a)
    >>> copp.interpolation.t_to_s_topp2_uniform(s, a, t_s, 0.25)
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])
    """
    ...


def t_to_s_topp2_uniform(
    s: ArrayLike,
    a: ArrayLike,
    t_s: ArrayLike,
    dt: float,
    *,
    t0: float = 0.0,
    include_final: bool = True,
) -> NDArray[np.float64]:
    """Sample the inverse TOPP2/COPP2 mapping ``s(t)`` on a uniform time grid.

    The arguments are those of the uniform mode of ``t_to_s_topp2``, but
    ``dt`` is required and there is no ``t_sample``. This explicit entry point
    is preferred over the compatibility wrapper ``t_to_s_topp2`` when the
    query grid is generated from a time step.

    Examples
    --------
    >>> import numpy as np
    >>> import copp_py as copp
    >>> s = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    >>> a = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    >>> _, t_s = copp.interpolation.s_to_t_topp2(s, a)
    >>> copp.interpolation.t_to_s_topp2_uniform(s, a, t_s, 0.25)
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])
    """
    ...


def t_to_s_topp2_samples(
    s: ArrayLike,
    a: ArrayLike,
    t_s: ArrayLike,
    t_sample: ArrayLike,
) -> NDArray[np.float64]:
    """Sample the inverse TOPP2/COPP2 mapping ``s(t)`` at explicit query times.

    ``t_sample`` must be one-dimensional, finite, non-empty, and strictly
    increasing. The other arguments are those of ``t_to_s_topp2``. This
    explicit entry point is preferred over the compatibility wrapper
    ``t_to_s_topp2`` when the caller supplies the query grid.
    """
    ...


def s_to_t_topp3(
    s: ArrayLike,
    profile: Profile3rd,
    t0: float = 0.0,
) -> tuple[float, NDArray[np.float64]]:
    """Integrate a TOPP3/COPP3 profile into cumulative arrival times ``t(s)``.

    The input profile is node-based: both ``profile.a`` and ``profile.b`` must
    have the same length as ``s``. The returned array ``t_s`` satisfies
    ``t_s[i] == t(s[i])`` and starts from ``t_s[0] == t0``. The scalar
    ``t_final`` is equal to ``t_s[-1]``.

    Parameters
    ----------
    s : ArrayLike
        One-dimensional station grid convertible to float64. Values must be
        strictly increasing.
    profile : Profile3rd
        Third-order profile containing node samples of ``a = (ds/dt)^2`` and
        ``b = dds/dt`` plus stationary boundary counts.
    t0 : float, default=0.0
        Initial time assigned to ``s[0]``.

    Returns
    -------
    tuple[float, numpy.ndarray[numpy.float64]]
        ``(t_final, t_s)`` where ``t_s`` has the same length as ``s``.

    Raises
    ------
    ValueError
        If ``s`` cannot be converted to a one-dimensional float64 array.
    CoppError
        If the COPP core rejects the grid, profile, stationary counts, or time
        initial condition.
    """
    ...


def t_to_s_topp3(
    s: ArrayLike,
    profile: Profile3rd,
    t_s: ArrayLike,
    *,
    t0: float = 0.0,
    dt: float | None = None,
    include_final: bool = True,
    t_sample: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Compatibility wrapper for sampling inverse TOPP3/COPP3 mappings.

    New code should prefer ``t_to_s_topp3_uniform`` or
    ``t_to_s_topp3_samples``, which avoid mutually exclusive keyword modes.

    Exactly one sampling mode must be selected:

    - pass ``dt`` for a uniform time grid starting at ``t0``;
    - pass ``t_sample`` for an explicit strictly increasing nonuniform time
      grid.

    At query times outside the range of ``t_s``, the returned ``s(t)`` is
    ``NaN``.

    Parameters
    ----------
    s : ArrayLike
        One-dimensional station grid convertible to float64. Values must be
        strictly increasing.
    profile : Profile3rd
        Third-order profile used to integrate and invert the time mapping.
    t_s : ArrayLike
        One-dimensional arrival-time profile convertible to float64, usually
        returned by ``s_to_t_topp3``. Must have the same length as ``s`` and be
        strictly increasing.
    t0 : float, default=0.0
        Start time for uniform-grid sampling. Ignored when ``t_sample`` is
        provided.
    dt : float | None, default=None
        Positive uniform time step. Mutually exclusive with ``t_sample``.
    include_final : bool, default=True
        When using ``dt``, append ``s[-1]`` if the generated uniform grid does
        not already include the final station.
    t_sample : ArrayLike | None, default=None
        Explicit nonuniform query times. Must be one-dimensional, finite,
        non-empty, and strictly increasing. Mutually exclusive with ``dt``.

    Returns
    -------
    numpy.ndarray[numpy.float64]
        Sampled station values ``s(t)``.

    Raises
    ------
    ValueError
        If inputs cannot be converted to one-dimensional float64 arrays, if
        neither sampling mode is selected, or if both ``dt`` and ``t_sample``
        are provided.
    CoppError
        If the COPP core rejects the grid, profile, arrival times, or sampling
        parameters.
    """
    ...


def t_to_s_topp3_uniform(
    s: ArrayLike,
    profile: Profile3rd,
    t_s: ArrayLike,
    dt: float,
    *,
    t0: float = 0.0,
    include_final: bool = True,
) -> NDArray[np.float64]:
    """Sample the inverse TOPP3/COPP3 mapping ``s(t)`` on a uniform time grid.

    The arguments are those of the uniform mode of ``t_to_s_topp3``, but
    ``dt`` is required and there is no ``t_sample``. This explicit entry point
    is preferred over the compatibility wrapper ``t_to_s_topp3`` when the
    query grid is generated from a time step.

    Examples
    --------
    >>> import numpy as np
    >>> import copp_py as copp
    >>> s = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    >>> profile = copp.Profile3rd(
    ...     np.array([1.0, 1.0, 1.0], dtype=np.float64),
    ...     np.array([0.0, 0.0, 0.0], dtype=np.float64),
    ... )
    >>> _, t_s = copp.interpolation.s_to_t_topp3(s, profile)
    >>> copp.interpolation.t_to_s_topp3_uniform(s, profile, t_s, 0.25)
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])
    """
    ...


def t_to_s_topp3_samples(
    s: ArrayLike,
    profile: Profile3rd,
    t_s: ArrayLike,
    t_sample: ArrayLike,
) -> NDArray[np.float64]:
    """Sample the inverse TOPP3/COPP3 mapping ``s(t)`` at explicit query times.

    ``t_sample`` must be one-dimensional, finite, non-empty, and strictly
    increasing. The other arguments are those of ``t_to_s_topp3``. This
    explicit entry point is preferred over the compatibility wrapper
    ``t_to_s_topp3`` when the caller supplies the query grid.
    """
    ...
