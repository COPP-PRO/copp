from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable, ClassVar, Literal, Protocol, TypedDict, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import MatrixLayout, MatrixLayoutLike, OutOfRangeMode, OutOfRangeModeLike, Parametrization, ParametrizationLike

class _PathEvaluator2nd(Protocol):
    """Static protocol for ``Path.from_evaluator_2nd``.

    At runtime ``dim`` may be either a positive integer attribute or a
    zero-argument method returning a positive integer. ``evaluate_q`` is
    optional and may be implemented when position-only evaluation is cheaper
    than computing all second-order derivatives.
    """

    dim: int | Callable[[], int]

    def evaluate_up_to_2nd(
        self,
        s: NDArray[np.float64],
    ) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
        """Return ``(q, dq, ddq)`` for path parameters ``s``."""
        ...


class _PathEvaluator3rd(Protocol):
    """Static protocol for ``Path.from_evaluator_3rd`` and ``from_evaluator``.

    At runtime ``dim`` may be either a positive integer attribute or a
    zero-argument method returning a positive integer. ``evaluate_q`` and
    ``evaluate_up_to_2nd`` are optional. If ``evaluate_up_to_2nd`` is omitted,
    second-order evaluation falls back to ``evaluate_up_to_3rd`` and discards
    ``dddq``; this is supported for convenience but not recommended for
    performance-sensitive code.
    """

    dim: int | Callable[[], int]

    def evaluate_up_to_3rd(
        self,
        s: NDArray[np.float64],
    ) -> tuple[
        ArrayLike,
        ArrayLike,
        ArrayLike,
        ArrayLike,
    ]:
        """Return ``(q, dq, ddq, dddq)`` for path parameters ``s``."""
        ...


class SplineConfig:
    """Waypoint spline configuration for ``Path.from_waypoints``.

    The defaults build a quintic spline over ``s`` in ``[0, 1]`` with uniform
    waypoint spacing, zero endpoint derivatives, and errors for queries
    outside the range.

    Parameters
    ----------
    order : int, default=5
        Odd spline order, at least 3. Common values are 3, 5, and 7.
    s_min : float, default=0.0
        Lower endpoint of the path parameter range.
    s_max : float, default=1.0
        Upper endpoint of the path parameter range. Must be greater than
        ``s_min`` when building a path.
    out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
        Behavior when evaluating outside ``[s_min, s_max]``. Strings
        ``"error"`` and ``"clamp"`` are accepted for convenience.
    parametrization : Parametrization | str, default=Parametrization.UNIFORM
        Waypoint parameter assignment policy. Only uniform spacing is
        currently supported.
    start_state, end_state : ArrayLike | None
        Optional boundary derivative matrices convertible to float64 with shape
        ``(dim, (order - 1) // 2)``, scaled as described in
        ``SplineConfig.start_state``. ``None`` means zero endpoint
        derivatives.

    Raises
    ------
    ValueError
        If an option or the format of a boundary-state array is invalid.
        Checks that need the waypoints run when the path is built.
    """

    order: int
    s_min: float
    s_max: float

    @property
    def out_of_range(self) -> OutOfRangeMode:
        """Return the out-of-range evaluation policy."""
        ...

    @out_of_range.setter
    def out_of_range(self, value: OutOfRangeModeLike) -> None:
        ...

    @property
    def parametrization(self) -> Parametrization:
        """Return the waypoint parametrization policy."""
        ...

    @parametrization.setter
    def parametrization(self, value: ParametrizationLike) -> None:
        ...

    @property
    def start_state(self) -> NDArray[np.float64] | None:
        """Return a copy of the start boundary derivative matrix, if present.

        The shape is ``(dim, (order - 1) // 2)``. Column ``r - 1`` stores the
        ``r``-th derivative with respect to ``s`` at ``s_min``, multiplied by
        ``h^r / r!``, where ``h = (s_max - s_min) / (n_points - 1)`` is the
        parameter step between adjacent waypoints. For ``order=5`` the columns
        are ``h * dq/ds`` and ``h^2 / 2 * d2q/ds2``.
        """
        ...

    @start_state.setter
    def start_state(self, value: ArrayLike | None) -> None:
        ...

    @property
    def end_state(self) -> NDArray[np.float64] | None:
        """Return a copy of the end boundary derivative matrix, if present.

        It holds the derivatives at ``s_max``, with the same shape and scaling
        as ``start_state``.
        """
        ...

    @end_state.setter
    def end_state(self, value: ArrayLike | None) -> None:
        ...

    def __init__(
        self,
        *,
        order: int = 5,
        s_min: float = 0.0,
        s_max: float = 1.0,
        out_of_range: OutOfRangeModeLike = OutOfRangeMode.ERROR,
        parametrization: ParametrizationLike = Parametrization.UNIFORM,
        start_state: ArrayLike | None = None,
        end_state: ArrayLike | None = None,
    ) -> None:
        ...


class SmoothingConfig:
    """Tolerance-bounded waypoint fitting configuration for ``Path.from_waypoints_fitting``.

    This API is unstable: names, signatures, and configuration types may
    change as more waypoint algorithms are added.

    Parameters
    ----------
    tolerance : float | ArrayLike, default=0.001
        Maximum absolute deviation of each selected axis from the
        piecewise-linear reference polyline through the waypoints, in that
        axis's input units. A scalar applies to every selected axis. A
        one-dimensional array gives one finite, positive value per selected
        axis and follows the order of ``axes`` (natural dimension order
        when ``axes`` is ``None``).
    axes : list[int] | None, default=None
        Distinct 0-based path dimensions allowed to deviate from the
        waypoints. ``None`` selects every dimension. The other dimensions
        pass through every waypoint.
    parameters : ArrayLike | None, default=None
        Finite, strictly increasing path parameter for each waypoint. The
        first and last values become the path range. ``None`` assigns
        waypoints uniformly on ``[0, 1]``.
    max_refinements : int, default=20
        Maximum number of adaptive knot-refinement passes.
    max_segments : int, default=20000
        Maximum number of polynomial spans used by the selected axes.
    out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
        Behavior when evaluating outside the path range. Strings
        ``"error"`` and ``"clamp"`` are accepted for convenience.

    Raises
    ------
    ValueError
        If an option or an array format is invalid. Checks such as positive
        tolerances or distinct in-range axes run when the path is built and
        raise ``PathError``.
    """

    @property
    def tolerance(self) -> float | NDArray[np.float64]:
        """Return the tolerance as a float (uniform) or a per-axis array."""
        ...

    @tolerance.setter
    def tolerance(self, value: float | ArrayLike) -> None:
        ...

    @property
    def axes(self) -> list[int] | None:
        """Return the selected 0-based path dimensions, or ``None`` for all."""
        ...

    @axes.setter
    def axes(self, value: Sequence[int] | None) -> None:
        ...

    @property
    def parameters(self) -> NDArray[np.float64] | None:
        """Return a copy of the waypoint parameters, if present."""
        ...

    @parameters.setter
    def parameters(self, value: ArrayLike | None) -> None:
        ...

    max_refinements: int
    max_segments: int

    @property
    def out_of_range(self) -> OutOfRangeMode:
        """Return the out-of-range evaluation policy."""
        ...

    @out_of_range.setter
    def out_of_range(self, value: OutOfRangeModeLike) -> None:
        ...

    def __init__(
        self,
        *,
        tolerance: float | ArrayLike = 0.001,
        axes: Sequence[int] | None = None,
        parameters: ArrayLike | None = None,
        max_refinements: int = 20,
        max_segments: int = 20000,
        out_of_range: OutOfRangeModeLike = OutOfRangeMode.ERROR,
    ) -> None:
        ...


class PathDerivatives:
    """Batch path-evaluation result.

    Fields that the evaluation method did not compute are ``None``. The array
    shape follows the ``layout`` of the path:

    - ``MatrixLayout.SAMPLE_MAJOR``: ``(n_samples, dim)``;
    - ``MatrixLayout.DIM_MAJOR``: ``(dim, n_samples)``.
    """

    @property
    def q(self) -> NDArray[np.float64]:
        """Position samples as a 2D NumPy ``float64`` array in the selected layout."""
        ...

    @property
    def dq(self) -> NDArray[np.float64] | None:
        """First derivative samples, or ``None`` when not requested."""
        ...

    @property
    def ddq(self) -> NDArray[np.float64] | None:
        """Second derivative samples, or ``None`` when not requested."""
        ...

    @property
    def dddq(self) -> NDArray[np.float64] | None:
        """Third derivative samples, or ``None`` when not requested."""
        ...


class SmoothingReport:
    """Construction diagnostics of a tolerance-fitted waypoint path.

    ``Path.smoothing_report`` returns it. ``axes``, ``segments``, and
    ``interpolated_segments`` describe the final representation;
    ``refinements``, ``fitting_rows``, and ``checked_intervals`` are
    cumulative work counters. None of these values is an optimality or
    run-time guarantee. This API is unstable.
    """

    @property
    def axes(self) -> list[int]:
        """Return the selected 0-based path dimensions in tolerance/report order."""
        ...

    @property
    def segments(self) -> int:
        """Return the number of final polynomial spans shared by the selected axes."""
        ...

    @property
    def interpolated_segments(self) -> int:
        """Return the number of spans in the separate unselected-axis interpolant."""
        ...

    @property
    def refinements(self) -> int:
        """Return the number of completed local knot-refinement passes."""
        ...

    @property
    def fitting_rows(self) -> int:
        """Return the cumulative number of fitting rows assembled."""
        ...

    @property
    def checked_intervals(self) -> int:
        """Return the cumulative number of reference intervals visited by audits."""
        ...

    @property
    def max_errors(self) -> NDArray[np.float64]:
        """Return the final whole-domain absolute-error bound per selected axis.

        Values are in input units and follow ``axes`` order. They are
        Bernstein-derived numerical bounds computed in ordinary floating-point
        arithmetic, not formal certificates or Cartesian errors.
        """
        ...


class Path:
    """Geometric path supporting waypoint splines, tolerance-bounded fitting, and custom evaluators."""

    @property
    def dim(self) -> int:
        """Return the number of path dimensions."""
        ...

    @property
    def s_range(self) -> tuple[float, float]:
        """Return the inclusive valid path parameter range."""
        ...

    @property
    def smoothing_report(self) -> SmoothingReport | None:
        """Return construction diagnostics of a tolerance-fitted waypoint path.

        ``None`` for paths not built by ``Path.from_waypoints_fitting``, such
        as interpolated, evaluator-backed, and parametric paths.
        """
        ...

    @staticmethod
    @overload
    def from_waypoints_interpolating(
        waypoints: ArrayLike,
        config: SplineConfig,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Build a waypoint spline path that interpolates every waypoint.

        The path passes exactly through every waypoint. Use
        ``Path.from_waypoints_fitting`` instead when waypoints only need to be
        followed within a tolerance. This constructor family is unstable:
        names, signatures, and configuration types may change as more waypoint
        algorithms are added.

        Parameters
        ----------
        waypoints : ArrayLike
            Waypoint matrix convertible to float64. With the default
            ``MatrixLayout.SAMPLE_MAJOR``, shape is ``(n_points, dim)`` and
            each row is one waypoint. With ``MatrixLayout.DIM_MAJOR``, shape is
            ``(dim, n_points)`` and each column is one waypoint. Consecutive
            waypoints must differ.
        config : SplineConfig | None, default=None
            Spline construction options. When omitted, keyword arguments build
            an equivalent temporary ``SplineConfig``.
        order : int, default=5
            Odd spline order used only when ``config`` is omitted.
        s_min, s_max : float, default=0.0, 1.0
            Path-parameter range used only when ``config`` is omitted.
        out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
            Out-of-range policy used only when ``config`` is omitted.
        parametrization : Parametrization | str, default=Parametrization.UNIFORM
            Waypoint parameter assignment used only when ``config`` is omitted.
        start_state, end_state : ArrayLike | None
            Boundary derivative matrices, scaled as described in
            ``SplineConfig.start_state``. Used only when ``config`` is omitted.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout for both input waypoints and returned derivative
            arrays. Strings ``"sample_major"`` and ``"dim_major"`` are
            accepted for convenience.

        Returns
        -------
        Path
            The new path.

        Raises
        ------
        ValueError
            If array layout, dtype, wrapper-level options, or mixed
            ``config``/keyword options are invalid.
        CoppError
            If the COPP core rejects the path data or spline options.
        """
        ...

    @staticmethod
    @overload
    def from_waypoints_interpolating(
        waypoints: ArrayLike,
        config: None = None,
        *,
        order: int = 5,
        s_min: float = 0.0,
        s_max: float = 1.0,
        out_of_range: OutOfRangeModeLike = OutOfRangeMode.ERROR,
        parametrization: ParametrizationLike = Parametrization.UNIFORM,
        start_state: ArrayLike | None = None,
        end_state: ArrayLike | None = None,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        ...

    @staticmethod
    @overload
    def from_waypoints(
        waypoints: ArrayLike,
        config: SplineConfig,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Build a waypoint spline path.

        Equivalent alias for ``Path.from_waypoints_interpolating``: both names
        accept the same arguments and build the same interpolating path.

        Parameters
        ----------
        waypoints : ArrayLike
            Waypoint matrix convertible to float64. With the default
            ``MatrixLayout.SAMPLE_MAJOR``, shape is ``(n_points, dim)`` and
            each row is one waypoint. With ``MatrixLayout.DIM_MAJOR``, shape is
            ``(dim, n_points)`` and each column is one waypoint. Consecutive
            waypoints must differ.
        config : SplineConfig | None, default=None
            Spline construction options. When omitted, keyword arguments build
            an equivalent temporary ``SplineConfig``.
        order : int, default=5
            Odd spline order used only when ``config`` is omitted.
        s_min, s_max : float, default=0.0, 1.0
            Path-parameter range used only when ``config`` is omitted.
        out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
            Out-of-range policy used only when ``config`` is omitted.
        parametrization : Parametrization | str, default=Parametrization.UNIFORM
            Waypoint parameter assignment used only when ``config`` is omitted.
        start_state, end_state : ArrayLike | None
            Boundary derivative matrices, scaled as described in
            ``SplineConfig.start_state``. Used only when ``config`` is omitted.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout for both input waypoints and returned derivative
            arrays. Strings ``"sample_major"`` and ``"dim_major"`` are
            accepted for convenience.

        Returns
        -------
        Path
            The new path.

        Raises
        ------
        ValueError
            If array layout, dtype, wrapper-level options, or mixed
            ``config``/keyword options are invalid.
        CoppError
            If the COPP core rejects the path data or spline options.
        """
        ...

    @staticmethod
    @overload
    def from_waypoints(
        waypoints: ArrayLike,
        config: None = None,
        *,
        order: int = 5,
        s_min: float = 0.0,
        s_max: float = 1.0,
        out_of_range: OutOfRangeModeLike = OutOfRangeMode.ERROR,
        parametrization: ParametrizationLike = Parametrization.UNIFORM,
        start_state: ArrayLike | None = None,
        end_state: ArrayLike | None = None,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        ...

    @staticmethod
    @overload
    def from_waypoints_fitting(
        waypoints: ArrayLike,
        config: SmoothingConfig,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Build a tolerance-bounded fitted waypoint path.

        Unlike ``Path.from_waypoints_interpolating``, the path does not pass
        through the interior waypoints: each selected axis stays within its
        tolerance of the polyline through the waypoints, over the whole path
        and not only at the waypoints. The endpoints are kept, and the axes
        that are not selected pass through every waypoint. Construction
        diagnostics are available from ``Path.smoothing_report``.

        Parameters
        ----------
        waypoints : ArrayLike
            Waypoint matrix convertible to float64. With the default
            ``MatrixLayout.SAMPLE_MAJOR``, shape is ``(n_points, dim)`` and
            each row is one waypoint. With ``MatrixLayout.DIM_MAJOR``, shape is
            ``(dim, n_points)`` and each column is one waypoint. Consecutive
            waypoints must differ.
        config : SmoothingConfig | None, default=None
            Fitting options. When omitted, the keyword arguments below build
            them. Pass either ``config`` or those keyword arguments, not both.
        tolerance : float | ArrayLike, default=0.001
            Absolute per-axis tolerance, used only when ``config`` is omitted.
        axes : list[int] | None, default=None
            Selected 0-based path dimensions, used only when ``config`` is
            omitted.
        parameters : ArrayLike | None, default=None
            Waypoint parameters, used only when ``config`` is omitted.
        max_refinements : int, default=20
            Maximum number of adaptive knot-refinement passes, used only when
            ``config`` is omitted.
        max_segments : int, default=20000
            Maximum number of polynomial spans used by the selected axes, used
            only when ``config`` is omitted.
        out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
            Out-of-range policy, used only when ``config`` is omitted.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout for both the input waypoints and the returned
            derivative arrays. Strings ``"sample_major"`` and ``"dim_major"``
            are accepted for convenience.

        Returns
        -------
        Path
            The new path.

        Raises
        ------
        ValueError
            If array layout, dtype, or options are invalid, or if ``config`` is
            passed together with a keyword argument other than its default.
        PathError
            If path data cannot satisfy the requested options.

        Examples
        --------
        Fit dimensions 0 and 3 to different tolerances; the tolerances follow
        the order of ``axes``::

            path = copp.Path.from_waypoints_fitting(
                waypoints,
                tolerance=[1e-3, 1e-2],
                axes=[0, 3],
            )
            report = path.smoothing_report
            assert (report.max_errors <= [1e-3, 1e-2]).all()
        """
        ...

    @staticmethod
    @overload
    def from_waypoints_fitting(
        waypoints: ArrayLike,
        config: None = None,
        *,
        tolerance: float | ArrayLike = 0.001,
        axes: Sequence[int] | None = None,
        parameters: ArrayLike | None = None,
        max_refinements: int = 20,
        max_segments: int = 20000,
        out_of_range: OutOfRangeModeLike = OutOfRangeMode.ERROR,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        ...

    @staticmethod
    def from_line_segment(
        start: ArrayLike,
        end: ArrayLike,
        *,
        s_min: float = 0.0,
        s_max: float = 1.0,
        out_of_range: OutOfRangeModeLike = OutOfRangeMode.ERROR,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Build an exact straight-line path between two points.

        On ``[s_min, s_max]`` the position goes linearly from ``start`` to
        ``end``: the first derivative is the constant
        ``(end - start) / (s_max - s_min)``, and the second and third
        derivatives are zero. Use it, or ``Path.from_polyline_legs``, for the
        legs of a polyline when the motion stops at every corner. Each leg is
        then planned as its own path, and corners and reversals stay exact.

        Parameters
        ----------
        start, end : ArrayLike
            The two end points, each with ``dim`` finite values. They must
            differ.
        s_min, s_max : float, default=0.0, 1.0
            Path-parameter range, with ``s_min < s_max``.
        out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
            Policy for parameters outside ``[s_min, s_max]``.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout of the derivative arrays that the path returns.
            Strings ``"sample_major"`` and ``"dim_major"`` are accepted for
            convenience.

        Returns
        -------
        Path
            The straight-line path, with third derivatives.

        Raises
        ------
        ValueError
            If ``start`` or ``end`` does not convert to a one-dimensional
            float64 array, or an option is invalid.
        PathError
            If ``start`` is empty, the two points differ in length or are
            equal, a value is not finite, or the range is invalid.
        """
        ...

    @staticmethod
    def from_polyline_legs(
        waypoints: ArrayLike,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> list[Path]:
        """Split a polyline into exact straight-line paths, one per leg.

        Each pair of consecutive waypoints ``(p_k, p_{k+1})`` becomes one
        ``Path`` on the arc-length interval ``[s_k, s_{k+1}]``, with
        ``s_0 = 0`` and ``s_{k+1} = s_k + ||p_{k+1} - p_k||``. On every leg the
        first derivative has unit norm, and the second and third derivatives
        are zero. Plan each leg as its own path, from rest to rest: corners
        and reversals of the polyline then stay exact.

        Parameters
        ----------
        waypoints : ArrayLike
            Waypoint matrix convertible to float64. With the default
            ``MatrixLayout.SAMPLE_MAJOR``, shape is ``(n_points, dim)`` and
            each row is one waypoint. With ``MatrixLayout.DIM_MAJOR``, shape is
            ``(dim, n_points)`` and each column is one waypoint.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout for both input waypoints and the derivative arrays
            that the paths return. Strings ``"sample_major"`` and
            ``"dim_major"`` are accepted for convenience.

        Returns
        -------
        list[Path]
            One path per leg, in the order of the waypoints:
            ``n_points - 1`` paths.

        Raises
        ------
        ValueError
            If ``waypoints`` is not a two-dimensional float64 array, a value
            is not finite, or ``layout`` is invalid.
        PathError
            If the matrix has no coordinates or fewer than two waypoints, or
            two consecutive waypoints are equal.
        """
        ...


    @staticmethod
    def from_jax(
        q_fn: Callable[[Any], Any],
        s_min: float,
        s_max: float,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
        jit: bool = True,
        require_x64: bool = True,
    ) -> Path:
        """Build a path from a scalar-parametric Python callable using JAX.

        JAX differentiates ``q_fn(s)`` up to the third order. The derivatives are
        wrapped as a Python evaluator and passed to ``Path.from_evaluator_3rd``.

        Parameters
        ----------
        q_fn : callable
            Scalar-parametric function ``q_fn(s)`` returning one path vector.
            The function should use ``jax.numpy`` operations so JAX can trace it.
        s_min, s_max : float
            Valid path-parameter range. Queries outside it raise an error.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout used for returned derivative arrays.
        jit : bool, default=True
            JIT-compile the JAX batched evaluator.
        require_x64 : bool, default=True
            Require JAX 64-bit mode before constructing the path.

        Returns
        -------
        Path
            The new path.

        Raises
        ------
        ImportError
            If JAX is not installed. Install it with
            ``pip install "copp-py[jax]"``.
        ValueError
            If the callback output or the JAX configuration is invalid.
        CoppError
            If the COPP core rejects the path range or the dimension.

        Examples
        --------
        Enable 64-bit mode before constructing the path when using the default
        ``require_x64=True``::

            import numpy as np
            import jax
            import jax.numpy as jnp
            import copp_py as copp

            jax.config.update("jax_enable_x64", True)

            def q_fn(s):
                return jnp.array([jnp.sin(s), jnp.cos(s), s + 0.1 * s**2])

            path = copp.Path.from_jax(q_fn, 0.0, 1.0)
            out = path.evaluate_up_to_3rd(np.array([0.0, 0.5, 1.0]))
        """
        ...

    @staticmethod
    def from_autograd(
        q_fn: Callable[[Any], Any],
        s_min: float,
        s_max: float,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Build a path from a scalar-parametric Python callable using Autograd.

        This is the lightweight alternative to ``Path.from_jax``: Autograd
        differentiates ``q_fn(s)`` up to the third order, and the derivatives are
        passed to ``Path.from_evaluator_3rd``.

        Parameters
        ----------
        q_fn : callable
            Scalar-parametric function ``q_fn(s)`` returning one path vector.
            The function should use ``autograd.numpy`` operations so Autograd can
            trace it.
        s_min, s_max : float
            Valid path-parameter range. Queries outside it raise an error.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout used for returned derivative arrays.

        Returns
        -------
        Path
            The new path.

        Raises
        ------
        ImportError
            If Autograd is not installed. Install it with
            ``pip install "copp-py[autograd]"``.
        ValueError
            If the callback output is invalid.
        CoppError
            If the COPP core rejects the path range or the dimension.

        Examples
        --------
        Use ``autograd.numpy`` rather than ordinary ``numpy`` so Autograd can
        trace the function::

            import numpy as np
            import autograd.numpy as anp
            import copp_py as copp

            def q_fn(s):
                return anp.array([anp.sin(s), anp.cos(s), s + 0.1 * s**2])

            path = copp.Path.from_autograd(q_fn, 0.0, 1.0)
            out = path.evaluate_up_to_3rd(np.array([0.0, 0.5, 1.0]))
        """
        ...

    @staticmethod
    def from_casadi(
        q_expr: Any,
        *,
        symbol: Any,
        s_min: float = 0.0,
        s_max: float = 1.0,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Build a path from a scalar-parameter CasADi expression.

        CasADi differentiates the expression up to the third order, and the
        derivatives are passed to ``Path.from_evaluator_3rd``.

        Parameters
        ----------
        q_expr : casadi.SX | casadi.MX | sequence
            Vector expression, or sequence of expressions, for ``q(s)``.
        symbol : casadi.SX | casadi.MX
            Scalar path parameter used to differentiate ``q_expr``.
        s_min, s_max : float, default=0.0, 1.0
            Valid path-parameter range.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout used for returned derivative arrays.

        Returns
        -------
        Path
            The new path.

        Raises
        ------
        ImportError
            If CasADi is not installed. Install it with
            ``pip install "copp-py[casadi]"``.
        ValueError
            If ``symbol`` is not scalar or ``q_expr`` is empty.
        CoppError
            If the COPP core rejects the path range or the dimension.

        Examples
        --------
        Use a scalar ``SX`` or ``MX`` symbol as the path parameter::

            import numpy as np
            import casadi as ca
            import copp_py as copp

            s = ca.SX.sym("s")
            q_expr = ca.vertcat(ca.sin(s), ca.cos(s), s + 0.1 * s**2)
            path = copp.Path.from_casadi(q_expr, symbol=s, s_min=0.0, s_max=1.0)
            out = path.evaluate_up_to_3rd(np.array([0.0, 0.5, 1.0]))
        """
        ...

    @staticmethod
    def from_sympy(
        q_exprs: Any,
        *,
        symbol: Any,
        s_min: float = 0.0,
        s_max: float = 1.0,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Build a path from scalar-parameter SymPy expressions.

        SymPy differentiates the expressions symbolically, NumPy evaluates them,
        and the derivatives are passed to ``Path.from_evaluator_3rd``.

        Parameters
        ----------
        q_exprs : sympy.Expr | sequence | sympy.Matrix
            Position expression or vector of position expressions for ``q(s)``.
        symbol : sympy.Symbol
            Scalar path parameter used to differentiate ``q_exprs``.
        s_min, s_max : float, default=0.0, 1.0
            Valid path-parameter range.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout used for returned derivative arrays.

        Returns
        -------
        Path
            The new path.

        Raises
        ------
        ImportError
            If SymPy is not installed. Install it with
            ``pip install "copp-py[sympy]"``.
        ValueError
            If ``q_exprs`` is empty or evaluates to an unexpected shape.
        CoppError
            If the COPP core rejects the path range or the dimension.

        Examples
        --------
        Pass a SymPy symbol and one expression per path dimension::

            import numpy as np
            import sympy as sp
            import copp_py as copp

            s = sp.symbols("s")
            q_exprs = [sp.sin(s), sp.cos(s), s + sp.Rational(1, 10) * s**2]
            path = copp.Path.from_sympy(q_exprs, symbol=s, s_min=0.0, s_max=1.0)
            out = path.evaluate_up_to_3rd(np.array([0.0, 0.5, 1.0]))
        """
        ...

    @staticmethod
    def from_evaluator_2nd(
        evaluator: _PathEvaluator2nd,
        s_min: float,
        s_max: float,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Build a path from a Python evaluator object with derivatives up to second order.

        The evaluator receives ``s`` as a one-dimensional contiguous float64
        array. Its return values may be any ArrayLike convertible to
        two-dimensional float64 arrays, with the shape that ``layout`` gives:

        - ``MatrixLayout.SAMPLE_MAJOR``: ``(n_samples, dim)``;
        - ``MatrixLayout.DIM_MAJOR``: ``(dim, n_samples)``.

        Parameters
        ----------
        evaluator : object
            Python object implementing the evaluator protocol. It must provide
            ``dim`` as an integer attribute or zero-argument method, and
            ``evaluate_up_to_2nd(s) -> (q, dq, ddq)``. ``evaluate_q(s) -> q``
            is optional and is used when available.
        s_min, s_max : float
            Valid path-parameter range. Queries outside it raise an error.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout expected from callback return arrays and used for
            returned derivative arrays.

        Returns
        -------
        Path
            The new path.

        Raises
        ------
        ValueError
            If the evaluator protocol or callback return arrays are invalid.
        CoppError
            If the COPP core rejects the path range or the evaluator dimension.
        Exception
            Any exception raised by the Python evaluator callback is propagated
            unchanged.
        """
        ...

    @staticmethod
    def from_evaluator_3rd(
        evaluator: _PathEvaluator3rd,
        s_min: float,
        s_max: float,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Build a path from a Python evaluator object with derivatives up to third order.

        Parameters
        ----------
        evaluator : object
            Python object implementing the evaluator protocol. It must provide
            ``dim`` as an integer attribute or zero-argument method, and
            ``evaluate_up_to_3rd(s) -> (q, dq, ddq, dddq)``. ``evaluate_q`` and
            ``evaluate_up_to_2nd`` are optional. If ``evaluate_up_to_2nd`` is
            omitted, second-order evaluation calls ``evaluate_up_to_3rd`` and
            discards ``dddq``; this is supported for convenience but not
            recommended for performance-sensitive code. The arrays follow the
            rules of ``Path.from_evaluator_2nd``.
        s_min, s_max : float
            Valid path-parameter range. Queries outside it raise an error.
        layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
            Matrix layout expected from callback return arrays and used for
            returned derivative arrays.

        Returns
        -------
        Path
            The new path.

        Raises
        ------
        ValueError
            If the evaluator protocol or callback return arrays are invalid.
        CoppError
            If the COPP core rejects the path range or evaluator dimension.
        Exception
            Any exception raised by the Python evaluator callback is propagated
            unchanged.
        """
        ...

    @staticmethod
    def from_evaluator(
        evaluator: _PathEvaluator3rd,
        s_min: float,
        s_max: float,
        *,
        layout: MatrixLayoutLike = MatrixLayout.SAMPLE_MAJOR,
    ) -> Path:
        """Compatibility alias for ``Path.from_evaluator_3rd``.

        New Python code should prefer ``from_evaluator_2nd`` or
        ``from_evaluator_3rd`` so the supported derivative order is explicit.
        """
        ...

    def evaluate_q(self, s: ArrayLike) -> PathDerivatives:
        """Evaluate position ``q`` only at the query path parameters.

        Returns a ``PathDerivatives`` object whose ``q`` field is populated and
        whose derivative fields are ``None``.
        """
        ...

    def evaluate_up_to_2nd(self, s: ArrayLike) -> PathDerivatives:
        """Evaluate position, first derivative, and second derivative.

        Returns a ``PathDerivatives`` object with ``q``, ``dq``, and ``ddq``
        populated. ``dddq`` is ``None``.
        """
        ...

    def evaluate_up_to_3rd(self, s: ArrayLike) -> PathDerivatives:
        """Evaluate position and derivatives up to third order.

        Returns a ``PathDerivatives`` object with ``q``, ``dq``, ``ddq``, and
        ``dddq`` populated.
        """
        ...


