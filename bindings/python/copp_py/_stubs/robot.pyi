from __future__ import annotations

from typing import Callable, Literal, Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constraints import Constraints
from .path import Path

class _InverseDynamicsObject(Protocol):
    """Object protocol accepted by ``Robot`` for inverse dynamics."""

    def inverse_dynamics(
        self,
        q: ArrayLike,
        dq: ArrayLike,
        ddq: ArrayLike,
    ) -> ArrayLike:
        """Return torque values for one robot state."""
        ...


InverseDynamicsLike = (
    PointMass
    | Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], ArrayLike]
    | _InverseDynamicsObject
)
"""A ``PointMass``, a callable ``f(q, dq, ddq)``, or an object with
``inverse_dynamics(q, dq, ddq)``."""

BoundLike = Bound | float | Sequence[float] | NDArray[np.float64]
"""A ``Bound``, a number for every component, a sequence with one number per
component, or a two-dimensional array with one column per station."""

SignedBoundLike = SignedBound | tuple[BoundLike, BoundLike]
"""A ``SignedBound`` or a ``(max, min)`` tuple of bounds."""

PathSourceLike = (
    Path
    | tuple[ArrayLike, ArrayLike, ArrayLike]
    | tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike | None]
)
"""A ``Path`` or a tuple ``(q, dq, ddq)`` or ``(q, dq, ddq, dddq)`` of arrays
shaped ``(dim, len(s))``."""


class Bound:
    """Values of one bound, for every component and every station.

    A bound gives a value ``b_i(s)`` for every component ``i`` at every
    station ``s``; in the configuration space, the components are the joints.
    Upper values must be positive and lower values negative; an infinite value
    sets no limit and adds no row. The values at a station are computed when
    the limit becomes constraint rows there, so one bound serves any number of
    paths.

    Wherever a bound is expected, a number, a sequence, or a two-dimensional
    array works directly:

    - ``Bound(2.0)`` or ``2.0``: the same value for every component and
      station, ``b_i(s) = 2``.
    - ``Bound([1.0, 2.0])`` or ``[1.0, 2.0]``: one value per component,
      ``b_i(s) = b_i``.
    - ``Bound.per_station(values)`` or a two-dimensional array: one value per
      component and per station of a path instance.
    - ``Bound.piecewise(breaks, values)``: a piecewise-constant function of
      ``s``, the same for every component.
    - ``Bound.function(f)``: any function of ``s``; ``f(s)`` returns one value
      per component.

    Parameters
    ----------
    value : float | ArrayLike | Bound
        A number gives ``b_i(s) = value`` for every component ``i``. A
        one-dimensional sequence gives ``b_i(s) = value[i]``. A two-dimensional
        array gives the bound of ``Bound.per_station``.

    Raises
    ------
    TypeError
        If ``value`` is none of these.
    """

    def __init__(self, value: BoundLike) -> None:
        ...

    @staticmethod
    def per_station(values: ArrayLike) -> Bound:
        """Construct a bound with one value per component and per station of a
        path instance.

        ``values`` is a two-dimensional array shaped ``(k, n)``, with ``k`` the
        number of components and ``n`` the number of stations. Column ``j``
        holds the values at station ``j`` of the instance, counted from 0. A
        bound with one component takes a ``(1, n)`` array.

        Such a bound fits only path instances with ``n`` stations and is an
        error on any other. To limit a part of a longer path, use a path
        instance on just these stations; see ``Constraints.add_limits``.

        Raises
        ------
        ValueError
            If ``values`` is not a two-dimensional float64 array.
        """
        ...

    @staticmethod
    def piecewise(breaks: ArrayLike, values: ArrayLike) -> Bound:
        """Construct a piecewise-constant bound, the same for every component.

        ``breaks`` holds ``m + 1`` strictly increasing parameters and
        ``values`` holds ``m`` values: ``b_i(s) = values[k]`` for
        ``breaks[k] <= s < breaks[k + 1]``. At a break, the stricter of the two
        neighboring values applies. Every station must lie in
        ``[breaks[0], breaks[m]]``.

        Raises
        ------
        ValueError
            If an argument is not a one-dimensional float64 array.
        CoppError
            If the lengths do not match, or ``breaks`` is not finite and
            strictly increasing.
        """
        ...

    @staticmethod
    def function(f: Callable[[float], ArrayLike]) -> Bound:
        """Construct a bound given by a Python function of the path parameter.

        ``f(s)`` receives the parameter ``s`` of a station as a float and must
        return one value per component, as a sequence of numbers. It runs when
        the limit becomes constraint rows, in
        ``PathInstance.generate_constraints`` and ``Constraints.add_limits``.
        An exception it raises reaches the caller of that method unchanged. A
        ``NaN`` value is an error.

        Raises
        ------
        TypeError
            If ``f`` is not callable.
        """
        ...

    @property
    def kind(
        self,
    ) -> Literal["constant", "per_component", "per_station", "piecewise", "function"]:
        """The kind of the bound, one of ``"constant"``, ``"per_component"``,
        ``"per_station"``, ``"piecewise"``, and ``"function"``."""
        ...


class SignedBound:
    """Upper and lower values of a two-sided bound.

    It bounds a quantity ``c_i`` of every component ``i`` from both sides,
    ``min_i(s) <= c_i <= max_i(s)``. Each side is a bound: a number, one number
    per component, a two-dimensional array of per-station values, or a
    ``Bound``. The two sides need not be symmetric. Where a two-sided bound is
    expected, a ``(max, min)`` tuple works directly.

    The signs are checked when the limits are added to a ``LimitSet``. The
    values of a bound function are checked when the set becomes constraint
    rows.

    Parameters
    ----------
    max : float | ArrayLike | Bound
        Upper value ``max_i(s)``; must be positive.
    min : float | ArrayLike | Bound
        Lower value ``min_i(s)``; must be negative.
    """

    def __init__(self, max: BoundLike, min: BoundLike) -> None:
        ...

    @staticmethod
    def symmetric(limit: float) -> SignedBound:
        """Construct the symmetric bound with the upper value ``limit`` and the
        lower value ``-limit``, for a constant positive ``limit``."""
        ...

    @property
    def max(self) -> Bound:
        """Upper value ``max_i(s)`` as a ``Bound``."""
        ...

    @property
    def min(self) -> Bound:
        """Lower value ``min_i(s)`` as a ``Bound``."""
        ...


class KinematicLimits:
    """Kinematic limits on a space of a robot: bounds on the velocity,
    acceleration, and jerk of each of its coordinates.

    Kinematic means velocity, acceleration, and jerk, as opposed to forces and
    torques, which ``TorqueLimits`` bound. Pass the limits to
    ``LimitSet.add_kinematic`` together with the space they bound. The object
    is immutable: the ``with_*`` methods return a new object.

    In the configuration space the velocity is ``r = dq/dt``, and the fields
    bound each joint or axis ``i``:

    - ``component_velocity``: ``min_i <= r_i <= max_i``, with ``r_i``
      component ``i`` of ``r``;
    - ``component_acceleration``: ``min_i <= dr_i/dt <= max_i``;
    - ``component_jerk``: ``min_i <= d2r_i/dt2 <= max_i``.

    Every field is optional and is a ``SignedBound`` or a ``(max, min)``
    tuple. The jerk field needs third derivatives of the path. Constraint rows
    are added in a fixed order: velocity, acceleration, and jerk.

    Parameters
    ----------
    component_velocity : SignedBound | tuple | None, default=None
        Bounds ``min_i <= r_i <= max_i`` on each component of the velocity.
    component_acceleration : SignedBound | tuple | None, default=None
        Bounds ``min_i <= dr_i/dt <= max_i`` on the acceleration of each
        component.
    component_jerk : SignedBound | tuple | None, default=None
        Bounds ``min_i <= d2r_i/dt2 <= max_i`` on the jerk of each component.

    Raises
    ------
    TypeError
        If a field is not a ``SignedBound`` or a ``(max, min)`` tuple of
        bounds.
    """

    def __init__(
        self,
        component_velocity: SignedBoundLike | None = None,
        component_acceleration: SignedBoundLike | None = None,
        component_jerk: SignedBoundLike | None = None,
    ) -> None:
        ...

    @property
    def component_velocity(self) -> SignedBound | None:
        """Bounds ``min_i <= r_i <= max_i`` on each component of the velocity, or
        ``None``."""
        ...

    @property
    def component_acceleration(self) -> SignedBound | None:
        """Bounds ``min_i <= dr_i/dt <= max_i`` on the acceleration of each
        component, or ``None``."""
        ...

    @property
    def component_jerk(self) -> SignedBound | None:
        """Bounds ``min_i <= d2r_i/dt2 <= max_i`` on the jerk of each component,
        or ``None``. Needs third derivatives of the path."""
        ...

    def with_component_velocity(self, max: BoundLike, min: BoundLike) -> KinematicLimits:
        """Return a copy with ``min_i <= r_i <= max_i`` on each component of the
        velocity."""
        ...

    def with_component_acceleration(
        self,
        max: BoundLike,
        min: BoundLike,
    ) -> KinematicLimits:
        """Return a copy with ``min_i <= dr_i/dt <= max_i`` on the acceleration
        of each component."""
        ...

    def with_component_jerk(self, max: BoundLike, min: BoundLike) -> KinematicLimits:
        """Return a copy with ``min_i <= d2r_i/dt2 <= max_i`` on the jerk of each
        component."""
        ...


class TorqueLimits:
    """Torque limits on the joints of a robot.

    ``torque`` bounds ``min_i <= tau_i <= max_i`` on the torque or force of
    every joint ``i`` at every station. The torques come from the inverse
    dynamics given to the robot, so the robot needs them when the limits
    become constraint rows; ``PointMass`` gives ``tau = ddq``, with the joint
    acceleration ``ddq``. Pass the limits to ``LimitSet.add_dynamic``. The
    object is immutable: ``with_torque`` returns a new object.

    Parameters
    ----------
    torque : SignedBound | tuple | None, default=None
        Bounds ``min_i <= tau_i <= max_i``; ``None`` sets no limit.

    Raises
    ------
    TypeError
        If ``torque`` is not a ``SignedBound`` or a ``(max, min)`` tuple of
        bounds.
    """

    def __init__(self, torque: SignedBoundLike | None = None) -> None:
        ...

    @property
    def torque(self) -> SignedBound | None:
        """Bounds ``min_i <= tau_i <= max_i`` on the joint torques, or ``None``."""
        ...

    def with_torque(self, max: BoundLike, min: BoundLike) -> TorqueLimits:
        """Return a copy with ``min <= tau_i <= max`` on the joint torques."""
        ...


class Space:
    """Handle of a space of a robot.

    Every robot has the configuration space, returned by ``Robot.config()``:
    the coordinates the robot drives, such as joints or machine axes, along
    which the path is planned. Limits name the space they bound, and a path is
    given in a space.

    A handle is a small immutable value. Handles of the same space compare
    equal and hash alike. A handle is valid only with the robot that created
    it; using it with another robot is an error.
    """

    @property
    def dim(self) -> int:
        """Number of coordinates of the space; for the configuration space, the
        number of joints."""
        ...

    def __eq__(self, other: object) -> bool:
        ...

    def __hash__(self) -> int:
        ...


class PointMass:
    """Inverse dynamics of a unit point mass per joint, ``tau = ddq``.

    Torque limits and torque objectives need inverse dynamics. Pass a
    ``PointMass`` as ``inverse_dynamics`` to ``Robot`` when the torque of each
    joint is its acceleration, for example to bound the accelerations with a
    torque limit, or to penalize them with a torque objective. The library
    computes these torques itself and calls no Python code for them.

    Parameters
    ----------
    dim : int
        Number of joints. It must equal the ``dim`` of the robot.
    """

    def __init__(self, dim: int) -> None:
        ...

    @property
    def dim(self) -> int:
        """Number of joints."""
        ...

    def __repr__(self) -> str:
        ...


class Robot:
    """A robot model: its configuration space and its dynamics.

    The model describes the machine; a path describes where it goes, and
    limits describe how fast it may move.

    - The configuration space, ``robot.config()``, holds the ``dim``
      coordinates the robot drives, such as joints or machine axes; paths are
      given in it.
    - ``track`` puts a path on a grid of stations and returns a
      ``PathInstance``.
    - A ``LimitSet`` holds the limits, each in one space of the robot, and
      serves any number of paths of this robot.
      ``PathInstance.generate_constraints`` turns it into the constraint rows
      of a path, which the solvers read.

    The path instances of a robot share it.

    Parameters
    ----------
    dim : int
        Number of joints, the dimension of the configuration space.
    inverse_dynamics : PointMass | callable | object | None, default=None
        ``PointMass(dim)`` for ``tau = ddq``; or ``f(q, dq, ddq)``, or an
        object with an ``inverse_dynamics(q, dq, ddq)`` method, returning the
        joint torques of one state. The arguments are the joint positions,
        velocities, and accelerations, each a one-dimensional float64 array
        of length ``dim``; the result must convert to such an array. The
        torques must have the form given in the notes below. ``None`` gives a
        robot without joint torques: torque limits and torque objectives
        raise ``CoppError`` on it. The dynamics are fixed for the life of
        the robot. They run when torque limits become constraint rows and
        when COPP problems with torque objectives are built; an exception
        they raise reaches the caller unchanged.

    Raises
    ------
    ValueError
        If ``dim`` is zero or too large, ``inverse_dynamics`` is a
        ``PointMass`` of another dimension, or it is neither callable nor has
        a callable ``inverse_dynamics`` method.

    Notes
    -----
    The inverse dynamics must give the torques in the form
    ``tau = M(q) ddq + C(q, dq) dq + g(q) + f(q, sgn(dq))``, where ``M(q)`` is
    the inertia matrix, ``C(q, dq)`` the Coriolis and centrifugal matrix with
    ``C(q, k dq) = k C(q, dq)`` for any scalar ``k``, ``g(q)`` the gravity
    term, and ``f`` the friction, with the sign taken element-wise. The sign
    function must map zero and near-zero velocities to 0, for example
    ``abs(dq[i]) <= 1e-16``.

    The friction ``f`` may only be Coulomb friction, or no friction
    (``f = 0``). Coulomb friction may depend on the joint positions and on the
    direction of each joint velocity, but not on the size of the velocity, and
    it is zero for a joint whose velocity is zero. It may be asymmetric: for
    example ``f[i]`` is ``f_plus[i]``, ``-f_minus[i]``, or 0 when
    ``dq[i] > 0``, ``dq[i] < 0``, or ``dq[i] == 0``, respectively, where the
    magnitudes ``f_plus[i]`` and ``f_minus[i]`` of the two directions may
    differ and may depend on ``q``. Viscous friction, such as ``D dq``, and
    any other friction that changes with the size of the velocity are not
    supported: the library does not detect them, and torque limits and torque
    objectives then use wrong torques.
    """

    def __init__(
        self,
        dim: int,
        inverse_dynamics: InverseDynamicsLike | None = None,
    ) -> None:
        ...

    @property
    def dim(self) -> int:
        """Number of joints, the dimension of the configuration space."""
        ...

    @property
    def has_inverse_dynamics(self) -> bool:
        """Whether the robot has inverse dynamics, a ``PointMass`` or a Python
        function, and with them joint torques."""
        ...

    def config(self) -> Space:
        """Return the configuration space: the coordinates the robot drives.

        Returns
        -------
        Space
            The handle of the configuration space, to pass to ``track``,
            ``LimitSet.add_kinematic``, and ``PathInstance.eval``.
        """
        ...

    def track(
        self,
        space: Space,
        source: PathSourceLike,
        s: ArrayLike,
        *,
        idx_s_start: int = 0,
        path_regularity_tol: float | None = None,
    ) -> PathInstance:
        """Put a path on the stations ``s``.

        The returned instance holds no limits:
        ``PathInstance.generate_constraints`` turns a ``LimitSet`` into
        constraint rows on its stations.

        Parameters
        ----------
        space : Space
            The space the path is given in, for example ``robot.config()``:
            the path then gives the joint positions.
        source : Path | tuple
            A ``Path``, which the instance can evaluate anywhere in its range,
            or a tuple of derivatives ``(q, dq, ddq)`` or
            ``(q, dq, ddq, dddq)`` with respect to ``s``, each a
            two-dimensional array shaped ``(space.dim, len(s))``: one column
            per station. A ``None`` ``dddq`` means no third derivatives, as
            ``PathInstance.eval`` returns it. Jerk limits need ``dddq`` or a
            path with third derivatives.
        s : ArrayLike
            Strictly increasing, finite path parameters of the stations; at
            least one.
        idx_s_start : int, default=0
            Station id of the first station. Station ids say where the path
            lies within a longer one, whose ``Constraints`` grow batch by
            batch: ``Constraints.add_limits`` puts the rows at these ids. For
            the batch after the last one, pass ``constraints.idx_s_end``.
        path_regularity_tol : float | None, default=None
            Tolerance of the path regularity check that problems run on the
            instance: finite and non-negative, or ``inf`` to skip the check.
            ``None`` uses the default, ``0.2``.

        Returns
        -------
        PathInstance
            The stations and the path on them. It shares the robot and the
            path, and keeps working after the caller drops them.

        Raises
        ------
        ValueError
            If an array has the wrong shape or ``s`` is not finite.
        TypeError
            If ``space`` is not a ``Space``, or ``source`` is neither a
            ``Path`` nor a tuple of arrays.
        CoppError
            If ``space`` belongs to another robot, ``s`` is empty or not
            strictly increasing, the path does not cover ``s`` or has the
            wrong dimension, the derivatives are not finite, the station ids
            exceed the range of integers, or ``path_regularity_tol`` is
            negative or ``NaN``. An exception raised by a path evaluator is
            raised unchanged.
        """
        ...


class LimitSet:
    """Limits in physical terms: how fast a machine, a tool, or a process may
    move.

    A set holds any number of limits. ``add_kinematic`` bounds the motion in
    one space of the robot, and ``add_dynamic`` bounds the torque. Limits may
    overlap: each one gives its own constraint rows, so the stricter limit
    holds.

    Bound at least the velocity and the acceleration of every joint. Without
    acceleration or torque limits, the speed jumps between neighboring
    stations, for example from rest to full speed. When no limit bounds the
    motion at some station, the solver raises an error.

    A set belongs to one robot, but it knows no path and no station, so it
    serves any number of paths of this robot. It becomes constraint rows on
    the stations of a ``PathInstance`` in one of two ways:

    - ``PathInstance.generate_constraints`` creates the ``Constraints`` of one
      path;
    - ``Constraints.add_limits`` adds rows to existing constraints, for new
      stations after the last one or for stations that are there already.

    Mistakes are reported as early as they can be known:

    - When a limit is added: a space of another robot, a wrong number of
      values, an upper value that is not positive, a lower value that is not
      negative, or ``NaN``.
    - When the set becomes constraint rows: a piecewise bound that does not
      cover the stations, a per-station bound without one column per station,
      or a wrong value from a bound function.

    Parameters
    ----------
    robot : Robot
        The robot whose paths the limits bound.
    """

    def __init__(self, robot: Robot) -> None:
        ...

    @property
    def robot(self) -> Robot:
        """The robot whose paths the limits bound."""
        ...

    @property
    def is_empty(self) -> bool:
        """Whether the set has no limits."""
        ...

    def add_kinematic(self, space: Space, limits: KinematicLimits) -> LimitSet:
        """Bound the motion in ``space``.

        Parameters
        ----------
        space : Space
            The space the limits bound, for example ``robot.config()``.
        limits : KinematicLimits
            The bounds; see ``KinematicLimits``.

        Returns
        -------
        LimitSet
            This set, so that calls can be chained.

        Raises
        ------
        CoppError
            If ``space`` belongs to another robot, a bound has the wrong
            number of values, an upper value is not positive, a lower value is
            not negative, or a value is ``NaN``. The set is then unchanged.
        """
        ...

    def add_dynamic(self, limits: TorqueLimits) -> LimitSet:
        """Bound the torque that the dynamics of the robot give.

        The torques come from the inverse dynamics given to the robot;
        ``PointMass`` gives ``tau = ddq``. The robot needs the dynamics when
        the rows are generated, not yet when the limit is added.

        Parameters
        ----------
        limits : TorqueLimits
            The bounds; see ``TorqueLimits``.

        Returns
        -------
        LimitSet
            This set, so that calls can be chained.

        Raises
        ------
        CoppError
            If the bound does not have one value per joint, an upper value is
            not positive, a lower value is not negative, or a value is ``NaN``.
            The set is then unchanged.
        """
        ...

    def copy(self) -> LimitSet:
        """Return a copy of the set, with the same limits.

        The copy and the set change independently, so one set can be the
        common part of several: copy it, then add the limits that differ.
        """
        ...

    def __copy__(self) -> LimitSet:
        """Return a copy of the set, as ``copy`` does."""
        ...


class PathInstance:
    """A path of a robot on a grid of stations.

    ``Robot.track`` creates it. The instance holds the path and what follows
    from the path and the robot: the path parameter ``s`` and the id of every
    station, the derivatives of the path at every station, and the path
    itself, for ``eval``. It holds no limits and no constraint rows, and it
    never changes.

    ``generate_constraints`` turns a ``LimitSet`` into the constraint rows of
    this path, and ``Constraints.add_limits`` adds further rows. Both only
    read the instance, so one instance serves any number of limit sets.

    Give a problem the instance and its rows as a pair,
    ``(instance, constraints)``. The problem then checks that the path is
    regular enough to be time-parameterized, and takes the torque coefficients
    of COPP objectives from the instance.

    The instance shares the robot and the path, so it keeps working after the
    caller drops them. For online planning, create one instance per batch of
    stations, and number them with the ``idx_s_start`` argument of
    ``Robot.track``.
    """

    @property
    def robot(self) -> Robot:
        """The robot of this instance."""
        ...

    @property
    def source(self) -> Space:
        """The space the path is given in."""
        ...

    @property
    def dim(self) -> int:
        """Number of joints of the robot."""
        ...

    @property
    def len(self) -> int:
        """Number of stations, at least one."""
        ...

    @property
    def idx_s_start(self) -> int:
        """Station id of the first station, ``0`` unless ``Robot.track`` got
        another ``idx_s_start``."""
        ...

    @property
    def s(self) -> NDArray[np.float64]:
        """The path parameters of the stations, in increasing order.

        A fresh NumPy array is returned on each access.
        """
        ...

    @property
    def path_regularity_tol(self) -> float:
        """Tolerance of the path regularity check that problems run on this
        instance; ``inf`` skips the check.

        It is set by the ``path_regularity_tol`` argument of ``Robot.track``
        and defaults to ``0.2``.
        """
        ...

    def __len__(self) -> int:
        ...

    def check_path_regularity(
        self,
        idx_s_start: int | None = None,
        idx_s_final: int | None = None,
        order: int = 2,
        tol: float | None = None,
    ) -> None:
        """Check that the path is regular enough for a problem of ``order`` on
        the stations ``[idx_s_start, idx_s_final]``.

        A second-order problem needs a path with a continuous first
        derivative and a bounded second derivative; a third-order problem
        also needs a continuous second derivative. The solvers see the
        derivatives only at the stations, so both requirements are tested
        interval by interval: the trapezoidal step of the next derivative
        must reproduce the change across the interval, within ``tol`` times
        the derivative scale. The test of the second derivative needs third
        derivatives, which the instance has once a jerk limit needed them, or
        when the given derivatives include them; otherwise only the first
        test runs. Problems run this check with ``path_regularity_tol``.

        Parameters
        ----------
        idx_s_start, idx_s_final : int | None, default=None
            Station ids of the first and the last station, both included.
            ``None`` means the first and the last station of the instance.
        order : int, default=2
            ``2`` or ``3``: the order of the problem.
        tol : float | None, default=None
            Tolerance; ``None`` uses ``path_regularity_tol``.

        Raises
        ------
        ValueError
            If ``idx_s_final < idx_s_start``.
        CoppError
            If the path is not regular, the stations are not in the instance,
            or ``order`` or ``tol`` is invalid. The message names the interval
            and the remedy.
        """
        ...

    def eval(
        self,
        space: Space,
        s: ArrayLike,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64] | None,
    ]:
        """Evaluate the path in ``space`` at the parameters ``s``, with
        derivatives with respect to ``s``.

        For example, after solving, evaluate the configuration space on a time
        grid to get the commands of every axis. ``s`` needs no order. A
        ``Path`` source is evaluated anywhere in its range; derivatives given
        as arrays are known only at their stations.

        Parameters
        ----------
        space : Space
            The space to evaluate in, for example ``robot.config()``.
        s : ArrayLike
            Finite parameters to evaluate.

        Returns
        -------
        tuple
            ``(q, dq, ddq, dddq)``: arrays shaped ``(space.dim, len(s))`` of
            the position and its derivatives with respect to ``s``, one column
            per value of ``s``. ``dddq`` is ``None`` when the source has no
            third derivatives.

        Raises
        ------
        ValueError
            If ``s`` is not finite.
        CoppError
            If ``space`` belongs to another robot, or a parameter is outside
            the path or not a station of given derivatives. An exception
            raised by a path evaluator is raised unchanged.
        """
        ...

    def generate_constraints(self, limits: LimitSet) -> Constraints:
        """Turn limits into constraint rows on every station of this path.

        The rows carry the station ids of the instance and refer to neither
        the instance nor the limits. Give a problem both the instance and the
        rows, ``(instance, constraints)``: it then checks that the path can be
        time-parameterized, and its objectives may use the torque. From the
        ``Constraints`` object alone, it reads only the rows.

        To add further limits to the rows, or the stations of the next path,
        use ``Constraints.add_limits``.

        Parameters
        ----------
        limits : LimitSet
            The limits, of the robot of this instance.

        Returns
        -------
        Constraints
            The constraint rows on the stations of this path.

        Raises
        ------
        CoppError
            The errors of ``Constraints.add_limits``.
        """
        ...

    def torque_coefficients(
        self,
        idx_s_start: int | None = None,
        idx_s_final: int | None = None,
    ) -> TorqueCoefficients:
        """Return the torque coefficients of the robot dynamics on the stations
        ``[idx_s_start, idx_s_final]``.

        A problem given the instance takes them by itself. Call this when a
        COPP problem reads a ``Constraints`` object alone and an objective
        uses torque, and pass the result to the problem as
        ``torque_coefficients``. Coefficients that a torque limit computed are
        copied from the instance; the others are computed from the robot
        dynamics.

        Parameters
        ----------
        idx_s_start, idx_s_final : int | None, default=None
            Station ids of the first and the last station, both included.
            ``None`` means the first and the last station of the instance.

        Returns
        -------
        TorqueCoefficients
            The coefficients ``A_k``, ``B_k``, and ``G_k`` of
            ``tau_k = A_k * a_k + B_k * b_k + G_k`` on these stations.

        Raises
        ------
        ValueError
            If ``idx_s_final < idx_s_start``.
        CoppError
            If the robot has no inverse dynamics, a station is not in the
            instance, or the dynamics fail at a station. An exception raised by
            the inverse dynamics is raised unchanged.
        """
        ...


class TorqueCoefficients:
    """Torque coefficients on consecutive stations.

    At station ``k`` the joint torque is affine in ``a_k = (ds/dt)^2`` and
    ``b_k = d2s/dt2``::

        tau_k = A_k * a_k + B_k * b_k + G_k

    Column ``j`` of ``a``, ``b``, and ``g`` holds ``A_k``, ``B_k``, and
    ``G_k``, where ``k = idx_s_start + j`` is the station id.

    A COPP problem computes the coefficients from the robot dynamics when its
    input has a ``PathInstance``. When the input is a ``Constraints`` object
    alone and an objective uses torque, pass the coefficients to the problem
    as ``torque_coefficients``, for example the ones
    ``PathInstance.torque_coefficients`` returns. For a problem whose stations
    come from several path instances, join the arrays of their coefficients
    column by column. The object is immutable.

    Parameters
    ----------
    idx_s_start : int
        Station id of the first column.
    a, b, g : ArrayLike
        Two-dimensional arrays of one shape ``(dim, n)``, with ``dim`` the
        number of joints and ``n`` the number of stations: one column per
        station.

    Raises
    ------
    ValueError
        If an argument is not a two-dimensional float64 array.
    CoppError
        If the three arrays differ in shape, have no rows, or hold a value
        that is not finite.
    """

    def __init__(
        self,
        idx_s_start: int,
        a: ArrayLike,
        b: ArrayLike,
        g: ArrayLike,
    ) -> None:
        ...

    @property
    def idx_s_start(self) -> int:
        """Station id of the first column."""
        ...

    @property
    def dim(self) -> int:
        """Number of joints, the number of rows of each array."""
        ...

    @property
    def len(self) -> int:
        """Number of stations covered."""
        ...

    @property
    def a(self) -> NDArray[np.float64]:
        """Coefficients ``A_k`` of ``a_k``, shaped ``(dim, len)`` with one column
        per station.

        A fresh NumPy array is returned on each access.
        """
        ...

    @property
    def b(self) -> NDArray[np.float64]:
        """Coefficients ``B_k`` of ``b_k``, shaped ``(dim, len)`` with one column
        per station.

        A fresh NumPy array is returned on each access.
        """
        ...

    @property
    def g(self) -> NDArray[np.float64]:
        """Constant terms ``G_k``, shaped ``(dim, len)`` with one column per
        station.

        A fresh NumPy array is returned on each access.
        """
        ...

    def __len__(self) -> int:
        ...
