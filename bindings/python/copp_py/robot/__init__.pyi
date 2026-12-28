"""Robot models, paths, and limits.

Three objects describe what to plan. ``Robot`` is the model: its configuration
space, a ``Space``, and its inverse dynamics. ``PathInstance`` is one path of
the robot on a grid of stations, created by ``Robot.track``; it holds no
limits. ``LimitSet`` holds limits in physical terms, ``KinematicLimits`` and
``TorqueLimits`` with ``Bound`` and ``SignedBound`` values; it knows no path,
so one set serves any number of paths of the robot.

``PathInstance.generate_constraints`` turns a limit set into the constraint
rows of a path, a ``Constraints`` object. A solver problem reads the path and
its rows as a pair.

``TorqueCoefficients`` holds the terms of the inverse dynamics along a path.
``PathInstance.torque_coefficients`` computes them, and an objective that
depends on the torques can read them from a problem that has no path instance.
"""

from .._native import (
    Bound as Bound,
    KinematicLimits as KinematicLimits,
    LimitSet as LimitSet,
    PathInstance as PathInstance,
    PointMass as PointMass,
    Robot as Robot,
    SignedBound as SignedBound,
    Space as Space,
    TorqueCoefficients as TorqueCoefficients,
    TorqueLimits as TorqueLimits,
)

__all__: list[str]
