Robot, Limits, Path Instances, and Constraints
==============================================

``Robot`` is the model: the number of joints and the optional inverse
dynamics. Torque limits and torque objectives need the inverse dynamics;
``PointMass`` gives :math:`\tau = \ddot{q}`. ``Robot.track`` puts a path on a grid of stations and returns a
``PathInstance``. ``LimitSet`` holds the limits on the spaces of a robot, and
``PathInstance.generate_constraints`` turns a limit set into the constraint
rows of a path, a ``Constraints`` object. Solver problems read the rows, alone
or together with their path instance. Use ``Constraints`` directly when you
write path-domain rows by hand.

Limits are ``KinematicLimits`` and ``TorqueLimits`` objects. Each of their
fields is a ``SignedBound``, the upper and lower ``Bound`` of a quantity.
Wherever a bound is expected, a number, a sequence with one value per joint,
or a two-dimensional array with one column per station works directly. See
:doc:`../how_to/paths_and_constraints` for the workflow.

``Constraints.exceed_topp2`` and ``Constraints.exceed_topp3`` audit a solved
profile against the rows and return maximum violation
magnitudes. Each value is ``<= 0`` when the profile is feasible and positive
when violated. A solver meets active limits only within its tolerance, so
compare the values with a small positive tolerance rather than with zero. All
values are ``NaN`` when fewer than two stations are given,
the station range is unavailable, the station grid is not strictly increasing,
the profile shapes are inconsistent, or the profile contains non-finite values.

``TorqueCoefficients`` holds the terms of the inverse dynamics on the stations
of a path. A problem that reads a path instance computes them by itself. A
COPP problem that reads a ``Constraints`` object alone takes them as
``torque_coefficients`` when an objective uses torque;
``PathInstance.torque_coefficients`` returns them for one path instance.

.. autoclass:: copp_py.robot.Robot
   :members:

.. autoclass:: copp_py.robot.PointMass
   :members:

.. autoclass:: copp_py.robot.Space
   :members:

.. autoclass:: copp_py.robot.LimitSet
   :members:

.. autoclass:: copp_py.robot.PathInstance
   :members:

.. autoclass:: copp_py.robot.KinematicLimits
   :members:

.. autoclass:: copp_py.robot.TorqueLimits
   :members:

.. autoclass:: copp_py.robot.SignedBound
   :members:

.. autoclass:: copp_py.robot.Bound
   :members:

.. autoclass:: copp_py.robot.TorqueCoefficients
   :members:

.. autoclass:: copp_py.constraints.Constraints
   :members:
