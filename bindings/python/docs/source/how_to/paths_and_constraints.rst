Build Paths and Constraints
===========================

Path Options
------------

Use ``Path.from_waypoints_interpolating`` when your path is a sequence of
waypoints that it must pass through exactly. ``Path.from_waypoints`` is an
equivalent alias with the same arguments. The default Python matrix layout is
``sample_major``:

.. code-block:: text

   waypoints.shape == (n_points, dim)

Use ``Path.from_waypoints_fitting`` when the waypoints are noisy samples or a
dense programmed polyline that only needs to be followed within a tolerance.
It fits an adaptive nonuniform C4 quintic B-spline and does not pass through
interior waypoints: each selected axis may deviate from the piecewise-linear
reference polyline through the waypoints by at most its tolerance, audited at
the same path parameter over every complete reference interval. Endpoints are
retained, and unselected axes keep interpolating every waypoint. Tolerances
are in each axis's input units, and a per-axis tolerance array follows the
order of ``axes``:

.. code-block:: python

   path = copp.Path.from_waypoints_fitting(
       waypoints,
       tolerance=[1e-3, 1e-2],
       axes=[0, 3],  # 0-based path dimensions
   )
   report = path.smoothing_report
   assert (report.max_errors <= [1e-3, 1e-2]).all()

``path.smoothing_report`` is ``None`` for paths that were not fitted. Fitting
failures, such as a tolerance that cannot be met within ``max_segments``,
raise ``PathError``.

.. note::

   Both waypoint constructor families are unstable: their names, signatures,
   and configuration types (``SplineConfig`` and ``SmoothingConfig``) may
   change as more waypoint algorithms are added.

Use ``Path.from_evaluator_2nd`` or ``Path.from_evaluator_3rd`` when you already
have analytic derivatives. The evaluator receives a one-dimensional ``float64``
array of path parameters and returns contiguous arrays in the selected layout.

Use ``Path.from_jax``, ``Path.from_autograd``, ``Path.from_casadi``, or
``Path.from_sympy`` when you want Python to differentiate a scalar-parametric
function or symbolic expression. These optional backends are imported lazily
only when the corresponding constructor is called.

Path Evaluation
---------------

Path evaluation methods return a consistent ``PathDerivatives`` object rather
than switching between arrays and tuples. For position-only evaluation,
``evaluate_q`` fills only the ``q`` field:

.. code-block:: python

   out = path.evaluate_q(s)
   q = out.q
   assert out.dq is None
   assert out.ddq is None
   assert out.dddq is None

Higher-order calls fill the corresponding derivative fields on the same result
type:

.. code-block:: python

   out = path.evaluate_up_to_2nd(s)
   q = out.q
   dq = out.dq
   ddq = out.ddq

Robot, Path Instance, and Limit Set
-----------------------------------

Three objects describe what to plan:

- A ``Robot`` is the model: ``dim`` joints and optional inverse dynamics,
  which torque limits and torque objectives need. Its configuration space ``robot.config()`` has the joint positions ``q`` as
  coordinates.
- A ``PathInstance`` is one path of the robot on a grid of stations, created
  by ``Robot.track``. It holds the derivatives of the path at the stations,
  and no limits.
- A ``LimitSet`` holds limits in physical terms. It knows no path, so one set
  serves any number of paths of the robot.

A station is a value of the path parameter ``s`` at which the limits are
enforced. With more stations, the limits are also met more closely between
them, and the solve takes longer. ``PathInstance.generate_constraints`` turns
a limit set into the constraint rows of a path, a ``Constraints`` object: the
inequalities that the limits give at the stations. A solver problem reads the
path and its rows as a pair:

.. code-block:: python

   robot = copp.Robot(dim)
   instance = robot.track(robot.config(), path, s)

   limits = copp.LimitSet(robot)
   limits.add_kinematic(
       robot.config(),
       copp.KinematicLimits(
           component_velocity=(upper, lower),
           component_acceleration=(upper, lower),
           component_jerk=(upper, lower),
       ),
   )
   constraints = instance.generate_constraints(limits)

   problem = copp.solver.topp2_ra.Problem(
       (instance, constraints),
       idx_s_interval=(0, len(instance) - 1),
       a_boundary=(0.0, 0.0),
   )

``KinematicLimits`` bounds the time derivatives of every joint ``i`` at every
station. Each field is optional:

- ``component_velocity``: :math:`v_i^{\min}(s) \le \dot{q}_i \le v_i^{\max}(s)`;
- ``component_acceleration``:
  :math:`a_i^{\min}(s) \le \ddot{q}_i \le a_i^{\max}(s)`;
- ``component_jerk``: :math:`j_i^{\min}(s) \le \dddot{q}_i \le j_i^{\max}(s)`.
  Jerk limits need third derivatives of the path.

``TorqueLimits`` bounds the joint torques given by the inverse dynamics,
:math:`\tau_i^{\min}(s) \le \tau_i \le \tau_i^{\max}(s)`; add it with
``LimitSet.add_dynamic``. The robot needs inverse dynamics when the limits
become constraint rows; see
:ref:`Inverse Dynamics <paths-inverse-dynamics>`.

Each field is a ``SignedBound(max, min)`` or a ``(max, min)`` tuple. Upper
values must be positive and lower values negative; an infinite value sets no
limit. ``SignedBound.symmetric(v)`` has the upper value :math:`v` and the
lower value :math:`-v`. The limits objects are immutable, and their
``with_*`` methods return a new object:

.. code-block:: python

   limits = copp.KinematicLimits().with_component_velocity(upper, lower)

``LimitSet.add_kinematic`` and ``LimitSet.add_dynamic`` check the values at
once and raise ``CoppError`` for a bound with the wrong number of values or
the wrong sign. Checks that need the stations, such as a piecewise bound that
does not cover them, come when the limits become rows. Both methods return the
set, so calls can be chained.

Bounds
------

Each side of a ``SignedBound`` is a ``Bound``. Wherever a bound is expected, a
number, a sequence, or a two-dimensional array works directly:

- a number: the same value for every joint at every station;
- a sequence or one-dimensional array of ``dim`` values: one value per joint;
- a two-dimensional array shaped ``(dim, len(s))``, or
  ``Bound.per_station(values)``: one value per joint and per station; column
  ``j`` holds at station ``j`` of the path instance whose rows are generated;
- ``Bound.piecewise(breaks, values)``: piecewise constant in ``s`` and the same
  for every joint; ``values[k]`` holds for ``breaks[k] <= s < breaks[k + 1]``,
  and the stricter of the two neighboring values holds at a break;
- ``Bound.function(f)``: ``f(s)`` returns one value per joint. It runs when the
  limits become rows, in ``PathInstance.generate_constraints`` and
  ``Constraints.add_limits``; an exception it raises reaches the caller
  unchanged.

.. code-block:: python

   limits = copp.KinematicLimits(
       component_velocity=copp.SignedBound.symmetric(1.0),
       component_acceleration=(
           copp.Bound.piecewise([0.0, 0.5, 1.0], [2.0, 1.0]),
           [-2.0, -2.0, -3.0],
       ),
       component_jerk=(
           copp.Bound.function(lambda s: [10.0 + s] * 3),
           -10.0,
       ),
   )

Path Sources
------------

``Robot.track(space, source, s)`` accepts a ``Path``, which the path instance
can evaluate anywhere in its range, or the derivatives of the path with respect
to ``s`` at the stations: a tuple ``(q, dq, ddq)`` or ``(q, dq, ddq, dddq)`` of
arrays shaped ``(dim, len(s))``, one column per station:

.. code-block:: python

   instance = robot.track(robot.config(), (q, dq, ddq, dddq), s)

These arrays are dim-major, unlike the ``sample_major`` default of ``Path``
evaluation. ``PathInstance.eval(space, s)`` returns ``(q, dq, ddq, dddq)`` in
the same layout; ``dddq`` is ``None`` when the source has no third derivatives.

A path instance never changes after it is created. Two keyword arguments of
``Robot.track`` set what it carries besides the path: ``idx_s_start`` is the
station id of its first station, ``0`` by default, and ``path_regularity_tol``
is the tolerance of the path regularity check that problems run on it,
``0.2`` by default.

Sharing
-------

A path instance shares the robot and the path, and a limit set shares the
robot; both keep working after the caller drops them. A limit set may grow at
any time. Constraints that were generated before keep their rows, and the next
``generate_constraints`` or ``add_limits`` call reads the set as it is then.
``LimitSet.copy()`` returns an independent set, for example to put the limits
of one path on top of limits that all paths share:

.. code-block:: python

   path_limits = limits.copy().add_dynamic(copp.TorqueLimits(torque=(tau, -tau)))
   constraints = instance.generate_constraints(path_limits)

Limits on a Part of a Path
--------------------------

``Constraints.add_limits(limits, path)`` adds the rows of a limit set on the
stations of a path instance. When the station ids of the instance name
stations that the constraints already hold, at the same path parameters, these
stations get more rows and the stricter limit holds. Track a short instance to
limit only a part of a path:

.. code-block:: python

   # Slow down on the stations 100 to 199.
   part = robot.track(robot.config(), path, s[100:200], idx_s_start=100)
   slow = copp.LimitSet(robot).add_kinematic(
       robot.config(),
       copp.KinematicLimits(component_velocity=(slow_upper, slow_lower)),
   )
   constraints.add_limits(slow, part)

On error, the constraints keep their rows.

Online Planning
---------------

Online planning grows one ``Constraints`` object batch by batch. Each batch of
new stations is a path instance of its own, numbered to continue the stations
of the constraints; ``add_limits`` then appends the stations with their rows.
``pop_front_n`` drops stations from the front, for example those already
solved:

.. code-block:: python

   constraints = first_batch.generate_constraints(limits)

   # For each batch of new stations s_next, all after the last station:
   batch = robot.track(
       robot.config(), path, s_next, idx_s_start=constraints.idx_s_end
   )
   constraints.add_limits(limits, batch)
   constraints.pop_front_n(n_done)
   idx_s_start, idx_s_end = constraints.idx_s_range

Stations keep their ids: ``idx_s_start`` grows as stations are dropped from
the front, ``idx_s_end`` is one past the last station, and problem intervals
use these ids. Each batch may bring its own limit set. A problem whose
stations come from several batches reads the ``Constraints`` object alone, or
a pair with one path instance that covers all of its stations.

When such a problem reads the ``Constraints`` object alone and an objective
uses torque, give it the torque coefficients of its stations.
``PathInstance.torque_coefficients`` returns those of one batch, and the
arrays of consecutive batches join column by column:

.. code-block:: python

   parts = [batch.torque_coefficients() for batch in batches]
   coefficients = copp.TorqueCoefficients(
       parts[0].idx_s_start,
       np.hstack([part.a for part in parts]),
       np.hstack([part.b for part in parts]),
       np.hstack([part.g for part in parts]),
   )
   problem = copp.solver.copp2_socp.Problem(
       constraints,
       copp.objective.ThermalEnergy(1.0, np.ones(robot.dim)),
       idx_s_interval=(idx_s_start, idx_s_end - 1),
       torque_coefficients=coefficients,
   )

Rows Written by Hand
--------------------

``Constraints`` also holds rows written by hand: ``append_s`` adds stations,
and ``add_constraint_1st``, ``add_constraint_2nd``, and ``add_constraint_3rd``
add rows, alone or on top of rows generated from limits. A problem built on a
``Constraints`` object alone skips the path regularity check, and COPP
objectives that use torque, such as ``ThermalEnergy`` and
``TotalVariationTorque``, need the pair with a path instance or torque
coefficients given to the problem as ``torque_coefficients``.

Problem Descriptors Reference Live Rows
---------------------------------------

Solver-specific ``Problem`` classes take as their ``input`` argument a
``Constraints`` object or a pair ``(instance, constraints)``, and keep a
reference to it. A problem therefore sees later changes to the rows, such as
rows added with ``Constraints.add_limits`` or by hand; it is not a frozen
snapshot:

.. code-block:: python

   problem = copp.solver.topp2_ra.Problem(
       (instance, constraints),
       idx_s_interval=(0, len(instance) - 1),
       a_boundary=(0.0, 0.0),
   )

   tighter = copp.LimitSet(robot).add_kinematic(
       robot.config(),
       copp.KinematicLimits(component_velocity=(new_upper, new_lower)),
   )
   constraints.add_limits(tighter, instance)
   problem.validate()  # validates against the updated rows

While a solver reads the rows, changing the constraints, for example from
another thread or from a callback, raises ``RuntimeError``.

With a pair, the instance must cover the stations of the problem, with equal
station ids at equal path parameters. The problem then checks that the path is
regular enough to be time-parameterized: the derivatives at neighboring
stations must be consistent with a continuous :math:`q'` for a second-order
problem, and also with a continuous :math:`q''` for a third-order one. A
corner or an unresolved cusp raises ``CoppError``; the message names the
stations and the remedy. The keyword ``path_regularity_tol`` of a problem
replaces the tolerance of the instance, and ``float("inf")`` skips the check.

The problem's own configuration is immutable. Build a new problem when changing
the interval, boundary values, objective list, third-order
``a_linearization``, or ``amax_substitute``.

Third-order problem construction and validation linearize the jerk constraints
around the problem's copied ``a_linearization``. As with Rust
``build_with_linearization()``, the affine rows belong to the problem being
solved: the referenced rows are only read, the descriptor keeps no linearized
rows, and each solver call linearizes again. To refine a third-order solution,
construct a new problem with the new ``profile.a``.

When that profile comes from a third-order solve, also pass
``b_linearization=profile.b``. Each jerk row is then anchored where it is
nearly active at the feasible state ``(profile.a, profile.b)``. This is
recommended when ``a`` spans a wide range, especially near zero. In direct
linearization, the finite, distinct jerk bounds of an axis share an anchor.
Adding their rows cancels ``b`` and ``c`` and gives the upper bound
``a[k] <= 3 * max(a_linearization[k], a_linearization_floor)``.
``b_linearization`` must have the same length as ``a_linearization`` and must
come from the same third-order profile;
a TOPP2 profile's ``b`` is discretized differently and must not be used. On
profiles well away from zero, the default direct linearization is cheaper and
nearly identical.

.. code-block:: python

   problem = copp.solver.topp3_lp.Problem(
       (instance, constraints),
       profile.a,
       a_boundary=(0.0, 0.0),
       b_boundary=(0.0, 0.0),
       b_linearization=profile.b,
   )

Third-order problems also accept ``amax_substitute``: one value per station of
the problem, read as the first-order upper bounds :math:`a_k \le a_{\max,k}`
in place of the bounds of the rows. A TOPP2-RA profile is a common choice,
because it tightens the linearized jerk rows. A value must not be ``NaN`` or
negative. The problem copies the values and the rows do not change, so
``Constraints.exceed_topp3`` still audits a profile against the bounds of the
rows.

.. code-block:: python

   a_seed = copp.solver.topp2_ra.solve(topp2_problem, copp.solver.topp2_ra.Options())
   problem = copp.solver.topp3_socp.Problem(
       (instance, constraints),
       a_seed,
       a_boundary=(0.0, 0.0),
       b_boundary=(0.0, 0.0),
       amax_substitute=a_seed,
   )

``copp.solver.scp.ScpSolver`` does these steps by itself and is the
recommended way to solve a third-order problem. It needs no
``a_linearization``: TOPP2-RA computes the first reference, and every later
solve linearizes around the profile of the solve before it. Each method
solves with the solver that it names. ``ScpOptions`` sets the largest number
of solves, the rule that stops a run, and ``amax_substitute``.

.. code-block:: python

   solver = copp.solver.scp.ScpSolver(
       (instance, constraints),
       (0, len(instance) - 1),
   )
   options_scp = copp.solver.scp.ScpOptions(
       max_iterations=5, amax_substitute=True
   )
   result = solver.topp3_socp(options_scp=options_scp)
   profile = result.profile

.. _paths-inverse-dynamics:

Inverse Dynamics
----------------

Torque limits and torque objectives need the inverse dynamics of the robot. A
robot built without them has no joint torques: a torque limit raises
``CoppError`` when it becomes constraint rows, and so does a problem with a
torque objective when it is built. When the torque of each joint is its
acceleration,

.. math::

   \tau = \ddot{q},

attach a point mass per joint:

.. code-block:: python

   robot = copp.Robot(dim, inverse_dynamics=copp.PointMass(dim))

The library computes these torques itself and calls no Python code. For the
torques of a real robot, construct ``Robot`` with a callable or with an object
that has an ``inverse_dynamics(q, dq, ddq)`` method:

.. code-block:: python

   def inverse_dynamics(q, dq, ddq):
       return tau

   robot = copp.Robot(dim, inverse_dynamics=inverse_dynamics)

The callback receives contiguous one-dimensional ``float64`` arrays of shape
``(dim,)`` and must return a value convertible to the same shape. The dynamics
are fixed for the life of the robot. The callback runs when torque limits or
torque objectives are evaluated on stations, and an exception it raises reaches
the caller unchanged.

The torques must have the form
``tau = M(q) ddq + C(q, dq) dq + g(q) + f(q, sgn(dq))``; the notes of
``Robot`` state the full rules. The friction ``f`` may only be Coulomb
friction, whose size may differ between the two directions of motion, or no
friction. Viscous friction, such as ``D dq``, is not supported. Here is a
Coulomb friction of 0.1 forward and 0.08 backward that is zero at rest:

.. code-block:: python

   friction = 0.1 * (dq > 1e-16) - 0.08 * (dq < -1e-16)
