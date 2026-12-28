Optimal Path Parameterization
=============================

COPP solves optimal path-parameterization problems. The geometric path is fixed:

.. math::

   q = q(s),\qquad s \in [s_0, s_f].

The solver chooses a monotone time law ``s(t)`` so that the executed trajectory
``q(s(t))`` satisfies the configured limits. This separation is useful in
robotics because geometric planning and timing can be handled independently:
the COPP stage never moves the path away from ``q(s)``.

Second-Order Variables
----------------------

For velocity, acceleration, and many torque constraints, the useful path-domain
variables are

.. math::

   a(s) = \dot{s}^2,\qquad b(s) = \ddot{s}.

The chain rule gives

.. math::

   \dot{q} = q_s \dot{s},

and

.. math::

   \ddot{q} = q_{ss}\dot{s}^2 + q_s\ddot{s}
            = q_{ss}a + q_s b.

After sampling the path, second-order limits are stored as rows of the form

.. math::

   u_i(s_k)a_k + v_i(s_k)b_k \le h_i(s_k),

plus first-order upper bounds on ``a``. TOPP2/COPP2 solvers optimize over this
state and return a node-based ``a`` profile.

Third-Order Variables
---------------------

Third-order solvers add a control-like term

.. math::

   c(s) = \frac{\dddot{s}}{\dot{s}},

which is convenient when working in the path domain. Jerk-level rows use the
sampled form

.. math::

   \sqrt{a_k}\,(r_i a_k + s_i b_k + t_i c_k + d_i) \le f_i.

Because these rows depend on ``sqrt(a)``, the Python TOPP3/COPP3 problem
descriptors require an ``a_linearization`` profile. A common practical pattern
is:

1. Solve TOPP2-RA to obtain a feasible second-order seed ``a``.
2. Build a TOPP3 or COPP3 problem with that seed as ``a_linearization``.
3. Optionally pass the seed as ``amax_substitute`` as well: the problem reads
   it as the first-order upper bounds :math:`a_k \le a_{\max,k}`, which
   tightens the linearized jerk rows.
4. Rebuild the third-order problem with the previous third-order solution when
   running a second refinement iteration, passing its ``a`` as
   ``a_linearization`` and its ``b`` as ``b_linearization``.

``copp.solver.scp.ScpSolver`` runs this pattern by itself, without an
``a_linearization``, and is the recommended way to solve a third-order
problem; see :ref:`Sequential Convex Programming <scp>`.

Problem Descriptors and Live Data
---------------------------------

Python ``Problem`` objects are lightweight descriptors over live constraint
rows. Every problem stores a reference to its ``input``: a ``Constraints``
object, alone or as the pair ``(instance, constraints)`` with the path instance
whose stations it describes. COPP problems also store Python-owned objective
descriptors. Problems do not copy the rows. If you change the referenced rows
after constructing the problem, for example with ``Constraints.add_limits`` or
``Constraints.add_constraint_1st``, later ``validate()`` and solver calls use
the current contents.

The descriptor configuration itself is immutable. To change an interval,
boundary value, objective list, or third-order linearization profile, construct
a new problem object.

For third-order problems, construction follows the Rust
``build_with_linearization()`` model. ``Topp3Problem`` and ``Copp3Problem``
copy the supplied ``a_linearization`` into the descriptor, then build a Rust
problem that linearizes the jerk constraints into affine rows of its own. The
referenced rows are only read, and the descriptor keeps no linearized rows.
Calling ``validate()`` or a third-order solver later linearizes again against
the current rows and the descriptor's copied ``a_linearization``.

When refining a third-order solve with a new profile, build a new descriptor:

.. code-block:: python

   problem = copp.solver.topp3_socp.Problem(
       (instance, constraints),
       profile.a,
       idx_s_start=0,
       a_boundary=(0.0, 0.0),
       b_boundary=(0.0, 0.0),
       b_linearization=profile.b,
   )

``b_linearization`` selects adaptive linearization: each jerk row is anchored
where it is nearly active at the feasible state ``(profile.a, profile.b)``. It
must be the ``b`` of the same third-order profile, never a TOPP2 ``b``, and is
most useful when ``a`` approaches zero. Omit it to linearize every row directly
at ``a_linearization``.

TOPP vs COPP
------------

TOPP means time-optimal path parameterization. The objective is traversal time:

.. math::

   J = t_f.

COPP means convex-objective path parameterization. The solver optimizes a
weighted convex objective over the path-domain profile. In Python, objective
terms are created under ``copp.objective``:

.. code-block:: python

   objectives = [
       copp.objective.Time(1.0),
       copp.objective.ThermalEnergy(0.1, normalize),
   ]

The same path and constraints can therefore be used for time-optimal planning
or for application-specific convex cost tradeoffs.

Python Data Contract
--------------------

Numerical inputs accept NumPy-compatible ``ArrayLike`` values and are copied
into contiguous ``float64`` buffers at the native extension boundary. Most sampled
matrices default to ``sample_major`` layout:

.. code-block:: text

   shape = (n_samples, dim)

The alternative ``dim_major`` layout stores dimensions first:

.. code-block:: text

   shape = (dim, n_samples)

Both layouts are accepted where the API exposes a ``layout`` argument. New
Python code should use the default ``sample_major`` layout unless it is sharing
arrays directly with an external dim-major pipeline.
