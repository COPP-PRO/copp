TOPP3-LP
========

TOPP3-LP solves the third-order time-optimal problem with the Clarabel LP
backend. It is the cheapest open-source third-order method, and a good choice
when solve speed matters more than the last percent of traversal time; use
:doc:`topp3_socp` when solution quality matters more.

A third-order solve needs a reference profile of :math:`a = \dot{s}^2`,
around which the jerk rows are linearized. The example uses
``copp.solver.scp.ScpSolver``, the recommended way: given no reference,
TOPP2-RA computes one, and its ``topp3_lp`` method linearizes the jerk rows
around it. With
``ScpOptions(amax_substitute=True)`` every solve also reads the TOPP2-RA
profile as the first-order upper bounds :math:`a_k \le a_{\max,k}`, which
tightens the linearized jerk rows. ``ScpOptions(max_iterations=5)`` would
repeat the solve up to five times, each time around the profile of the solve
before it; the result reports the number of solves and the rule that stopped
the run.

To control every step yourself, build a ``Problem`` with your own
``a_linearization`` and call ``solve``. When the reference comes from a
third-order solution, pass its ``b`` as ``b_linearization`` together with its
``a`` to linearize the jerk rows adaptively at that feasible state; see
:doc:`../how_to/paths_and_constraints`.

``ScpSolver.topp3_lp`` returns an ``ScpResult``, whose ``profile`` is the
``Profile3rd`` of the last solve. ``solve`` returns a ``Profile3rd`` directly.
Use ``solve_expert`` when you need raw Clarabel status, residuals, primal/dual
vectors, or accepted-profile checks.

Runnable Example
----------------

.. literalinclude:: ../../../examples/solvers/topp3_lp.py
   :language: python
   :linenos:

Related API
-----------

See :meth:`copp_py.solver.scp.ScpSolver.topp3_lp`,
:func:`copp_py.solver.topp3_lp.solve`,
:func:`copp_py.solver.topp3_lp.solve_expert`, and the Clarabel reference in
:doc:`../api/clarabel`.
