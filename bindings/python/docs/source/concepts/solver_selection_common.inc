The Python namespaces follow the Rust solver-module layout:

.. list-table::
   :header-rows: 1

   * - Problem class
     - Python modules
     - Typical output
     - Use when
   * - TOPP2
     - ``copp.solver.topp2_ra``
     - ``a`` profile
     - You need a fast time-optimal baseline under second-order constraints.
   * - TOPP2 / COPP2
     - ``copp.solver.reach_set2``
     - ``ReachSet2`` with bounds ``a_min`` and ``a_max``
     - You need the reachable interval at each station.
   * - COPP2
     - ``copp.solver.copp2_socp``
     - ``a`` profile
     - You need convex objectives under second-order constraints.
   * - TOPP3
     - ``copp.solver.topp3_lp``, ``copp.solver.topp3_socp``
     - ``Profile3rd(a, b)``
     - You need jerk-aware time-optimal timing.
   * - COPP3
     - ``copp.solver.copp3_socp``
     - ``Profile3rd(a, b)``
     - You need jerk-aware convex-objective timing.
   * - TOPP3 / COPP3
     - ``copp.solver.scp``
     - ``ScpResult`` with the profile in ``result.profile``
     - You want ``ScpSolver`` to build the reference profile or refine it over several solves.

Recommended Starting Points
---------------------------

Use ``copp.solver.topp2_ra.solve`` first when you need a robust second-order
baseline or a seed for a third-order run. It is the simplest solver to get
working because it needs only constraint rows (a ``Constraints`` object, alone
or with its path instance), an interval, and boundary values for ``a``.

Use ``copp.solver.topp3_socp`` when you want the best third-order optimality
of the open-source solvers and can afford a conic solve.
``copp.solver.scp.ScpSolver.topp3_socp`` computes the reference profile with
TOPP2-RA by itself; before the ``solve`` of the module, first call
``copp.solver.topp2_ra.solve`` to build ``a_linearization``.

Use ``copp.solver.topp3_lp.solve`` as a faster approximation only after
benchmarking on your own paths. It can be attractive when jerk bounds are
loose, but it can be suboptimal when jerk limits are tight.

Use ``copp.solver.copp2_socp.solve`` or ``copp.solver.copp3_socp.solve`` when
traversal time is not the only objective. These solvers accept objective
descriptors such as
``Time``, ``ThermalEnergy``, ``TotalVariationTorque``, and ``Linear``.
COPP2-SOCP and COPP3-SOCP use absolute torque differences for
``TotalVariationTorque``.

Repeated Third-Order Solves
---------------------------

A third-order solve needs a reference profile of :math:`a = \dot{s}^2`.
Sequential convex programming (SCP) computes the first reference with
TOPP2-RA and then solves again around each new profile.
``copp.solver.scp.ScpSolver`` does this with the solver that each method
names, and is the recommended way to solve a third-order problem. Several
runs can share one solver, for example a time-optimal profile first and then
a smoother one that starts from it: it keeps the reference and the last
result between calls. See :doc:`../api/scp`.

Strict and Expert APIs
----------------------

Clarabel-backed solvers have two forms:

.. code-block:: python

   profile = copp.solver.topp3_socp.solve(problem, options)
   result = copp.solver.topp3_socp.solve_expert(problem, options)

The strict form returns a profile or raises ``CoppError`` when no accepted
profile is available. The expert form returns raw solver diagnostics so you can
inspect ``solver_status``, residuals, objective values, and whether
``result.profile`` is present.

Reachability Artifacts
----------------------

The second-order reachability solvers expose intermediate data because it is
often useful for debugging feasibility. ``copp.solver.reach_set2.backward`` and
``copp.solver.reach_set2.bidirectional`` return one-dimensional lower/upper
intervals for ``a``.
