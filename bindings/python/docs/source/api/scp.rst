.. _scp:

Sequential Convex Programming
=============================

.. automodule:: copp_py.solver.scp

A third-order problem is solved around a reference profile of
:math:`a = \dot{s}^2`: the solver linearizes the third-order constraints
around it. Sequential convex programming (SCP) computes the first reference
with TOPP2-RA and then solves again around each new profile. ``ScpSolver`` is
the recommended way to solve a third-order problem. It runs SCP on one
station interval of the same rows, with the solver that each method names:
``topp3_lp``, ``topp3_socp``, or ``copp3_socp``. ``ScpOptions`` sets how many
solves a run may do and when it stops; the default is a single solve. Every
call returns an ``ScpResult``.

The solver keeps two things between calls:

- The reference profile. Without ``a_ref``, the first call creates it with
  TOPP2-RA, and later calls start from the same reference. A call with
  ``update_reference=True`` replaces it by the ``a`` of its profile, so that
  the next call continues from there.
- The result of the last successful call, as ``ScpSolver.result``, and its
  profile, as ``ScpSolver.profile``. A failed call leaves both as they were,
  except a reference that TOPP2-RA created before the failure.

A typical use is a time-optimal profile first, then a smoother one that
starts from it:

.. code-block:: python

   from copp_py.solver.scp import ScpOptions, ScpSolver

   solver = ScpSolver((instance, constraints), (0, len(instance) - 1),
                      objectives=[copp.objective.Time(1.0)])
   fast = solver.topp3_socp(update_reference=True)
   smooth = solver.copp3_socp(options_scp=ScpOptions(max_iterations=5))
   profile = smooth.profile

The solver reads the rows at every call. ``topp3_lp`` and ``topp3_socp``
ignore the objectives; ``copp3_socp`` uses the objectives given at
construction, or those passed to the call. One call runs at a time: a second
call on the same solver while one runs raises ``RuntimeError``.

To run single steps by hand, build the problems yourself, as
:ref:`the TOPP3 page <api-topp3-scp>` shows.

.. autoclass:: copp_py.solver.scp.ScpSolver
   :members:

.. autoclass:: copp_py.solver.scp.ScpOptions
   :members:

.. autoclass:: copp_py.solver.scp.ScpResult
   :members:

.. autoclass:: copp_py.solver.scp.ScpStopReason
   :members:
