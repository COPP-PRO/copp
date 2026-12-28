Exception Model
---------------

Python wrapper argument errors use ordinary Python exceptions such as
``ValueError``. Examples include invalid array dtype/shape, mutually exclusive
keyword arguments, or unsupported string tokens.

Errors returned by the solver core use ``CoppError`` and its typed subclasses.
These usually mean the path, constraints, solver options, or numerical backend
rejected an otherwise well-formed Python call.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Exception
     - Meaning
   * - ``PathError``
     - A path cannot be built or evaluated.
   * - ``ConstraintError``
     - Stations or constraint rows cannot be stored or read.
   * - ``InfeasibleError``
     - A solver reports that the problem is infeasible: the limits, the
       boundary values, and the path admit no motion together.
   * - ``UnboundedError``
     - A solver reports that the problem is unbounded, for example because no
       limit bounds the speed at a station.
   * - ``SolverError``
     - A solver fails at run time: the Clarabel backend reported an error, or
       ended with a status that the options do not accept.
   * - ``CoppError``
     - Any other error of the solver core, such as an invalid option. It is
       the base class of the exceptions above.

A solver of the Clarabel backend reports an infeasible or unbounded problem as
a ``SolverError`` whose message names the Clarabel status, for example
``PrimalInfeasible``. Catch ``CoppError`` to handle every failure of a solve:

.. code-block:: python

   try:
       a = copp.solver.topp2_ra.solve(problem)
   except copp.InfeasibleError:
       ...  # loosen the limits or the boundary values
   except copp.CoppError as error:
       print(f"solve failed: {error}")

Verbosity
---------

Most option objects accept ``verbosity``. You may pass either an enum value or a
string:

.. code-block:: python

   options = copp.solver.copp3_socp.Options(verbosity="summary")

The accepted strings are ``"silent"``, ``"summary"``, ``"debug"``, and
``"trace"``. |verbosity-guidance|

Message Destination
-------------------

Solver messages are printed to the standard output of the process by default.
``copp.set_verbosity_output("log")`` sends them to the Python logger named
``copp_py`` instead:

.. code-block:: python

   import logging

   logging.basicConfig(level=logging.INFO)
   copp.set_verbosity_output("log")

``copp.set_verbosity_log_file(path)`` appends them to a file, one line per
message with the local time and the level:

.. code-block:: python

   copp.set_verbosity_log_file("logs/copp.log")

The choice holds for the whole process and for every solver, and
``copp.verbosity_output()`` returns it. The default destination is the output
stream of the operating system process, not ``sys.stdout``: a Jupyter notebook,
or a test runner that captures ``sys.stdout``, does not show the messages. Use
the logger there.

Clarabel Strict vs Expert Calls
-------------------------------

Strict Clarabel-backed calls return only an accepted high-level profile:

.. code-block:: python

   profile = copp.solver.copp3_socp.solve(problem, options)

Expert calls expose raw diagnostics:

.. code-block:: python

   result = copp.solver.copp3_socp.solve_expert(problem, options)
   print(result.solver_status)
   print(result.iterations)
   print(result.r_prim, result.r_dual)

If ``result.profile`` is ``None``, Clarabel did not produce a profile accepted
by the configured status policy. The raw status and residuals are still useful
for tuning tolerances or debugging scaling.

Reachability Debugging
----------------------

For TOPP2, inspect ``ReachSet2.a_min`` and ``ReachSet2.a_max`` to find where
|reachability-guidance|
