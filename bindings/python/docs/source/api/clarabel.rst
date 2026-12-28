Clarabel
========

.. currentmodule:: copp_py.clarabel

Clarabel-backed solvers expose strict APIs that return accepted profiles and
expert APIs that return raw status, residuals, objective values, and primal/dual
vectors for diagnostics.

``copp_py.clarabel`` also exports every class below under a short name:
``Options``, ``Settings``, ``SolverStatus``, ``DirectSolveMethod``,
``LinearSolverInfo``, ``Copp2Result``, and ``Copp3Result``. The solver modules
use these short names as well, for example ``copp_py.solver.topp3_socp.Options``.

.. autoclass:: ClarabelOptions
   :members:

.. autoclass:: ClarabelSettings
   :members:

.. autoclass:: ClarabelSolverStatus
   :members:

.. autoclass:: ClarabelDirectSolveMethod
   :members:

.. autoclass:: ClarabelLinearSolverInfo
   :members:

.. autoclass:: Copp2SocpResult
   :members:

.. autoclass:: Copp3ClarabelResult
   :members:
