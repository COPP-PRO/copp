TOPP3
=====

TOPP3-related Python APIs follow the Rust solver-module layout.

Every solver module exports its classes under short names such as ``Problem``
and ``Options``, and several modules share one class. Each class is therefore
described once, under its own name, in `Classes`_ below; the short names of
the modules link to these entries.

LP
--

.. automodule:: copp_py.solver.topp3_lp
   :members:

SOCP
----

.. automodule:: copp_py.solver.topp3_socp
   :members:

.. _api-topp3-scp:

Single SCP Steps
----------------

A third-order problem is solved around a reference profile of
:math:`a = \dot{s}^2`: the solver linearizes the third-order constraints
around it. We recommend ``copp_py.solver.scp.ScpSolver``. If you omit
``a_ref``, the first call computes the reference with TOPP2-RA. Each call
performs one third-order solve by default. Increase ``max_iterations``
to allow further iterations, as :doc:`scp` describes.
To run single steps by hand, build the ``Topp3Problem`` yourself:

1. Solve a ``copp_py.solver.topp2_ra.Problem`` over the same stations, with
   the same values of :math:`a` at both ends, with TOPP2-RA. Its profile is
   the first reference.
2. Build a ``Topp3Problem`` with the reference as ``a_linearization``, and
   solve it with the solver of a module.
3. For a further step, build it again around the ``a`` of the new profile
   and solve again.

Classes
-------

.. autoclass:: copp_py._native.Topp3Problem
   :members:
