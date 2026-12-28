COPP3
=====

COPP3-related Python APIs follow the Rust solver-module layout.

Every solver module exports its classes under short names such as ``Problem``
and ``Options``, and several modules share one class. Each class is therefore
described once, under its own name, in `Classes`_ below; the short names of
the modules link to these entries.

SOCP
----

.. automodule:: copp_py.solver.copp3_socp
   :members:

Single SCP Steps
----------------

``copp_py.solver.scp.ScpSolver`` is the recommended way, as :doc:`scp`
describes. To run single steps by hand, follow the steps that
:ref:`the TOPP3 page <api-topp3-scp>` lists with a ``Copp3Problem``, which
also takes the objectives.

Classes
-------

.. autoclass:: copp_py._native.Copp3Problem
   :members:
