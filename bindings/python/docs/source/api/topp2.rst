TOPP2
=====

TOPP2-related Python APIs follow the Rust solver-module layout.

Every solver module exports its classes under short names such as ``Problem``
and ``Options``, and several modules share one class. Each class is therefore
described once, under its own name, in :ref:`Classes <api-topp2-classes>` below; the short names of
the modules link to these entries.

Reach Set
---------

.. automodule:: copp_py.solver.reach_set2
   :members:

Reachability Analysis
---------------------

.. automodule:: copp_py.solver.topp2_ra
   :members:

.. _api-topp2-classes:

Classes
-------

.. autoclass:: copp_py._native.Topp2Problem
   :members:

.. autoclass:: copp_py._native.ReachSet2Options
   :members:

.. autoclass:: copp_py._native.ReachSet2
   :members:
