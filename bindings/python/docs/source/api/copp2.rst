COPP2
=====

COPP2-related Python APIs follow the Rust solver-module layout.

Every solver module exports its classes under short names such as ``Problem``
and ``Options``, and several modules share one class. Each class is therefore
described once, under its own name, in `Classes`_ below; the short names of
the modules link to these entries.

SOCP
----

.. automodule:: copp_py.solver.copp2_socp
   :members:

Classes
-------

.. autoclass:: copp_py._native.Copp2Problem
   :members:
