Core
====

.. currentmodule:: copp_py

Package
-------

.. automodule:: copp_py

.. autofunction:: version

Errors
------

.. autoexception:: CoppError

.. autoexception:: PathError

.. autoexception:: ConstraintError

.. autoexception:: InfeasibleError

.. autoexception:: UnboundedError

.. autoexception:: SolverError

Enums
-----

.. autoclass:: OutOfRangeMode
   :members:

.. autoclass:: Parametrization
   :members:

.. autoclass:: MatrixLayout
   :members:

.. autoclass:: Verbosity
   :members:

.. autoclass:: VerbosityOutput
   :members:

Solver Messages
---------------

A solver writes messages when its options ask for them through ``verbosity``.
These functions choose where the messages go, for the whole process and for
every solver. See :doc:`../how_to/diagnostics` for examples.

.. autofunction:: set_verbosity_output

.. autofunction:: verbosity_output

.. autofunction:: set_verbosity_log_file

.. autofunction:: verbosity_log_file
