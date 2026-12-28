COPP3-SOCP
==========

COPP3-SOCP extends the third-order conic formulation to convex objectives. The
path and robot setup is the same as TOPP3-SOCP, and the solver reads the same
pair of a path instance and its constraints; it also stores an objective list.
As in :doc:`topp3_socp`, the example solves with
``copp.solver.scp.ScpSolver``, whose ``copp3_socp`` method computes the
reference profile with TOPP2-RA.

Objective terms such as thermal energy and torque variation evaluate the joint
torques at the stations from the path derivatives and the inverse dynamics of
the robot. They therefore need the pair with a path instance whose robot has
inverse dynamics: a ``Constraints`` object alone has no torques, and neither
has a robot without inverse dynamics. The example attaches a point mass per
joint, ``copp.PointMass(dim)``, for :math:`\tau = \ddot{q}`. A ``Problem`` of
the module also accepts torque coefficients as ``torque_coefficients``.

Runnable Example
----------------

.. literalinclude:: ../../../examples/solvers/copp3_socp.py
   :language: python
   :linenos:

Related API
-----------

See :doc:`../api/copp3`, :doc:`../api/objective`, and :doc:`../api/clarabel`.
