COPP2-SOCP
==========

COPP2-SOCP solves a second-order convex-objective path-parameterization
problem with Clarabel. It uses the same path and constraint construction as
TOPP2, but the problem descriptor also owns an objective list:

.. code-block:: python

   objectives = [
       copp.objective.Time(1.0),
       copp.objective.ThermalEnergy(0.1, np.ones(dim)),
   ]

The thermal energy depends on the joint torques, so the robot needs inverse
dynamics. The example attaches a point mass per joint,
``copp.Robot(dim, inverse_dynamics=copp.PointMass(dim))``, which gives

.. math::

   \tau = \ddot{q}.

For real robots, pass a callable or object with ``inverse_dynamics(q, dq, ddq)``
when constructing ``Robot``. Torque-related objectives read the joint torques of
the path instance, so build their problems on the pair
``(instance, constraints)``. A problem that reads a ``Constraints`` object
alone needs the torque coefficients of its stations as
``torque_coefficients``; see :doc:`../how_to/paths_and_constraints`.

Runnable Example
----------------

.. literalinclude:: ../../../examples/solvers/copp2_socp.py
   :language: python
   :linenos:

Related API
-----------

See :doc:`../api/copp2`, :doc:`../api/objective`, and :doc:`../api/clarabel`.
