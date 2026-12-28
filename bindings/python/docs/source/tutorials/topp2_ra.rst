TOPP2-RA
========

TOPP2-RA is the recommended first solver to try. It solves a time-optimal
second-order problem and returns the node profile

.. math::

   a(s) = \dot{s}^2.

The example uses an analytic Lissajous path, samples it on ``N`` stations, adds
symmetric velocity and acceleration limits, and solves with boundary values
``a(0)=0`` and ``a(1)=0``.

Key Calls
---------

``Path.from_jax`` differentiates the Python function ``q_fn``. ``Robot.track``
samples the path on the stations ``s`` and returns a path instance.
``LimitSet.add_kinematic`` collects symmetric velocity and acceleration limits
on the configuration space of the robot, and
``PathInstance.generate_constraints`` turns them into the path-domain rows of
that path. The TOPP2-RA problem reads the pair of the path instance and its
rows.

After solving, ``s_to_t_topp2`` computes the arrival-time profile and
``t_to_s_topp2_uniform`` samples ``s(t)`` at a controller-friendly time step.

Runnable Example
----------------

.. literalinclude:: ../../../examples/solvers/topp2_ra.py
   :language: python
   :linenos:

Related API
-----------

See :doc:`../api/topp2`, :doc:`../api/path`, :doc:`../api/robot`, and
the interpolation reference in :doc:`../api/interpolation`.
