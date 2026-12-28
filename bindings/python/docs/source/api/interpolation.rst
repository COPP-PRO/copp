Interpolation
=============

.. currentmodule:: copp_py.interpolation

Interpolation helpers convert solver profiles from the path domain into
arrival times ``t(s)`` and sampled inverse trajectories ``s(t)``.

Second Order
------------

.. autofunction:: a_to_b_topp2

.. autofunction:: s_to_t_topp2

.. autofunction:: t_to_s_topp2_uniform

.. autofunction:: t_to_s_topp2_samples

.. autofunction:: t_to_s_topp2

Third Order
-----------

.. autoclass:: Profile3rd
   :members:

If rounding makes interpolated ``a(s)`` reach or cross zero inside a motion
interval, use ``Profile3rd.force_positive_a(s, a_min=1e-12)`` before
``s_to_t_topp3``. Zero parameter speed at a start or end station is valid. The method
adjusts ``a`` and ``b`` in place. It returns ``True`` if no local repair
reported a failure, including when no repair was attempted. Time integration
can still fail. A ``False`` result may leave partial adjustments.
Check the adjusted profile against the original limits with
:meth:`copp_py.constraints.Constraints.exceed_topp3`.
Allow for rounding at active limits by choosing a small positive tolerance
appropriate for the solver settings and the units of the constraints.

.. code-block:: python

   repaired = profile.force_positive_a(s)
   violations = constraints.exceed_topp3(profile)
   tol = 1e-6
   if repaired and all(value <= tol for value in violations):
       t_final, t_s = copp.interpolation.s_to_t_topp3(s, profile)

.. autofunction:: s_to_t_topp3

.. autofunction:: t_to_s_topp3_uniform

.. autofunction:: t_to_s_topp3_samples

.. autofunction:: t_to_s_topp3
