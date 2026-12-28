\page cpp_example_socp SOCP - Objectives and Solver Diagnostics

The two-axis COPP2-SOCP example reports both traversal time and the combined objective. On the same three-axis path, TOPP3-SOCP minimizes traversal time alone and COPP3-SOCP also accounts for motor heating.

# COPP2-SOCP - Time and Thermal Energy for Two-Axis Motion {#cpp_example_socp2}

`copp2_socp.cpp` plans a rest-to-rest move along @f$q(s)=(s,s^2)@f$. The program accounts for both traversal time and motor heating and calls @ref copp::solver::copp2_socp::solve_expert "solve_expert" to obtain the profile and objective value.

<details>
<summary>Full example · copp2_socp.cpp</summary>

@anchor cpp_src_copp2_socp
@include copp2_socp.cpp

</details>

## Set Kinematic and Torque Limits

Define the path with @ref copp::Path::from_parametric "Path::from_parametric" and choose five equally spaced stations on @f$s\in[0,1]@f$.

@dontinclude copp2_socp.cpp
@skip std::vector<double> s{
@until 1.0);

The velocity, acceleration and torque limits for each axis are @f$[-10,10]@f$. This example uses a unit-mass @ref copp::PointMass "PointMass" model, so the numerical values of axis torque and acceleration coincide.

@skip copp::Robot robot =
@until instance.generate_constraints

## Combine Objectives and Read the Result

The program sets the time weight to 1 and the thermal energy weight to 0.05. Both axes use a normalization factor of 1.

@skip namespace copp2 =
@until };

The program limits Clarabel to 200 iterations and allows solutions that meet relaxed tolerances. It converts squared speeds to time only if `expert.a` holds a profile.

@skip copp::clarabel::Options options;
@until objective_value

Read the traversal time from `time.t_final` and the objective value from `expert.objective_value`. In this example, `expert.objective_terms[1]` corresponds to the second entry in the objective list, thermal energy.

If `expert.a` is empty, the program reports that no profile was accepted and exits. In that case, inspect the solver status and residuals using @ref cpp_clarabel "Clarabel diagnostics".

# TOPP3-SOCP - Traversal Time for Three-Axis Motion {#cpp_example_socp_time}

With jerk limits, the solver must also plan parameter acceleration. The third-order example `topp3_socp.cpp` uses the same three-axis path, 1001 stations and axis limits as the @ref cpp_example_lp "TOPP3-LP example". Under these conditions, @ref cpp_topp3_socp "TOPP3-SOCP" directly minimizes discrete motion time.

The example calls @ref copp::solver::scp::Solver::topp3_socp "scp::Solver::topp3_socp" with zero parameter speed and acceleration at both ends and no explicit initial reference.

<details>
<summary>Full example · topp3_socp.cpp</summary>

@anchor cpp_src_topp3_socp
@include topp3_socp.cpp

</details>

@dontinclude topp3_socp.cpp
@skip scp::Solver solver(
@until const copp::Profile3rd &profile

The field `result.stop_reason` records why the @ref cpp_solvers_scp "outer SCP iteration" stopped. The default allows one solve. When a profile is returned, `IterationLimit` here means SCP has completed that one iteration. The program uses the @ref cpp_interpolation "time interpolation functions" to compute traversal time from `result.profile`.

For the Clarabel status and residuals, construct a @ref cpp_third_order_problem "single-step problem" with a given reference and call @ref copp::solver::topp3_socp::solve_expert "solve_expert". The diagnostics apply only to that single solve.

# COPP3-SOCP - Add a Thermal Energy Objective {#cpp_example_socp_energy}

The @ref cpp_copp3_socp "COPP3-SOCP" example `copp3_socp.cpp` uses the same path, limits and endpoint conditions. It sets the time and thermal energy weights to 1 and 0.1, respectively, and supplies a normalization vector with one entry per axis.

<details>
<summary>Full example · copp3_socp.cpp</summary>

@anchor cpp_src_copp3_socp
@include copp3_socp.cpp

</details>

@dontinclude copp3_socp.cpp
@skip std::vector<copp::Objective> objectives{
@until };

With the thermal energy, the cone problem is ill-conditioned near its optimum, and Clarabel can stall before its default tolerances of `1e-8`. The example sets three @ref cpp_clarabel "Clarabel tolerances" to `1e-6`, which avoids this and changes `t_final` by about `1e-6` s.

@skip copp::clarabel::Options options_socp;
@until tol_feas

The example attaches @ref copp::PointMass "PointMass" dynamics to the robot, passes the objective list to the solver constructor and calls @ref copp::solver::scp::Solver::copp3_socp "scp::Solver::copp3_socp".

@skip scp::Solver solver(
@until const copp::Profile3rd &profile

Both three-axis programs report traversal time as `t_final`. For the single-step interface, @ref copp::solver::copp3_socp::solve_expert "solve_expert" returns the values of the selected objectives in `expert.objective_terms`. See [inverse dynamics](@ref cpp_inverse_dynamics) for the model inputs.
