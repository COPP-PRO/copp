\page cpp_example_lp LP - Three-Axis Motion with Jerk Limits

A three-axis machine follows a Lissajous curve. Velocity, acceleration and jerk on each axis are bounded by @f$[-1,1]@f$. The program uses @ref cpp_topp3_lp "TOPP3-LP" to plan a rest-to-rest move, then computes the traversal time from the profile.

<details>
<summary>Full example · topp3_lp.cpp</summary>

@anchor cpp_src_topp3_lp
@include topp3_lp.cpp

</details>

# Generate Constraints from the Three-Axis Path

The program uses `Path::from_parametric` to specify each axis position as a sinusoidal function of @f$s@f$, with a different frequency and phase for each axis.

@dontinclude topp3_lp.cpp
@skip const copp::Path path =
@until 1.0);

The program samples 1001 evenly spaced stations on @f$s\in[0,1]@f$. It applies axis limits in the machine's configuration space and uses the path instance to @ref copp::PathInstance::generate_constraints "generate constraints".

@skip copp::LimitSet limits(robot);
@until instance.generate_constraints

# Set the Endpoint States and Initial Reference

The example calls @ref copp::solver::scp::Solver::topp3_lp "scp::Solver::topp3_lp". Parameter speed and acceleration are zero at both endpoints, with at most one stationary interval allowed at each end.

The example omits the initial reference. Setting [`options_scp.amax_substitute`](@ref copp::solver::topp3::ScpOptions::amax_substitute) to `true` uses the initial reference as the @ref cpp_amax_substitute "upper bounds on squared parameter speed" for this call. The original constraints are unchanged.

@skip scp::ScpOptions options_scp;
@until options_scp.amax_substitute = true;
@skip scp::Solver solver(
@until const copp::Profile3rd &profile

# Solver Status and Traversal Time

This example uses the default limit of one @ref cpp_solvers_scp "SCP iteration". The reported `stop_reason` is `IterationLimit`.

Starting at time zero, the program computes station arrival times along the third-order profile, then samples at a fixed period.

@skip const auto time =
@until t_to_s_topp3_uniform

`time.t_final` gives the traversal time. The sequence `s_t` contains path parameters sampled every 1 ms and includes the endpoint.

The @ref cpp_example_socp_time "TOPP3-SOCP example" minimizes discrete motion time directly with the same three-axis path, grid, limits, boundary states and initial reference.
