\page cpp_second_order Second-Order Solvers

Second-order solvers compute squared parameter speeds @f$a=\dot{s}^2@f$ along a prescribed path subject to endpoint speeds and velocity, acceleration and torque limits.

- @ref cpp_topp2_ra "TOPP2-RA" computes a minimum-time profile.
- @ref cpp_copp2_socp "COPP2-SOCP" supports weighted combinations of time, thermal energy, linear cost and total torque variation. It reports individual costs and solver residuals.

# Planning Range and Profile Representation

`copp::IndexInterval` specifies an @ref cpp_station_ranges "inclusive interval" of station indices. The two entries in `copp::Boundary2` specify squared parameter speed at the start and finish, respectively. The result `a` follows station order, with `a[0]` at the first station in the planning range and `a.back()` at the last.

The station array `s` must match `a` element by element. Use @ref copp::interpolation::a_to_b_topp2 "a_to_b_topp2" for interval accelerations and @ref copp::interpolation::s_to_t_topp2 "s_to_t_topp2" for arrival times. Two consecutive zero speeds do not give a finite travel time.

The snippets below use a path instance `instance` and its associated constraints `constraints` as the @ref cpp_solver_input "problem input". Station indices start at zero. The solver uses the path instance’s regularity tolerance by default. Set `path_regularity_tol` when constructing the problem to override it. Positive infinity skips the check. You can also supply constraints alone, in which case the solver skips the regularity check.

# TOPP2-RA {#cpp_topp2_ra}

[`solve`](@ref copp::solver::topp2_ra::solve) returns the squared parameter speed at each station of a minimum-time profile.

The [`Problem`](@ref copp::solver::topp2_ra::Problem) below covers all stations and starts and ends at rest. The [`Options`](@ref copp::solver::topp2_ra::Options) keep the default tolerances and disable logging.

```cpp
namespace topp2 = copp::solver::topp2_ra;

topp2::Problem problem{
    {instance, constraints},
    copp::IndexInterval{0, s.size() - 1},
    copp::Boundary2{0.0, 0.0},
};

topp2::Options options;
options.verbosity = copp::Verbosity::Silent;

auto a = topp2::solve(problem, options);
```

The @ref cpp_example_ra2 "three-axis motion and uniform sampling" example computes @ref cpp_example_topp2_result "axis velocities" from the first path derivative and `a`.

# COPP2-SOCP {#cpp_copp2_socp}

Pass the [objective list](@ref cpp_objectives_clarabel) to COPP2-SOCP together with the problem input, planning range and endpoint speeds.

For thermal energy or total torque variation in a [`Problem`](@ref copp::solver::copp2_socp::Problem), include a path instance with dynamics in the @ref cpp_problem_input "problem input" or supply torque coefficients through @ref copp::ProblemInput::with_torque_coefficients "ProblemInput::with_torque_coefficients".

This example minimizes traversal time alone. With `allow_almost_solved` set to `true`, the solver accepts `Solved` and also `AlmostSolved` at reduced accuracy. [`solve`](@ref copp::solver::copp2_socp::solve) returns the profile `a`. The call below throws `copp::Error` if the solver status is rejected.

```cpp
namespace copp2 = copp::solver::copp2_socp;

copp2::Problem problem{
    {instance, constraints},
    {copp::objective::Time(1.0)},
    copp::IndexInterval{0, s.size() - 1},
    copp::Boundary2{0.0, 0.0},
};

copp::clarabel::Options options;
options.allow_almost_solved = true;

auto a = copp2::solve(problem, options);
```

For the @ref cpp_clarabel "solver status and residuals", replace the last line above with a call to [`solve_expert`](@ref copp::solver::copp2_socp::solve_expert).

```cpp
auto expert = copp2::solve_expert(problem, options);
```

`expert.solver_status` records the solver status. The primal and dual residuals are `expert.r_prim` and `expert.r_dual`, respectively. If the status is rejected, `expert.a` is empty and these diagnostics remain available.

When `expert.a` contains a profile, use it directly without a second solve. `expert.objective_value` gives the weighted total and `expert.objective_terms` gives the unweighted costs in input order.

@ref cpp_example_socp2 "Example · Time and thermal energy for two-axis motion"

