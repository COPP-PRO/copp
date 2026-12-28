# Overview

COPP solves <b>optimal path parameterization</b> (OPP) problems. A geometric path @f$q(s)@f$ gives the axis positions as functions of a path parameter @f$s\in[s_{\min},s_{\max}]@f$. All axes follow the same time law @f$s(t)@f$, which gives the parameter at each instant. Evaluating the path at that parameter yields the axis trajectories @f$q(s(t))@f$.

@f[
t \quad\longmapsto\quad s(t) \quad\longmapsto\quad q(s(t)).
@f]

The path parameter increases strictly with time on each motion segment. The solver optimizes the time law for the specified objective subject to endpoint conditions and motion constraints. You can limit axis velocity, acceleration, jerk and torque or supply custom path constraints directly.

# From Geometry to Motion

Consider a two-axis table that starts at rest at the origin, passes through @f$P=(0.5,0.25)@f$ and stops at @f$(1,1)@f$. The task is to minimize traversal time subject to velocity and acceleration limits on both axes and to output position commands every 1 ms.

<ol class="copp-workflow">
<li><b>Build the path</b><span>Three waypoints</span></li>
<li><b>Apply limits</b><span>@f$N=101@f$ path stations</span></li>
<li><b>Plan speeds</b><span>Minimum travel time</span></li>
<li><b>Interpolate in time</b><span>1 ms cycle</span></li>
</ol>

<b>Build the path</b> Use @ref copp::Path "Path" for the curve through the three waypoints and @ref copp::Robot "Robot" for the table. Choose @f$N@f$ equally spaced stations on @f$s\in[0,1]@f$ and call @ref copp::Robot::track "Robot::track" to create a @ref copp::PathInstance "PathInstance".

<b>Apply limits</b> Set the velocity and acceleration limits for both axes in a @ref copp::LimitSet "LimitSet". Pass it to @ref copp::PathInstance::generate_constraints "PathInstance::generate_constraints" to obtain the path constraints.

<b>Plan the motion</b> Use @ref cpp_topp2_ra "TOPP2-RA" to minimize travel time with the table at rest at both ends. The result gives the squared parameter speed at each station.

<b>Interpolate</b> Use the @ref cpp_interpolation "interpolation functions" to obtain arrival times and sample the path parameter every 1 ms. Evaluate the path at those samples to get the X and Y position commands.

<details>
<summary>C++ example · Planning and sampling a two-axis table motion</summary>

@anchor cpp_overview_table
Only the COPP umbrella header is needed for this example.

```cpp
#include <copp/copp.hpp>
```

By default, @ref copp::Path::from_waypoints_interpolating "Path::from_waypoints_interpolating" spaces the three waypoint parameters evenly on @f$[0,1]@f$, placing P at @f$s=0.5@f$. The program sets up 101 planning stations on the curve. Both axes have velocity bounds of @f$[-2,2]@f$ and acceleration bounds of @f$[-4,4]@f$.

```cpp
auto path = copp::Path::from_waypoints_interpolating({
    {0.0, 0.0}, {0.5, 0.25}, {1.0, 1.0},
});
std::vector<double> s(101);
for (std::size_t k = 0; k < s.size(); ++k) {
    s[k] = static_cast<double>(k) / 100.0;
}

copp::Robot robot(2);
auto instance = robot.track(robot.config(), path, s);
copp::LimitSet limits(robot);
limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                         .with_component_velocity(2.0, -2.0)
                                         .with_component_acceleration(4.0, -4.0));
auto constraints = instance.generate_constraints(limits);
```

The range specified by [`copp::IndexInterval`](@ref copp::IndexInterval) includes both endpoint stations. The [`copp::Boundary2`](@ref copp::Boundary2) values set squared parameter speed to zero at both ends. After solving, the program computes station arrival times from the squared parameter speeds in `a` and samples the motion at the control period.

```cpp
namespace topp2 = copp::solver::topp2_ra;

topp2::Problem problem{
    {instance, constraints},
    copp::IndexInterval{0, s.size() - 1},
    copp::Boundary2{0.0, 0.0},
};
auto a = topp2::solve(problem);
auto time = copp::interpolation::s_to_t_topp2(s, a);
auto s_t = copp::interpolation::t_to_s_topp2_uniform(s, a, time.t_s, 0.001);
auto positions = instance.eval(robot.config(), s_t).q;
```

| Result | Meaning in this example |
|---|---|
| [`time.t_s`](@ref copp::interpolation::TimeProfile::t_s) | @f$N@f$ arrival times, with `time.t_s[k]` corresponding to station `s[k]` |
| [`time.t_final`](@ref copp::interpolation::TimeProfile::t_final) | Final arrival time, equal to traversal time when starting at time zero |
| `s_t` | Path parameters at the sampling times, including both endpoints |
| `positions` | Position matrix returned by [`PathInstance::eval`](@ref copp::PathInstance::eval), with one column per sample and rows for X and Y respectively |

<b>Stations and interpolation samples</b> Waypoint P coincides with station 50. Its arrival time need not be a sampling time. The sample count depends on traversal time and sampling period. By default the interface appends an off-grid endpoint, making the last time interval shorter than one period.

</details>

# Types of Planning Problems

The number in a solver name indicates the order of the problem. The table example limits only axis velocity and acceleration, so it uses a second-order model. Use a third-order model for jerk limits or objectives that require parameter acceleration at each station. Both models can include torque limits.

<b>Time-optimal path parameterization (TOPP)</b> targets minimum traversal time. <b>Convex objective path parameterization (COPP)</b> accepts a list of objectives and a weight for each one.

| Order | Quantities at each station | Minimum time | Convex objectives |
|---|---|:---:|:---:|
| Second | Squared parameter speed @f$a=\dot{s}^2@f$ | @ref cpp_topp2_ra "TOPP2" | @ref cpp_second_order "COPP2" |
| Third | Squared parameter speed @f$a@f$ and parameter acceleration @f$b=\ddot{s}@f$ | @ref cpp_third_order "TOPP3" | @ref cpp_third_order "COPP3" |

In the second-order model, parameter acceleration is constant on each interval and follows from the squared endpoint speeds and the parameter spacing. The third-order model solves for acceleration at each station. See @ref cpp_problem for path derivatives, profile variables, boundary conditions and indexing.

For supported objectives and required inputs, see @ref cpp_objectives_clarabel "Objectives". For the interfaces available for each model, see @ref cpp_solver_selection "Solver selection".

# Whole-Path Planning

The two-axis table example uses <b>whole-path planning</b>. With the path and limits known in advance, supply all stations, constraints and endpoint states together to plan the entire motion. The path instance and constraints can be reused when only objective weights change.


# C++ Interface

The C++, Rust and Python APIs share the same path, constraint and solver concepts. In C++17 the umbrella header [`<copp/copp.hpp>`](@ref copp.hpp) provides the public API. Public symbols are in the @ref copp namespace. Solvers are grouped by algorithm, for example
`copp::solver::topp2_ra`, `copp::solver::copp2_socp` and `copp::solver::topp3_socp`.

After installing the C++ library, use `find_package(copp CONFIG REQUIRED)` in the application project and link to `copp::copp`.

The C++ API manages resources through object ownership and RAII. In the two-axis table example, `problem` borrows the path instance `instance` and the constraints `constraints`. Keep both objects alive throughout the solve. See @ref cpp_problem_input "Problem input" for borrowing rules.

Applications can catch exceptions on failure. Some interfaces also offer no-throw overloads. For object lifetimes and error handling see @ref cpp_core_types. The API reference is generated from public headers. For complete programs see @ref cpp_applications.

# Find a Task

| Task | Reference |
|---|---|
| Define geometry from waypoints or a parametric equation | @ref cpp_path "Construct a path" · @ref cpp_stations "Choose stations" |
| Set axis limits or supply existing constraint rows | @ref cpp_robot_constraints "Robots and constraints" · @ref cpp_manual_rows "Explicit rows" |
| Model the dynamics and limit joint torques | @ref cpp_inverse_dynamics |
| Set objectives and weights | @ref cpp_objectives_clarabel "Objectives" · @ref cpp_solver_selection "Solver selection" |
| Reuse a reference profile for iterative third-order solves | @ref cpp_solvers_scp |
| Adjust tolerances, inspect residuals or verify motion limits | @ref cpp_clarabel "Clarabel settings and diagnostics" · @ref cpp_check_profile "Check constraints" |
| Output axis positions at controller ticks | @ref cpp_interpolation |
| Look up ownership, errors, matrices and Eigen adapters | @ref cpp_core_types |
| Browse complete C++ programs | @ref cpp_applications |
