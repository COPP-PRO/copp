\page cpp_solvers Planning Solvers

# Solver Selection {#cpp_solver_selection}

The second-order model handles velocity, acceleration and torque constraints. Parameter acceleration is constant between consecutive stations. Choose the @ref cpp_order_profiles "third-order model" for jerk limits or objectives that depend on parameter acceleration at the stations.

Use TOPP for time-optimal planning. To account for motor heating, torque variation or a linear cost, select a COPP solver that supports the required @ref cpp_objectives_clarabel "combination of objectives".

## Second-Order Planning

@subpage cpp_second_order compute the squared parameter speed @f$a=\dot{s}^2@f$ at each station. Specify @f$a@f$ at both endpoints.

| Solver | Objectives and results |
|---|---|
| @ref cpp_topp2_ra "topp2_ra" | Minimize traversal time subject to endpoint speeds and constraints along the path. |
| @ref cpp_copp2_socp "copp2_socp" | Combine time, thermal energy, linear costs and total torque variation. Inspect individual costs and solver residuals. |

## Third-Order Planning

@subpage cpp_third_order returns squared parameter speed @f$a@f$ and parameter acceleration @f$b=\ddot{s}@f$ at every station. Specify both quantities at each endpoint.

| Solver | Objectives and results |
|---|---|
| @ref cpp_topp3_lp "topp3_lp" | Uses a fixed objective. Read traversal time from the returned profile. |
| @ref cpp_topp3_socp "topp3_socp" | Optimizes traversal time. The returned profile can be used as a new reference. |
| @ref cpp_copp3_socp "copp3_socp" | Supports time, thermal energy, linear objectives and total variation of torque. Reports individual objective values and residuals. |

# Choosing a Call

Each solver name in the tables denotes a namespace under [`copp::solver`](@ref copp::solver). For TOPP2-RA, for example, specify the planning interval along the path, motion constraints and endpoint states in [`topp2_ra::Problem`](@ref copp::solver::topp2_ra::Problem) and call [`topp2_ra::solve`](@ref copp::solver::topp2_ra::solve) to obtain squared parameter speeds at the stations.

- <b>Single solve over a complete path.</b> Call `solve` once. Third-order problems require a @ref cpp_third_order_problem "reference profile".
- <b>Full-path third-order iterations</b> @ref copp::solver::scp::Solver "scp::Solver" accepts an optional initial reference. [`max_iterations`](@ref copp::solver::topp3::ScpOptions::max_iterations) limits iterations per call and defaults to 1. See @subpage cpp_solvers_scp .
- <b>Inspect solver status.</b> Call `solve_expert` for status and residuals from Clarabel LP and SOCP solvers. The result also contains the profile if accepted. See @subpage cpp_clarabel.

# Problem Inputs and Lifetimes {#cpp_solver_input}

The [`copp::ProblemInput`](@ref copp::ProblemInput) argument to a `Problem` constructor takes two forms.

- <b>Path instance and constraints.</b> Pass the path instance created by [`copp::Robot::track`](@ref copp::Robot::track) and its [`copp::Constraints`](@ref copp::Constraints) as `copp::ProblemInput{instance, constraints}`. The instance must cover all stations in the planning interval, with matching station IDs at equal path parameters. The solver can check path regularity and, by default, obtains torque coefficients for torque objectives from the robot's dynamics.
- <b>Constraints alone.</b> Pass the constraints directly for manually specified rows or a planning interval spanning several path instances. The solver skips the path regularity check in this case. For single-step solves, supply torque coefficients through [`ProblemInput::with_torque_coefficients`](@ref copp::ProblemInput::with_torque_coefficients) for objectives that require them. See @ref cpp_robot_constraints for how to construct constraints.

For thermal energy or torque variation, `scp::Solver` requires a path instance with robot dynamics. If `ProblemInput` contains explicit torque coefficients, constructing `scp::Solver` throws [`copp::Error`](@ref copp::Error).

`Problem` borrows the path instance, constraints and torque coefficients you supply. Keep these objects alive while using the problem. Ordinary move construction preserves the borrow. Destroying or reassigning an object that owns the data invalidates the borrow. A subsequent call to `solve(problem)` throws [`copp::Error`](@ref copp::Error). See @ref cpp_problem_input "problem input" for the effect of moving objects, changing station IDs or modifying the path regularity tolerance.

# Examples by Solver {#cpp_solver_examples}

| Solver | Application |
|---|---|
| TOPP2-RA | @ref cpp_example_ra2 "Three-axis motion and uniform sampling" |
| TOPP3-LP | @ref cpp_example_lp "Three-axis motion with jerk limits" |
| COPP2-SOCP | @ref cpp_example_socp2 "Time and thermal energy for two-axis motion" |
| TOPP3-SOCP | @ref cpp_example_socp_time "Three-axis traversal time" |
| COPP3-SOCP | @ref cpp_example_socp_energy "Adding thermal energy" |
