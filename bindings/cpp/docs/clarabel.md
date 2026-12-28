\page cpp_clarabel Clarabel Settings and Diagnostics

Clarabel solves convex optimization problems including linear programs (LPs) and second-order cone programs (SOCPs). @ref cpp_copp2_socp "COPP2-SOCP", @ref cpp_topp3_lp "TOPP3-LP", @ref cpp_topp3_socp "TOPP3-SOCP" and @ref cpp_copp3_socp "COPP3-SOCP" share its settings and diagnostics interface.

For @ref cpp_solvers_scp "third-order SCP", Clarabel reports the status of a single solve. SCP's `stop_reason` describes the entire call.

```cpp
#include <copp/clarabel.hpp>
```

# Termination and Acceptance

In @ref copp::clarabel::Options "Options", [`clarabel_settings`](@ref copp::clarabel::Options::clarabel_settings) controls when Clarabel stops. After the solve, COPP uses the status and the `allow_*` flags to decide whether to return a profile.

The example uses [`max_iter`](@ref copp::clarabel::Settings::max_iter) to limit each solve to 200 iterations. With [`allow_max_iterations`](@ref copp::clarabel::Options::allow_max_iterations) at its default of `false`, COPP returns no profile if Clarabel stops with `MaxIterations`. Enabling the flag changes only the acceptance rule and leaves the iteration limit unchanged.

```cpp
copp::clarabel::Options options;
options.allow_almost_solved = true;
options.clarabel_settings.max_iter = 200;
options.clarabel_settings.verbose = false;
```

@ref copp::clarabel::Settings "Settings" exposes the raw Clarabel settings directly in C++.

| Purpose | Main settings | Meaning |
|---|---|---|
| Bound the work | [`max_iter`](@ref copp::clarabel::Settings::max_iter), `time_limit` | Iteration limit and solve time limit in seconds |
| Set convergence accuracy | [`tol_feas`](@ref copp::clarabel::Settings::tol_feas), [`tol_gap_abs`](@ref copp::clarabel::Settings::tol_gap_abs), [`tol_gap_rel`](@ref copp::clarabel::Settings::tol_gap_rel) | Feasibility tolerance and absolute and relative tolerances on the primal-dual objective gap |
| Set approximate accuracy | Corresponding `reduced_tol_*` fields | Relaxed convergence tests |
| Adjust numerical settings | [`equilibrate_enable`](@ref copp::clarabel::Settings::equilibrate_enable), [`direct_solve_method`](@ref copp::clarabel::Settings::direct_solve_method) | Equilibration and direct linear solver selection |

# Profiles and Diagnostics

Both alternatives below use the preceding `options` and a prepared COPP2-SOCP `problem`. For the profile alone, call [`solve`](@ref copp::solver::copp2_socp::solve). The overload below throws [`copp::Error`](@ref copp::Error) if COPP rejects the solver status.

```cpp
auto a = copp::solver::copp2_socp::solve(problem, options);
```

For diagnostics, replace that call with [`solve_expert`](@ref copp::solver::copp2_socp::solve_expert). After the solve, the status, iteration count and residuals remain available even if COPP rejects the status. Problem construction and API errors can still throw.

```cpp
auto expert = copp::solver::copp2_socp::solve_expert(problem, options);

if (expert.a) {
    std::cout << "accepted profile length = " << expert.a->size() << "\n";
} else {
    std::cout << "Clarabel status = "
              << static_cast<int>(expert.solver_status)
              << ", iterations = "
              << expert.iterations
              << "\n";
}
```

The profile is stored in [`expert.a`](@ref copp::solver::copp2_socp::Result::a) for second-order problems and [`expert.profile`](@ref copp::solver::topp3::Result::profile) for third-order problems. When the field has a value, use that profile directly without a second call to `solve`.

# Solver Status and Profile Availability

[`solver_status`](@ref copp::solver::copp2_socp::Result::solver_status) records the Clarabel termination status. The table lists the conditions under which COPP returns a profile. Of the `allow_*` flags, only [`allow_almost_solved`](@ref copp::clarabel::Options::allow_almost_solved) is enabled by default.

| Status | Meaning | Acceptance rule |
|---|---|---|
| [`Solved`](@ref copp::clarabel::SolverStatus::Solved) | Requested tolerances met | Accepted |
| [`AlmostSolved`](@ref copp::clarabel::SolverStatus::AlmostSolved) | Relaxed tolerances met | [`allow_almost_solved`](@ref copp::clarabel::Options::allow_almost_solved) |
| [`MaxIterations`](@ref copp::clarabel::SolverStatus::MaxIterations) | Iteration limit reached | [`allow_max_iterations`](@ref copp::clarabel::Options::allow_max_iterations) |
| [`MaxTime`](@ref copp::clarabel::SolverStatus::MaxTime) | Time limit reached | [`allow_max_time`](@ref copp::clarabel::Options::allow_max_time) |
| [`CallbackTerminated`](@ref copp::clarabel::SolverStatus::CallbackTerminated) | Terminated by a callback | [`allow_callback_terminated`](@ref copp::clarabel::Options::allow_callback_terminated) |
| [`InsufficientProgress`](@ref copp::clarabel::SolverStatus::InsufficientProgress) | Iterations stalled | [`allow_insufficient_progress`](@ref copp::clarabel::Options::allow_insufficient_progress) or the checks below |
| [`PrimalInfeasible`](@ref copp::clarabel::SolverStatus::PrimalInfeasible) | Primal infeasibility. Check endpoint states and limits. | Rejected |
| [`AlmostPrimalInfeasible`](@ref copp::clarabel::SolverStatus::AlmostPrimalInfeasible) | Primal infeasibility under relaxed tolerances | Rejected |
| [`DualInfeasible`](@ref copp::clarabel::SolverStatus::DualInfeasible) | Dual infeasibility. Check the objective and variable bounds. | Rejected |
| [`AlmostDualInfeasible`](@ref copp::clarabel::SolverStatus::AlmostDualInfeasible) | Dual infeasibility under relaxed tolerances | Rejected |
| [`NumericalError`](@ref copp::clarabel::SolverStatus::NumericalError) | Numerical failure | Rejected |
| [`Unsolved`](@ref copp::clarabel::SolverStatus::Unsolved) | No solve yet | Rejected |

[`iterations`](@ref copp::solver::copp2_socp::Result::iterations) and [`solve_time`](@ref copp::solver::copp2_socp::Result::solve_time) report the iteration count and elapsed time of this Clarabel solve. A profile accepted after an iteration limit, a time limit or a callback stop gives no guarantee of convergence.

## Accepting a stalled solve

[`allow_insufficient_progress`](@ref copp::clarabel::Options::allow_insufficient_progress) accepts `InsufficientProgress` directly. With this option disabled, [`allow_almost_solved`](@ref copp::clarabel::Options::allow_almost_solved) can still permit a result that meets the reduced accuracy requirements. Check the optional profile returned by `solve_expert`.

# Numerical Diagnostics and Profile Checks

<b>Residuals and objective gap.</b> [`r_prim`](@ref copp::solver::copp2_socp::Result::r_prim) measures how closely the primal variables satisfy the conic constraints. [`r_dual`](@ref copp::solver::copp2_socp::Result::r_dual) measures satisfaction of the dual conditions. The absolute difference between the primal objective [`obj_val`](@ref copp::solver::copp2_socp::Result::obj_val) and the dual objective [`obj_val_dual`](@ref copp::solver::copp2_socp::Result::obj_val_dual) gives the absolute gap.

<b>Profile costs.</b> When COPP2-SOCP or COPP3-SOCP returns a profile, [`objective_value`](@ref copp::solver::copp2_socp::Result::objective_value) gives the weighted cost evaluated on that profile. [`objective_terms`](@ref copp::solver::copp2_socp::Result::objective_terms) gives the unweighted costs in input order. TOPP3-LP and TOPP3-SOCP leave both fields empty. The @ref cpp_example_socp2 "two-axis example" combines time and thermal energy.

<b>Solver data.</b> [`x`](@ref copp::solver::copp2_socp::Result::x), [`z`](@ref copp::solver::copp2_socp::Result::z) and [`s`](@ref copp::solver::copp2_socp::Result::s) hold the primal, dual and slack variables, respectively. Here [`s`](@ref copp::solver::copp2_socp::Result::s) is unrelated to the path parameter. [`linsolver`](@ref copp::solver::copp2_socp::Result::linsolver) reports the linear solver, thread count and related metadata.

Conic residuals do not directly measure excess speed or torque on an axis. Use the original constraints to @ref cpp_check_profile "check the profile". To locate a violation, compute each axis velocity or torque at each station and compare it with the applicable limit.
