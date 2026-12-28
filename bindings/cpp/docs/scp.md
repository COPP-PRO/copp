\page cpp_solvers_scp Third-Order Sequential Convex Programming (SCP)

Use @ref copp::solver::scp::Solver "copp::solver::scp::Solver" for sequential convex programming (SCP) over a complete path. It accepts an optional initial reference and returns a third-order profile, an iteration count and a stop reason. A @ref cpp_scp_single_step "single-step problem" requires an explicit reference.

# Planning Range and Initial Reference

Use `copp::IndexInterval` to specify an inclusive station range and `copp::Boundary3` to set squared parameter speed @f$a=\dot{s}^2@f$ and parameter acceleration @f$b=\ddot{s}@f$ at both ends.

The optional `a_ref` array contains one finite, nonnegative squared parameter speed per station, in station order.

The solver borrows the path instance and constraints in [`ProblemInput`](@ref copp::ProblemInput) and reads the current constraint rows on each call. Keep these objects alive while using the solver. Each copy of the solver stores its own reference and result.

# Methods and Objectives

The method determines how to supply objectives.

- [`topp3_lp`](@ref copp::solver::scp::Solver::topp3_lp) and [`topp3_socp`](@ref copp::solver::scp::Solver::topp3_socp) require no objective list.
- [`copp3_socp`](@ref copp::solver::scp::Solver::copp3_socp) accepts a list of [objectives and weights](@ref cpp_objectives_clarabel).

COPP3 methods use the objectives supplied at construction unless overridden for one call.

For thermal energy or total torque variation, pass a path instance with dynamics and the matching constraints to the whole-path SCP solver. Only a @ref cpp_scp_single_step "single-step solve" accepts torque coefficients supplied separately through [`ProblemInput::with_torque_coefficients`](@ref copp::ProblemInput::with_torque_coefficients).

# Reference Values and Speed Bounds

`a_linearization_floor` sets the lower bound on @ref cpp_linearization "reference values". It does not impose a minimum speed on the trajectory.

[`amax_substitute`](@ref copp::solver::topp3::ScpOptions::amax_substitute) in [`ScpOptions`](@ref copp::solver::topp3::ScpOptions) defaults to `false`. When enabled, the initial reference replaces the upper bounds on squared parameter speed for the entire call.

As with [`topp3::Problem`](@ref copp::solver::topp3::Problem) and its [`amax_substitute`](@ref cpp_amax_substitute) argument, replacement does not take the minimum of the original and supplied bounds. A high reference can relax the original limits, and a low one can exclude feasible profiles.

# Iteration Count and Stopping Criteria

[`max_iterations`](@ref copp::solver::topp3::ScpOptions::max_iterations) sets the number of third-order solves allowed per call, including the first. It must be a positive integer and defaults to `1`. For @ref cpp_clarabel "Clarabel", `max_iter` separately limits iterations per solve.

Starting with the second solve, [`objective_rel_tol`](@ref copp::solver::topp3::ScpOptions::objective_rel_tol) sets the relative tolerance for changes in the objective between successive solves. It must be finite and nonnegative and defaults to `1e-4`. Set it to `std::nullopt` to disable the check.

[`consecutive_hits`](@ref copp::solver::topp3::ScpOptions::consecutive_hits) sets the number of consecutive comparisons required to pass. It must be a positive integer and defaults to `1`. A failed comparison resets the count to zero.

## Results

After a successful call, [`ScpResult`](@ref copp::solver::topp3::ScpResult) contains the final [`profile`](@ref copp::solver::topp3::ScpResult::profile) and the actual number of third-order solves in [`iterations`](@ref copp::solver::topp3::ScpResult::iterations). The [`stop_reason`](@ref copp::solver::topp3::ScpResult::stop_reason) field has two possible values.

| Stop reason | Meaning |
|---|---|
| [`ScpStopReason::ObjectiveTolerance`](@ref copp::solver::topp3::ScpStopReason::ObjectiveTolerance) | The objective change met the relative tolerance for `consecutive_hits` consecutive comparisons. |
| [`ScpStopReason::IterationLimit`](@ref copp::solver::topp3::ScpStopReason::IterationLimit) | All `max_iterations` iterations completed without meeting the criterion above. |

The default single iteration provides no pair of objectives to compare. A successful call therefore reports `IterationLimit` in this case. Neither stop reason proves optimality.

If a solve fails, the loop stops immediately and throws [`copp::Error`](@ref copp::Error) without returning a profile from an earlier iteration of the current call. [`result()`](@ref copp::solver::scp::Solver::result) retains the result of the last successful call. It is empty until the first success.

# Reusing the Reference Across Calls {#cpp_scp_reuse}

`update_reference` selects the reference for the next call.

- `false` (default) keeps the initial reference for the current call.
- `true` replaces the stored reference with the squared parameter speeds from the final profile after a successful call.

`a_ref()` returns the reference for the next call. If no reference was supplied, this array is empty before the first solve. A reference generated before a failed third-order solve remains available.

The example first minimizes traversal time on a three-axis path, then uses that solution as the reference for a combined time and thermal energy objective. The station array `s` covers the entire path, with rest at both ends. The robot in the path instance `instance` requires a dynamics model. The path constraints are stored in `constraints`.

```cpp
namespace scp = copp::solver::scp;

scp::Solver solver({instance, constraints}, copp::IndexInterval{0, s.size() - 1});

copp::clarabel::Options options;
scp::ScpOptions options_scp;
options_scp.max_iterations = 5;

const scp::ScpResult time_result = solver.topp3_socp(options, options_scp, true);

const std::vector<copp::Objective> objectives{
    copp::Objective::Time(1.0),
    copp::Objective::ThermalEnergy(0.1, std::vector<double>{1.0, 1.0, 1.0}),
};
const scp::ScpResult combined = solver.copp3_socp(objectives);
```

The first call to [`topp3_socp`](@ref copp::solver::scp::Solver::topp3_socp) sets `max_iterations` to 5, allowing up to five third-order solves. The final argument `true` enables `update_reference`, so the solver stores `time_result.profile.a` as the starting reference for the next call.

The second call, [`copp3_socp`](@ref copp::solver::scp::Solver::copp3_socp), assigns weights of 1.0 to time and 0.1 to thermal energy. It uses the default iteration settings for one solve. After success, `result()` holds `combined` and `a_ref()` still contains `time_result.profile.a`.

# Single-Step Solves {#cpp_scp_single_step}

For a single step, pass the reference array as [`a_linearization`](@ref cpp_linearization) to [`topp3::Problem`](@ref copp::solver::topp3::Problem). To include a list of objectives, construct a [`copp3_socp::Problem`](@ref copp::solver::copp3_socp::Problem).

This example calls [`topp2_ra::solve`](@ref copp::solver::topp2_ra::solve) with explicit TOPP2-RA options, then uses the resulting `a_ref` as the reference for one TOPP3-SOCP solve. Problems with the same stations and boundary conditions can share these reference values.

```cpp
namespace topp2 = copp::solver::topp2_ra;
namespace topp3 = copp::solver::topp3;

topp2::Options options_topp2;
const std::vector<double> a_ref = topp2::solve(
    topp2::Problem{{instance, constraints}, copp::IndexInterval{0, s.size() - 1}}, options_topp2);

copp::clarabel::Options options;
const copp::Profile3rd step =
    copp::solver::topp3_socp::solve(topp3::Problem{{instance, constraints}, a_ref}, options);
```

