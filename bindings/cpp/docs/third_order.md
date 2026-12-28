\page cpp_third_order Third-Order Solvers

Third-order solvers support axis jerk limits in addition to velocity, acceleration and torque constraints. The resulting `copp::Profile3rd` stores two values per station, squared parameter speed @f$a=\dot{s}^2@f$ in `profile.a` and parameter acceleration @f$b=\ddot{s}@f$ in `profile.b`.

- <b>Solver interfaces</b> A @ref cpp_third_order_problem "single-step problem" requires a reference profile. The @ref cpp_solvers_scp "sequential convex programming (SCP) interface" accepts an optional initial reference and an iteration limit.
- <b>Objectives</b> @ref cpp_topp3_lp "TOPP3-LP" and @ref cpp_topp3_socp "TOPP3-SOCP" use fixed objectives. @ref cpp_copp3_socp "COPP3-SOCP" accepts a list of objectives and weights.

Before interpolation, @ref cpp_profile_checks "check the profile" against the original constraints.

# Single-Step Problems and Reference Profiles {#cpp_third_order_problem}

[`topp3_lp::Problem`](@ref copp::solver::topp3_lp::Problem) and [`topp3_socp::Problem`](@ref copp::solver::topp3_socp::Problem) are aliases for [`copp::solver::topp3::Problem`](@ref copp::solver::topp3::Problem). COPP3-SOCP uses [`copp3_socp::Problem`](@ref copp::solver::copp3_socp::Problem), which also takes an objective list.

Both problem types accept a path instance `instance` and its constraints `constraints`, or the constraints alone. The problem borrows these inputs, so keep the corresponding objects alive while using it.

<b>Planning range.</b> `idx_s_start` specifies the global index of the first station. The length of `a_linearization` determines the station count. Each entry gives the reference squared parameter speed at one station and must be finite and nonnegative. For a range starting at station 100, `a_linearization[0]` corresponds to station 100. A TOPP2-RA solution can serve as the initial reference.

<b>Boundary conditions.</b> The four entries in `copp::Boundary3` are `a_start`, `a_final`, `b_start` and `b_final`, in that order. To continue a profile, use the squared parameter speed and parameter acceleration at the join as initial conditions. Zero initial speed requires nonnegative initial parameter acceleration. Zero final speed requires nonpositive final parameter acceleration.

The example begins at station 0. `copp::Boundary3{0.0, 0.0, 0.0, 0.0}` specifies rest with zero parameter acceleration at both ends.

```cpp
namespace topp3_socp = copp::solver::topp3_socp;

topp3_socp::Problem problem{
    {instance, constraints},
    a_linearization,
    0,
    copp::Boundary3{0.0, 0.0, 0.0, 0.0},
};
```

When @f$a=b=0@f$ at an endpoint, the third-order model uses adjacent @ref cpp_stationary_intervals "stationary intervals" to describe startup or braking. The default `StationaryBounds{}` allows one stationary interval at each end and requires at least four stations in the planning range. The profile records the actual counts in `profile.num_stationary_start` and `profile.num_stationary_end`.

The problem object copies the reference arrays. The original constraints remain unchanged.

As with @ref cpp_second_order "second-order solvers", the regularity check uses the path instance’s tolerance by default. Set `path_regularity_tol` to override it. Positive infinity or constraints alone skip this check.

## Reference Arrays {#cpp_linearization}

`a_linearization` gives the reference squared parameter speed at each station. `a_linearization_floor` sets a lower bound on reference values only. It must be finite and positive and defaults to `1e-10`.

[`topp3::Problem`](@ref copp::solver::topp3::Problem) and
`copp3_socp::Problem` accept
the optional argument `b_linearization` for the reference parameter acceleration at each station.

The example uses a feasible `profile` from a previous third-order solve. Both `profile.a` and `profile.b` must come from the same profile and have one entry per station. Second-order `b` values belong to intervals and cannot be used directly for `b_linearization`.

```cpp
topp3_socp::Problem with_accelerations{
    {instance, constraints},
    profile.a,
    0,
    copp::Boundary3{0.0, 0.0, 0.0, 0.0},
    copp::solver::topp3::StationaryBounds{},
    1.0e-10,
    profile.b,
};
```

## Replacing Squared Parameter Speed Bounds {#cpp_amax_substitute}

`a_linearization` supplies reference squared speeds. Both [`topp3::Problem`](@ref copp::solver::topp3::Problem) and [`copp3_socp::Problem`](@ref copp::solver::copp3_socp::Problem) accept [`amax_substitute`](@ref copp::solver::topp3::Problem::amax_substitute) to replace the squared-speed bounds @f$a_k \le a_k^{\max}@f$ for this solve.

An empty argument keeps the original bounds by default. With an array, each station uses the supplied value directly. A larger value relaxes the bound at that station. The original constraint rows remain intact. A nonempty array with the wrong length, a `NaN` or a negative value causes the constructor to throw `copp::Error`.

The example passes `a_topp2` from TOPP2-RA on the same grid `s` as the new upper bounds. `a_linearization` remains the reference.

```cpp
const auto a_topp2 = copp::solver::topp2_ra::solve(
    copp::solver::topp2_ra::Problem{{instance, constraints}, copp::IndexInterval{0, s.size() - 1}});

topp3_socp::Problem tightened{
    {instance, constraints},
    a_linearization,
    0,
    copp::Boundary3{0.0, 0.0, 0.0, 0.0},
    copp::solver::topp3::StationaryBounds{},
    1.0e-10,
    {},
    a_topp2,
};
```


@anchor cpp_topp3_conic
# TOPP3-LP {#cpp_topp3_lp}

[`solve`](@ref copp::solver::topp3_lp::solve) returns a third-order profile. Pass the station array `s` and the profile `lp_profile` to [`s_to_t_topp3`](@ref copp::interpolation::s_to_t_topp3) to compute station arrival times. Traversal time is the difference between the final and initial times. With the default initial time of zero, `time.t_final` gives traversal time.

```cpp
auto lp_profile = copp::solver::topp3_lp::solve(problem);
auto time = copp::interpolation::s_to_t_topp3(s, lp_profile);
```

@ref cpp_example_lp "Example · Three-axis motion with jerk limits"

# TOPP3-SOCP {#cpp_topp3_socp}

TOPP3-SOCP optimizes traversal time. Use `s_to_t_topp3` to compute arrival times from the returned profile.

Call `solve` once with `problem`.

```cpp
namespace topp3_socp = copp::solver::topp3_socp;

copp::clarabel::Options options;
options.allow_almost_solved = true;

auto profile = topp3_socp::solve(problem, options);
```

For a second call, the example passes `profile.a` as the new reference and omits `b_linearization`.

```cpp
topp3_socp::Problem next_problem{
    {instance, constraints},
    profile.a,
    0,
    copp::Boundary3{0.0, 0.0, 0.0, 0.0},
};

profile = topp3_socp::solve(next_problem, options);
```

For @ref cpp_solvers_scp "multiple iterations" in a single call, use @ref copp::solver::scp::Solver::topp3_socp "scp::Solver::topp3_socp".

@ref cpp_example_socp_time "Example · Traversal time for three-axis motion"

# COPP3-SOCP {#cpp_copp3_socp}

COPP3-SOCP supports time, thermal energy, linear objectives and total variation of torque. Its @ref copp::solver::copp3_socp::Problem "Problem" takes the objective list after the problem input and uses the same reference data and settings as @ref cpp_topp3_socp "TOPP3-SOCP".

The example calls @ref copp::solver::copp3_socp::solve_expert "solve_expert" to optimize time and thermal energy with weights of 1.0 and 0.1, respectively. The solver computes torque coefficients at each station from the dynamics model associated with `instance`. The second argument to `ThermalEnergy` specifies one normalization factor per torque component. Here the single component has a factor of 1.0.

```cpp
namespace copp3 = copp::solver::copp3_socp;

copp3::Problem copp3_problem{
    {instance, constraints},
    {copp::objective::Time(1.0),
     copp::objective::ThermalEnergy(0.1, {1.0})},
    a_linearization,
    0,
    copp::Boundary3{0.0, 0.0, 0.0, 0.0},
};

copp::clarabel::Options options;
auto expert = copp3::solve_expert(copp3_problem, options);
if (expert.profile) {
    auto time = copp::interpolation::s_to_t_topp3(s, *expert.profile);
}
```

Traversal time can be computed from the profile only when `expert.profile` has a value. In that case `expert.objective_value` gives the weighted total and `expert.objective_terms` gives the unweighted costs in input order. If the solver status is rejected, the @ref cpp_clarabel "termination status and residuals" remain available.

For a single-step solve with constraints alone, use @ref copp::ProblemInput::with_torque_coefficients "ProblemInput::with_torque_coefficients" to supply the coefficients required by thermal energy or total torque variation. See @ref cpp_problem_input "Problem input".

To solve a TOPP3 problem on the same stations with the same constraints, call [`copp3::Problem::as_topp3_problem`](@ref copp::solver::copp3_socp::Problem::as_topp3_problem). The returned [`topp3::Problem`](@ref copp::solver::topp3::Problem) keeps the original rows, stations, boundary conditions and reference data and settings and omits the objective list.

@ref cpp_example_socp_energy "Example · Combining time and thermal energy"


# Profile Checks Before Time Integration {#cpp_profile_checks}

If squared parameter speed @f$a(s)@f$ reaches zero or becomes negative inside an ordinary motion interval, time integration may fail. In this case @ref copp::Profile3rd::force_positive_a "Profile3rd::force_positive_a" can attempt an in-place correction of `profile.a` and `profile.b`. See @ref cpp_positive_a "Squared speed inside motion intervals" for the affected intervals, input requirements and return value.

Even if `repaired` is `false`, some intervals may already have changed. Call @ref copp::Constraints::exceed_topp3 "Constraints::exceed_topp3" to @ref cpp_check_profile "check the resulting profile" against the original constraints. The example starts at global station 0.

```cpp
bool repaired = profile.force_positive_a(s);
auto exceed = constraints.exceed_topp3(profile);
```

The three entries in `exceed` give the maximum violations of first-, second- and third-order constraints, respectively. The profile passes if all three are nonpositive or exceed zero only by about the solver tolerance. A larger entry indicates a violation. If all three are `NaN`, the check is invalid. Check station coverage and profile data. For a nonzero first station ID, pass `idx_s_start` as the second argument to `exceed_topp3`.

First- and second-order checks cover every station. The third-order check skips stationary intervals at both ends and evaluates the original jerk constraints at both ends of each remaining interval. Interior values require separate checks. Verify the limits before @ref cpp_interpolation "time interpolation".
