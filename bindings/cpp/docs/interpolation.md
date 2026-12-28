\page cpp_interpolation Interpolation And Time Profiles

[`<copp/interpolation.hpp>`](@ref interpolation.hpp)

The solver returns motion states at stations `s[k]`. Even with equally spaced stations, the time between arrivals varies with speed. With a control period of 1 ms, sample times generally fall between station arrivals.

After @ref cpp_check_profile "checking the profile against the original constraints", compute the axis positions at each control tick in two steps.

| Step | Mapping | Result |
|---|---|---|
| Compute arrival times | @f$t(s)@f$ | For each station @f$s_k@f$, compute its arrival time @f$t_k@f$ |
| Sample in time | @f$s(t)@f$ | The path parameter at each sample time, used to evaluate the original path for axis positions @f$\boldsymbol{q}(s(t))@f$ |

Both second- and third-order time integration return a [`TimeProfile`](@ref copp::interpolation::TimeProfile). In a result named `time`, `time.t_s[k]` corresponds to station `s[k]` and `time.t_final` is the arrival time at the last station. The first station's time `t0` defaults to 0. The traversal time is `time.t_final - t0`.

# Second-Order Arrival Times

Pass the squared parameter speeds `a` from TOPP2 or COPP2 together with the station array `s`. For @f$N@f$ stations, [`a_to_b_topp2`](@ref copp::interpolation::a_to_b_topp2) returns @f$N-1@f$ interval accelerations. `b[k]` corresponds to @f$[s_k,s_{k+1}]@f$. [`s_to_t_topp2`](@ref copp::interpolation::s_to_t_topp2) returns the arrival times.

The inputs must satisfy `s.size() >= 2` and `a.size() == s.size()`. All entries must be finite, `s` strictly increasing and `a` nonnegative. For finite travel time, the parameter speed can be zero at only one end of any interval.

The example samples one constant-speed profile at a fixed period and at specified times.

```cpp
std::vector<double> s{0.0, 0.5, 1.0};
std::vector<double> a{1.0, 1.0, 1.0};

auto b = copp::interpolation::a_to_b_topp2(s, a);
auto time = copp::interpolation::s_to_t_topp2(s, a);

auto s_uniform = copp::interpolation::t_to_s_topp2_uniform(
    s,
    a,
    time.t_s,
    0.1);

std::vector<double> t_query{0.0, 0.25, 0.5, 1.0};
auto s_query = copp::interpolation::t_to_s_topp2_samples(
    s,
    a,
    time.t_s,
    t_query);
```

`s_uniform` uses a period of 0.1 s and includes both endpoints. The parameters in `s_query` correspond one-to-one to the times in `t_query`.

# Third-Order Arrival Times

TOPP3 and COPP3 solvers return both squared parameter speed `a` and parameter acceleration `b` at every station.

When calling [`s_to_t_topp3`](@ref copp::interpolation::s_to_t_topp3), keep the @ref cpp_stationary_intervals "stationary interval" counts `num_stationary_start` and `num_stationary_end` that accompany the profile.

## Slices and External Arrays

[`copp::Profile3rd`](@ref copp::Profile3rd) owns both arrays `a` and `b` and stores the stationary interval counts at both ends. Both arrays must match the length of the strictly increasing station grid `s`. All values must be finite and `a` must be nonnegative.

[`copp::Profile3rdRef`](@ref copp::Profile3rdRef) borrows external arrays or a portion of an existing profile without copying. The original arrays must remain valid while the view is in use. Only stationary intervals inside the slice count. Each slice must retain at least one non-stationary interval.

The example computes arrival times for the full profile and keeps the original time base for a slice.

Parameter speed is constant at 1 and parameter acceleration is zero at all three stations.

```cpp
std::vector<double> s{0.0, 0.5, 1.0};
copp::Profile3rd profile{
    {1.0, 1.0, 1.0},
    {0.0, 0.0, 0.0},
};

auto time = copp::interpolation::s_to_t_topp3(s, profile);
auto s_uniform = copp::interpolation::t_to_s_topp3_uniform(
    s,
    profile,
    time.t_s,
    0.1);
```

[`slice`](@ref copp::Profile3rd::slice) includes both station indices. The call `profile.slice(1, 2)` selects stations 1 and 2. Passing `time.t_s[1]` as the initial time preserves their original arrival times of 0.5 s and 1 s.

```cpp
auto part = profile.slice(1, 2); // inclusive station indices
auto local_s = copp::Span<const double>(s.data() + 1, 2);
auto local_time = copp::interpolation::s_to_t_topp3(local_s, part, time.t_s[1]);
```

When a profile is delivered in consecutive chunks without shared stations, one interval spans each cut. To include it in incremental timing, prepend the preceding chunk's last path parameter and profile values to the next chunk and use that station's arrival time as the initial time. Keep only one entry for that station when merging results.

## Squared Speed Inside Motion Intervals {#cpp_positive_a}

The parameter speed may be zero at the path endpoints. Ordinary motion intervals require @f$a(s)>0@f$ throughout their interiors. Violations can cause time integration to fail even when the speeds at both ends are positive.

In that case, call [`Profile3rd::force_positive_a`](@ref copp::Profile3rd::force_positive_a) to adjust the profile in place before computing arrival times. The example uses a third-order planning problem with at least four stations, starting at station 0.

```cpp
auto profile = copp::solver::topp3_socp::solve(problem, options);
bool repaired = profile.force_positive_a(s); // a_min defaults to 1e-12
auto exceed = constraints.exceed_topp3(profile);
```

`a_min` sets the target lower bound on squared speed and defaults to `1e-12`. The method skips the first and last motion intervals.

- A `repaired` value of `true` means all attempted adjustments succeeded or none were attempted. Time integration can still fail.
- A return value of `false` may leave partial updates in `a` and `b`.

Fewer than four stations, mismatched lengths, a station grid that is not strictly increasing, nonfinite inputs, negative `a` or `a_min`, or stationary counts that leave no motion interval cause the method to throw [`copp::Error`](@ref copp::Error).

After adjustment, use [`Constraints::exceed_topp3`](@ref copp::Constraints::exceed_topp3) to @ref cpp_check_profile "check the profile" against the original constraints, then recompute arrival times from the adjusted profile. If the first station ID is nonzero, pass `idx_s_start` as the second argument to the check.

# Uniform and Explicit Time Grids

The interpolation functions return the path parameter @f$s(t)@f$ at each requested time @f$t@f$. `time.t_s` must match the length of `s` and contain finite, strictly increasing times. Recompute arrival times after changing a profile.

## Sampling at the Control Period

[`t_to_s_topp2_uniform`](@ref copp::interpolation::t_to_s_topp2_uniform) and [`t_to_s_topp3_uniform`](@ref copp::interpolation::t_to_s_topp3_uniform) sample from `grid.t0` at a fixed step `dt`. The step must be finite and positive, in seconds.

In [`TimeGridOptions`](@ref copp::interpolation::TimeGridOptions), `grid.t0` defaults to 0 and sets the first sample time. The `t0` passed to time integration sets the first station's arrival time. For a profile that starts at a nonzero time, set `grid.t0` to `time.t_s.front()` to sample from the first station.

The example samples a second-order profile starting at 0 s every 1 ms.

```cpp
copp::interpolation::TimeGridOptions grid;
grid.t0 = 0.0;
grid.include_final = true;

auto s_t = copp::interpolation::t_to_s_topp2_uniform(
    s,
    a,
    time.t_s,
    0.001,
    grid);
```

`grid.include_final` defaults to `true`. If the final time falls between ticks, the function appends the endpoint and the last sample interval is shorter than 1 ms. For a controller that requires exactly equal intervals, set the option to `false` to keep only points on the grid. Both settings keep an endpoint that falls on a tick.

See @ref cpp_applications for complete programs that sample second- and third-order profiles at a fixed period.

## Sampling at Specified Times

For diagnostics, plots or synchronization with an external clock, specify query times directly with [`t_to_s_topp2_samples`](@ref copp::interpolation::t_to_s_topp2_samples) or [`t_to_s_topp3_samples`](@ref copp::interpolation::t_to_s_topp3_samples). The array `t_sample` must be nonempty, finite and strictly increasing. The example queries a third-order profile at 0, 0.02 and 0.05 s and at the final time, assuming `time.t_final` exceeds 0.05 s.

```cpp
std::vector<double> t_sample{0.0, 0.02, 0.05, time.t_final};
auto s_t = copp::interpolation::t_to_s_topp3_samples(
    s,
    profile,
    time.t_s,
    t_sample);
```

## From Path Parameters to Axis Positions

Both sampling modes return path parameters in sample order. For a single profile, a sample time outside the range of `time.t_s` produces `NaN` at the corresponding position. In that case, check the time base and range of the queries against the profile before evaluating the path.

If `path` directly describes axis motion in configuration space and every parameter in `s_t` is in its domain, use [`Path::evaluate_q`](@ref copp::Path::evaluate_q) to compute axis positions.

```cpp
auto q = path.evaluate_q(s_t).q;
```

The entry `q(i, j)` is the position of axis `i` at sample `j`.
