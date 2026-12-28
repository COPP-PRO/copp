\page cpp_problem Problem Formulation and Notation

Given a geometric path @f$q(s)@f$, endpoint states and motion limits, the solver optimizes the time law @f$s(t)@f$ for the chosen objective to obtain the axis trajectories @f$q(s(t))@f$. On each motion segment, @f$s(t)@f$ is strictly increasing, even when the parameter speed is zero at one or both endpoints. The same conventions apply to the full path and to any segment of it.

Time-optimal path parameterization (TOPP) aims to minimize traversal time. Convex-objective path parameterization (COPP) can combine costs such as time and thermal energy. See @ref cpp_objectives_clarabel for the objectives supported by each solver.

# Paths, Stations and Times {#cpp_stations}

Path construction uses waypoints, speed planning uses stations, and sampling at the control period produces interpolated points. These three sets of points can differ in both location and count.

| Data | Purpose | Count |
|---|---|---|
| Waypoints | Construct a @ref copp::Path "Path" by interpolation or fitting | Set by the input geometry |
| Stations @f$s_k@f$ | Specify constraints and read the planned states | @f$N@f$ stations, @f$N-1@f$ intervals |
| Arrival times @f$t_k@f$ | Associate a time with each station such that @f$s(t_k)=s_k@f$ | @f$N@f$ |
| Interpolated points | Find the path parameter at each requested time, then evaluate the axis positions | Set by the time grid |

Waypoints need not coincide with stations. Station parameters increase strictly and need not be equally spaced. @ref copp::Robot::track "Robot::track" associates the robot model, path and stations in a @ref cpp_path_instance "path instance". Checks at stations do not cover the interior of an interval.

# Path Derivatives and Motion Variables {#cpp_path_derivatives}

Let @f$q_i(s)@f$ denote the position of axis @f$i@f$. Primes denote derivatives with respect to the path parameter @f$s@f$ and dots denote derivatives with respect to time @f$t@f$. For example, @f$\displaystyle q_i'=\frac{\mathrm{d}q_i}{\mathrm{d}s}@f$ and @f$\displaystyle \dddot{s}=\frac{\mathrm{d}^3s}{\mathrm{d}t^3}@f$.

The solver uses @f$a@f$ for squared parameter speed and @f$b@f$ for parameter acceleration.

@f[
a=\dot{s}^{\,2},\qquad \dot{s}=\sqrt{a},\qquad b=\ddot{s}.
@f]

In configuration space, @ref copp::PathInstance::eval "PathInstance::eval" returns matrices with one row per axis and one column per input path parameter, in input order. On the planning grid, `dq(i, k)` is @f$q_i'(s_k)@f$.

When @f$s@f$ is the arc length of the tool tip path, @f$\dot{s}@f$ is the feed rate. With normalized arc length, the feed rate is the path length times the path speed.

# Constraint Order and Profiles {#cpp_order_profiles}

The digit in TOPP2, COPP2, TOPP3 and COPP3 identifies the problem order. Second-order models support velocity, acceleration and torque limits. Third-order models also support jerk limits.

| Model | Solver output | Parameter acceleration |
|---|---|---|
| @ref cpp_second_order "Second order" | `a[k]` at @f$N@f$ stations | One value per interval, @f$N-1@f$ in total |
| @ref cpp_third_order "Third order" | `a[k]` and `b[k]` in @ref copp::Profile3rd "Profile3rd" | One value per station, @f$N@f$ in total |

@anchor cpp_station_dynamics
For second-order results, @ref copp::interpolation::a_to_b_topp2 "a_to_b_topp2" returns the parameter acceleration `b[k]` for each interval @f$[s_k,s_{k+1}]@f$. For third-order results, `b[k]` is the parameter acceleration at @f$s_k@f$.

The second-order profile `a` can serve as the @ref cpp_third_order_problem "initial reference for third-order planning". A second-order `b[k]` represents an entire interval and cannot directly supply a third-order station acceleration.

## Boundary Conditions and Stationary Intervals {#cpp_stationary_intervals}

In a second-order problem, @ref copp::Boundary2 "Boundary2" specifies the squared endpoint speeds in the order `a_start`, `a_final`. In a third-order problem, @ref copp::Boundary3 "Boundary3" appends the endpoint accelerations `b_start`, `b_final` in that order.

A <b>stationary interval</b> is an interval at the start or end of a third-order profile where the corresponding endpoint has @f$a=b=0@f$. A profile can have several such intervals at either end. The term refers to the endpoint state and does not imply a dwell.

By default, @ref copp::solver::topp3::StationaryBounds "StationaryBounds" allows one stationary interval at each end. The returned profile records the actual counts at the start and end in `num_stationary_start` and `num_stationary_end`, respectively.

See @ref cpp_third_order_problem for solver-specific boundary conditions.

# Index Conventions {#cpp_station_ranges}

The closed interval of station indices @f$[i,j]@f$ is [`copp::IndexInterval{i, j}`](@ref copp::IndexInterval) in C++. It contains @f$j-i+1@f$ stations and @f$j-i@f$ intervals. Result arrays start at zero, so `a[k]` corresponds to station @f$i+k@f$.

@ref copp::Constraints::idx_s_end "Constraints::idx_s_end()" returns one past the last station index in the constraint object.

See @ref cpp_interpolation for converting profiles to station arrival times and control samples.
