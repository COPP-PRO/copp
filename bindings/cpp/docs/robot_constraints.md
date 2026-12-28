\page cpp_robot_constraints Robots and Constraints

[`<copp/robot.hpp>`](@ref robot.hpp)

A <b>limit</b> specifies a physical bound on velocity, acceleration, jerk or torque. Combine the limits in a `LimitSet`. The <b>constraints</b> passed to the solver apply to a particular path instance.

One limit set can serve multiple paths of the same robot. When the toolpath changes, keep the machine's axis limits and regenerate the constraints for the new path. If roughing and finishing share a toolpath and stations, reuse the path instance with different feedrate limits.

| Object | Data | When to update |
|---|---|---|
| @ref copp::Robot "Robot" | Configuration space and dynamics of the robot | Machine model changes |
| @ref copp::PathInstance "PathInstance" | Path and stations supplied to @ref copp::Robot::track "Robot::track" | Path or stations change |
| @ref copp::LimitSet "LimitSet" | Velocity, acceleration and jerk limits in @ref copp::KinematicLimits "KinematicLimits" and torque limits in @ref copp::TorqueLimits "TorqueLimits" | Operating conditions change |
| @ref copp::Constraints "Constraints" | Inequality rows at each station | Path instance or applied limits change |

Call @ref copp::PathInstance::generate_constraints "PathInstance::generate_constraints" to generate constraints for the current path instance and pass both to the solver. If the mathematical TOPP/COPP constraints are already available, you can also @ref cpp_manual_rows "write rows by hand" and pass only the constraints.

Limits apply at the stations. Check the motion between stations separately. After changing the grid, recreate the path instance and regenerate the constraints.

- Torque limits and objectives need torque coefficients. See @subpage cpp_inverse_dynamics.

# Configuration Space and Units

[`robot.config()`](@ref copp::Robot::config) returns the configuration space: the coordinates the robot
drives, such as joints or machine axes, along which the path is planned.  A
[`copp::Space`](@ref copp::Space) is a small copyable handle, valid only with the robot that
returned it.  A default-constructed handle names no space.  An operation given
the handle of another robot, or a handle that names no space, throws
`copp::Error`.

Use consistent units for path coordinates and limits. With joint angles in radians and velocity and acceleration limits in rad/s and rad/s², the resulting times are in seconds. The example uses these units throughout, from joint limits to sampling at the control period.

<details>
<summary>Example · Planning and Sampling a Two-Joint Motion</summary>

@anchor cpp_two_joint_example

The two joint positions are @f$\sin s@f$ and @f$\cos s@f$. Use 101 equally spaced stations on @f$[0,1]@f$. Each joint has a speed limit of 1 rad/s and an acceleration magnitude limit of 2 rad/s². The solver computes a time-optimal motion from rest to rest and returns @f$a=\dot{s}^2@f$ at each station.

Use @ref cpp_interpolation "time interpolation" to find the path parameter every 10 ms, then evaluate the path. The position matrix `q` has one row per joint and one column per sample time. An off-grid endpoint is appended by default.

```cpp
// A path of two joints on 101 stations.
auto path = copp::Path::from_parametric(
    [](copp::Jet3 s) {
        return std::vector<copp::Jet3>{copp::sin(s), copp::cos(s)};
    },
    0.0,
    1.0);

std::vector<double> s(101);
for (std::size_t k = 0; k < s.size(); ++k) {
    s[k] = static_cast<double>(k) / 100.0;
}

copp::Robot robot(2);
copp::PathInstance instance = robot.track(robot.config(), path, s);

// -1 <= dq_i/dt <= 1 and -2 <= d2q_i/dt2 <= 2 for every joint i.
copp::LimitSet limits(robot);
limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                         .with_component_velocity(1.0, -1.0)
                                         .with_component_acceleration(2.0, -2.0));
copp::Constraints constraints = instance.generate_constraints(limits);

// A time-optimal solve from rest to rest.
namespace topp2 = copp::solver::topp2_ra;
topp2::Problem problem{
    {instance, constraints},
    copp::IndexInterval{0, s.size() - 1},
    copp::Boundary2{0.0, 0.0},
};
auto a = topp2::solve(problem);

// The time of each station, then the joint positions every 10 ms, one column
// per sample.
auto time = copp::interpolation::s_to_t_topp2(s, a);
auto s_t = copp::interpolation::t_to_s_topp2_uniform(s, a, time.t_s, 0.01);
copp::Matrix q = instance.eval(robot.config(), s_t).q;
```

</details>

# Setting Limits and Generating Constraints

## Limits

`copp::KinematicLimits` bounds the velocity, acceleration, and jerk of each
component of a space.  In the configuration space the fields bound, for every
joint or axis @f$i@f$ at every station:

| Field | Bound |
|---|---|
| `component_velocity` | @f$v_i^{\min} \le \dot q_i \le v_i^{\max}@f$ |
| `component_acceleration` | @f$a_i^{\min} \le \ddot q_i \le a_i^{\max}@f$ |
| `component_jerk` | @f$j_i^{\min} \le \dddot q_i \le j_i^{\max}@f$ |

`copp::TorqueLimits` bounds the joint torques computed by the robot dynamics, enforcing @f$\tau_i^{\min} \le \tau_i \le \tau_i^{\max}@f$.

All fields above are optional. Each enabled field holds a `copp::SignedBound` with a positive upper bound `max` and a negative lower bound `min`. Use positive or negative infinity to leave the corresponding side unbounded.

Each side is a `copp::Bound`. Its value can be constant or vary by component, station or path parameter. In this table @f$b_i(s)@f$ denotes a bound on component @f$i@f$, independent of the parameter acceleration @f$b(s)@f$.

| Factory | Value at component @f$i@f$ and path parameter @f$s@f$ |
|---|---|
| [`Bound::constant(b)`](@ref copp::Bound::constant), or a `double` | @f$b_i(s) = b@f$ |
| [`Bound::per_component(values)`](@ref copp::Bound::per_component), or a `std::vector<double>` | @f$b_i(s) = b_i@f$, one value per component |
| [`Bound::per_station(values)`](@ref copp::Bound::per_station), or a `copp::Matrix` | one value per component and per station: a `(components x stations)` matrix whose column @f$j@f$ holds the values at station @f$j@f$ of the path instance, counted from 0 |
| [`Bound::piecewise(breaks, values)`](@ref copp::Bound::piecewise) | @f$v_j@f$ for @f$s_j \le s \le s_{j+1}@f$, the same for every component |
| [`Bound::function(f)`](@ref copp::Bound::function) | @f$b_i(s)@f$ written by `f(s, out)` into `out[i]` |

A bare brace list cannot convert to a per-component bound. Use `std::vector<double>{1.0, 2.0}` or `copp::Bound::per_component({1.0, 2.0})`. For per-station bounds, column 0 corresponds to the first station of the current path instance, regardless of its global ID.

[`copp::LimitSet::add_kinematic`](@ref copp::LimitSet::add_kinematic) applies kinematic limits to one space and [`copp::LimitSet::add_dynamic`](@ref copp::LimitSet::add_dynamic) adds torque limits. A set can hold any number of limits. The allowed range for a quantity is the intersection of all applicable ranges.

Both adjacent bounds apply at an interior breakpoint. The example narrows the velocity range from @f$[-2,2]@f$ to @f$[-1,1]@f$ at @f$s=0.5@f$. The breakpoint itself takes the stricter range @f$[-1,1]@f$. A callback computes the torque upper bound from @f$s@f$.

```cpp
// A velocity limit that drops on the second half of the path.
auto v_max = copp::Bound::piecewise({0.0, 0.5, 1.0}, {2.0, 1.0});
auto v_min = copp::Bound::piecewise({0.0, 0.5, 1.0}, {-2.0, -1.0});

// A bound computed from s.
auto torque_max = copp::Bound::function([](double s, copp::Span<double> out) {
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = 10.0 + 5.0 * s;
    }
});

copp::LimitSet limits(robot);
limits.add_kinematic(robot.config(), copp::KinematicLimits{}.with_component_velocity(v_max, v_min))
    .add_dynamic(copp::TorqueLimits{}.with_torque(torque_max, -10.0));
```

@anchor cpp_axis_limits
Set velocity, acceleration and torque limits independently. A velocity limit alone does not impose an acceleration limit. If motion at a station is entirely unbounded, the solver throws `copp::Error`.

You can create the limit set before the path instance. Validation takes place in two steps.

- When a limit is added: a space of another robot, a wrong number of values, an
  upper value that is not positive, a lower value that is not negative, or
  `NaN`.  `add_kinematic` or `add_dynamic` then throws `copp::Error`, and the set
  is unchanged.
- When the set becomes constraint rows: a piecewise bound that does not cover
  the stations, a matrix without one column per station, or a wrong value from
  a function of @f$s@f$.  The values at a station are computed at this point,
  so one bound serves any number of paths.

A limit set is copyable; a copy holds the same limits, and function bounds are
shared with it.  The set does not refer to its `Robot` object and stays valid
after the robot is destroyed.

## Path Instances {#cpp_path_instance}

[`Robot::track`](@ref copp::Robot::track) associates a path with a strictly increasing sequence of station parameters `s`. The two overloads accept a continuous path or precomputed data.

- [`track(space, path, s)`](@ref copp::Robot::track) takes a continuous `copp::Path` and a station grid.
- [`track(space, q, dq, ddq, dddq, s)`](@ref copp::Robot::track) accepts precomputed positions and path derivatives. Each matrix has shape `(dim x s.size())`, with column `j` corresponding to `s[j]`. Third derivatives `dddq` are required only for jerk limits.

A path instance holds station data independently of limits and constraint rows. Multiple limit sets can use the same instance. It shares the robot model and any continuous path supplied to it and remains valid after the original `Robot` and `Path` objects are destroyed.

Two methods return the instance with one property changed.  Both take the
instance by value: call them on the result of [`Robot::track`](@ref copp::Robot::track), or on
`std::move(instance)`.

| Method | Effect |
|---|---|
| [`with_idx_s_start(k)`](@ref copp::PathInstance::with_idx_s_start) | Numbers stations consecutively starting at `k` instead of 0. Path parameters and matrix column order stay the same |
| [`with_path_regularity_tol(tol)`](@ref copp::PathInstance::with_path_regularity_tol) | sets the tolerance of the path regularity check; the default is `0.2`, and `+infinity` skips the check |

[`PathInstance::eval(space, s)`](@ref copp::PathInstance::eval) evaluates the path with derivatives with respect
to @f$s@f$, for example to compute the axis commands on a time grid after
solving.  A continuous path is evaluated anywhere in its range; derivatives
given to `track` are read only at their stations.

### Path Regularity Check

When the input includes a path instance, the problem constructor checks regularity interval by interval by default. Second-order problems require @f$\boldsymbol{q} \in C^1@f$ with bounded second derivatives. Third-order problems also require @f$\boldsymbol{q} \in C^2@f$.

The @f$C^2@f$ check requires third derivatives. Without them, the interface checks only @f$C^1@f$.

When passing only constraints to the solver, call [`PathInstance::check_path_regularity`](@ref copp::PathInstance::check_path_regularity) beforehand. The first two arguments are the starting station ID and the station count. The example checks all stations starting at ID 0 for a third-order problem with tolerance `0.1`.

```cpp
// The stations [0, s.size()), for a third-order problem, with the tolerance 0.1.
instance.check_path_regularity(0, s.size(), 3, 0.1);
```

## Constraints From Limits

[`PathInstance::generate_constraints`](@ref copp::PathInstance::generate_constraints) creates constraints with the station IDs of the current path instance. The constraints can outlive both the instance and the limit set.

[`copp::Constraints::add_limits`](@ref copp::Constraints::add_limits) adds constraints to an existing `Constraints` object. The station IDs and path parameters of the supplied instance determine how the new rows apply.

- <b>Additional constraints on existing stations</b> The IDs and parameters must match existing stations. Both sets of constraints apply, allowing tighter limits on a subrange.
- <b>New stations and their constraints</b> The next batch starts at [`Constraints::idx_s_end()`](@ref copp::Constraints::idx_s_end), one past the last existing ID. Path parameters must continue to increase strictly across the batch boundary.

Both operations preserve existing station IDs. For a planning range spanning several instances, you can pass just the constraints to the solver. See @ref cpp_problem_input "problem inputs".

<b>Tightening the Velocity Limits at Stations 40 Through 59</b>

Reuse the stations and constraints from the @ref cpp_two_joint_example "two-joint example". Take 20 parameters starting at `s[40]` and assign ID 40 to the first station of the subrange. The new bounds narrow both joint velocities to @f$[-0.2,0.2]@f$ rad/s only at stations 40 through 59.

```cpp
// A further limit on the stations 40 to 59 of the workflow example only.
copp::PathInstance part =
    robot.track(robot.config(), path, copp::Span<const double>(s.data() + 40, 20))
        .with_idx_s_start(40);
copp::LimitSet slow(robot);
slow.add_kinematic(robot.config(), copp::KinematicLimits{}.with_component_velocity(0.2, -0.2));
constraints.add_limits(slow, part);
```

<b>Appending Two Batches and Removing the First 30 Stations</b>

Start with an empty `Constraints` object and append two batches of 50 stations and their constraints. Station IDs start at zero.

```cpp
// Two batches of 50 stations, each with its own limits.
copp::Constraints online;
for (std::size_t batch = 0; batch < 2; ++batch) {
    copp::Span<const double> stations(s.data() + 50 * batch, 50);
    copp::PathInstance batch_instance = robot.track(robot.config(), path, stations)
                                            .with_idx_s_start(online.idx_s_end());
    const double speed = batch == 0 ? 1.0 : 0.5;
    copp::LimitSet batch_limits(robot);
    batch_limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                                   .with_component_velocity(speed, -speed)
                                                   .with_component_acceleration(2.0, -2.0));
    online.add_limits(batch_limits, batch_instance);
}

// Drop the first 30 stations. The others keep their ids.
online.pop_front_n(30);
auto [idx_s_begin, idx_s_end] = online.idx_s_range(); // [30, 100)
```

After dropping the first 30 stations, `idx_s_range()` reports the half-open range @f$[30,100)@f$. The next ID is still 100. To plan over all remaining stations, use `copp::IndexInterval{30, 99}`, which includes both endpoints.

If piecewise limits leave stations uncovered or a dynamics evaluation fails, both `generate_constraints` and `add_limits` throw. A failed append leaves the existing constraints unchanged.

## Writing Constraint Rows by Hand {#cpp_manual_rows}

When the coefficients of the inequalities are available at each station, write them directly to `Constraints`. Register the stations with `append_s`, then supply each order's data and starting station ID.

The example assumes that `s` contains at least five stations. Starting at ID 0, it bounds squared parameter speed at the first five stations and applies second-order rows at the first three. The matrices `acc_a`, `acc_b` and `acc_max` hold the coefficients of @f$a@f$, the coefficients of @f$b@f$ and the right-hand sides, respectively, with one column per station. The two rows enforce @f$b\le 2@f$ and @f$-b\le 2@f$, giving @f$-2\le b\le 2@f$.

```cpp
copp::Constraints constraints(s.size());
constraints.append_s(s)
    .add_constraint_1st(std::vector<double>{1.0, 0.8, 1.0, 0.8, 1.0}, 0);

auto acc_a = copp::Matrix::from_rows({
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
});
auto acc_b = copp::Matrix::from_rows({
    {1.0, 1.0, 1.0},
    {-1.0, -1.0, -1.0},
});
auto acc_max = copp::Matrix::from_rows({
    {2.0, 2.0, 2.0},
    {2.0, 2.0, 2.0},
});

constraints.add_constraint_2nd(acc_a.view(), acc_b.view(), acc_max.view(), 0);
```

You can also generate rows from limits and then add rows by hand using the same methods.

```cpp
copp::Constraints constraints = instance.generate_constraints(limits);
constraints.add_constraint_2nd(acc_a.view(), acc_b.view(), acc_max.view(), 0);
```

# Problem Input {#cpp_problem_input}

When constructing a solver `Problem`, [`copp::ProblemInput`](@ref copp::ProblemInput) borrows the supplied data. Pass the path instance and constraints as a pair or just the constraints. Both problems below include all `n` stations from 0 through `n - 1`.

```cpp
copp::solver::topp2_ra::Problem on_path{{instance, constraints}, copp::IndexInterval{0, n - 1}};
copp::solver::topp2_ra::Problem on_rows{constraints, copp::IndexInterval{0, n - 1}};
```

| Input | Automatic path regularity check | Torque coefficients for thermal energy and total torque variation |
|---|---|---|
| `copp::ProblemInput{instance, constraints}` | yes | Computed from robot dynamics by default. Explicit coefficients take precedence in a single-step solve. |
| `constraints` | no | Supplied through [`ProblemInput::with_torque_coefficients`](@ref copp::ProblemInput::with_torque_coefficients) for a single-step solve |

When passing a pair, the instance must cover the whole planning range. Each station must have the same ID and parameter in both objects. Constraints alone can supply handwritten rows or cover a range spanning several path instances.

<b>Multiple instances</b> Call [`PathInstance::check_path_regularity`](@ref copp::PathInstance::check_path_regularity) on each instance. It checks only intervals within that instance. Verify smoothness across instance boundaries separately.

<b>Torque objectives</b> For a single-step solve spanning multiple instances, concatenate each of the three matrices returned by [`PathInstance::torque_coefficients`](@ref copp::PathInstance::torque_coefficients) in station order and construct a [`copp::TorqueCoefficients`](@ref copp::TorqueCoefficients) object. For @ref cpp_solvers_scp "whole-path SCP", provide a path instance with a dynamics model and the matching constraints. Missing coefficients cause a `copp::Error`.

<b>Borrowed inputs</b> A problem cannot borrow a temporary. Ordinary move construction transfers the data to the new owner and preserves the view. Destroying or reassigning the owner invalidates the view. Calling [`with_idx_s_start`](@ref copp::PathInstance::with_idx_s_start) or [`with_path_regularity_tol`](@ref copp::PathInstance::with_path_regularity_tol) on a borrowed instance also invalidates it. Set station IDs and tolerances before constructing the problem.

After invalidation, [`ProblemInput::valid()`](@ref copp::ProblemInput::valid) returns `false` and solving the original problem throws `copp::Error`.

# Checking A Profile Against The Constraints {#cpp_check_profile}

[`Constraints::exceed_topp2`](@ref copp::Constraints::exceed_topp2) and [`Constraints::exceed_topp3`](@ref copp::Constraints::exceed_topp3) return the maximum violation for each order, starting with first order. The profile passes if all entries are nonpositive. A solver meets active limits only within its tolerance, so accept positive entries of that size. A larger entry indicates a violation of that order and `NaN` is inconclusive. Both profiles below start at ID 0. For other starting IDs, pass the station ID of `a[0]` as `idx_s_start`.

```cpp
std::array<double, 2> e2 = constraints.exceed_topp2(a);       // {1st, 2nd}
std::array<double, 3> e3 = constraints.exceed_topp3(profile); // {1st, 2nd, 3rd}
```

Both functions check first-order constraints at each station.

- `exceed_topp2` checks second-order constraints at both ends of each interval.
- `exceed_topp3` checks second-order constraints at each station and third-order constraints at both ends of each interval except the @ref cpp_stationary_intervals "stationary intervals" at the start and end.

If all entries are `NaN`, first verify that the constraints cover all stations starting at `idx_s_start` and that the profile contains only finite values. For second-order profiles, the interval accelerations must be recoverable. For third-order profiles, both arrays must have the same length and at least one interval must remain after excluding the stationary intervals at both ends.

Repeat the checks after any profile adjustment such as [`Profile3rd::force_positive_a`](@ref copp::Profile3rd::force_positive_a).

# Related Examples

- @ref cpp_example_ra2
