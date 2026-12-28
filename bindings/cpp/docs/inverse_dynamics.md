\page cpp_inverse_dynamics Inverse Dynamics

[`<copp/robot.hpp>`](@ref robot.hpp)

An inverse dynamics model computes the required joint torques from joint positions, velocities and accelerations. An extended arm may need torque to support a payload even when all joints are at rest.

Both torque constraints and torque objectives use station torque coefficients. Computing these coefficients from a path instance requires a dynamics model on the robot. Without one, the operation throws `copp::Error`. For a single solve, you can also @ref cpp_problem_input "supply station torque coefficients directly".

# Dynamics Models and Callbacks

For @f$\boldsymbol{\tau} = \ddot{\boldsymbol{q}}@f$, explicitly attach @ref copp::PointMass "PointMass" dynamics.

```cpp
copp::Robot robot = copp::Robot(2).with_dynamics(copp::PointMass(2));
```

To account for inertia, gravity or other effects, pass an inverse dynamics callback when constructing the robot. Each call receives one joint state and must write every component of `tau`. Here `dq` and `ddq` are the first and second derivatives of joint position with respect to <b>time</b>. The matrices with the same names in path evaluation hold derivatives with respect to the path parameter.

The inverse dynamics callback must follow the model

@f[
\boldsymbol{\tau} = \boldsymbol{M}(\boldsymbol{q}) \ddot{\boldsymbol{q}}
+ \boldsymbol{C}(\boldsymbol{q}, \dot{\boldsymbol{q}}) \dot{\boldsymbol{q}}
+ \boldsymbol{g}(\boldsymbol{q})
+ \boldsymbol{f}(\boldsymbol{q}, \operatorname{sgn}(\dot{\boldsymbol{q}})).
@f]

The friction term @f$\boldsymbol{f}@f$ may be zero or use Coulomb friction. Magnitudes may differ by direction and must be independent of speed. Set the friction torque to zero at or near zero joint velocity. [`copp::InverseDynamics`](@ref copp::InverseDynamics) does not support viscous friction. An unsupported model may give incorrect torques and objective values without an error.

The example reuses `path` and `s` from the @ref cpp_two_joint_example "two-joint example". Both joints have inertia and gravity terms. Only the first has friction, with different magnitudes for the two directions. Both torque ranges are @f$[-5,5]@f$. Pass the limit set to `generate_constraints`.

```cpp
copp::Robot robot(
    2,
    [](copp::Span<const double> q,
       copp::Span<const double> dq,
       copp::Span<const double> ddq,
       copp::Span<double> tau) {
        const double friction = dq[0] > 1e-16 ? 0.1 : (dq[0] < -1e-16 ? -0.08 : 0.0);
        tau[0] = 1.5 * ddq[0] + friction + std::sin(q[0]);
        tau[1] = 0.8 * ddq[1] + 0.5 * std::sin(q[1]);
    });
copp::PathInstance instance = robot.track(robot.config(), path, s);

std::vector<double> tau_upper{5.0, 5.0};
std::vector<double> tau_lower{-5.0, -5.0};
copp::LimitSet limits(robot);
limits.add_dynamic(copp::TorqueLimits{}.with_torque(tau_upper, tau_lower));
copp::Constraints constraints = instance.generate_constraints(limits);
```

## Replacing the Dynamics Model

To attach or replace the dynamics of an existing robot, call [`copp::Robot::with_dynamics`](@ref copp::Robot::with_dynamics) before creating a path instance. The method takes ownership of the original robot and returns it with the new model. Existing limit sets remain valid.

```cpp
// `dynamics` is a callback like the one above.
copp::Robot bare(2);
copp::Robot robot = std::move(bare).with_dynamics(dynamics);
```

While a path instance still shares the robot model, `with_dynamics` throws `copp::Error`. The original robot is left in a moved-from state even if the call fails.

## Callback Timing and Lifetime

The robot and its path instances retain the inverse dynamics callback. Objects captured by reference must outlive the robot and all its path instances.

The following operations may invoke the callback. Calls are serialized.

- Generating torque constraints.
- Requesting coefficients with [`PathInstance::torque_coefficients`](@ref copp::PathInstance::torque_coefficients).
- Constructing or solving a problem with a path instance and a torque objective.

Callbacks, both inverse dynamics and bound functions, report failures by
throwing.  The operation that called them throws `copp::Error` with the message
of the original exception.  A callback that changes the limit set being read,
or touches the constraints being changed, gets `copp::Error` instead of
corrupting them.

@anchor cpp_dynamics_example
# Inputs for Torque Objectives

[`ThermalEnergy`](@ref copp::Objective::ThermalEnergy) and [`TotalVariationTorque`](@ref copp::Objective::TotalVariationTorque) require a path instance with a dynamics model and the corresponding constraints for @ref cpp_solvers_scp "full-path SCP". For a single step with only `Constraints`, supply the torque coefficients separately.

The example reuses the torque constraints generated above. It extracts coefficients at all stations with [`PathInstance::torque_coefficients`](@ref copp::PathInstance::torque_coefficients) and passes the constraints and [`copp::TorqueCoefficients`](@ref copp::TorqueCoefficients) to a second-order solver to optimize traversal time and thermal energy together.

```cpp
// The coefficients of every station, then a problem on the constraints alone.
copp::TorqueCoefficients coefficients = instance.torque_coefficients(0, s.size());

copp::solver::copp2_socp::Problem problem{
    copp::ProblemInput(constraints).with_torque_coefficients(coefficients),
    {copp::objective::Time(1.0), copp::objective::ThermalEnergy(0.05, {1.0, 1.0})},
    copp::IndexInterval{0, s.size() - 1},
    copp::Boundary2{0.0, 0.0},
};
```

[`a()`](@ref copp::TorqueCoefficients::a), [`b()`](@ref copp::TorqueCoefficients::b) and [`g()`](@ref copp::TorqueCoefficients::g) return the coefficient matrices for squared parameter speed, parameter acceleration and the constant term, respectively. Each row corresponds to a joint. Column `j` corresponds to station `idx_s_start() + j`. Each matrix must cover all stations in the planning range. For multiple path instances concatenate the corresponding matrices in station order.

For torque objectives see @ref cpp_objectives_clarabel. Input lifetimes are described in @ref cpp_solver_input.
