// Tutorial example: create a robot with a C++ inverse-dynamics callback.
//
// The callback is used by torque limits and torque objectives. This example
// keeps the dynamics intentionally small so the data flow is visible:
// `tau = inertia * ddq + friction + gravity * sin(q)`, where the Coulomb
// friction is `friction_forward` when `dq > 0`, `-friction_backward` when
// `dq < 0`, and zero at rest. The library supports only Coulomb friction,
// whose size may differ between the two directions as here, or no friction;
// viscous friction, such as `c * dq`, is not supported.

#include <cmath>
#include <exception>
#include <iostream>
#include <vector>

#include <copp/copp.hpp>

struct ToyArmDynamics
{
    std::vector<double> inertia{1.2, 0.8};
    std::vector<double> friction_forward{0.08, 0.05};
    std::vector<double> friction_backward{0.06, 0.04};
    std::vector<double> gravity{0.4, 0.25};

    void operator()(
        copp::Span<const double> q,
        copp::Span<const double> dq,
        copp::Span<const double> ddq,
        copp::Span<double> tau) const
    {
        // The callback receives one state at a time. All spans have length equal
        // to the robot dimension, and `tau` must be fully overwritten. A joint
        // whose velocity is zero or nearly zero has no friction.
        for (std::size_t i = 0; i < tau.size(); ++i)
        {
            double friction = 0.0;
            if (dq[i] > 1e-16)
            {
                friction = friction_forward[i];
            }
            else if (dq[i] < -1e-16)
            {
                friction = -friction_backward[i];
            }
            tau[i] = inertia[i] * ddq[i] + friction + gravity[i] * std::sin(q[i]);
        }
    }
};

static int run()
{
    // Step 1: Create stations and joint/torque limits. Torque limits use the
    // dynamics of the robot, here the callback below.
    std::vector<double> s{0.0, 0.25, 0.5, 0.75, 1.0};
    std::vector<double> upper{3.0, 3.0};
    std::vector<double> lower{-3.0, -3.0};
    std::vector<double> torque_upper{50.0, 50.0};
    std::vector<double> torque_lower{-50.0, -50.0};

    // Step 2: Build a path with derivatives available through Jet3.
    auto path = copp::Path::from_parametric(
        [](copp::Jet3 x)
        {
            return std::vector<copp::Jet3>{
                x,
                copp::sin(x),
            };
        },
        0.0,
        1.0);

    ToyArmDynamics dynamics;

    // Step 3: Create the robot with the callback. The robot and its path
    // instances own a copy of the callback; captured objects must remain valid
    // while they exist.
    copp::Robot robot(
        2,
        [dynamics](
            copp::Span<const double> q,
            copp::Span<const double> dq,
            copp::Span<const double> ddq,
            copp::Span<double> tau)
        {
            dynamics(q, dq, ddq, tau);
        });

    // Step 4: Create the path instance and set velocity, acceleration and torque limits.
    // The robot uses `ToyArmDynamics` for the torque limits.
    copp::PathInstance instance = robot.track(robot.config(), path, s);
    copp::LimitSet limits(robot);
    limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                             .with_component_velocity(upper, lower)
                                             .with_component_acceleration(upper, lower))
        .add_dynamic(copp::TorqueLimits{}.with_torque(torque_upper, torque_lower));
    copp::Constraints constraints = instance.generate_constraints(limits);

    namespace copp2 = copp::solver::copp2_socp;

    // Step 5: ThermalEnergy uses inverse dynamics as part of the objective. It
    // reads them through the path instance of the input.
    copp2::Problem problem{
        {instance, constraints},
        {
            copp::objective::Time(1.0),
            copp::objective::ThermalEnergy(0.05, {1.0, 1.0}),
        },
        copp::IndexInterval{0, s.size() - 1},
        copp::Boundary2{0.0, 0.0},
    };

    // Step 6: Expert output exposes accepted profile and objective diagnostics.
    auto expert = copp2::solve_expert(problem);
    if (!expert.a)
    {
        std::cerr << "Clarabel did not return an accepted profile\n";
        return 1;
    }

    auto time = copp::interpolation::s_to_t_topp2(s, *expert.a, 0.0);
    std::cout << "has_inverse_dynamics = " << robot.has_inverse_dynamics() << "\n";
    std::cout << "accepted a length = " << expert.a->size() << "\n";
    std::cout << "t_final = " << time.t_final << "\n";
    std::cout << "objective = " << *expert.objective_value << "\n";

    return 0;
}

int main()
{
    // Never let an exception escape main(): on Windows an uncaught C++ exception
    // terminates the process silently (exit code 0xC0000409) with no output.
    try
    {
        return run();
    }
    catch (const copp::Error &err)
    {
        std::cerr << "Error: " << err.what() << "\n";
        return 1;
    }
    catch (const std::exception &err)
    {
        std::cerr << "Error: " << err.what() << "\n";
        return 1;
    }
}
