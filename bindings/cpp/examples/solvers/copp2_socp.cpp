// Tutorial example: solve a second-order COPP2-SOCP problem with Clarabel.
//
// COPP extends TOPP by optimizing an objective list. This example attaches the
// point-mass torque model (`tau = ddq`) to the robot and asks for expert
// diagnostics so we can print the accepted objective value.

#include <exception>
#include <iostream>
#include <vector>

#include <copp/copp.hpp>

static int run()
{
    // Step 1: Define a small station grid and symmetric joint limits.
    std::vector<double> s{0.0, 0.25, 0.5, 0.75, 1.0};
    std::vector<double> upper{10.0, 10.0};
    std::vector<double> lower{-10.0, -10.0};

    // Step 2: Define both coordinates as functions of the path parameter.
    auto path = copp::Path::from_parametric(
        [](copp::Jet3 x) {
            return std::vector<copp::Jet3>{
                x,
                copp::powi(x, 2),
            };
        },
        0.0,
        1.0);

    // Step 3: Create the robot and apply velocity, acceleration and torque limits.
    // The point-mass model supplies the dynamics required for torque limits.
    copp::Robot robot = copp::Robot(2).with_dynamics(copp::PointMass(2));
    copp::PathInstance instance = robot.track(robot.config(), path, s);
    copp::LimitSet limits(robot);
    limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                             .with_component_velocity(upper, lower)
                                             .with_component_acceleration(upper, lower))
        .add_dynamic(copp::TorqueLimits{}.with_torque(upper, lower));
    copp::Constraints constraints = instance.generate_constraints(limits);

    namespace copp2 = copp::solver::copp2_socp;

    // Step 4: Objective descriptors are copied into the problem. The path
    // instance and the constraints are borrowed, so they must remain alive
    // through the solve. The torque objective reads the dynamics through the
    // path instance.
    copp2::Problem problem{
        {instance, constraints},
        {
            copp::objective::Time(1.0),
            copp::objective::ThermalEnergy(0.05, {1.0, 1.0}),
        },
        copp::IndexInterval{0, s.size() - 1},
        copp::Boundary2{0.0, 0.0},
    };

    // Step 5: Adjust Clarabel acceptance/settings and request expert output.
    copp::clarabel::Options options;
    options.allow_almost_solved = true;
    options.clarabel_settings.max_iter = 200;

    auto expert = copp2::solve_expert(problem, options);
    if (!expert.a)
    {
        std::cerr << "Clarabel did not return an accepted profile\n";
        return 1;
    }

    // Step 6: Convert the accepted profile into a time trajectory.
    auto time = copp::interpolation::s_to_t_topp2(s, *expert.a, 0.0);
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
