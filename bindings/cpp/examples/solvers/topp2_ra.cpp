// Tutorial example: solve a second-order TOPP2-RA problem.
//
// Supply a path, stations and axis limits. Read `a(s) = (ds/dt)^2` at each
// station and interpolate the profile in time.

#include <cmath>
#include <exception>
#include <iostream>
#include <vector>

#include <copp/copp.hpp>

static int run()
{
    constexpr std::size_t dim = 3;
    constexpr std::size_t n = 1001;

    // Step 1: Provide a smooth path with analytic derivatives up to second
    // order. TOPP2 does not need third derivatives.
    auto path = copp::Path::from_evaluator_2nd(
        dim,
        0.0,
        1.0,
        [](copp::Span<const double> s,
           copp::MatrixRef q,
           copp::MatrixRef dq,
           copp::MatrixRef ddq)
        {
            const double pi_local = 3.14159265358979323846;
            const double freq[3] = {2.0 * pi_local, 3.0 * pi_local, 5.0 * pi_local};
            const double phase[3] = {0.0, 0.3, 0.7};

            for (std::size_t j = 0; j < s.size(); ++j)
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    const double x = freq[axis] * s[j] + phase[axis];
                    q(axis, j) = std::sin(x);
                    dq(axis, j) = freq[axis] * std::cos(x);
                    ddq(axis, j) = -freq[axis] * freq[axis] * std::sin(x);
                }
            }
        });

    // Step 2: Build a uniform station grid on the path parameter interval.
    std::vector<double> s(n);
    for (std::size_t k = 0; k < n; ++k)
    {
        s[k] = static_cast<double>(k) / static_cast<double>(n - 1);
    }

    const std::vector<double> upper(dim, 1.0);
    const std::vector<double> lower(dim, -1.0);

    // Step 3: Create the robot and put the path on the stations. The path
    // instance samples the path derivatives there.
    copp::Robot robot(dim);
    copp::PathInstance instance = robot.track(robot.config(), path, s);

    // Step 4: Collect the limits in a limit set:
    // `-1 <= dq_i/dt <= 1` and `-1 <= d2q_i/dt2 <= 1` for every axis `i`.
    copp::LimitSet limits(robot);
    limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                             .with_component_velocity(upper, lower)
                                             .with_component_acceleration(upper, lower));
    copp::Constraints constraints = instance.generate_constraints(limits);

    namespace topp2 = copp::solver::topp2_ra;

    // Step 5: The problem borrows the path instance and the constraints, which
    // must outlive the problem and the solver call.
    topp2::Problem problem{
        {instance, constraints},
        copp::IndexInterval{0, n - 1},
        copp::Boundary2{0.0, 0.0},
    };

    // Step 6: Solve for the node profile `a`, integrate time, and create a
    // uniform `s(t)` sampling.
    auto a = topp2::solve(problem);
    auto time = copp::interpolation::s_to_t_topp2(s, a, 0.0);
    auto s_t = copp::interpolation::t_to_s_topp2_uniform(s, a, time.t_s, 1.0e-3);

    std::cout << "TOPP2-RA done.\n";
    std::cout << "dim = " << dim << ", N = " << n << "\n";
    std::cout << "t_final = " << time.t_final << " s\n";
    std::cout << "a_profile.len() = " << a.size() << "\n";
    std::cout << "s(t) samples = " << s_t.size() << "\n";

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
