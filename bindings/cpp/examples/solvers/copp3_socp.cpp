// Tutorial example: plan a Lissajous path with COPP3-SOCP so that the
// velocity, acceleration and jerk of every axis stay within [-1, 1], trading
// motion time against thermal energy.
//
// The returned profile contains `a = (ds/dt)^2` and `b = d^2s/dt^2` at each station.

#include <cstddef>
#include <cstdio>
#include <exception>
#include <iostream>
#include <utility>
#include <vector>

#include <copp/copp.hpp>

namespace
{
    constexpr double kPi = 3.14159265358979323846;

    const char *stop_reason_name(copp::solver::scp::ScpStopReason reason)
    {
        switch (reason)
        {
        case copp::solver::scp::ScpStopReason::IterationLimit:
            return "IterationLimit";
        case copp::solver::scp::ScpStopReason::ObjectiveTolerance:
            return "ObjectiveTolerance";
        }
        return "unknown";
    }

} // namespace

static int run()
{
    namespace scp = copp::solver::scp;

    // Step 1: A deterministic 3-axis Lissajous path q(s), s in [0, 1].
    const copp::Path path = copp::Path::from_parametric(
        [](copp::Jet3 s)
        {
            return std::vector<copp::Jet3>{
                copp::sin(2.0 * kPi * s + 0.0),
                copp::sin(3.0 * kPi * s + 0.3),
                copp::sin(5.0 * kPi * s + 0.7),
            };
        },
        0.0,
        1.0);

    // `n` is the number of stations s_i at which the constraints hold.
    const std::size_t n = 1001;
    std::vector<double> s(n);
    for (std::size_t j = 0; j < n; ++j)
    {
        s[j] = static_cast<double>(j) / static_cast<double>(n - 1);
    }

    // Step 2: A 3-axis robot, a point mass per axis, and the path on its
    // stations.
    constexpr std::size_t kDim = 3;
    const copp::Robot robot = copp::Robot(kDim).with_dynamics(copp::PointMass(kDim));
    const copp::PathInstance instance = robot.track(robot.config(), path, s);

    // Step 3: Set velocity, acceleration and jerk limits of [-1, 1] on each axis.
    copp::LimitSet limits(robot);
    limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                             .with_component_velocity(1.0, -1.0)
                                             .with_component_acceleration(1.0, -1.0)
                                             .with_component_jerk(1.0, -1.0));
    const copp::Constraints constraints = instance.generate_constraints(limits);

    // Step 4: Configure the objectives, the backend and the outer SCP iteration.
    // Set the time weight to 1.0 and the thermal energy weight to 0.1.
    // The thermal energy uses the torque of the robot, and with it the
    // dynamics: the point mass of step 2, tau = ddq. A real robot attaches its
    // own inverse dynamics with `Robot::with_dynamics`.
    std::vector<copp::Objective> objectives{
        copp::Objective::Time(1.0),
        copp::Objective::ThermalEnergy(0.1, std::vector<double>(kDim, 1.0)),
    };

    copp::clarabel::Options options_socp;
    options_socp.allow_almost_solved = true;
    options_socp.allow_insufficient_progress = true;
    // With the thermal energy, the cone problem is ill-conditioned near its
    // optimum, and Clarabel can stall before its default tolerances of 1e-8.
    // Tolerances of 1e-6 avoid this and change t_final by about 1e-6 s.
    options_socp.clarabel_settings.tol_gap_abs = 1.0e-6;
    options_socp.clarabel_settings.tol_gap_rel = 1.0e-6;
    options_socp.clarabel_settings.tol_feas = 1.0e-6;
    // Use the initial reference as the upper bounds on squared parameter speed.
    scp::ScpOptions options_scp;
    options_scp.amax_substitute = true;

    // Step 5: Solve on [0, n - 1] with both endpoints at rest. Omit a_ref.
    scp::Solver solver(
        {instance, constraints},
        copp::IndexInterval{0, n - 1},
        copp::Boundary3{0.0, 0.0, 0.0, 0.0},
        copp::solver::topp3::StationaryBounds::both(1),
        std::move(objectives));
    // Passing true as update_reference would make this profile the next reference.
    const scp::ScpResult result = solver.copp3_socp(options_socp, options_scp, false);
    const copp::Profile3rd &profile = result.profile;

    // Step 6: Post-process the final profile: (profile, s) -> t(s) -> s(t).
    // t_final is the traversal time; t_s[i] is the time at which s_i is reached.
    const auto time = copp::interpolation::s_to_t_topp3(s, profile, 0.0);
    // Sample s(t) every 1e-3 seconds for plotting or downstream control.
    const double dt = 1.0e-3;
    const auto s_t = copp::interpolation::t_to_s_topp3_uniform(s, profile, time.t_s, dt);

    // Step 7: Report the final trajectory and the outcome of the outer loop.
    std::printf("COPP3-SOCP done.\n");
    std::printf("dim = %zu, N = %zu\n", kDim, n);
    std::printf("iterations = %zu, stop_reason = %s\n",
                result.iterations, stop_reason_name(result.stop_reason));
    std::printf("t_final = %.6f s\n", time.t_final);
    std::printf("a_profile.len() = %zu\n", profile.a.size());
    std::printf("b_profile.len() = %zu\n", profile.b.size());
    std::printf("s(t) samples = %zu\n", s_t.size());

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
