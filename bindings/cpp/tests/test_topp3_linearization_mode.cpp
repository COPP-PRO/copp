// Test purpose: verify the optional `b_linearization` problem argument. A
// solved third-order profile is fed back as `(a_linearization,
// b_linearization)` to select adaptive anchoring for TOPP3 and COPP3.

#include <cmath>
#include <iostream>
#include <vector>

#include <copp/copp.hpp>

namespace
{

    int fail(const char *message)
    {
        std::cerr << message << "\n";
        return 1;
    }

} // namespace

int main()
{
    const std::vector<double> s{0.0, 0.1666666667, 0.3333333333, 0.5, 0.6666666667, 0.8333333333, 1.0};
    const std::vector<double> upper{1.0, 1.0};
    const std::vector<double> lower{-1.0, -1.0};
    const std::vector<double> a_linearization(s.size(), 1.0);
    const copp::Boundary3 boundary{0.0, 0.0, 0.0, 0.0};

    auto path = copp::Path::from_parametric(
        [](copp::Jet3 x)
        {
            return std::vector<copp::Jet3>{x, 2.0 * x};
        },
        0.0,
        1.0);

    copp::Robot robot(2);
    copp::LimitSet limits(robot);
    limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                             .with_component_velocity(upper, lower)
                                             .with_component_acceleration(upper, lower)
                                             .with_component_jerk(upper, lower));
    const copp::PathInstance instance = robot.track(robot.config(), path, s);
    const copp::Constraints constraints = instance.generate_constraints(limits);

    copp::clarabel::Options options;
    options.allow_almost_solved = true;
    options.allow_max_iterations = true;
    options.allow_insufficient_progress = true;

    namespace topp3 = copp::solver::topp3;
    namespace copp3 = copp::solver::copp3_socp;
    topp3::Problem problem{{instance, constraints}, a_linearization, 0, boundary, 1};
    if (!problem.b_linearization().empty())
    {
        return fail("default TOPP3 problem should use direct linearization");
    }

    const auto check_refinement = [&](const copp::Profile3rd &first,
                                      const auto &check_topp3,
                                      const auto &check_copp3)
    {
        topp3::Problem refined{
            {instance, constraints},
            first.a,
            0,
            boundary,
            1,
            1.0e-10,
            first.b,
        };
        if (refined.b_linearization() != first.b || refined.a_linearization() != first.a)
        {
            return fail("TOPP3 problem should copy the linearization profile");
        }

        if (const int result = check_topp3(refined); result != 0)
        {
            return result;
        }

        const std::vector<double> short_b(first.b.begin(), first.b.end() - 1);
        try
        {
            topp3::Problem mismatched{
                {instance, constraints},
                first.a,
                0,
                boundary,
                1,
                1.0e-10,
                short_b,
            };
            return fail("expected mismatched b_linearization to throw");
        }
        catch (const copp::Error &error)
        {
            if (error.status() != copp::Status::invalid_input)
            {
                return fail("unexpected mismatched b_linearization error status");
            }
        }

        copp3::Problem copp_problem{
            {instance, constraints},
            {copp::objective::Time(1.0)},
            first.a,
            0,
            boundary,
            1,
            1.0e-10,
            first.b,
        };
        if (copp_problem.b_linearization() != first.b)
        {
            return fail("COPP3 problem should copy b_linearization");
        }

        return check_copp3(copp_problem);
    };

    const auto has_positive_duration = [&](const copp::Profile3rd &profile)
    {
        const auto time = copp::interpolation::s_to_t_topp3(s, profile);
        return std::isfinite(time.t_final) && time.t_final > 0.0;
    };

    const auto check_clarabel_topp3 = [&](const topp3::Problem &refined)
    {
        // Adaptive anchoring must still yield a solvable third-order problem on
        // both Clarabel backends.
        const auto second = copp::solver::topp3_lp::solve(refined, options);
        if (second.len() != s.size())
        {
            return fail("unexpected adaptive TOPP3-LP profile");
        }
        if (!has_positive_duration(second))
        {
            return fail("unexpected adaptive TOPP3-LP time interpolation");
        }

        const auto second_socp = copp::solver::topp3_socp::solve(refined, options);
        if (second_socp.len() != s.size())
        {
            return fail("unexpected adaptive TOPP3-SOCP profile");
        }
        return 0;
    };
    const auto check_clarabel_copp3 = [&](const copp3::Problem &copp_problem)
    {
        const auto copp_profile = copp3::solve(copp_problem, options);
        if (copp_profile.len() != s.size())
        {
            return fail("unexpected adaptive COPP3-SOCP profile");
        }
        return 0;
    };
    const auto lp_seed = copp::solver::topp3_lp::solve(problem, options);
    int result = check_refinement(lp_seed, check_clarabel_topp3, check_clarabel_copp3);
    return result;
}
