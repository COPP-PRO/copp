// Test purpose: solve a minimal TOPP2-RA problem through the C++ facade and
// verify the returned `a(s)` profile respects boundary and upper-bound checks,
// and that a tolerance given to the problem replaces the path regularity
// tolerance of the path instance.

#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <copp/copp.hpp>

namespace
{
    int fail(const char *message)
    {
        std::cerr << message << "\n";
        return 1;
    }

    bool near(double lhs, double rhs)
    {
        return std::abs(lhs - rhs) < 1.0e-10;
    }

    template <typename Fn>
    bool throws_error(Fn &&fn)
    {
        try
        {
            fn();
        }
        catch (const copp::Error &)
        {
            return true;
        }
        return false;
    }
} // namespace

int main()
{
    const std::vector<double> s{0.0, 0.5, 1.0};
    const std::vector<double> amax{1.0, 1.0, 1.0};

    copp::Constraints constraints(s.size());
    constraints.append_s(s).add_constraint_1st(amax, 0);

    namespace topp2 = copp::solver::topp2_ra;

    topp2::Problem problem{
        constraints,
        copp::IndexInterval{0, s.size() - 1},
        copp::Boundary2{0.0, 0.0},
    };

    if (problem.s_len() != s.size())
    {
        return fail("unexpected TOPP2 problem length");
    }

    const auto reach_backward = topp2::reach_set_backward(problem);
    const auto reach_bidirectional = topp2::reach_set_bidirectional(problem);
    const auto a = topp2::solve(problem);

    if (reach_backward.len() != s.size() || reach_bidirectional.len() != s.size())
    {
        return fail("unexpected reach set length");
    }
    if (a.size() != s.size())
    {
        return fail("unexpected a profile length");
    }
    if (!near(a.front(), 0.0) || !near(a.back(), 0.0))
    {
        return fail("unexpected boundary values");
    }
    if (!std::isfinite(a[1]) || a[1] < 0.0 || a[1] > 1.0 + 1.0e-8)
    {
        return fail("unexpected interior a value");
    }

    const auto time = copp::interpolation::s_to_t_topp2(s, a, 0.0);
    const auto s_t = copp::interpolation::t_to_s_topp2_uniform(s, a, time.t_s, 0.25);
    if (s_t.empty() || !near(s_t.front(), 0.0) || !near(s_t.back(), 1.0))
    {
        return fail("unexpected interpolated s(t)");
    }

    // The problem checks the path regularity with the tolerance of the path
    // instance, unless it is given its own. This path turns by a right angle
    // between two stations, which a tolerance of 0.05 rejects.
    {
        const double infinity = std::numeric_limits<double>::infinity();
        const std::vector<double> q{0.0, 0.0, 1.0, 0.0, 1.0, 1.0};
        const std::vector<double> dq{1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
        const std::vector<double> ddq(6, 0.0);
        const copp::Robot robot(2);
        copp::LimitSet limits(robot);
        limits.add_kinematic(robot.config(), copp::KinematicLimits{}.with_component_velocity(1.0, -1.0));
        copp::PathInstance corner = robot.track(
            robot.config(),
            copp::MatrixView::column_major(q.data(), 2, 3),
            copp::MatrixView::column_major(dq.data(), 2, 3),
            copp::MatrixView::column_major(ddq.data(), 2, 3),
            std::nullopt,
            s);
        corner = std::move(corner).with_path_regularity_tol(0.05);
        const copp::Constraints rows = corner.generate_constraints(limits);
        const copp::IndexInterval all{0, s.size() - 1};

        if (!throws_error([&] { (void)topp2::Problem({corner, rows}, all); }) ||
            !throws_error([&] { (void)topp2::Problem({corner, rows}, all, {}, -1.0); }))
        {
            return fail("the path regularity check must reject the corner and a negative tolerance");
        }
        const topp2::Problem unchecked({corner, rows}, all, {}, infinity);
        if (unchecked.path_regularity_tol() != infinity ||
            topp2::solve(unchecked) != topp2::solve(topp2::Problem(rows, all)) ||
            topp2::reach_set_backward(unchecked).len() != s.size())
        {
            return fail("an infinite tolerance must skip the path regularity check");
        }

        corner = std::move(corner).with_path_regularity_tol(infinity);
        if (topp2::Problem({corner, rows}, all).path_regularity_tol().has_value() ||
            !throws_error([&] { (void)topp2::Problem({corner, rows}, all, {}, 0.05); }))
        {
            return fail("a tolerance given to the problem must replace that of the path instance");
        }
    }

    return 0;
}
