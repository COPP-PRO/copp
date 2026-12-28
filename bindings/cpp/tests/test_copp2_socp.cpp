// Test purpose: solve COPP2-SOCP in both normal and expert modes. The expert
// branch verifies Clarabel status conversion, raw vector copying, and objective
// diagnostics. A tolerance given to the problem replaces the path regularity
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
        return std::abs(lhs - rhs) < 1.0e-8;
    }

    bool accepted(copp::clarabel::SolverStatus status)
    {
        return status == copp::clarabel::SolverStatus::Solved ||
               status == copp::clarabel::SolverStatus::AlmostSolved;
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

    namespace copp2 = copp::solver::copp2_socp;

    copp2::Problem problem{
        constraints,
        {copp::objective::Time(1.0)},
        copp::IndexInterval{0, s.size() - 1},
        copp::Boundary2{0.0, 0.0},
    };

    if (problem.s_len() != s.size())
    {
        return fail("unexpected COPP2 problem length");
    }

    copp::clarabel::Options options;
    options.clarabel_settings.max_iter = 200;
    options.allow_almost_solved = true;

    const auto a = copp2::solve(problem, options);
    if (a.size() != s.size())
    {
        return fail("unexpected a profile length");
    }
    if (!near(a.front(), 0.0) || !near(a.back(), 0.0))
    {
        return fail("unexpected boundary values");
    }
    if (!std::isfinite(a[1]) || a[1] < -1.0e-10)
    {
        return fail("unexpected interior a value");
    }

    const auto expert = copp2::solve_expert(problem, options);
    if (!accepted(expert.solver_status))
    {
        return fail("unexpected Clarabel status");
    }
    if (!expert.has_a() || expert.a->size() != s.size())
    {
        return fail("expert result did not include accepted a");
    }
    if (expert.x.empty() || expert.s.empty() || expert.z.empty())
    {
        return fail("expert result missed raw Clarabel vectors");
    }
    if (!expert.objective_value.has_value() || expert.objective_terms.size() != 1)
    {
        return fail("expert result missed objective diagnostics");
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

        if (!throws_error([&] { (void)copp2::Problem({corner, rows}, {copp::objective::Time(1.0)}, all); }) ||
            !throws_error([&]
                          { (void)copp2::Problem({corner, rows}, {copp::objective::Time(1.0)}, all, {}, -1.0); }))
        {
            return fail("the path regularity check must reject the corner and a negative tolerance");
        }
        const copp2::Problem unchecked({corner, rows}, {copp::objective::Time(1.0)}, all, {}, infinity);
        if (unchecked.path_regularity_tol() != infinity ||
            copp2::solve(unchecked, options) !=
                copp2::solve(copp2::Problem(rows, {copp::objective::Time(1.0)}, all), options))
        {
            return fail("an infinite tolerance must skip the path regularity check");
        }

        corner = std::move(corner).with_path_regularity_tol(infinity);
        if (copp2::Problem({corner, rows}, {copp::objective::Time(1.0)}, all).path_regularity_tol().has_value() ||
            !throws_error([&]
                          { (void)copp2::Problem({corner, rows}, {copp::objective::Time(1.0)}, all, {}, 0.05); }))
        {
            return fail("a tolerance given to the problem must replace that of the path instance");
        }
    }

    return 0;
}
