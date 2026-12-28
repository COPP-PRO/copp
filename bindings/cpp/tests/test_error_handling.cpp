// Test purpose: exercise user-facing error paths. The test verifies that Rust
// validation failures and C++ facade checks become `copp::Error` diagnostics
// instead of crashes or silent invalid objects.

#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <copp/copp.hpp>

static_assert(sizeof(copp::Path) == sizeof(void *));
static_assert(sizeof(copp::Robot) == sizeof(void *));
static_assert(sizeof(copp::PathInstance) == sizeof(void *));
static_assert(sizeof(copp::Constraints) == sizeof(void *));
static_assert(sizeof(copp::LimitSet) == sizeof(void *));
static_assert(sizeof(copp::TorqueCoefficients) == sizeof(void *));

namespace
{

    template <typename Fn>
    bool expect_invalid_input(Fn &&fn, const char *context)
    {
        try
        {
            fn();
        }
        catch (const copp::Error &error)
        {
            if (error.status() != copp::Status::invalid_input)
            {
                std::cerr << context << ": unexpected status\n";
                return false;
            }
            if (std::string(error.what()).empty())
            {
                std::cerr << context << ": empty error message\n";
                return false;
            }
            return true;
        }
        std::cerr << context << ": expected copp::Error\n";
        return false;
    }

} // namespace

int main()
{
    if (!expect_invalid_input(
            [] { (void)copp::Path::from_waypoints({{0.0}}); },
            "single-waypoint path"))
    {
        return 1;
    }

    if (!expect_invalid_input(
            [] { (void)copp::Robot(0); },
            "Robot zero dimension"))
    {
        return 1;
    }
    if (!expect_invalid_input(
            [] { (void)copp::Robot(std::size_t{1} << 30); },
            "Robot excessive dimension"))
    {
        return 1;
    }
    if (!expect_invalid_input(
            [] { (void)copp::Robot(2, copp::InverseDynamics{}); },
            "Robot empty inverse dynamics"))
    {
        return 1;
    }
    if (!expect_invalid_input(
            [] { (void)copp::Constraints(std::size_t{1} << 50); },
            "Constraints excessive capacity"))
    {
        return 1;
    }
    if (!expect_invalid_input(
            [] { (void)copp::Bound::function(copp::BoundFunction{}); },
            "empty bound function"))
    {
        return 1;
    }
    if (!expect_invalid_input(
            [] { (void)copp::Matrix(std::size_t{1} << 40, std::size_t{1} << 40); },
            "Matrix multiplication overflow"))
    {
        return 1;
    }
    if (!expect_invalid_input(
            [] { (void)copp::Matrix(std::size_t{1} << 50, 2); },
            "Matrix budget overflow"))
    {
        return 1;
    }
    if (!expect_invalid_input(
            [] {
                copp::Constraints constraints(4);
                constraints.append_s(copp::Span<const double>(nullptr, 3));
            },
            "null Span with non-zero length"))
    {
        return 1;
    }
    if (!expect_invalid_input(
            [] {
                copp::Constraints constraints(4);
                const double bad_s[] = {0.0, std::numeric_limits<double>::quiet_NaN(), 1.0};
                constraints.append_s(bad_s);
            },
            "NaN in Constraints::append_s"))
    {
        return 1;
    }
    {
        const auto path = copp::Path::from_waypoints({{0.0, 0.0}, {0.5, 0.25}, {1.0, 1.0}});
        copp::Robot robot(2);
        if (!expect_invalid_input(
                [&] { (void)robot.track(robot.config(), path, copp::Span<const double>(nullptr, 3)); },
                "null Span in Robot::track"))
        {
            return 1;
        }
        if (!expect_invalid_input(
                [&] {
                    const double bad_s[] = {0.0, std::numeric_limits<double>::quiet_NaN(), 1.0};
                    (void)robot.track(robot.config(), path, bad_s);
                },
                "NaN in Robot::track"))
        {
            return 1;
        }
        if (!expect_invalid_input(
                [&] { (void)robot.track(robot.config(), path, std::vector<double>{0.5, 0.25}); },
                "decreasing stations in Robot::track"))
        {
            return 1;
        }
        if (!expect_invalid_input(
                [&] { (void)robot.track(copp::Space{}, path, std::vector<double>{0.0, 1.0}); },
                "empty space handle in Robot::track"))
        {
            return 1;
        }
        const copp::Robot other(2);
        if (!expect_invalid_input(
                [&] { (void)robot.track(other.config(), path, std::vector<double>{0.0, 1.0}); },
                "space of another robot in Robot::track"))
        {
            return 1;
        }
        copp::LimitSet limits(robot);
        if (!expect_invalid_input(
                [&] {
                    limits.add_kinematic(
                        robot.config(),
                        copp::KinematicLimits{}.with_component_velocity(std::vector<double>{1.0, 1.0, 1.0}, -1.0));
                },
                "bound with the wrong number of components"))
        {
            return 1;
        }
        if (!expect_invalid_input(
                [&] { limits.add_kinematic(robot.config(), copp::KinematicLimits{}.with_component_velocity(-1.0, 1.0)); },
                "bound with the wrong sign"))
        {
            return 1;
        }
        if (!expect_invalid_input(
                [&] {
                    limits.add_kinematic(
                        robot.config(),
                        copp::KinematicLimits{}.with_component_velocity(
                            copp::Bound::piecewise({0.0, 0.5, 0.25}, {1.0, 1.0}),
                            -1.0));
                },
                "piecewise bound with decreasing breaks"))
        {
            return 1;
        }
        if (!expect_invalid_input(
                [&] {
                    limits.add_kinematic(
                        other.config(),
                        copp::KinematicLimits{}.with_component_velocity(1.0, -1.0));
                },
                "space of another robot in LimitSet::add_kinematic"))
        {
            return 1;
        }
        if (!limits.is_empty())
        {
            std::cerr << "a rejected limit must leave the limit set unchanged\n";
            return 1;
        }
        const copp::Matrix q(3, 2);
        const copp::Matrix dq(2, 2);
        if (!expect_invalid_input(
                [&] { (void)robot.track(robot.config(), q.view(), dq.view(), dq.view(), std::nullopt, std::vector<double>{0.0, 1.0}); },
                "derivative matrix with the wrong shape"))
        {
            return 1;
        }
    }
    if (!expect_invalid_input(
            [] {
                (void)copp::Path::from_waypoints({
                    {0.0, 0.0},
                    {std::numeric_limits<double>::quiet_NaN(), 0.25},
                    {1.0, 1.0},
                });
            },
            "NaN in Path::from_waypoints"))
    {
        return 1;
    }
    if (!expect_invalid_input(
            [] {
                copp::SmoothingConfig cfg;
                cfg.tolerance = 1.0e-3;
                (void)copp::Path::from_waypoints_fitting(
                    {
                        {0.0, 0.0},
                        {std::numeric_limits<double>::infinity(), 0.25},
                        {1.0, 1.0},
                    },
                    cfg);
            },
            "Inf in Path::from_waypoints_fitting"))
    {
        return 1;
    }

    // The bridge classification must survive `throw_bridge_error` on every ABI:
    // a solver failure has to surface as its own status, never `invalid_input`.
    {
        const std::vector<double> s{0.0, 0.5, 1.0};
        const std::vector<double> amax{1.0, 1.0, 1.0};
        copp::Constraints constraints(s.size());
        constraints.append_s(s).add_constraint_1st(amax, 0);
        copp::solver::topp2_ra::Problem problem{
            constraints,
            copp::IndexInterval{0, s.size() - 1},
            copp::Boundary2{10.0, 0.0},
        };
        bool thrown = false;
        try
        {
            (void)copp::solver::topp2_ra::solve(problem);
        }
        catch (const copp::Error &error)
        {
            thrown = true;
            if (error.status() != copp::Status::infeasible)
            {
                std::cerr << "infeasible TOPP2-RA: unexpected status "
                          << static_cast<int>(error.status()) << ": " << error.what() << "\n";
                return 1;
            }
            if (std::string(error.what()).empty())
            {
                std::cerr << "infeasible TOPP2-RA: empty error message\n";
                return 1;
            }
        }
        if (!thrown)
        {
            std::cerr << "infeasible TOPP2-RA: expected copp::Error\n";
            return 1;
        }
    }

    // Unbounded, even, and out-of-range spline orders must throw copp::Error without aborting.
    for (const std::size_t bad_order :
         std::vector<std::size_t>{0, 2, 4, 22, 23, 100001, 1000000001})
    {
        if (!expect_invalid_input(
                [bad_order]
                {
                    copp::SplineConfig cfg;
                    cfg.order = bad_order;
                    (void)copp::Path::from_waypoints_interpolating({{0.0, 0.0}, {1.0, 1.0}}, cfg);
                },
                "invalid spline order"))
        {
            return 1;
        }
    }

    // Constraints::add_constraint_2nd/3rd must reject NaN and -Inf RHS while allowing +Inf RHS.
    {
        copp::Constraints c(3);
        const std::vector<double> s{0.0, 0.5, 1.0};
        c.append_s(s);
        const auto ones = copp::Matrix::from_rows({{1.0, 1.0, 1.0}});
        const auto rhs_nan = copp::Matrix::from_rows(
            {{1.0, std::numeric_limits<double>::quiet_NaN(), 1.0}});
        const auto rhs_neg_inf = copp::Matrix::from_rows(
            {{1.0, -std::numeric_limits<double>::infinity(), 1.0}});
        const auto rhs_pos_inf = copp::Matrix::from_rows(
            {{1.0, std::numeric_limits<double>::infinity(), 1.0}});

        if (!expect_invalid_input(
                [&] { c.add_constraint_2nd(ones.view(), ones.view(), rhs_nan.view(), 0, false); },
                "NaN acc_max"))
        {
            return 1;
        }
        if (!expect_invalid_input(
                [&] { c.add_constraint_2nd(ones.view(), ones.view(), rhs_neg_inf.view(), 0, false); },
                "-Inf acc_max"))
        {
            return 1;
        }
        if (!expect_invalid_input(
                [&] { c.add_constraint_2nd(ones.view(), ones.view(), rhs_pos_inf.view(), 0, true); },
                "+Inf acc_max with is_negative=true"))
        {
            return 1;
        }
        // Valid unconstrained upper bounds must succeed.
        c.add_constraint_2nd(ones.view(), ones.view(), rhs_pos_inf.view(), 0, false);
        c.add_constraint_2nd(ones.view(), ones.view(), rhs_neg_inf.view(), 0, true);
    }

    // Moving from Matrix must zero rows/cols and produce a safe empty view.
    {
        copp::Matrix m(2, 3);
        m(1, 2) = 42.0;
        copp::Matrix moved = std::move(m);
        if (m.rows() != 0 || m.cols() != 0 || !m.empty() || moved(1, 2) != 42.0)
        {
            std::cerr << "moved-from Matrix should be empty with zero shape\n";
            return 1;
        }
        const auto view = m.view();
        if (view.rows() != 0 || view.cols() != 0 || view.data() != nullptr)
        {
            std::cerr << "moved-from Matrix::view() should be empty\n";
            return 1;
        }
        const copp::Matrix empty_rows(3, 0);
        const auto view_3x0 = empty_rows.view();
        if (view_3x0.rows() != 3 || view_3x0.cols() != 0 || view_3x0.data() != nullptr)
        {
            std::cerr << "Matrix(3, 0)::view() must preserve shape\n";
            return 1;
        }
        const copp::Matrix empty_cols(0, 4);
        const auto view_0x4 = empty_cols.view();
        if (view_0x4.rows() != 0 || view_0x4.cols() != 4 || view_0x4.data() != nullptr)
        {
            std::cerr << "Matrix(0, 4)::view() must preserve shape\n";
            return 1;
        }
    }

    // Profile3rd::force_positive_a must reject overlapping buffers.
    {
        copp::Profile3rd prof{{0.0, 0.5, 1.0}, {0.0, 0.0, 0.0}};
        if (!expect_invalid_input(
                [&] { (void)prof.force_positive_a(prof.a, 1.0e-12); },
                "Profile3rd::force_positive_a overlapping s and a"))
        {
            return 1;
        }
    }

    // A problem whose rows were destroyed or assigned to must throw, and a move
    // must keep it usable.
    {
        const std::vector<double> s{0.0, 0.5, 1.0};
        const std::vector<double> amax{1.0, 1.0, 1.0};
        const copp::IndexInterval interval{0, s.size() - 1};
        const auto make_rows = [&]
        {
            copp::Constraints rows(s.size());
            rows.append_s(s).add_constraint_1st(amax, 0);
            return rows;
        };

        std::optional<copp::ProblemInput> dangling_input;
        std::optional<copp::solver::topp2_ra::Problem> dangling_topp2;
        std::optional<copp::solver::copp2_socp::Problem> dangling_socp;
        {
            const copp::Constraints rows = make_rows();
            dangling_input.emplace(rows);
            dangling_topp2.emplace(rows, interval);
            dangling_socp.emplace(
                rows,
                std::vector<copp::Objective>{copp::Objective::Time(1.0)},
                interval);
            if (!dangling_input->valid())
            {
                std::cerr << "ProblemInput should be valid while its object lives\n";
                return 1;
            }
        }
        if (dangling_input->valid() || dangling_topp2->input().valid())
        {
            std::cerr << "ProblemInput should be invalid after its object is destroyed\n";
            return 1;
        }
        if (!expect_invalid_input(
                [&] { (void)copp::solver::topp2_ra::Problem(*dangling_input, interval); },
                "problem on destroyed Constraints") ||
            !expect_invalid_input(
                [&] { (void)copp::solver::topp2_ra::solve(*dangling_topp2); },
                "topp2_ra::solve with destroyed Constraints") ||
            !expect_invalid_input(
                [&] { (void)copp::solver::copp2_socp::solve(*dangling_socp); },
                "copp2_socp::solve with destroyed Constraints"))
        {
            return 1;
        }

        std::optional<copp::solver::topp2_ra::Problem> on_destroyed_instance;
        const copp::Constraints instance_rows = make_rows();
        {
            const copp::Robot robot(1);
            const copp::PathInstance instance = robot.track(
                robot.config(),
                copp::Path::from_parametric(
                    [](copp::Jet3 x) { return std::vector<copp::Jet3>{x}; },
                    0.0,
                    1.0),
                s);
            on_destroyed_instance.emplace(copp::ProblemInput{instance, instance_rows}, interval);
        }
        if (!expect_invalid_input(
                [&] { (void)copp::solver::topp2_ra::solve(*on_destroyed_instance); },
                "topp2_ra::solve with a destroyed PathInstance"))
        {
            return 1;
        }

        copp::Constraints rows = make_rows();
        const copp::solver::topp2_ra::Problem moved_problem(rows, interval);
        copp::Constraints moved_to = std::move(rows);
        if (copp::solver::topp2_ra::solve(moved_problem).size() != s.size())
        {
            std::cerr << "a problem should stay usable after its Constraints move\n";
            return 1;
        }
        moved_to = make_rows();
        if (!expect_invalid_input(
                [&] { (void)copp::solver::topp2_ra::solve(moved_problem); },
                "topp2_ra::solve after the Constraints were assigned to"))
        {
            return 1;
        }
    }

    return 0;
}
