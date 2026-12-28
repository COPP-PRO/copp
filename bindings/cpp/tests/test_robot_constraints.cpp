// Test purpose: exercise the C++ Robot, LimitSet, PathInstance, and Constraints
// facades.
//
// It verifies space handles, a limit set made into the constraint rows of a
// path instance, the read-only queries of an instance and of its rows, raw
// first-/second-/third-order constraints, station pop and clear operations,
// the path regularity check of an instance, and moved-from objects.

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
    const std::vector<double> upper{3.0, 3.0};
    const std::vector<double> lower{-3.0, -3.0};
    const double infinity = std::numeric_limits<double>::infinity();

    auto path = copp::Path::from_parametric(
        [](copp::Jet3 x)
        {
            return std::vector<copp::Jet3>{
                copp::powi(x, 3),
                copp::sin(x),
            };
        },
        0.0,
        1.0);

    // A space handle belongs to the robot that gave it. The handle constructed
    // by default names no space.
    copp::Robot robot(2);
    const copp::Robot other(2);
    const copp::Space config = robot.config();
    if (config != robot.config() || config == copp::Space{} || config == other.config() ||
        copp::Space{} != copp::Space{} || robot.has_inverse_dynamics())
    {
        return fail("unexpected robot configuration space or dynamics");
    }

    // Torque limits need dynamics: a point mass per joint, tau = ddq. The
    // space handles stay valid for the robot that comes back.
    robot = std::move(robot).with_dynamics(copp::PointMass(2));
    if (!robot.has_inverse_dynamics() || config != robot.config())
    {
        return fail("a point mass must give the robot dynamics and keep its spaces");
    }

    copp::LimitSet limits(robot);
    if (!limits.is_empty())
    {
        return fail("a new limit set must be empty");
    }
    limits.add_kinematic(config, copp::KinematicLimits{}
                                     .with_component_velocity(upper, lower)
                                     .with_component_acceleration(upper, lower)
                                     .with_component_jerk(upper, lower))
        .add_dynamic(copp::TorqueLimits{}.with_torque(upper, lower));
    if (limits.is_empty())
    {
        return fail("a limit set with limits must not be empty");
    }

    const copp::PathInstance instance = robot.track(config, path, s);
    if (robot.dim() != 2 || instance.dim() != 2 || instance.len() != s.size() || instance.size() != s.size() ||
        instance.s() != s || instance.idx_s_start() != 0 || instance.source() != config)
    {
        return fail("unexpected robot or path instance metadata");
    }

    const copp::Constraints constraints = instance.generate_constraints(limits);
    const auto range = constraints.idx_s_range();
    if (range.first != 0 || range.second != s.size() || constraints.idx_s_start() != 0 ||
        constraints.idx_s_end() != s.size() || constraints.len() != s.size() || constraints.is_empty())
    {
        return fail("unexpected constraint range");
    }

    const auto exported_s = constraints.s_values(0, s.size());
    if (exported_s.size() != s.size() || !near(exported_s[1], 0.5) || !near(constraints.s_value(2), 1.0))
    {
        return fail("unexpected exported station values");
    }
    if (!std::isfinite(constraints.amax_value(1)))
    {
        return fail("expected finite velocity-derived amax");
    }

    // A limit set is a value: a copy holds the same limits and changes on its
    // own. One path instance serves any number of limit sets.
    copp::LimitSet tighter = limits;
    tighter.add_kinematic(config, copp::KinematicLimits{}.with_component_velocity(1.0, -1.0));
    if (!(instance.generate_constraints(tighter).amax_value(1) < constraints.amax_value(1)) ||
        instance.generate_constraints(limits).amax_value(1) != constraints.amax_value(1))
    {
        return fail("a copied limit set must change on its own");
    }

    const std::vector<double> replacement_amax{1.0, 0.8, 1.0};
    copp::Constraints raw(s.size());
    raw.append_s(s).add_constraint_1st(replacement_amax, 0);
    if (!near(raw.amax_value(1), 0.8) || raw.amax_values(0, s.size()).size() != s.size())
    {
        return fail("unexpected raw first-order constraint");
    }

    auto zeros = copp::Matrix::from_rows({
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0},
    });
    auto signed_rows = copp::Matrix::from_rows({
        {1.0, 1.0, 1.0},
        {-1.0, -1.0, -1.0},
    });
    auto bounds = copp::Matrix::from_rows({
        {2.0, 2.0, 2.0},
        {2.0, 2.0, 2.0},
    });

    raw.add_constraint_2nd(zeros.view(), signed_rows.view(), bounds.view(), 0)
        .add_constraint_3rd(
            zeros.view(),
            zeros.view(),
            signed_rows.view(),
            zeros.view(),
            bounds.view(),
            0);

    raw.pop_front_n(1);
    if (raw.idx_s_range().first != 1 || raw.idx_s_start() != 1)
    {
        return fail("unexpected pop_front_n result");
    }
    raw.pop_back_until(2);
    if (raw.idx_s_range().second != 2 || raw.idx_s_end() != 2)
    {
        return fail("unexpected pop_back_until result");
    }
    raw.clear();
    if (!raw.is_empty())
    {
        return fail("raw constraints should be empty after clear");
    }

    // The path regularity check belongs to path instances. On the smooth path
    // it passes for second- and third-order problems; it rejects orders it does
    // not know and stations the instance does not have.
    instance.check_path_regularity(0, s.size());
    instance.check_path_regularity(0, s.size(), 3);
    if (!throws_error([&] { instance.check_path_regularity(0, s.size(), 4); }) ||
        !throws_error([&] { instance.check_path_regularity(1, s.size()); }))
    {
        return fail("check_path_regularity must reject unknown orders and stations it does not have");
    }

    // A path whose direction turns by a right angle between two stations.
    const std::vector<double> q_reg{0.0, 0.0, 1.0, 0.0, 1.0, 1.0};
    const std::vector<double> dq_reg{1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
    const std::vector<double> ddq_reg{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    copp::Robot reg_robot(2);
    const auto track_reg = [&]
    {
        return reg_robot.track(
            reg_robot.config(),
            copp::MatrixView::column_major(q_reg.data(), 2, 3),
            copp::MatrixView::column_major(dq_reg.data(), 2, 3),
            copp::MatrixView::column_major(ddq_reg.data(), 2, 3),
            std::nullopt,
            s);
    };
    copp::PathInstance reg_instance = track_reg();
    if (!near(reg_instance.path_regularity_tol(), 0.2))
    {
        return fail("unexpected default path_regularity_tol");
    }
    reg_instance = std::move(reg_instance).with_path_regularity_tol(0.25);
    if (!near(reg_instance.path_regularity_tol(), 0.25) || reg_instance.len() != s.size())
    {
        return fail("unexpected updated path_regularity_tol");
    }

    // A rejected tolerance consumes the instance it was called on.
    copp::PathInstance rejected = track_reg();
    if (!throws_error([&] { (void)std::move(rejected).with_path_regularity_tol(-1.0); }) ||
        !throws_error([&] { (void)rejected.len(); }))
    {
        return fail("a negative path_regularity_tol must be rejected");
    }

    // Omitting `tol` must inherit the configured `path_regularity_tol()`.
    reg_instance = std::move(reg_instance).with_path_regularity_tol(infinity);
    reg_instance.check_path_regularity(0, s.size());

    reg_instance = std::move(reg_instance).with_path_regularity_tol(0.05);
    if (!throws_error([&] { reg_instance.check_path_regularity(0, s.size()); }))
    {
        return fail("check_path_regularity should inherit configured path_regularity_tol");
    }
    reg_instance.check_path_regularity(0, s.size(), 2, infinity);

    // Station ids move with the instance, and so does the tolerance.
    reg_instance = std::move(reg_instance).with_idx_s_start(7);
    if (reg_instance.idx_s_start() != 7 || !near(reg_instance.path_regularity_tol(), 0.05) ||
        reg_instance.s() != s)
    {
        return fail("unexpected instance after with_idx_s_start");
    }
    reg_instance.check_path_regularity(7, s.size(), 2, infinity);
    if (!throws_error([&] { reg_instance.check_path_regularity(0, s.size(), 2, infinity); }))
    {
        return fail("check_path_regularity must use the station ids of the instance");
    }

    // Moved-from objects must throw copp::Error cleanly instead of dereferencing null.
    copp::PathInstance moved_instance = std::move(reg_instance);
    if (!throws_error([&] { (void)reg_instance.path_regularity_tol(); }) ||
        !throws_error([&] { reg_instance.check_path_regularity(7, s.size()); }) ||
        !throws_error([&] { (void)reg_instance.generate_constraints(limits); }) ||
        moved_instance.len() != 3)
    {
        return fail("moved-from PathInstance must throw");
    }
    copp::LimitSet moved_limits = std::move(tighter);
    if (!throws_error([&] { (void)tighter.is_empty(); }) ||
        !throws_error([&] { tighter.add_kinematic(config, copp::KinematicLimits{}); }) ||
        !throws_error([&] { (void)instance.generate_constraints(tighter); }) ||
        !throws_error([&] { (void)copp::LimitSet(tighter); }) ||
        moved_limits.is_empty())
    {
        return fail("moved-from LimitSet must throw");
    }
    copp::Robot moved_robot = std::move(reg_robot);
    if (!throws_error([&] { (void)reg_robot.dim(); }) ||
        !throws_error([&] { (void)reg_robot.config(); }) ||
        !throws_error([&] { (void)reg_robot.track(config, path, s); }) ||
        !throws_error([&] { (void)copp::LimitSet(reg_robot); }) ||
        moved_robot.dim() != 2)
    {
        return fail("moved-from Robot must throw");
    }
    copp::Constraints moved_raw = std::move(raw);
    if (!throws_error([&] { (void)raw.len(); }) ||
        !throws_error([&] { raw.add_limits(limits, instance); }) ||
        !moved_raw.is_empty())
    {
        return fail("moved-from Constraints must throw");
    }

    return 0;
}
