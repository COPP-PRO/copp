// Test purpose: verify that a C++ inverse-dynamics callback is owned by Robot
// and its path instances, and used by torque limits, torque coefficients, and
// COPP objectives without exposing callback details through the public Rust
// bridge; and that `Robot::with_dynamics` replaces the dynamics of a robot
// before its first path instance.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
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

    bool contains(const copp::Error &error, const char *text)
    {
        return std::string(error.what()).find(text) != std::string::npos;
    }

    // Coulomb friction of one joint: `forward` while it moves forward,
    // `-backward` while it moves backward, and zero at rest. The library
    // supports only this kind of friction, or none.
    double coulomb(double dq, double forward, double backward)
    {
        if (dq > 1.0e-16)
        {
            return forward;
        }
        if (dq < -1.0e-16)
        {
            return -backward;
        }
        return 0.0;
    }

    copp::KinematicLimits loose_limits()
    {
        return copp::KinematicLimits{}
            .with_component_velocity(std::vector<double>{2.0, 2.0}, std::vector<double>{-2.0, -2.0})
            .with_component_acceleration(std::vector<double>{4.0, 4.0}, std::vector<double>{-4.0, -4.0});
    }

    std::vector<copp::Objective> time_and_thermal_energy()
    {
        return {
            copp::Objective::Time(1.0),
            copp::Objective::ThermalEnergy(1.0, {1.0, 1.0}),
        };
    }
} // namespace

int main()
{
    const std::vector<double> s{0.0, 0.5, 1.0};
    const std::vector<double> torque_upper{10.0, 10.0};
    const std::vector<double> torque_lower{-10.0, -10.0};
    const auto torque_limits = copp::TorqueLimits{}.with_torque(torque_upper, torque_lower);

    auto path = copp::Path::from_parametric(
        [](copp::Jet3 x)
        {
            return std::vector<copp::Jet3>{
                x,
                copp::powi(x, 2),
            };
        },
        0.0,
        1.0);

    std::size_t calls = 0;
    copp::Robot robot(
        2,
        [&calls](
            copp::Span<const double> q,
            copp::Span<const double> dq,
            copp::Span<const double> ddq,
            copp::Span<double> tau)
        {
            ++calls;
            for (std::size_t i = 0; i < tau.size(); ++i)
            {
                tau[i] = 2.0 * ddq[i] + coulomb(dq[i], 0.1, 0.08) + std::sin(q[i]);
            }
        });

    if (!robot.has_inverse_dynamics())
    {
        return fail("expected inverse dynamics to be installed");
    }

    copp::LimitSet limits(robot);
    limits.add_kinematic(robot.config(), loose_limits()).add_dynamic(torque_limits);
    const auto instance = robot.track(robot.config(), path, s);
    if (calls != 0)
    {
        return fail("adding a torque limit and tracking a path must not call the dynamics");
    }
    const auto constraints = instance.generate_constraints(limits);
    if (calls == 0)
    {
        return fail("inverse dynamics was not called");
    }

    const auto exported_s = constraints.s_values(0, s.size());
    if (exported_s.size() != s.size() || !near(exported_s.back(), 1.0))
    {
        return fail("unexpected station export");
    }

    // 1. Reentrant calls from the dynamics follow the borrow rules and throw
    //    `copp::Error` cleanly without aliasing the Rust objects.
    {
        copp::Constraints *reentrant_rows = nullptr;
        copp::LimitSet *reentrant_limits = nullptr;
        const copp::PathInstance *reentrant_instance = nullptr;
        bool rows_read_rejected = false;
        bool rows_write_rejected = false;
        bool limits_write_rejected = false;
        bool limits_read_allowed = false;
        bool instance_read_allowed = false;
        bool nested_dynamics_rejected = false;

        copp::Robot owner(
            2,
            [&](copp::Span<const double> /*q*/,
                copp::Span<const double> /*dq*/,
                copp::Span<const double> ddq,
                copp::Span<double> tau)
            {
                if (reentrant_rows != nullptr)
                {
                    try
                    {
                        (void)reentrant_rows->len();
                    }
                    catch (const copp::Error &)
                    {
                        rows_read_rejected = true;
                    }
                    try
                    {
                        reentrant_rows->pop_front_n(1);
                    }
                    catch (const copp::Error &)
                    {
                        rows_write_rejected = true;
                    }
                }
                if (reentrant_limits != nullptr)
                {
                    try
                    {
                        reentrant_limits->add_dynamic(torque_limits);
                    }
                    catch (const copp::Error &error)
                    {
                        limits_write_rejected = contains(error, "LimitSet is currently borrowed");
                    }
                    try
                    {
                        limits_read_allowed = !reentrant_limits->is_empty();
                    }
                    catch (const copp::Error &)
                    {
                        limits_read_allowed = false;
                    }
                }
                if (reentrant_instance != nullptr)
                {
                    try
                    {
                        instance_read_allowed = reentrant_instance->len() == 2;
                    }
                    catch (const copp::Error &)
                    {
                        instance_read_allowed = false;
                    }
                    try
                    {
                        (void)reentrant_instance->torque_coefficients(0, 1);
                    }
                    catch (const copp::Error &error)
                    {
                        nested_dynamics_rejected = contains(error, "reentrant callback invocation");
                    }
                }
                for (std::size_t i = 0; i < tau.size(); ++i)
                {
                    tau[i] = ddq[i];
                }
            });
        copp::LimitSet owner_limits(owner);
        owner_limits.add_dynamic(torque_limits);
        const auto tracked = owner.track(owner.config(), path, std::vector<double>{0.0, 0.5});

        // `generate_constraints` reads the limit set and the path instance:
        // the dynamics may read both, cannot change the limit set, and cannot
        // run inside themselves.
        reentrant_limits = &owner_limits;
        reentrant_instance = &tracked;
        copp::Constraints rows = tracked.generate_constraints(owner_limits);
        reentrant_limits = nullptr;
        reentrant_instance = nullptr;
        if (!limits_write_rejected || !limits_read_allowed || !instance_read_allowed ||
            !nested_dynamics_rejected || rows.len() != 2)
        {
            return fail("expected reentrant calls during generate_constraints to follow the borrow rules");
        }

        // `add_limits` changes the constraints: the dynamics can neither read
        // nor change them.
        const auto next =
            owner.track(owner.config(), path, std::vector<double>{1.0}).with_idx_s_start(rows.idx_s_end());
        reentrant_rows = &rows;
        rows.add_limits(owner_limits, next);
        reentrant_rows = nullptr;
        if (!rows_read_rejected || !rows_write_rejected || rows.len() != 3)
        {
            return fail("expected reentrant Constraints calls during add_limits to throw copp::Error");
        }
    }

    // 2. A reentrant solve or mutation during a read-only `copp2_socp::solve`,
    //    which holds a shared borrow of the constraints and the callback lock,
    //    must fail cleanly with `copp::Error` instead of deadlocking or racing.
    {
        bool nested_solve_rejected = false;
        bool nested_pop_rejected = false;
        bool attempted_reentry = false;
        const copp::solver::copp2_socp::Problem *active_problem = nullptr;
        copp::Constraints *active_rows = nullptr;

        copp::Robot socp_robot(
            2,
            [&](copp::Span<const double> /*q*/,
                copp::Span<const double> /*dq*/,
                copp::Span<const double> ddq,
                copp::Span<double> tau)
            {
                if (active_problem != nullptr && !attempted_reentry)
                {
                    attempted_reentry = true;
                    try
                    {
                        active_rows->pop_front_n(1);
                    }
                    catch (const copp::Error &)
                    {
                        nested_pop_rejected = true;
                    }
                    try
                    {
                        (void)copp::solver::copp2_socp::solve(*active_problem);
                    }
                    catch (const copp::Error &)
                    {
                        nested_solve_rejected = true;
                    }
                }
                for (std::size_t i = 0; i < tau.size(); ++i)
                {
                    tau[i] = ddq[i];
                }
            });
        copp::LimitSet socp_limits(socp_robot);
        socp_limits.add_kinematic(socp_robot.config(), loose_limits());
        const auto socp_instance = socp_robot.track(socp_robot.config(), path, s);
        copp::Constraints socp_rows = socp_instance.generate_constraints(socp_limits);

        const copp::solver::copp2_socp::Problem problem(
            {socp_instance, socp_rows},
            time_and_thermal_energy(),
            {0, s.size() - 1},
            {0.0, 0.0});

        active_problem = &problem;
        active_rows = &socp_rows;
        const auto profile = copp::solver::copp2_socp::solve(problem);
        active_problem = nullptr;
        active_rows = nullptr;
        if (profile.size() != s.size() || !attempted_reentry || !nested_pop_rejected || !nested_solve_rejected ||
            socp_rows.len() != s.size())
        {
            return fail("expected same-thread reentrant solve and pop_front_n to fail cleanly");
        }
    }

    // 3. Concurrent multi-threaded `copp2_socp::solve` calls sharing a
    //    `const copp::PathInstance` and its `const copp::Constraints` must
    //    serialize C++ `inverse_dynamics` callback invocations so non-atomic
    //    captured C++ state has zero data races.
    {
        std::atomic<int> in_flight{0};
        std::atomic<bool> overlap_detected{false};
        std::vector<std::uint64_t> non_atomic_scratch(16, 0);

        copp::Robot shared_robot(
            2,
            [&](copp::Span<const double> q,
                copp::Span<const double> dq,
                copp::Span<const double> ddq,
                copp::Span<double> tau)
            {
                if (in_flight.fetch_add(1, std::memory_order_acq_rel) != 0)
                {
                    overlap_detected.store(true, std::memory_order_relaxed);
                }
                for (std::size_t k = 0; k < non_atomic_scratch.size(); ++k)
                {
                    non_atomic_scratch[k] += 1;
                }
                for (std::size_t i = 0; i < tau.size(); ++i)
                {
                    tau[i] = 1.5 * ddq[i] + coulomb(dq[i], 0.05, 0.04) + 0.1 * q[i];
                }
                in_flight.fetch_sub(1, std::memory_order_acq_rel);
            });
        copp::LimitSet shared_limits(shared_robot);
        shared_limits.add_kinematic(shared_robot.config(), loose_limits());

        const copp::PathInstance shared_instance = shared_robot.track(shared_robot.config(), path, s);
        const copp::Constraints shared_rows = shared_instance.generate_constraints(shared_limits);
        const copp::solver::copp2_socp::Problem problem(
            {shared_instance, shared_rows},
            time_and_thermal_energy(),
            {0, s.size() - 1},
            {0.0, 0.0});

        std::atomic<bool> worker_failed{false};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t)
        {
            threads.emplace_back(
                [&]()
                {
                    for (int iter = 0; iter < 6; ++iter)
                    {
                        try
                        {
                            const auto a = copp::solver::copp2_socp::solve(problem);
                            if (a.size() != s.size())
                            {
                                worker_failed.store(true, std::memory_order_relaxed);
                                return;
                            }
                        }
                        catch (...)
                        {
                            worker_failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
        }
        for (auto &th : threads)
        {
            th.join();
        }

        if (worker_failed.load() || overlap_detected.load() || non_atomic_scratch[0] == 0)
        {
            return fail("concurrent const PathInstance solve detected callback race or failure");
        }
        for (std::size_t k = 1; k < non_atomic_scratch.size(); ++k)
        {
            if (non_atomic_scratch[k] != non_atomic_scratch[0])
            {
                return fail("non-atomic callback scratch corrupted under concurrent solves");
            }
        }
    }

    // 4. Exceptions thrown by the dynamics reach the caller as `copp::Error`:
    //    a `std::exception` keeps its message, and any other throw becomes a
    //    `copp::Error` instead of calling std::terminate().
    {
        copp::Robot throwing_robot(
            2,
            [](copp::Span<const double>,
               copp::Span<const double>,
               copp::Span<const double>,
               copp::Span<double>)
            {
                throw std::runtime_error("dynamics model is not loaded");
            });
        copp::LimitSet throwing_limits(throwing_robot);
        throwing_limits.add_dynamic(torque_limits);
        const auto throwing_instance = throwing_robot.track(throwing_robot.config(), path, s);

        bool kept_message = false;
        try
        {
            (void)throwing_instance.generate_constraints(throwing_limits);
        }
        catch (const copp::Error &err)
        {
            kept_message = contains(err, "dynamics model is not loaded");
        }
        if (!kept_message)
        {
            return fail("expected the inverse_dynamics exception message in copp::Error");
        }

        copp::Robot non_std_robot(
            2,
            [](copp::Span<const double>,
               copp::Span<const double>,
               copp::Span<const double>,
               copp::Span<double>)
            {
                throw 42;
            });
        copp::LimitSet plain_limits(non_std_robot);
        plain_limits.add_kinematic(non_std_robot.config(), loose_limits());
        copp::LimitSet non_std_limits(non_std_robot);
        non_std_limits.add_dynamic(torque_limits);
        const auto plain = non_std_robot.track(non_std_robot.config(), path, s);
        copp::Constraints rows = plain.generate_constraints(plain_limits);
        const auto before = rows.amax_values(0, s.size());
        bool caught = false;
        try
        {
            rows.add_limits(non_std_limits, plain);
        }
        catch (const copp::Error &err)
        {
            caught = contains(err, "non-std::exception");
        }
        if (!caught || rows.len() != s.size() || rows.amax_values(0, s.size()) != before)
        {
            return fail("expected non-std::exception in inverse_dynamics callback to throw copp::Error");
        }

        caught = false;
        try
        {
            (void)plain.torque_coefficients(0, s.size());
        }
        catch (const copp::Error &err)
        {
            caught = contains(err, "non-std::exception");
        }
        if (!caught)
        {
            return fail("expected torque_coefficients to report the inverse_dynamics failure");
        }

        // A COPP objective that uses torque calls the dynamics when the
        // problem is built and solved.
        caught = false;
        try
        {
            const copp::solver::copp2_socp::Problem problem(
                {plain, rows},
                time_and_thermal_energy(),
                {0, s.size() - 1},
                {0.0, 0.0});
            (void)copp::solver::copp2_socp::solve(problem);
        }
        catch (const copp::Error &err)
        {
            caught = contains(err, "non-std::exception");
        }
        if (!caught)
        {
            return fail("expected a torque objective to report the inverse_dynamics failure");
        }
    }

    // 5. Torque coefficients carry the dynamics to a problem on the rows
    //    alone: building and solving it does not call the dynamics.
    {
        const copp::TorqueCoefficients torque = instance.torque_coefficients(0, s.size());
        // B = M q' with M = 2 and q' = (1, 2 s).
        const auto b = torque.b();
        if (torque.len() != s.size() || torque.dim() != 2 || !near(b(0, 1), 2.0) || !near(b(1, 1), 2.0) ||
            !near(b(1, 2), 4.0))
        {
            return fail("unexpected torque coefficients of the dynamics");
        }

        const std::size_t calls_before = calls;
        const copp::solver::copp2_socp::Problem problem(
            copp::ProblemInput(constraints).with_torque_coefficients(torque),
            time_and_thermal_energy(),
            {0, s.size() - 1},
            {0.0, 0.0});
        const auto profile = copp::solver::copp2_socp::solve(problem);
        if (profile.size() != s.size() || calls != calls_before)
        {
            return fail("a problem with torque coefficients must not call the dynamics");
        }
    }

    // 6. `with_dynamics` replaces the dynamics of a robot before its first
    //    path instance. The robot moves into the call; its configuration
    //    space and its limit sets go on with the robot that comes back.
    {
        const auto mass = [](double m)
        {
            return [m](copp::Span<const double>,
                       copp::Span<const double>,
                       copp::Span<const double> ddq,
                       copp::Span<double> tau)
            {
                for (std::size_t i = 0; i < tau.size(); ++i)
                {
                    tau[i] = m * ddq[i];
                }
            };
        };
        // Whether a robot is moved-from.
        const auto released = [](const copp::Robot &released_robot)
        {
            try
            {
                (void)released_robot.dim();
            }
            catch (const copp::Error &err)
            {
                return contains(err, "moved from");
            }
            return false;
        };

        copp::Robot plain(2);
        const copp::Space config = plain.config();
        copp::LimitSet plain_limits(plain);
        plain_limits.add_kinematic(config, loose_limits()).add_dynamic(torque_limits);
        if (plain.has_inverse_dynamics())
        {
            return fail("a robot created from its dimension has no inverse dynamics");
        }

        copp::Robot heavy = std::move(plain).with_dynamics(mass(3.0));
        if (!heavy.has_inverse_dynamics() || heavy.dim() != 2 || heavy.config() != config || !released(plain))
        {
            return fail("expected with_dynamics to return the robot with dynamics");
        }
        // Replace them once more: B = M q' with M = 5 and q' = (1, 2 s).
        heavy = std::move(heavy).with_dynamics(mass(5.0));
        const copp::PathInstance tracked = heavy.track(config, path, s);
        const auto b = tracked.torque_coefficients(0, s.size()).b();
        if (!near(b(0, 1), 5.0) || !near(b(1, 1), 5.0) || !near(b(1, 2), 10.0))
        {
            return fail("unexpected torque coefficients after with_dynamics");
        }
        if (tracked.generate_constraints(plain_limits).len() != s.size())
        {
            return fail("a limit set created before with_dynamics must go on with the robot");
        }

        // A path instance shares the model: the dynamics no longer change.
        // The robot is moved-from also after a call that throws, and its
        // path instance lives on.
        bool rejected = false;
        try
        {
            (void)std::move(heavy).with_dynamics(mass(7.0));
        }
        catch (const copp::Error &err)
        {
            rejected = contains(err, "a path instance of the robot exists");
        }
        if (!rejected || !released(heavy) || tracked.len() != s.size() ||
            !near(tracked.torque_coefficients(0, s.size()).b()(0, 1), 5.0))
        {
            return fail("expected with_dynamics to fail while a path instance exists");
        }

        // An empty callback and a moved-from robot are errors.
        copp::Robot other(2);
        rejected = false;
        try
        {
            (void)std::move(other).with_dynamics(copp::InverseDynamics{});
        }
        catch (const copp::Error &err)
        {
            rejected = contains(err, "inverse_dynamics callback is empty");
        }
        if (!rejected || !released(other))
        {
            return fail("expected an empty callback in with_dynamics to throw copp::Error");
        }
        rejected = false;
        try
        {
            (void)std::move(other).with_dynamics(mass(1.0));
        }
        catch (const copp::Error &err)
        {
            rejected = contains(err, "moved from");
        }
        if (!rejected)
        {
            return fail("expected with_dynamics on a moved-from robot to throw copp::Error");
        }

        // Point masses give tau = ddq, the torques of a unit mass, and need
        // the dimension of the robot.
        rejected = false;
        try
        {
            (void)copp::Robot(2).with_dynamics(copp::PointMass(3));
        }
        catch (const copp::Error &err)
        {
            rejected = contains(err, "the dynamics have 3 joints, but the robot has 2");
        }
        if (!rejected)
        {
            return fail("expected a point mass of another dimension to throw copp::Error");
        }
        const copp::Robot unit = copp::Robot(2).with_dynamics(copp::PointMass(2));
        const copp::Robot unit_callback(2, mass(1.0));
        const copp::TorqueCoefficients from_point_mass =
            unit.track(unit.config(), path, s).torque_coefficients(0, s.size());
        const copp::TorqueCoefficients from_callback =
            unit_callback.track(unit_callback.config(), path, s).torque_coefficients(0, s.size());
        if (!unit.has_inverse_dynamics() || from_point_mass.a().values() != from_callback.a().values() ||
            from_point_mass.b().values() != from_callback.b().values() ||
            from_point_mass.g().values() != from_callback.g().values() || !near(from_point_mass.b()(1, 2), 2.0))
        {
            return fail("expected a point mass to give the torques of a unit mass");
        }
    }

    // 7. A callback that leaves `tau` unwritten, or writes NaN, fails with a
    //    `copp::Error` instead of feeding stale values to the limits.
    {
        copp::Robot unwritten_robot(
            2,
            [](copp::Span<const double>,
               copp::Span<const double>,
               copp::Span<const double>,
               copp::Span<double>) {});
        copp::LimitSet unwritten_limits(unwritten_robot);
        unwritten_limits.add_dynamic(torque_limits);
        const copp::PathInstance unwritten_instance =
            unwritten_robot.track(unwritten_robot.config(), path, s);

        bool caught = false;
        try
        {
            (void)unwritten_instance.generate_constraints(unwritten_limits);
        }
        catch (const copp::Error &err)
        {
            caught = contains(err, "non-finite or missing torque values");
        }
        if (!caught)
        {
            return fail("expected unwritten inverse_dynamics output to throw copp::Error");
        }
    }

    // 8. A callback may destroy the objects the running call started from:
    //    the call keeps what it needs until it returns.
    {
        std::optional<copp::Robot> doomed_robot;
        std::optional<copp::PathInstance> doomed_instance;
        std::optional<copp::LimitSet> doomed_limits;
        doomed_robot.emplace(
            2,
            [&](copp::Span<const double>,
                copp::Span<const double>,
                copp::Span<const double> ddq,
                copp::Span<double> tau)
            {
                doomed_robot.reset();
                doomed_instance.reset();
                doomed_limits.reset();
                for (std::size_t i = 0; i < tau.size(); ++i)
                {
                    tau[i] = ddq[i];
                }
            });
        doomed_instance.emplace(doomed_robot->track(doomed_robot->config(), path, s));
        doomed_limits.emplace(*doomed_robot);
        doomed_limits->add_dynamic(torque_limits);
        const copp::Constraints rows = doomed_instance->generate_constraints(*doomed_limits);
        if (doomed_robot || doomed_instance || doomed_limits || rows.len() != s.size())
        {
            return fail("expected the callback to destroy the robot, the instance and the limit set");
        }
    }

    return 0;
}
