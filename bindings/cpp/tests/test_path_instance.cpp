// Test purpose: exercise the limit-set and path-instance flow of the C++ facade.
//
// It verifies every bound kind, exceptions thrown by bound functions, limits
// checked when they are added, path instances outliving their Robot and Path,
// constraints that grow by batches through `Constraints::add_limits`,
// `PathInstance::eval`, `ProblemInput` from rows alone and from a pair, torque
// objectives with a path instance or with torque coefficients, and the
// `amax_substitute` problem option.

#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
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
        return std::abs(lhs - rhs) < 1.0e-12;
    }

    // Whether `fn` throws `copp::Error` whose message contains `text`.
    template <typename Fn>
    bool throws_with(Fn &&fn, const char *text)
    {
        try
        {
            fn();
        }
        catch (const copp::Error &error)
        {
            if (std::string(error.what()).find(text) != std::string::npos)
            {
                return true;
            }
            std::cerr << "unexpected message: " << error.what() << "\n";
            return false;
        }
        return false;
    }

    // The straight path q(s) = (s, 2 s): q' = (1, 2) and q'' = 0. A symmetric
    // velocity bound v on both axes gives a <= (v / 2)^2.
    copp::Path line_path()
    {
        return copp::Path::from_parametric(
            [](copp::Jet3 x)
            {
                return std::vector<copp::Jet3>{x, 2.0 * x};
            },
            0.0,
            1.0);
    }

    copp::KinematicLimits velocity(copp::Bound max, copp::Bound min)
    {
        return copp::KinematicLimits{}.with_component_velocity(std::move(max), std::move(min));
    }

    // A limit set of `robot` with one velocity limit on its configuration space.
    copp::LimitSet velocity_set(const copp::Robot &robot, copp::Bound max, copp::Bound min)
    {
        copp::LimitSet limits(robot);
        limits.add_kinematic(robot.config(), velocity(std::move(max), std::move(min)));
        return limits;
    }

    // The first-order bounds that `limits` give on `path` at `s`.
    std::vector<double> amax_with(
        const copp::KinematicLimits &limits,
        const copp::Path &path,
        const std::vector<double> &s)
    {
        copp::Robot robot(2);
        copp::LimitSet set(robot);
        set.add_kinematic(robot.config(), limits);
        return robot.track(robot.config(), path, s).generate_constraints(set).amax_values(0, s.size());
    }
} // namespace

int main()
{
    const std::vector<double> s{0.0, 0.5, 1.0};
    const auto path = line_path();

    // 1. Every bound kind with the same values gives the same rows.
    {
        const auto constant = amax_with(velocity(1.5, -1.5), path, s);
        const auto per_component =
            amax_with(velocity(std::vector<double>{1.5, 1.5}, copp::Bound::per_component({-1.5, -1.5})), path, s);
        const auto per_station = amax_with(
            velocity(
                copp::Matrix::from_rows({{1.5, 1.5, 1.5}, {1.5, 1.5, 1.5}}),
                copp::Bound::per_station(copp::Matrix::from_rows({{-1.5, -1.5, -1.5}, {-1.5, -1.5, -1.5}}))),
            path,
            s);
        const auto piecewise = amax_with(
            velocity(copp::Bound::piecewise({0.0, 1.0}, {1.5}), copp::Bound::piecewise({0.0, 1.0}, {-1.5})),
            path,
            s);
        const auto function = amax_with(
            velocity(
                copp::Bound::function([](double, copp::Span<double> out)
                                      {
                                          for (std::size_t i = 0; i < out.size(); ++i)
                                          {
                                              out[i] = 1.5;
                                          }
                                      }),
                copp::Bound::function([](double, copp::Span<double> out)
                                      {
                                          for (std::size_t i = 0; i < out.size(); ++i)
                                          {
                                              out[i] = -1.5;
                                          }
                                      })),
            path,
            s);
        if (!near(constant[1], 0.5625) || per_component != constant || per_station != constant ||
            piecewise != constant || function != constant)
        {
            return fail("bound kinds with the same values must give the same rows");
        }

        // A bound that varies along the path: v(s) = 1 + s gives a <= ((1 + s) / 2)^2.
        const auto varying = amax_with(
            velocity(
                copp::Bound::function([](double at, copp::Span<double> out)
                                      {
                                          for (std::size_t i = 0; i < out.size(); ++i)
                                          {
                                              out[i] = 1.0 + at;
                                          }
                                      }),
                -10.0),
            path,
            s);
        if (!near(varying[0], 0.25) || !near(varying[1], 0.5625) || !near(varying[2], 1.0))
        {
            return fail("unexpected rows of a function bound");
        }

        // The same bound as one column of values per station.
        const auto tabled = amax_with(
            velocity(copp::Matrix::from_rows({{1.0, 1.5, 2.0}, {1.0, 1.5, 2.0}}), -10.0),
            path,
            s);
        if (tabled != varying)
        {
            return fail("unexpected rows of a per-station bound");
        }
        if (!throws_with(
                [&] { (void)amax_with(velocity(copp::Matrix::from_rows({{1.0, 1.5}, {1.0, 1.5}}), -10.0), path, s); },
                "the matrix has 2 columns, but the path instance has 3 stations"))
        {
            return fail("a per-station bound needs one column per station");
        }

        // At the interior break s = 0.5 the stricter segment value applies.
        const auto stepped = amax_with(
            velocity(copp::Bound::piecewise({0.0, 0.5, 1.0}, {2.0, 1.0}), copp::Bound::piecewise({0.0, 0.5, 1.0}, {-2.0, -1.0})),
            path,
            s);
        if (!near(stepped[0], 1.0) || !near(stepped[1], 0.25) || !near(stepped[2], 0.25))
        {
            return fail("unexpected rows of a piecewise bound");
        }

        const auto bound = copp::Bound::piecewise({0.0, 1.0}, {1.5});
        const auto table = copp::Bound::per_station(copp::Matrix(2, 3));
        if (bound.kind() != copp::Bound::Kind::piecewise || bound.breaks().size() != 2 || bound.values().size() != 1 ||
            table.kind() != copp::Bound::Kind::per_station || table.station_values().cols() != 3 ||
            copp::Bound(2.0).value() != 2.0 || copp::SignedBound::symmetric(3.0).min.value() != -3.0)
        {
            return fail("unexpected bound accessors");
        }
    }

    // 2. A bound function is called when its limit set becomes rows. An
    //    exception that it throws reaches the caller with its message, and a
    //    failing `Constraints::add_limits` keeps the previous rows.
    {
        const auto throwing = copp::Bound::function([](double at, copp::Span<double> out)
                                                    {
                                                        if (at > 0.75)
                                                        {
                                                            throw std::runtime_error("feed table has no entry");
                                                        }
                                                        for (std::size_t i = 0; i < out.size(); ++i)
                                                        {
                                                            out[i] = 1.0;
                                                        }
                                                    });
        copp::Robot robot(2);
        const auto limits = velocity_set(robot, throwing, -1.0);
        const auto whole = robot.track(robot.config(), path, s);
        if (!throws_with([&] { (void)whole.generate_constraints(limits); }, "feed table has no entry"))
        {
            return fail("expected the bound function message from PathInstance::generate_constraints");
        }

        const auto head = robot.track(robot.config(), path, std::vector<double>{0.0, 0.5});
        copp::Constraints rows = head.generate_constraints(limits);
        const auto before = rows.amax_values(0, 2);
        const auto tail = robot.track(robot.config(), path, std::vector<double>{1.0}).with_idx_s_start(rows.idx_s_end());
        if (!throws_with([&] { rows.add_limits(limits, tail); }, "feed table has no entry") ||
            rows.len() != 2 || rows.amax_values(0, 2) != before)
        {
            return fail("expected the bound function message from Constraints::add_limits");
        }

        const auto non_std = velocity_set(
            robot,
            copp::Bound::function([](double, copp::Span<double>)
                                  { throw 7; }),
            -1.0);
        if (!throws_with([&] { rows.add_limits(non_std, head); }, "non-std::exception") ||
            rows.amax_values(0, 2) != before)
        {
            return fail("expected a non-std exception of a bound function to become copp::Error");
        }

        const auto unwritten = velocity_set(
            robot,
            copp::Bound::function([](double, copp::Span<double> out)
                                  { out[0] = 1.0; }),
            -1.0);
        if (!throws_with([&] { rows.add_limits(unwritten, head); }, "") ||
            rows.amax_values(0, 2) != before)
        {
            return fail("a bound function that leaves an entry unwritten must be rejected");
        }

        // A bound function that re-enters the constraints being changed gets
        // `copp::Error` instead of aliasing them.
        bool reentry_rejected = false;
        const auto reentrant = velocity_set(
            robot,
            copp::Bound::function([&](double, copp::Span<double> out)
                                  {
                                      try
                                      {
                                          (void)rows.len();
                                      }
                                      catch (const copp::Error &)
                                      {
                                          reentry_rejected = true;
                                      }
                                      for (std::size_t i = 0; i < out.size(); ++i)
                                      {
                                          out[i] = 0.5;
                                      }
                                  }),
            -0.5);
        rows.add_limits(reentrant, head);
        if (!reentry_rejected || !(rows.amax_value(1) < before[1]))
        {
            return fail("expected reentrant Constraints access from a bound function to throw");
        }
    }

    // 3. A limit is checked when it is added, and a failing addition keeps the
    //    set as it was; a later limit tightens the rows.
    {
        copp::Robot robot = copp::Robot(2).with_dynamics(copp::PointMass(2));
        const copp::Robot other(2);
        const copp::Space config = robot.config();
        auto limits = velocity_set(robot, 2.0, -2.0);
        const auto instance = robot.track(config, path, s);
        const auto before = instance.generate_constraints(limits).amax_values(0, s.size());
        if (!throws_with([&] { limits.add_kinematic(config, velocity(std::vector<double>{1.0, 1.0, 1.0}, -1.0)); },
                         "one per component") ||
            !throws_with([&] { limits.add_kinematic(config, velocity(1.0, 1.0)); }, "") ||
            !throws_with([&] { limits.add_kinematic(copp::Space{}, velocity(1.0, -1.0)); }, "names no space") ||
            !throws_with([&] { limits.add_kinematic(other.config(), velocity(1.0, -1.0)); }, "another robot") ||
            !throws_with([&] { limits.add_dynamic(copp::TorqueLimits{}.with_torque(std::vector<double>{1.0}, -1.0)); },
                         "one per component") ||
            instance.generate_constraints(limits).amax_values(0, s.size()) != before)
        {
            return fail("a failing LimitSet addition must keep the previous limits");
        }
        limits.add_kinematic(config, velocity(1.0, -1.0))
            .add_dynamic(copp::TorqueLimits{}.with_torque(5.0, -5.0));
        const auto after = instance.generate_constraints(limits);
        if (!near(after.amax_value(1), 0.25) || !(after.amax_value(1) < before[1]))
        {
            return fail("a further limit must tighten the rows");
        }

        // A limit set serves only the paths of its robot.
        const auto foreign = other.track(other.config(), path, s);
        if (!throws_with([&] { (void)foreign.generate_constraints(limits); }, "the limit set belongs to another robot"))
        {
            return fail("expected a limit set of another robot to be rejected");
        }
    }

    // 4. A path instance and a limit set outlive their Robot and Path and keep
    //    working.
    {
        std::optional<copp::PathInstance> survivor;
        std::optional<copp::LimitSet> kept;
        {
            copp::Robot robot(2);
            kept.emplace(velocity_set(robot, 1.0, -1.0));
            const auto inner_path = line_path();
            survivor.emplace(robot.track(robot.config(), inner_path, std::vector<double>{0.0, 0.25, 0.5, 0.75, 1.0}));
        }
        const auto eval = survivor->eval(survivor->source(), std::vector<double>{0.25, 1.0});
        const auto rows = survivor->generate_constraints(*kept);
        if (survivor->len() != 5 || survivor->dim() != 2 || !near(eval.q(1, 0), 0.5) || !near(eval.q(1, 1), 2.0) ||
            !near(rows.amax_value(4), 0.25))
        {
            return fail("unexpected path instance after its Robot and Path were destroyed");
        }
        const copp::solver::topp2_ra::Problem problem{{*survivor, rows}, copp::IndexInterval{0, 4}};
        if (copp::solver::topp2_ra::solve(problem).size() != 5)
        {
            return fail("expected a solve on a path instance that outlived its Robot and Path");
        }
    }

    // 5. Constraints grow batch by batch, each batch with its own limits, and
    //    take further rows on stations that exist.
    {
        copp::Robot robot(2);
        const copp::Space config = robot.config();
        const auto fast = velocity_set(robot, 2.0, -2.0);
        const auto slow = velocity_set(robot, 1.0, -1.0);
        const std::vector<double> head{0.0, 0.2, 0.4};
        const std::vector<double> tail{0.6, 0.8, 1.0};

        copp::Constraints constraints;
        const auto first = robot.track(config, path, head);
        constraints.add_limits(fast, first);
        // Numbered from 0, the next batch names stations that exist, at other
        // path parameters.
        if (!throws_with([&] { constraints.add_limits(slow, robot.track(config, path, tail)); }, "in the constraints") ||
            constraints.len() != 3)
        {
            return fail("a batch must be numbered after the stations that exist");
        }
        const auto second = robot.track(config, path, tail).with_idx_s_start(constraints.idx_s_end());
        constraints.add_limits(slow, second);
        if (second.idx_s_start() != 3 || constraints.idx_s_start() != 0 || constraints.idx_s_end() != 6 ||
            constraints.s_values(0, 6) != std::vector<double>{0.0, 0.2, 0.4, 0.6, 0.8, 1.0} ||
            constraints.amax_values(0, 6) != std::vector<double>{1.0, 1.0, 1.0, 0.25, 0.25, 0.25})
        {
            return fail("unexpected constraints after two batches");
        }

        // A batch that leaves a gap in the station ids is rejected.
        if (!throws_with(
                [&] { constraints.add_limits(slow, robot.track(config, path, tail).with_idx_s_start(8)); },
                "PathInstance::with_idx_s_start") ||
            constraints.len() != 6)
        {
            return fail("a batch that leaves a gap in the station ids must be rejected");
        }

        // A further limit on the stations 1 and 2 only: the stricter limit holds there.
        const auto crawl = velocity_set(robot, 0.5, -0.5);
        constraints.add_limits(crawl, robot.track(config, path, std::vector<double>{0.2, 0.4}).with_idx_s_start(1));
        if (constraints.len() != 6 ||
            constraints.amax_values(0, 6) != std::vector<double>{1.0, 0.0625, 0.0625, 0.25, 0.25, 0.25})
        {
            return fail("unexpected rows after a limit on a part of the path");
        }

        // A problem over the stations of several batches takes the constraints
        // alone; a pair needs a path instance that has the stations.
        namespace topp2 = copp::solver::topp2_ra;
        const topp2::Problem whole{constraints, copp::IndexInterval{0, 5}};
        const topp2::Problem part{{second, constraints}, copp::IndexInterval{3, 5}};
        if (topp2::solve(whole).size() != 6 || topp2::solve(part).size() != 3 ||
            !throws_with([&] { (void)topp2::Problem({first, constraints}, copp::IndexInterval{0, 5}); },
                         "PathInstance::with_idx_s_start"))
        {
            return fail("unexpected problems on constraints that grew by batches");
        }

        // Stations drop from the front of the constraints; the path instances
        // stay as they are.
        constraints.pop_front_n(2);
        if (constraints.idx_s_start() != 2 || constraints.idx_s_end() != 6 || first.s() != head ||
            first.idx_s_start() != 0 || first.len() != 3)
        {
            return fail("unexpected constraints or path instance after pop_front_n");
        }
    }

    // 6. eval.
    {
        copp::Robot robot(2);
        const copp::Robot other(2);
        const copp::Space config = robot.config();
        const auto instance = robot.track(config, path, s);
        const auto eval = instance.eval(config, std::vector<double>{1.0, 0.5});
        const auto want = path.evaluate_up_to_3rd(std::vector<double>{1.0, 0.5});
        if (eval.q.values() != want.q.values() || eval.dq.values() != want.dq->values() ||
            eval.ddq.values() != want.ddq->values() || !eval.dddq || eval.dddq->values() != want.dddq->values())
        {
            return fail("unexpected PathInstance::eval");
        }
        if (!throws_with([&] { (void)instance.eval(config, std::vector<double>{1.5}); }, "") ||
            !throws_with([&] { (void)instance.eval(copp::Space{}, std::vector<double>{0.5}); }, "names no space") ||
            !throws_with([&] { (void)instance.eval(other.config(), std::vector<double>{0.5}); }, "another robot"))
        {
            return fail("expected PathInstance::eval to reject uncovered values and spaces of other robots");
        }

        // Derivatives without dddq: they are read back only at their stations,
        // and a jerk limit cannot use them.
        const std::vector<double> q{0.0, 0.0, 1.0, 2.0, 2.0, 4.0};
        const std::vector<double> dq{1.0, 2.0, 1.0, 2.0, 1.0, 2.0};
        const std::vector<double> ddq(6, 0.0);
        const auto sampled = robot.track(
            config,
            copp::MatrixView::column_major(q.data(), 2, 3),
            copp::MatrixView::column_major(dq.data(), 2, 3),
            copp::MatrixView::column_major(ddq.data(), 2, 3),
            std::nullopt,
            std::vector<double>{0.0, 1.0, 2.0});
        const auto at_station = sampled.eval(config, std::vector<double>{2.0});
        if (sampled.len() != 3 || at_station.q.values() != std::vector<double>{2.0, 4.0} ||
            at_station.dddq.has_value() ||
            !throws_with([&] { (void)sampled.eval(config, std::vector<double>{0.5}); }, "is not a station"))
        {
            return fail("unexpected derivative-sourced path instance");
        }
        copp::LimitSet jerk(robot);
        jerk.add_kinematic(config, copp::KinematicLimits{}.with_component_jerk(1.0, -1.0));
        if (sampled.generate_constraints(velocity_set(robot, 1.0, -1.0)).len() != 3 ||
            !throws_with([&] { (void)sampled.generate_constraints(jerk); }, ""))
        {
            return fail("a jerk limit must need third derivatives");
        }
    }

    // 7. ProblemInput takes the rows alone or paired with their path instance.
    {
        copp::Robot robot(2);
        const auto limits = velocity_set(robot, 1.0, -1.0);
        const auto instance = robot.track(robot.config(), path, s);
        copp::Constraints rows = instance.generate_constraints(limits);
        if (rows.len() != s.size() || rows.amax_values(0, s.size()) != std::vector<double>{0.25, 0.25, 0.25})
        {
            return fail("unexpected rows of a limit set");
        }

        namespace topp2 = copp::solver::topp2_ra;
        const copp::ProblemInput paired{instance, rows};
        const copp::ProblemInput alone = rows;
        const topp2::Problem paired_problem{paired, copp::IndexInterval{0, 2}};
        const topp2::Problem alone_problem{alone, copp::IndexInterval{0, 2}};
        const auto profile = topp2::solve(paired_problem);
        if (!paired.valid() || !alone.valid() || profile.size() != s.size() || topp2::solve(alone_problem) != profile)
        {
            return fail("unexpected solve on a problem input");
        }

        // Rows written by hand join those of the limits.
        rows.add_constraint_1st(std::vector<double>{0.1}, 1);
        const topp2::Problem capped_problem{{instance, rows}, copp::IndexInterval{0, 2}};
        const auto capped = topp2::solve(capped_problem);
        if (capped.size() != s.size() || capped[1] > 0.1 + 1.0e-12)
        {
            return fail("unexpected solve on rows with a row written by hand");
        }

        // A pair must put every station at the same path parameter.
        const auto elsewhere = robot.track(robot.config(), path, std::vector<double>{0.0, 0.25, 1.0});
        if (!throws_with([&] { (void)topp2::Problem({elsewhere, rows}, copp::IndexInterval{0, 2}); },
                         "in the constraints"))
        {
            return fail("a path instance must have the stations of its rows");
        }

        // Moved-from objects make no valid input.
        auto consumed = robot.track(robot.config(), path, s);
        const auto kept_instance = std::move(consumed);
        const copp::ProblemInput stale_instance{consumed, rows};
        copp::Constraints moved_rows = std::move(rows);
        const copp::ProblemInput stale_rows = rows;
        if (stale_instance.valid() || stale_rows.valid() || kept_instance.len() != s.size() ||
            moved_rows.len() != s.size() ||
            !throws_with([&] { (void)topp2::Problem(rows, copp::IndexInterval{0, 2}); }, "moved-from") ||
            !throws_with([&] { (void)topp2::Problem(stale_instance, copp::IndexInterval{0, 2}); }, "moved-from"))
        {
            return fail("a moved-from object must not make a valid problem");
        }
    }

    // 8. COPP objectives that use torque take its coefficients from the path
    //    instance of the input, or from coefficients given beside the rows.
    {
        namespace copp2 = copp::solver::copp2_socp;
        const std::vector<double> grid{0.0, 0.25, 0.5, 0.75, 1.0};
        const copp::IndexInterval interval{0, grid.size() - 1};
        const copp::Boundary2 boundary{0.0, 0.0};
        const std::vector<copp::Objective> objectives{
            copp::Objective::Time(1.0),
            copp::Objective::ThermalEnergy(1.0, {1.0, 1.0}),
        };
        copp::clarabel::Options options;
        options.allow_almost_solved = true;

        copp::Constraints bare(grid.size());
        bare.append_s(grid).add_constraint_1st(std::vector<double>(grid.size(), 1.0), 0);
        if (!throws_with(
                [&]
                {
                    const copp2::Problem problem(bare, objectives, interval, boundary);
                    (void)copp2::solve(problem, options);
                },
                "build the problem on a path instance"))
        {
            return fail("expected a torque objective on bare constraints to be rejected");
        }

        // A robot without dynamics has no torques.
        {
            copp::Robot plain(2);
            const auto plain_limits = velocity_set(plain, 1.0, -1.0);
            const auto plain_instance = plain.track(plain.config(), path, grid);
            const auto plain_constraints = plain_instance.generate_constraints(plain_limits);
            if (!throws_with([&]
                             { (void)copp2::Problem({plain_instance, plain_constraints}, objectives, interval, boundary); },
                             "for a torque objective need dynamics") ||
                !throws_with([&] { (void)plain_instance.torque_coefficients(0, grid.size()); },
                             "for torque coefficients need dynamics"))
            {
                return fail("expected torque objectives and coefficients to need dynamics");
            }
        }

        copp::Robot robot = copp::Robot(2).with_dynamics(copp::PointMass(2));
        const auto limits = velocity_set(robot, 1.0, -1.0);
        const auto instance = robot.track(robot.config(), path, grid);
        const auto constraints = instance.generate_constraints(limits);
        const copp2::Problem on_instance({instance, constraints}, objectives, interval, boundary);
        const auto from_instance = copp2::solve(on_instance, options);
        if (from_instance.size() != grid.size())
        {
            return fail("expected a torque objective on a path instance to solve");
        }

        // The coefficients of the instance serve the rows alone. With point
        // masses, tau = q'' a + q' b, so on the straight path A = 0,
        // B = q' = (1, 2), and G = 0.
        const copp::TorqueCoefficients torque = instance.torque_coefficients(0, grid.size());
        const auto coeff_a = torque.a();
        const auto coeff_b = torque.b();
        const auto coeff_g = torque.g();
        if (torque.idx_s_start() != 0 || torque.len() != grid.size() || torque.dim() != 2 || torque.is_empty() ||
            coeff_a.rows() != 2 || coeff_a.cols() != grid.size() ||
            coeff_a.values() != std::vector<double>(2 * grid.size(), 0.0) || coeff_g.values() != coeff_a.values() ||
            !near(coeff_b(0, 3), 1.0) || !near(coeff_b(1, 3), 2.0))
        {
            return fail("unexpected torque coefficients of a path instance");
        }
        const copp2::Problem on_rows(
            copp::ProblemInput(constraints).with_torque_coefficients(torque),
            objectives,
            interval,
            boundary);
        if (copp2::solve(on_rows, options) != from_instance)
        {
            return fail("torque coefficients beside the rows must give the profile of the path instance");
        }

        // Coefficients written by hand are checked and copied.
        const copp::TorqueCoefficients made(0, coeff_a.view(), coeff_b.view(), coeff_g.view());
        const copp::TorqueCoefficients copy = made;
        const copp2::Problem on_made(
            copp::ProblemInput(constraints).with_torque_coefficients(copy),
            objectives,
            interval,
            boundary);
        if (copy.b().values() != coeff_b.values() || copy.len() != grid.size() ||
            copp2::solve(on_made, options) != from_instance)
        {
            return fail("unexpected torque coefficients written by hand");
        }
        const copp::Matrix short_b(2, grid.size() - 1);
        if (!throws_with([&] { (void)copp::TorqueCoefficients(0, coeff_a.view(), short_b.view(), coeff_g.view()); }, "") ||
            !throws_with([&] { (void)instance.torque_coefficients(3, 3); }, ""))
        {
            return fail("expected malformed torque coefficients to be rejected");
        }

        // Coefficients that miss stations of the problem are rejected when the
        // problem is built.
        const copp::TorqueCoefficients part = instance.torque_coefficients(0, 2);
        if (part.len() != 2 ||
            !throws_with(
                [&]
                {
                    (void)copp2::Problem(
                        copp::ProblemInput(constraints).with_torque_coefficients(part),
                        objectives,
                        interval,
                        boundary);
                },
                "the torque coefficients cover stations [0, 2), not [0, 4)"))
        {
            return fail("expected torque coefficients that miss stations to be rejected");
        }

        // A moved-from coefficients object makes no valid input.
        copp::TorqueCoefficients taken = instance.torque_coefficients(0, grid.size());
        const copp::TorqueCoefficients holder = std::move(taken);
        if (copp::ProblemInput(constraints).with_torque_coefficients(taken).valid() ||
            !throws_with([&] { (void)taken.len(); }, "moved from") || holder.len() != grid.size())
        {
            return fail("moved-from torque coefficients must not make a valid problem");
        }
    }

    // 9. The amax_substitute option of third-order problems.
    {
        const std::vector<double> grid{0.0, 0.1666666667, 0.3333333333, 0.5, 0.6666666667, 0.8333333333, 1.0};
        copp::Robot robot(2);
        copp::LimitSet limits(robot);
        limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                                 .with_component_velocity(1.0, -1.0)
                                                 .with_component_acceleration(1.0, -1.0)
                                                 .with_component_jerk(1.0, -1.0));
        const auto instance = robot.track(robot.config(), path, grid);
        const auto constraints = instance.generate_constraints(limits);
        const copp::ProblemInput input{instance, constraints};
        const std::vector<double> a_linearization(grid.size(), 0.1);
        const copp::Boundary3 boundary{0.0, 0.0, 0.0, 0.0};
        namespace topp3 = copp::solver::topp3;

        if (!throws_with(
                [&] { (void)topp3::Problem(input, a_linearization, 0, boundary, 1, 1.0e-10, {}, std::vector<double>(6, 0.05)); },
                "the amax substitute has 6 values, but the problem has 7 stations"))
        {
            return fail("expected a short amax_substitute to be rejected");
        }
        std::vector<double> negative(grid.size(), 0.05);
        negative[3] = -1.0;
        if (!throws_with(
                [&] { (void)topp3::Problem(input, a_linearization, 0, boundary, 1, 1.0e-10, {}, negative); },
                "NaN or negative at station 3") ||
            !throws_with(
                [&]
                {
                    (void)copp::solver::copp3_socp::Problem(
                        input,
                        {copp::Objective::Time(1.0)},
                        a_linearization,
                        0,
                        boundary,
                        1,
                        1.0e-10,
                        {},
                        negative);
                },
                "NaN or negative at station 3"))
        {
            return fail("expected a negative amax_substitute to be rejected");
        }

        const std::vector<double> cap(grid.size(), 0.05);
        const topp3::Problem capped{input, a_linearization, 0, boundary, 1, 1.0e-10, {}, cap};
        if (capped.amax_substitute() != cap ||
            !topp3::Problem(input, a_linearization, 0, boundary, 1).amax_substitute().empty())
        {
            return fail("a problem must copy its amax_substitute");
        }
        copp::clarabel::Options options;
        options.allow_almost_solved = true;
        const auto profile = copp::solver::topp3_lp::solve(capped, options);
        for (double value : profile.a)
        {
            if (value > 0.05 + 1.0e-7)
            {
                return fail("a TOPP3-LP profile must respect amax_substitute");
            }
        }
        if (constraints.amax_value(3) <= 0.05)
        {
            return fail("amax_substitute must not change the rows");
        }
    }

    return 0;
}
