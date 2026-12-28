// Test purpose: exercise the SCP solver of the C++ facade with TOPP3-LP,
// TOPP3-SOCP and COPP3-SOCP.
//
// It verifies that one iteration of the solver without a reference gives the
// plain solve around the TOPP2-RA seed, bit for bit, and keeps the seed as its
// reference; that the TOPP3 view of a COPP3 problem keeps its linearization;
// that a plain third-order problem checks the path with a tolerance of its
// own; that a given reference and the `amax_substitute` option give the plain
// solve with the same inputs; that the loop stops after `max_iterations`
// solves or after `consecutive_hits` hits of the objective tolerance; that
// torque coefficients given by hand to a plain problem give the profile of
// the path instance; that the solver takes a profile as its reference only
// when asked, keeps the seed when a solve fails, lets one call replace its
// objectives, and copies its state; and that wrong input throws
// `copp::Error`.

#include <cmath>
#include <cstddef>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <copp/copp.hpp>

namespace
{
    namespace topp3 = copp::solver::topp3;
    namespace lp = copp::solver::topp3_lp;
    namespace socp = copp::solver::topp3_socp;
    namespace copp3 = copp::solver::copp3_socp;
    namespace scp = copp::solver::scp;

    constexpr double kPi = 3.14159265358979323846;
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr std::size_t kDim = 3;
    constexpr std::size_t kStations = 101;

    int fail(const std::string &message)
    {
        std::cerr << message << "\n";
        return 1;
    }

    // Whether `run` throws `copp::Error` with `status` and a message that
    // contains `needle`.
    bool throws(const std::function<void()> &run, copp::Status status, const std::string &needle = "")
    {
        try
        {
            run();
        }
        catch (const copp::Error &error)
        {
            const std::string message = error.what();
            if (error.status() == status && message.find(needle) != std::string::npos)
            {
                return true;
            }
            std::cerr << "unexpected error: " << message << "\n";
            return false;
        }
        std::cerr << "no error\n";
        return false;
    }

    // Whether two profiles agree bit for bit.
    bool same(const copp::Profile3rd &lhs, const copp::Profile3rd &rhs)
    {
        return lhs.a == rhs.a && lhs.b == rhs.b &&
               lhs.num_stationary_start == rhs.num_stationary_start &&
               lhs.num_stationary_end == rhs.num_stationary_end;
    }

    // Whether a profile covers every station and starts and ends at rest.
    bool at_rest(const copp::Profile3rd &profile)
    {
        return profile.len() == kStations && profile.a.front() == 0.0 && profile.a.back() == 0.0 &&
               profile.b.front() == 0.0 && profile.b.back() == 0.0;
    }

    // The three-axis Lissajous path of the examples, with velocity,
    // acceleration and jerk within [-1, 1] on every axis. The robot has a
    // point mass per axis, tau = ddq, for the thermal energy.
    struct Fixture
    {
        std::vector<double> s;
        copp::Robot robot = copp::Robot(kDim).with_dynamics(copp::PointMass(kDim));
        copp::PathInstance instance;
        copp::Constraints constraints;

        Fixture()
            : s(stations()),
              instance(robot.track(robot.config(), lissajous(), s)),
              constraints(instance.generate_constraints(limits(robot)))
        {
        }

        copp::ProblemInput input() const { return {instance, constraints}; }

        static std::vector<double> stations()
        {
            std::vector<double> s(kStations);
            for (std::size_t j = 0; j < kStations; ++j)
            {
                s[j] = static_cast<double>(j) / static_cast<double>(kStations - 1);
            }
            return s;
        }

        static copp::Path lissajous()
        {
            return copp::Path::from_parametric(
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
        }

        static copp::LimitSet limits(const copp::Robot &robot)
        {
            copp::LimitSet limits(robot);
            limits.add_kinematic(robot.config(), copp::KinematicLimits{}
                                                     .with_component_velocity(1.0, -1.0)
                                                     .with_component_acceleration(1.0, -1.0)
                                                     .with_component_jerk(1.0, -1.0));
            return limits;
        }
    };

    const copp::IndexInterval kAll{0, kStations - 1};
    const copp::Boundary3 kRest{0.0, 0.0, 0.0, 0.0};

    std::vector<copp::Objective> time_and_energy()
    {
        return {
            copp::Objective::Time(1.0),
            copp::Objective::ThermalEnergy(0.1, std::vector<double>(kDim, 1.0)),
        };
    }

    std::vector<copp::Objective> time_only()
    {
        return {copp::Objective::Time(1.0)};
    }

} // namespace

int main()
{
    const Fixture fx;
    const std::vector<double> seed =
        copp::solver::topp2_ra::solve(copp::solver::topp2_ra::Problem{fx.input(), kAll, copp::Boundary2{0.0, 0.0}});
    if (seed.size() != kStations)
    {
        return fail("unexpected TOPP2-RA seed length");
    }

    // 1. One iteration without a reference is the plain solve around the
    //    seed, and the solver keeps the seed as its reference.
    const topp3::Problem around_seed{fx.input(), seed, 0, kRest};
    {
        scp::Solver solver(fx.input(), kAll);
        if (!solver.a_ref().empty() || solver.result().has_value() || solver.profile() != nullptr ||
            solver.objectives().size() != 1 || solver.s_len() != kStations ||
            solver.path_regularity_tol().has_value())
        {
            return fail("a new solver has no reference and no result");
        }
        const scp::ScpResult result = solver.topp3_lp();
        if (result.iterations != 1 || result.stop_reason != scp::ScpStopReason::IterationLimit ||
            !at_rest(result.profile) || !same(result.profile, lp::solve(around_seed)))
        {
            return fail("one TOPP3-LP iteration must equal the plain solve around the seed");
        }
        if (solver.a_ref() != seed || !solver.result().has_value() || solver.result()->iterations != 1 ||
            solver.profile() == nullptr || !same(*solver.profile(), result.profile))
        {
            return fail("the first solve must keep the seed and the result");
        }
        const scp::ScpResult socp_result = scp::Solver(fx.input(), kAll).topp3_socp();
        if (socp_result.iterations != 1 || !at_rest(socp_result.profile) ||
            !same(socp_result.profile, socp::solve(around_seed)))
        {
            return fail("one TOPP3-SOCP iteration must equal the plain solve around the seed");
        }
    }

    // 1b. The TOPP3 view of a COPP3 problem keeps its linearization.
    {
        const double infinity = std::numeric_limits<double>::infinity();
        const copp::Profile3rd expected = lp::solve(around_seed);
        const copp3::Problem plain{fx.input(), time_and_energy(), seed, 0, kRest};
        const std::vector<double> cap(kStations, 10.0);
        const topp3::Problem copp_view = plain.as_topp3_problem();
        const copp3::Problem anchored{
            fx.input(), time_and_energy(), expected.a, 0, kRest, topp3::StationaryBounds{}, 1.0e-10, expected.b,
            cap, infinity};
        const topp3::Problem anchored_view = anchored.as_topp3_problem();
        if (copp_view.a_linearization() != seed || copp_view.idx_s_final() != kStations - 1 ||
            copp_view.path_regularity_tol().has_value() || !same(lp::solve(copp_view), expected) ||
            anchored_view.a_linearization() != expected.a || anchored_view.b_linearization() != expected.b ||
            anchored_view.amax_substitute() != cap || anchored_view.path_regularity_tol() != infinity)
        {
            return fail("the TOPP3 view of a COPP3 problem must keep its linearization and tolerance");
        }
    }

    // 1c. A plain third-order problem checks the path with a tolerance of its
    //     own: a zero tolerance rejects this path, a negative one is invalid,
    //     and an infinite one skips the check.
    {
        const double infinity = std::numeric_limits<double>::infinity();
        const auto topp_problem = [&](double tol)
        { return topp3::Problem(fx.input(), seed, 0, kRest, topp3::StationaryBounds{}, 1.0e-10, {}, {}, tol); };
        const auto copp_problem = [&](double tol)
        {
            return copp3::Problem(
                fx.input(), time_and_energy(), seed, 0, kRest, topp3::StationaryBounds{}, 1.0e-10, {}, {}, tol);
        };
        if (!throws([&] { (void)topp_problem(0.0); }, copp::Status::invalid_input, "not C^") ||
            !throws([&] { (void)topp_problem(-1.0); }, copp::Status::invalid_input, "nonnegative") ||
            !throws([&] { (void)copp_problem(0.0); }, copp::Status::invalid_input, "not C^") ||
            !throws([&] { (void)copp_problem(-1.0); }, copp::Status::invalid_input, "nonnegative"))
        {
            return fail("a plain third-order problem must check the path with its own tolerance");
        }
        const topp3::Problem unchecked = topp_problem(infinity);
        if (unchecked.path_regularity_tol() != infinity || copp_problem(infinity).path_regularity_tol() != infinity ||
            !same(lp::solve(unchecked), lp::solve(around_seed)))
        {
            return fail("an infinite tolerance must skip the path regularity check");
        }
    }

    // 2. A given reference skips the seed; amax_substitute caps a(s) by it.
    {
        std::vector<double> reference(seed);
        for (double &value : reference)
        {
            value *= 0.5;
        }
        const topp3::Problem around_reference{fx.input(), reference, 0, kRest};
        const auto with_reference = [&]
        { return scp::Solver(fx.input(), kAll, kRest, {}, time_only(), reference); };
        if (!same(with_reference().topp3_lp().profile, lp::solve(around_reference)))
        {
            return fail("a given reference must replace the seed");
        }
        scp::ScpOptions substitute;
        substitute.amax_substitute = true;
        const topp3::Problem capped{
            fx.input(), reference, 0, kRest, topp3::StationaryBounds{}, 1.0e-10, {}, reference};
        const copp::Profile3rd profile = with_reference().topp3_lp({}, substitute).profile;
        if (!same(profile, lp::solve(capped)))
        {
            return fail("amax_substitute must cap a(s) by the initial reference");
        }
        for (std::size_t k = 0; k < kStations; ++k)
        {
            if (profile.a[k] > reference[k] * (1.0 + 1.0e-9) + 1.0e-12)
            {
                return fail("amax_substitute did not bound a(s)");
            }
        }
    }

    // 3. The loop stops after max_iterations solves, or after consecutive hits
    //    of the objective tolerance.
    {
        scp::ScpOptions options;
        options.max_iterations = 3;
        options.objective_rel_tol = std::nullopt;
        const scp::ScpResult limit = scp::Solver(fx.input(), kAll).topp3_lp({}, options);
        if (limit.iterations != 3 || limit.stop_reason != topp3::ScpStopReason::IterationLimit ||
            !at_rest(limit.profile))
        {
            return fail("without a tolerance the loop must run max_iterations solves");
        }
        options.max_iterations = 5;
        options.objective_rel_tol = 1.0e9;
        const scp::ScpResult hit = scp::Solver(fx.input(), kAll).topp3_lp({}, options);
        if (hit.iterations != 2 || hit.stop_reason != topp3::ScpStopReason::ObjectiveTolerance)
        {
            return fail("one hit must stop the loop after the second solve");
        }
        options.consecutive_hits = 2;
        const scp::ScpResult hits = scp::Solver(fx.input(), kAll).topp3_socp({}, options);
        if (hits.iterations != 3 || hits.stop_reason != topp3::ScpStopReason::ObjectiveTolerance)
        {
            return fail("two hits in a row must stop the loop after the third solve");
        }
    }

    // 4. COPP3-SOCP: the plain solve around the seed, also with torque
    //    coefficients given by hand to a plain problem.
    {
        const scp::ScpResult result = scp::Solver(fx.input(), kAll, kRest, {}, time_and_energy()).copp3_socp();
        const copp3::Problem plain{fx.input(), time_and_energy(), seed, 0, kRest};
        if (result.iterations != 1 || !at_rest(result.profile) || !same(result.profile, copp3::solve(plain)))
        {
            return fail("one COPP3-SOCP iteration must equal the plain solve around the seed");
        }
        const copp::TorqueCoefficients coefficients = fx.instance.torque_coefficients(0, kStations);
        const copp3::Problem by_hand{
            copp::ProblemInput(fx.constraints).with_torque_coefficients(coefficients), time_and_energy(), seed, 0,
            kRest};
        if (!same(copp3::solve(by_hand), result.profile))
        {
            return fail("torque coefficients given by hand must give the same profile");
        }
    }

    // 5. The solver takes a profile as its reference only when asked, keeps
    //    the seed when a solve fails, lets one call replace its objectives,
    //    and copies its state.
    {
        scp::Solver solver(fx.input(), kAll);
        (void)solver.topp3_lp();
        const scp::ScpResult second = solver.topp3_socp({}, {}, true);
        if (!same(second.profile, socp::solve(around_seed)) || solver.a_ref() != second.profile.a ||
            !same(solver.result()->profile, second.profile))
        {
            return fail("update_reference must take the profile as the new reference");
        }
        const std::vector<double> reference = solver.a_ref();
        const scp::ScpResult third = solver.topp3_lp();
        const topp3::Problem around_reference{fx.input(), reference, 0, kRest};
        if (solver.a_ref() != reference || !same(third.profile, lp::solve(around_reference)))
        {
            return fail("a solve without update_reference must keep the reference");
        }

        scp::Solver copy = solver;
        (void)copy.topp3_socp({}, {}, true);
        if (solver.a_ref() != reference || copy.a_ref() == reference ||
            !same(solver.result()->profile, third.profile))
        {
            return fail("a copy must keep its own reference and result");
        }

        scp::Solver fresh(fx.input(), kAll);
        copp::clarabel::Options one_step;
        one_step.clarabel_settings.max_iter = 1;
        bool thrown = false;
        try
        {
            (void)fresh.topp3_socp(one_step);
        }
        catch (const copp::Error &error)
        {
            thrown = error.status() != copp::Status::invalid_input;
        }
        if (!thrown || fresh.a_ref() != seed || fresh.result().has_value())
        {
            return fail("a failed solve must keep the seed and no result");
        }
        scp::ScpOptions zero;
        zero.max_iterations = 0;
        if (!throws([&] { (void)fresh.topp3_lp({}, zero, true); }, copp::Status::invalid_input, "max_iterations") ||
            fresh.a_ref() != seed || fresh.result().has_value())
        {
            return fail("invalid options must leave the solver unchanged");
        }

        scp::Solver mixed(fx.input(), kAll, kRest, {}, time_and_energy(), seed);
        scp::Solver timed(fx.input(), kAll, kRest, {}, time_only(), seed);
        const scp::ScpResult overridden = mixed.copp3_socp(time_only());
        if (!same(overridden.profile, timed.copp3_socp().profile) || mixed.objectives().size() != 2)
        {
            return fail("objectives of one call must replace the solver's objectives for that call");
        }
        const copp3::Problem plain{fx.input(), time_and_energy(), seed, 0, kRest};
        if (!same(mixed.copp3_socp().profile, copp3::solve(plain)))
        {
            return fail("COPP3-SOCP of the solver must equal the plain solve around its reference");
        }
    }

    // 6. Wrong input throws.
    {
        const auto with_options = [&](scp::ScpOptions options)
        { return [&fx, options] { (void)scp::Solver(fx.input(), kAll).topp3_lp({}, options); }; };
        scp::ScpOptions options;
        options.max_iterations = 0;
        const auto zero_iterations = with_options(options);
        options = {};
        options.consecutive_hits = 0;
        const auto zero_hits = with_options(options);
        options = {};
        options.objective_rel_tol = -1.0;
        const auto negative_tol = with_options(options);
        options.objective_rel_tol = kNaN;
        const auto nan_tol = with_options(options);
        if (!throws(zero_iterations, copp::Status::invalid_input, "max_iterations") ||
            !throws(zero_hits, copp::Status::invalid_input, "consecutive_hits") ||
            !throws(negative_tol, copp::Status::invalid_input, "objective_rel_tol") ||
            !throws(nan_tol, copp::Status::invalid_input, "objective_rel_tol"))
        {
            return fail("invalid SCP options must throw");
        }

        const std::vector<double> short_reference(kStations - 1, 0.1);
        std::vector<double> nan_reference(kStations, 0.1);
        nan_reference[3] = kNaN;
        const copp::TorqueCoefficients coefficients = fx.instance.torque_coefficients(0, kStations);
        if (!throws([&] { (void)scp::Solver(fx.input(), copp::IndexInterval{5, 2}); },
                    copp::Status::invalid_input, "nonempty") ||
            !throws([&] { (void)scp::Solver(fx.input(), copp::IndexInterval{0, kStations}); },
                    copp::Status::invalid_input) ||
            !throws([&]
                    { (void)scp::Solver(fx.input(), copp::IndexInterval{0, std::numeric_limits<std::size_t>::max()}); },
                    copp::Status::invalid_input, "overflow") ||
            !throws([&] { (void)scp::Solver(fx.input(), kAll, kRest, {}, time_only(), short_reference); },
                    copp::Status::invalid_input, "a_ref") ||
            !throws([&] { (void)scp::Solver(fx.input(), kAll, kRest, {}, time_only(), nan_reference); },
                    copp::Status::invalid_input) ||
            !throws([&] { (void)scp::Solver(fx.input(), kAll, kRest, {}, time_only(), {}, 0.0); },
                    copp::Status::invalid_input, "a_linearization_floor") ||
            !throws([&] { (void)scp::Solver(fx.input(), kAll, kRest, {}, time_only(), {}, 1.0e-10, -1.0); },
                    copp::Status::invalid_input, "path_regularity_tol") ||
            !throws([&]
                    { (void)scp::Solver(fx.input(), kAll, kRest, {},
                                        {copp::Objective::ThermalEnergy(0.1, std::vector<double>(kDim + 1, 1.0))}); },
                    copp::Status::invalid_input) ||
            !throws([&]
                    { (void)scp::Solver(copp::ProblemInput(fx.constraints).with_torque_coefficients(coefficients),
                                        kAll); },
                    copp::Status::invalid_input, "torque coefficients given by hand"))
        {
            return fail("invalid SCP solvers must throw");
        }

        // A torque objective needs a robot with dynamics, also when one
        // solve names it.
        const copp::Robot plain(kDim);
        const copp::PathInstance plain_instance = plain.track(plain.config(), Fixture::lissajous(), fx.s);
        const copp::Constraints plain_rows = plain_instance.generate_constraints(Fixture::limits(plain));
        scp::Solver time_solver({plain_instance, plain_rows}, kAll, kRest);
        if (!throws([&] { (void)scp::Solver({plain_instance, plain_rows}, kAll, kRest, {}, time_and_energy()); },
                    copp::Status::invalid_input, "for a torque objective need dynamics") ||
            !throws([&] { (void)time_solver.copp3_socp(time_and_energy()); },
                    copp::Status::invalid_input, "for a torque objective need dynamics"))
        {
            return fail("a torque objective on a robot without dynamics must throw");
        }

        copp::Constraints rows = fx.instance.generate_constraints(Fixture::limits(fx.robot));
        const copp::Constraints taken = std::move(rows);
        if (!throws([&] { (void)scp::Solver(copp::ProblemInput(rows), kAll); },
                    copp::Status::invalid_input, "moved-from") ||
            taken.len() != kStations)
        {
            return fail("a moved-from object must not make a valid SCP solver");
        }
    }

    return 0;
}
