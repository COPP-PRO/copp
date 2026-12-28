#include "copp/solver/topp2_ra.hpp"

// TOPP2 reachable-analysis facade.
//
// Public C++ problem objects are non-owning descriptors over a `ProblemInput`.
// This file checks that the referenced Rust handles exist, forwards interval
// and tolerance data to Rust, then copies reachable intervals or accepted
// profiles into STL containers.

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "internal_handles.hpp"
#include "rust/cxx.h"
#include "copp/src/ffi/cpp/mod.rs.h"

namespace
{

    std::string to_std_string(const rust::Error &error)
    {
        return std::string(error.what());
    }

    [[noreturn]] void throw_bridge_error(const rust::Error &error)
    {
        std::string message = to_std_string(error);
        const copp::Status status = copp::detail::status_from_bridge_message(message);
        throw copp::Error(status, std::move(message));
    }

    uint8_t to_bridge(copp::Verbosity verbosity)
    {
        switch (verbosity)
        {
        case copp::Verbosity::Silent:
            return 0;
        case copp::Verbosity::Summary:
            return 1;
        case copp::Verbosity::Debug:
            return 2;
        case copp::Verbosity::Trace:
            return 3;
        default:
            throw copp::Error(copp::Status::invalid_input, "unsupported Verbosity");
        }
    }

    // Share the rows of a problem, with the path instance and the torque
    // coefficients that go with them, so that they outlive the solver call.
    copp::detail::SharedProblemInput checked_input(const copp::ProblemInput &input)
    {
        return copp::detail::share_problem_input(
            input,
            "TOPP2 problem refers to a moved-from or destroyed path instance, constraints, or torque coefficients object");
    }

    std::vector<double> copy_vec(const rust::Box<copp::bridge::VecF64Result> &values)
    {
        const auto slice = values->values();
        return std::vector<double>(slice.begin(), slice.end());
    }

    copp::solver::topp2_ra::ReachSet copy_reach_set(
        const rust::Box<copp::bridge::ReachSet2Result> &reach)
    {
        const auto a_max = reach->a_max();
        const auto a_min = reach->a_min();
        return copp::solver::topp2_ra::ReachSet{
            std::vector<double>(a_max.begin(), a_max.end()),
            std::vector<double>(a_min.begin(), a_min.end()),
        };
    }

    template <typename Fn>
    auto call_bridge(Fn &&fn) -> decltype(fn())
    {
        try
        {
            return fn();
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

} // namespace

namespace copp::solver::topp2_ra
{

    Problem::Problem(
        ProblemInput input,
        IndexInterval idx_s_interval,
        Boundary2 a_boundary,
        std::optional<double> path_regularity_tol)
        : input_(input),
          idx_s_interval_(idx_s_interval),
          a_boundary_(a_boundary),
          path_regularity_tol_(path_regularity_tol)
    {
        const auto shared = checked_input(input_);
        const auto bridged = shared.bridge();
        s_len_ = call_bridge([&]
                             { return bridged.topp2_problem_s_len(
                                   idx_s_interval_.idx_s_start,
                                   idx_s_interval_.idx_s_final,
                                   a_boundary_.a_start,
                                   a_boundary_.a_final,
                                   path_regularity_tol_.has_value(),
                                   path_regularity_tol_.value_or(0.0)); });
    }

    ReachSet reach_set_backward(const Problem &problem, const Options &options)
    {
        const auto shared = checked_input(problem.input());
        const auto bridged = shared.bridge();
        auto reach = call_bridge([&]
                                 { return bridged.reach_set2_backward(
                                       problem.idx_s_interval().idx_s_start,
                                       problem.idx_s_interval().idx_s_final,
                                       problem.a_boundary().a_start,
                                       problem.a_boundary().a_final,
                                       problem.path_regularity_tol().has_value(),
                                       problem.path_regularity_tol().value_or(0.0),
                                       options.lp_feas_tol,
                                       options.a_cmp_abs_tol,
                                       options.a_cmp_rel_tol,
                                       to_bridge(options.verbosity)); });
        return copy_reach_set(reach);
    }

    ReachSet reach_set_bidirectional(const Problem &problem, const Options &options)
    {
        const auto shared = checked_input(problem.input());
        const auto bridged = shared.bridge();
        auto reach = call_bridge([&]
                                 { return bridged.reach_set2_bidirectional(
                                       problem.idx_s_interval().idx_s_start,
                                       problem.idx_s_interval().idx_s_final,
                                       problem.a_boundary().a_start,
                                       problem.a_boundary().a_final,
                                       problem.path_regularity_tol().has_value(),
                                       problem.path_regularity_tol().value_or(0.0),
                                       options.lp_feas_tol,
                                       options.a_cmp_abs_tol,
                                       options.a_cmp_rel_tol,
                                       to_bridge(options.verbosity)); });
        return copy_reach_set(reach);
    }

    std::vector<double> solve(const Problem &problem, const Options &options)
    {
        const auto shared = checked_input(problem.input());
        const auto bridged = shared.bridge();
        auto a = call_bridge([&]
                             { return bridged.topp2_ra_solve(
                                   problem.idx_s_interval().idx_s_start,
                                   problem.idx_s_interval().idx_s_final,
                                   problem.a_boundary().a_start,
                                   problem.a_boundary().a_final,
                                   problem.path_regularity_tol().has_value(),
                                   problem.path_regularity_tol().value_or(0.0),
                                   options.lp_feas_tol,
                                   options.a_cmp_abs_tol,
                                   options.a_cmp_rel_tol,
                                   to_bridge(options.verbosity)); });
        return copy_vec(a);
    }

} // namespace copp::solver::topp2_ra
