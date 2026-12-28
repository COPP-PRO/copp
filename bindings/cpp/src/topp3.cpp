#include "copp/solver/topp3.hpp"

// Third-order TOPP/COPP facade implementation.
//
// This translation unit collects the shared bridge plumbing for TOPP3-LP,
// TOPP3-SOCP, and COPP3-SOCP. Problem
// constructors copy `a_linearization`, immediately ask Rust to validate and
// linearize the problem, and keep only lightweight descriptors. Each solver call
// builds and linearizes the Rust problem again from the descriptor.

#include "copp/solver/copp3_socp.hpp"
#include "copp/solver/scp.hpp"
#include "copp/solver/topp3_lp.hpp"
#include "copp/solver/topp3_socp.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "internal_handles.hpp"
#include "rust/cxx.h"
#include "copp/src/ffi/cpp/mod.rs.h"

namespace
{

    struct ObjectiveBridgeData
    {
        std::vector<copp::bridge::ObjectiveDescriptor> descriptors;
        std::vector<double> data;
    };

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

    uint8_t to_bridge(copp::clarabel::DirectSolveMethod method)
    {
        switch (method)
        {
        case copp::clarabel::DirectSolveMethod::Auto:
            return 0;
        case copp::clarabel::DirectSolveMethod::Qdldl:
            return 1;
        case copp::clarabel::DirectSolveMethod::Faer:
            return 2;
        case copp::clarabel::DirectSolveMethod::Mkl:
            return 3;
        case copp::clarabel::DirectSolveMethod::Panua:
            return 4;
        default:
            throw copp::Error(copp::Status::invalid_input, "unsupported Clarabel direct solve method");
        }
    }

    copp::clarabel::SolverStatus status_from_bridge(uint8_t status)
    {
        switch (status)
        {
        case 0:
            return copp::clarabel::SolverStatus::Unsolved;
        case 1:
            return copp::clarabel::SolverStatus::Solved;
        case 2:
            return copp::clarabel::SolverStatus::PrimalInfeasible;
        case 3:
            return copp::clarabel::SolverStatus::DualInfeasible;
        case 4:
            return copp::clarabel::SolverStatus::AlmostSolved;
        case 5:
            return copp::clarabel::SolverStatus::AlmostPrimalInfeasible;
        case 6:
            return copp::clarabel::SolverStatus::AlmostDualInfeasible;
        case 7:
            return copp::clarabel::SolverStatus::MaxIterations;
        case 8:
            return copp::clarabel::SolverStatus::MaxTime;
        case 9:
            return copp::clarabel::SolverStatus::NumericalError;
        case 10:
            return copp::clarabel::SolverStatus::InsufficientProgress;
        case 11:
            return copp::clarabel::SolverStatus::CallbackTerminated;
        default:
            throw copp::Error(copp::Status::bridge_error, "unsupported Clarabel solver status");
        }
    }

    copp::clarabel::DirectSolveMethod method_from_bridge(uint8_t method)
    {
        switch (method)
        {
        case 0:
            return copp::clarabel::DirectSolveMethod::Auto;
        case 1:
            return copp::clarabel::DirectSolveMethod::Qdldl;
        case 2:
            return copp::clarabel::DirectSolveMethod::Faer;
        case 3:
            return copp::clarabel::DirectSolveMethod::Mkl;
        case 4:
            return copp::clarabel::DirectSolveMethod::Panua;
        default:
            throw copp::Error(copp::Status::bridge_error, "unsupported Clarabel direct solve method");
        }
    }

    copp::bridge::ClarabelSettingsBridge to_bridge(const copp::clarabel::Settings &settings)
    {
        return copp::bridge::ClarabelSettingsBridge{
            settings.max_iter,
            settings.time_limit,
            settings.verbose,
            settings.max_step_fraction,
            settings.tol_gap_abs,
            settings.tol_gap_rel,
            settings.tol_feas,
            settings.tol_infeas_abs,
            settings.tol_infeas_rel,
            settings.tol_ktratio,
            settings.reduced_tol_gap_abs,
            settings.reduced_tol_gap_rel,
            settings.reduced_tol_feas,
            settings.reduced_tol_infeas_abs,
            settings.reduced_tol_infeas_rel,
            settings.reduced_tol_ktratio,
            settings.equilibrate_enable,
            settings.equilibrate_max_iter,
            settings.equilibrate_min_scaling,
            settings.equilibrate_max_scaling,
            settings.linesearch_backtrack_step,
            settings.min_switch_step_length,
            settings.min_terminate_step_length,
            settings.max_threads,
            settings.direct_kkt_solver,
            to_bridge(settings.direct_solve_method),
            settings.static_regularization_enable,
            settings.static_regularization_constant,
            settings.static_regularization_proportional,
            settings.dynamic_regularization_enable,
            settings.dynamic_regularization_eps,
            settings.dynamic_regularization_delta,
            settings.iterative_refinement_enable,
            settings.iterative_refinement_reltol,
            settings.iterative_refinement_abstol,
            settings.iterative_refinement_max_iter,
            settings.iterative_refinement_stop_ratio,
            settings.presolve_enable,
            settings.input_sparse_dropzeros,
        };
    }

    copp::bridge::ClarabelOptionsBridge to_bridge(const copp::clarabel::Options &options)
    {
        return copp::bridge::ClarabelOptionsBridge{
            to_bridge(options.verbosity),
            options.allow_almost_solved,
            options.allow_max_iterations,
            options.allow_max_time,
            options.allow_callback_terminated,
            options.allow_insufficient_progress,
            to_bridge(options.clarabel_settings),
        };
    }

    rust::Slice<const double> to_rust_slice(const std::vector<double> &values)
    {
        copp::detail::check_rust_slice_bounds(values.data(), values.size());
        static const double empty = 0.0;
        return rust::Slice<const double>(values.empty() ? &empty : values.data(), values.size());
    }

    rust::Slice<const double> to_rust_slice(copp::Span<const double> values)
    {
        copp::detail::check_rust_slice_bounds(values.data(), values.size());
        static const double empty = 0.0;
        return rust::Slice<const double>(values.empty() ? &empty : values.data(), values.size());
    }

    rust::Slice<const copp::bridge::ObjectiveDescriptor> to_rust_slice(
        const std::vector<copp::bridge::ObjectiveDescriptor> &values)
    {
        copp::detail::check_rust_slice_bounds(values.data(), values.size());
        return rust::Slice<const copp::bridge::ObjectiveDescriptor>(values.data(), values.size());
    }

    std::pair<std::size_t, std::size_t> append_payload(
        ObjectiveBridgeData &out,
        copp::Span<const double> payload)
    {
        copp::detail::check_span_non_null(payload.data(), payload.size());
        const std::size_t offset = out.data.size();
        if (!payload.empty())
        {
            out.data.insert(out.data.end(), payload.data(), payload.data() + payload.size());
        }
        return {offset, payload.size()};
    }

    ObjectiveBridgeData to_bridge(const std::vector<copp::Objective> &objectives)
    {
        ObjectiveBridgeData out;
        out.descriptors.reserve(objectives.size());

        for (const auto &objective : objectives)
        {
            std::pair<std::size_t, std::size_t> first{0, 0};
            std::pair<std::size_t, std::size_t> second{0, 0};
            uint8_t kind = 0;

            switch (objective.kind())
            {
            case copp::ObjectiveKind::Time:
                kind = 0;
                break;
            case copp::ObjectiveKind::Linear:
                kind = 1;
                first = append_payload(out, objective.alpha());
                second = append_payload(out, objective.beta());
                break;
            case copp::ObjectiveKind::ThermalEnergy:
                kind = 2;
                first = append_payload(out, objective.normalize());
                break;
            case copp::ObjectiveKind::TotalVariationTorque:
                kind = 3;
                first = append_payload(out, objective.normalize());
                break;
            default:
                throw copp::Error(copp::Status::invalid_input, "unsupported ObjectiveKind");
            }

            out.descriptors.push_back(copp::bridge::ObjectiveDescriptor{
                kind,
                objective.weight(),
                first.first,
                first.second,
                second.first,
                second.second,
            });
        }

        return out;
    }

    // Share the rows of a problem, with the path instance and the torque
    // coefficients that go with them, so that they outlive the solver call.
    copp::detail::SharedProblemInput checked_input(const copp::ProblemInput &input)
    {
        return copp::detail::share_problem_input(
            input,
            "third-order problem refers to a moved-from or destroyed path instance, constraints, or torque coefficients object");
    }

    std::vector<double> copy_span(copp::Span<const double> values)
    {
        copp::detail::check_span_non_null(values.data(), values.size());
        if (values.empty())
        {
            return {};
        }
        return std::vector<double>(values.data(), values.data() + values.size());
    }

    std::vector<double> copy_slice(rust::Slice<const double> values)
    {
        return std::vector<double>(values.begin(), values.end());
    }

    copp::Profile3rd copy_profile(const copp::bridge::Profile3rdResult &profile)
    {
        return copp::Profile3rd{
            copy_slice(profile.a()),
            copy_slice(profile.b()),
            profile.num_stationary_start(),
            profile.num_stationary_end(),
        };
    }

    copp::Profile3rd copy_profile(const rust::Box<copp::bridge::Profile3rdResult> &profile)
    {
        return copy_profile(*profile);
    }

    copp::clarabel::LinearSolverInfo linsolver_from_bridge(
        copp::bridge::LinearSolverInfoBridge info)
    {
        return copp::clarabel::LinearSolverInfo{
            method_from_bridge(info.method),
            info.threads,
            info.direct,
            info.nnz_a,
            info.nnz_l,
        };
    }

    std::optional<copp::Profile3rd> copy_optional_profile(
        const rust::Box<copp::bridge::Topp3SolverResult> &result)
    {
        if (!result->has_profile())
        {
            return std::nullopt;
        }
        return copp::Profile3rd{
            copy_slice(result->profile_a()),
            copy_slice(result->profile_b()),
            result->profile_num_stationary_start(),
            result->profile_num_stationary_end(),
        };
    }

    copp::solver::topp3::Result copy_result(
        const rust::Box<copp::bridge::Topp3SolverResult> &result)
    {
        copp::solver::topp3::Result out;
        out.profile = copy_optional_profile(result);
        out.x = copy_slice(result->x());
        out.z = copy_slice(result->z());
        out.s = copy_slice(result->s());
        out.solver_status = status_from_bridge(result->solver_status());
        out.obj_val = result->obj_val();
        out.obj_val_dual = result->obj_val_dual();
        out.solve_time = result->solve_time();
        out.iterations = result->iterations();
        out.r_prim = result->r_prim();
        out.r_dual = result->r_dual();
        out.linsolver = linsolver_from_bridge(result->linsolver());
        if (result->has_objective_value())
        {
            out.objective_value = result->objective_value();
        }
        out.objective_terms = copy_slice(result->objective_terms());
        return out;
    }

    void apply_info(
        copp::bridge::Topp3ProblemInfoBridge info,
        std::size_t &idx_s_final,
        copp::solver::topp3::StationaryBounds &num_stationary)
    {
        idx_s_final = info.idx_s_final;
        num_stationary = copp::solver::topp3::StationaryBounds{
            info.num_stationary_start,
            info.num_stationary_end,
        };
    }

    copp::bridge::ScpOptionsBridge to_bridge(const copp::solver::topp3::ScpOptions &options)
    {
        return copp::bridge::ScpOptionsBridge{
            options.max_iterations,
            options.objective_rel_tol.has_value(),
            options.objective_rel_tol.value_or(0.0),
            options.consecutive_hits,
            options.amax_substitute,
        };
    }

    // The scalar settings of an SCP solver.
    copp::bridge::ScpSolverSettingsBridge to_bridge_scp(const copp::solver::scp::Solver &solver)
    {
        const copp::IndexInterval idx_s_interval = solver.idx_s_interval();
        const copp::Boundary3 boundary = solver.boundary();
        const copp::solver::topp3::StationaryBounds num_stationary_max =
            solver.num_stationary_max();
        const std::optional<double> path_regularity_tol = solver.path_regularity_tol();
        return copp::bridge::ScpSolverSettingsBridge{
            idx_s_interval.idx_s_start,
            idx_s_interval.idx_s_final,
            boundary.a_start,
            boundary.a_final,
            boundary.b_start,
            boundary.b_final,
            num_stationary_max.start,
            num_stationary_max.end,
            solver.a_linearization_floor(),
            path_regularity_tol.has_value(),
            path_regularity_tol.value_or(0.0),
        };
    }

    copp::solver::topp3::ScpResult copy_scp_result(const copp::bridge::ScpRunResult &result)
    {
        copp::solver::topp3::ScpStopReason stop_reason;
        switch (result.stop_reason())
        {
        case 0:
            stop_reason = copp::solver::topp3::ScpStopReason::IterationLimit;
            break;
        case 1:
            stop_reason = copp::solver::topp3::ScpStopReason::ObjectiveTolerance;
            break;
        default:
            throw copp::Error(copp::Status::bridge_error, "SCP run returned an unknown stop reason");
        }
        return copp::solver::topp3::ScpResult{
            copy_profile(result.profile()),
            result.iterations(),
            stop_reason,
        };
    }

} // namespace

namespace copp::solver::topp3
{

    Problem::Problem(
        ProblemInput input,
        Span<const double> a_linearization,
        std::size_t idx_s_start,
        Boundary3 boundary,
        StationaryBounds num_stationary_max,
        double a_linearization_floor,
        Span<const double> b_linearization,
        Span<const double> amax_substitute,
        std::optional<double> path_regularity_tol)
        : input_(input),
          a_linearization_(copy_span(a_linearization)),
          b_linearization_(copy_span(b_linearization)),
          amax_substitute_(copy_span(amax_substitute)),
          idx_s_start_(idx_s_start),
          boundary_(boundary),
          num_stationary_max_(num_stationary_max),
          a_linearization_floor_(a_linearization_floor),
          path_regularity_tol_(path_regularity_tol)
    {
        const auto shared = checked_input(input_);
        const auto bridged = shared.bridge();
        const auto info = call_bridge([&]
                                      { return bridged.topp3_problem_prepare(
                                            idx_s_start_,
                                            to_rust_slice(a_linearization_),
                                            to_rust_slice(b_linearization_),
                                            boundary_.a_start,
                                            boundary_.a_final,
                                            boundary_.b_start,
                                            boundary_.b_final,
                                            num_stationary_max_.start,
                                            num_stationary_max_.end,
                                            a_linearization_floor_,
                                            to_rust_slice(amax_substitute_),
                                            path_regularity_tol_.has_value(),
                                            path_regularity_tol_.value_or(0.0)); });
        apply_info(info, idx_s_final_, num_stationary_);
    }

    Problem::Problem(
        ProblemInput input,
        Span<const double> a_linearization,
        std::size_t idx_s_start,
        Boundary3 boundary,
        std::size_t symmetric_num_stationary_max,
        double a_linearization_floor,
        Span<const double> b_linearization,
        Span<const double> amax_substitute,
        std::optional<double> path_regularity_tol)
        : Problem(
              input,
              a_linearization,
              idx_s_start,
              boundary,
              StationaryBounds::both(symmetric_num_stationary_max),
              a_linearization_floor,
              b_linearization,
              amax_substitute,
              path_regularity_tol) {}

} // namespace copp::solver::topp3

namespace copp::solver::topp3_lp
{

    Profile3rd solve(const Problem &problem, const clarabel::Options &options)
    {
        const auto shared = checked_input(problem.input());
        const auto bridged = shared.bridge();
        auto profile = call_bridge([&]
                                   { return bridged.topp3_lp_solve(
                                         problem.idx_s_start(),
                                         to_rust_slice(problem.a_linearization()),
                                         to_rust_slice(problem.b_linearization()),
                                         problem.boundary().a_start,
                                         problem.boundary().a_final,
                                         problem.boundary().b_start,
                                         problem.boundary().b_final,
                                         problem.num_stationary_max().start,
                                         problem.num_stationary_max().end,
                                         problem.a_linearization_floor(),
                                         to_rust_slice(problem.amax_substitute()),
                                         problem.path_regularity_tol().has_value(),
                                         problem.path_regularity_tol().value_or(0.0),
                                         to_bridge(options)); });
        return copy_profile(profile);
    }

    Result solve_expert(const Problem &problem, const clarabel::Options &options)
    {
        const auto shared = checked_input(problem.input());
        const auto bridged = shared.bridge();
        auto result = call_bridge([&]
                                  { return bridged.topp3_lp_solve_expert(
                                        problem.idx_s_start(),
                                        to_rust_slice(problem.a_linearization()),
                                        to_rust_slice(problem.b_linearization()),
                                        problem.boundary().a_start,
                                        problem.boundary().a_final,
                                        problem.boundary().b_start,
                                        problem.boundary().b_final,
                                        problem.num_stationary_max().start,
                                        problem.num_stationary_max().end,
                                        problem.a_linearization_floor(),
                                        to_rust_slice(problem.amax_substitute()),
                                        problem.path_regularity_tol().has_value(),
                                        problem.path_regularity_tol().value_or(0.0),
                                        to_bridge(options)); });
        return copy_result(result);
    }

} // namespace copp::solver::topp3_lp

namespace copp::solver::topp3_socp
{

    Profile3rd solve(const Problem &problem, const clarabel::Options &options)
    {
        const auto shared = checked_input(problem.input());
        const auto bridged = shared.bridge();
        auto profile = call_bridge([&]
                                   { return bridged.topp3_socp_solve(
                                         problem.idx_s_start(),
                                         to_rust_slice(problem.a_linearization()),
                                         to_rust_slice(problem.b_linearization()),
                                         problem.boundary().a_start,
                                         problem.boundary().a_final,
                                         problem.boundary().b_start,
                                         problem.boundary().b_final,
                                         problem.num_stationary_max().start,
                                         problem.num_stationary_max().end,
                                         problem.a_linearization_floor(),
                                         to_rust_slice(problem.amax_substitute()),
                                         problem.path_regularity_tol().has_value(),
                                         problem.path_regularity_tol().value_or(0.0),
                                         to_bridge(options)); });
        return copy_profile(profile);
    }

    Result solve_expert(const Problem &problem, const clarabel::Options &options)
    {
        const auto shared = checked_input(problem.input());
        const auto bridged = shared.bridge();
        auto result = call_bridge([&]
                                  { return bridged.topp3_socp_solve_expert(
                                        problem.idx_s_start(),
                                        to_rust_slice(problem.a_linearization()),
                                        to_rust_slice(problem.b_linearization()),
                                        problem.boundary().a_start,
                                        problem.boundary().a_final,
                                        problem.boundary().b_start,
                                        problem.boundary().b_final,
                                        problem.num_stationary_max().start,
                                        problem.num_stationary_max().end,
                                        problem.a_linearization_floor(),
                                        to_rust_slice(problem.amax_substitute()),
                                        problem.path_regularity_tol().has_value(),
                                        problem.path_regularity_tol().value_or(0.0),
                                        to_bridge(options)); });
        return copy_result(result);
    }

} // namespace copp::solver::topp3_socp

namespace copp::solver::copp3_socp
{

    Problem::Problem(
        ProblemInput input,
        std::vector<Objective> objectives,
        Span<const double> a_linearization,
        std::size_t idx_s_start,
        Boundary3 boundary,
        StationaryBounds num_stationary_max,
        double a_linearization_floor,
        Span<const double> b_linearization,
        Span<const double> amax_substitute,
        std::optional<double> path_regularity_tol)
        : input_(input),
          objectives_(std::move(objectives)),
          a_linearization_(copy_span(a_linearization)),
          b_linearization_(copy_span(b_linearization)),
          amax_substitute_(copy_span(amax_substitute)),
          idx_s_start_(idx_s_start),
          boundary_(boundary),
          num_stationary_max_(num_stationary_max),
          a_linearization_floor_(a_linearization_floor),
          path_regularity_tol_(path_regularity_tol)
    {
        const auto shared = checked_input(input_);
        const auto bridged = shared.bridge();
        const auto objective_bridge = to_bridge(objectives_);
        const auto info = call_bridge([&]
                                      { return bridged.copp3_problem_prepare(
                                            idx_s_start_,
                                            to_rust_slice(a_linearization_),
                                            to_rust_slice(b_linearization_),
                                            boundary_.a_start,
                                            boundary_.a_final,
                                            boundary_.b_start,
                                            boundary_.b_final,
                                            num_stationary_max_.start,
                                            num_stationary_max_.end,
                                            a_linearization_floor_,
                                            to_rust_slice(amax_substitute_),
                                            path_regularity_tol_.has_value(),
                                            path_regularity_tol_.value_or(0.0),
                                            to_rust_slice(objective_bridge.descriptors),
                                            to_rust_slice(objective_bridge.data)); });
        apply_info(info, idx_s_final_, num_stationary_);
    }

    Problem::Problem(
        ProblemInput input,
        std::initializer_list<Objective> objectives,
        Span<const double> a_linearization,
        std::size_t idx_s_start,
        Boundary3 boundary,
        StationaryBounds num_stationary_max,
        double a_linearization_floor,
        Span<const double> b_linearization,
        Span<const double> amax_substitute,
        std::optional<double> path_regularity_tol)
        : Problem(
              input,
              std::vector<Objective>(objectives),
              a_linearization,
              idx_s_start,
              boundary,
              num_stationary_max,
              a_linearization_floor,
              b_linearization,
              amax_substitute,
              path_regularity_tol) {}

    Problem::Problem(
        ProblemInput input,
        std::vector<Objective> objectives,
        Span<const double> a_linearization,
        std::size_t idx_s_start,
        Boundary3 boundary,
        std::size_t symmetric_num_stationary_max,
        double a_linearization_floor,
        Span<const double> b_linearization,
        Span<const double> amax_substitute,
        std::optional<double> path_regularity_tol)
        : Problem(
              input,
              std::move(objectives),
              a_linearization,
              idx_s_start,
              boundary,
              StationaryBounds::both(symmetric_num_stationary_max),
              a_linearization_floor,
              b_linearization,
              amax_substitute,
              path_regularity_tol) {}

    topp3::Problem Problem::as_topp3_problem() const
    {
        return topp3::Problem(
            input_,
            a_linearization_,
            idx_s_start_,
            boundary_,
            num_stationary_max_,
            a_linearization_floor_,
            b_linearization_,
            amax_substitute_,
            path_regularity_tol_);
    }

    Profile3rd solve(const Problem &problem, const clarabel::Options &options)
    {
        const auto shared = checked_input(problem.input());
        const auto bridged = shared.bridge();
        const auto objective_bridge = to_bridge(problem.objectives());
        auto profile = call_bridge([&]
                                   { return bridged.copp3_socp_solve(
                                         problem.idx_s_start(),
                                         to_rust_slice(problem.a_linearization()),
                                         to_rust_slice(problem.b_linearization()),
                                         problem.boundary().a_start,
                                         problem.boundary().a_final,
                                         problem.boundary().b_start,
                                         problem.boundary().b_final,
                                         problem.num_stationary_max().start,
                                         problem.num_stationary_max().end,
                                         problem.a_linearization_floor(),
                                         to_rust_slice(problem.amax_substitute()),
                                         problem.path_regularity_tol().has_value(),
                                         problem.path_regularity_tol().value_or(0.0),
                                         to_rust_slice(objective_bridge.descriptors),
                                         to_rust_slice(objective_bridge.data),
                                         to_bridge(options)); });
        return copy_profile(profile);
    }

    Result solve_expert(const Problem &problem, const clarabel::Options &options)
    {
        const auto shared = checked_input(problem.input());
        const auto bridged = shared.bridge();
        const auto objective_bridge = to_bridge(problem.objectives());
        auto result = call_bridge([&]
                                  { return bridged.copp3_socp_solve_expert(
                                        problem.idx_s_start(),
                                        to_rust_slice(problem.a_linearization()),
                                        to_rust_slice(problem.b_linearization()),
                                        problem.boundary().a_start,
                                        problem.boundary().a_final,
                                        problem.boundary().b_start,
                                        problem.boundary().b_final,
                                        problem.num_stationary_max().start,
                                        problem.num_stationary_max().end,
                                        problem.a_linearization_floor(),
                                        to_rust_slice(problem.amax_substitute()),
                                        problem.path_regularity_tol().has_value(),
                                        problem.path_regularity_tol().value_or(0.0),
                                        to_rust_slice(objective_bridge.descriptors),
                                        to_rust_slice(objective_bridge.data),
                                        to_bridge(options)); });
        return copy_result(result);
    }

} // namespace copp::solver::copp3_socp

namespace copp::solver::scp
{

    namespace
    {
        // The algorithm of one solve, as its bridge function numbers it.
        constexpr std::uint8_t kTopp3Lp = 0;
        constexpr std::uint8_t kTopp3Socp = 1;
        constexpr std::uint8_t kCopp3Socp = 2;

        // Take over what one solve gives back. The reference changes whenever
        // the bridge returns one, also after a failed solve: the reference
        // that TOPP2-RA created before the failure stays, as in the Rust
        // solver. A failed solve then throws its error; a successful one
        // replaces the result and returns it.
        ScpResult keep_outcome(
            const copp::bridge::ScpSolverRun &outcome,
            std::vector<double> &a_ref,
            std::optional<ScpResult> &result)
        {
            if (outcome.has_a_ref())
            {
                a_ref = copy_slice(outcome.a_ref());
            }
            if (!outcome.solved())
            {
                std::string message(outcome.error());
                const Status status = copp::detail::status_from_bridge_message(message);
                throw Error(status, std::move(message));
            }
            result = copy_scp_result(outcome.result());
            return *result;
        }
    } // namespace

    Solver::Solver(
        ProblemInput input,
        IndexInterval idx_s_interval,
        Boundary3 boundary,
        StationaryBounds num_stationary_max,
        std::vector<Objective> objectives,
        Span<const double> a_ref,
        double a_linearization_floor,
        std::optional<double> path_regularity_tol)
        : input_(input),
          idx_s_interval_(idx_s_interval),
          boundary_(boundary),
          num_stationary_max_(num_stationary_max),
          objectives_(std::move(objectives)),
          a_ref_(copy_span(a_ref)),
          a_linearization_floor_(a_linearization_floor),
          path_regularity_tol_(path_regularity_tol)
    {
        const auto shared = checked_input(input_);
        const auto bridged = shared.bridge();
        const auto objective_bridge = to_bridge(objectives_);
        call_bridge([&]
                    { bridged.scp_solver_check(
                          to_bridge_scp(*this),
                          to_rust_slice(a_ref_),
                          to_rust_slice(objective_bridge.descriptors),
                          to_rust_slice(objective_bridge.data)); });
    }

    ScpResult Solver::topp3_lp(
        const clarabel::Options &options,
        const ScpOptions &options_scp,
        bool update_reference)
    {
        return run_clarabel(kTopp3Lp, nullptr, options, options_scp, update_reference);
    }

    ScpResult Solver::topp3_socp(
        const clarabel::Options &options,
        const ScpOptions &options_scp,
        bool update_reference)
    {
        return run_clarabel(kTopp3Socp, nullptr, options, options_scp, update_reference);
    }

    ScpResult Solver::copp3_socp(
        const clarabel::Options &options,
        const ScpOptions &options_scp,
        bool update_reference)
    {
        return run_clarabel(kCopp3Socp, nullptr, options, options_scp, update_reference);
    }

    ScpResult Solver::copp3_socp(
        const std::vector<Objective> &objectives,
        const clarabel::Options &options,
        const ScpOptions &options_scp,
        bool update_reference)
    {
        return run_clarabel(kCopp3Socp, &objectives, options, options_scp, update_reference);
    }


    // Run one solve with TOPP3-LP, TOPP3-SOCP or COPP3-SOCP.
    ScpResult Solver::run_clarabel(
        std::uint8_t kind,
        const std::vector<Objective> *objectives,
        const clarabel::Options &options,
        const ScpOptions &options_scp,
        bool update_reference)
    {
        const auto shared = checked_input(input_);
        const auto bridged = shared.bridge();
        const auto objective_bridge = to_bridge(objectives_);
        const auto call_objective_bridge = objectives != nullptr ? to_bridge(*objectives) : ObjectiveBridgeData{};
        const copp::bridge::ScpSolverStepBridge step{kind, update_reference, objectives != nullptr};
        const auto outcome = call_bridge([&]
                                         { return bridged.scp_solver_run_clarabel(
                                               to_bridge_scp(*this),
                                               to_rust_slice(a_ref_),
                                               to_rust_slice(objective_bridge.descriptors),
                                               to_rust_slice(objective_bridge.data),
                                               step,
                                               to_rust_slice(call_objective_bridge.descriptors),
                                               to_rust_slice(call_objective_bridge.data),
                                               to_bridge(options),
                                               to_bridge(options_scp)); });
        return keep_outcome(*outcome, a_ref_, result_);
    }


} // namespace copp::solver::scp
