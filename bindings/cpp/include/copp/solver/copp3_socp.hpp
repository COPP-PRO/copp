#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <vector>

#include "copp/clarabel.hpp"
#include "copp/interpolation.hpp"
#include "copp/objective.hpp"
#include "copp/robot.hpp"
#include "copp/solver/topp3.hpp"

namespace copp::solver::copp3_socp
{

    using Result = copp::solver::topp3::Result;
    using StationaryBounds = copp::solver::topp3::StationaryBounds;

    /// COPP3-SOCP problem.
    ///
    /// Supply a path instance with its constraints or constraints alone through `ProblemInput`. Keep the referenced objects alive. Destroying or assigning to one of them makes subsequent solves throw `copp::Error`.
    ///
    /// The problem stores the objective list. Torque objectives require a path instance with robot dynamics or constraints with coefficients supplied through `ProblemInput::with_torque_coefficients`.
    ///
    /// The problem copies `a_linearization`, one reference squared parameter speed per station. Its length sets the station count. If you supply `b_linearization`, use `a` and `b` from the same feasible third-order profile. Interval accelerations from TOPP2 are not valid here.
    ///
    /// A nonempty `amax_substitute` replaces the upper bound on squared parameter speed at each station without changing the original constraints. As in `copp::solver::topp3::Problem`, `path_regularity_tol` sets the path regularity tolerance.
    ///
    /// @code
    /// copp::solver::copp3_socp::Problem problem{
    ///     {instance, constraints},
    ///     {copp::objective::Time(1.0)},
    ///     a_linearization,
    ///     0,
    ///     copp::Boundary3{0.25, 0.25, 0.0, 0.0},
    /// };
    /// @endcode
    class COPP_API Problem
    {
    public:
        Problem(
            ProblemInput input,
            std::vector<Objective> objectives,
            Span<const double> a_linearization,
            std::size_t idx_s_start = 0,
            Boundary3 boundary = {},
            StationaryBounds num_stationary_max = {},
            double a_linearization_floor = 1.0e-10,
            Span<const double> b_linearization = {},
            Span<const double> amax_substitute = {},
            std::optional<double> path_regularity_tol = std::nullopt);

        Problem(
            ProblemInput input,
            std::initializer_list<Objective> objectives,
            Span<const double> a_linearization,
            std::size_t idx_s_start = 0,
            Boundary3 boundary = {},
            StationaryBounds num_stationary_max = {},
            double a_linearization_floor = 1.0e-10,
            Span<const double> b_linearization = {},
            Span<const double> amax_substitute = {},
            std::optional<double> path_regularity_tol = std::nullopt);

        Problem(
            ProblemInput input,
            std::vector<Objective> objectives,
            Span<const double> a_linearization,
            std::size_t idx_s_start,
            Boundary3 boundary,
            std::size_t symmetric_num_stationary_max,
            double a_linearization_floor = 1.0e-10,
            Span<const double> b_linearization = {},
            Span<const double> amax_substitute = {},
            std::optional<double> path_regularity_tol = std::nullopt);

        /// The rows the problem reads.
        ProblemInput input() const noexcept { return input_; }
        const std::vector<Objective> &objectives() const noexcept { return objectives_; }
        const std::vector<double> &a_linearization() const noexcept { return a_linearization_; }
        /// Copy of `b_linearization`, empty if omitted.
        const std::vector<double> &b_linearization() const noexcept { return b_linearization_; }
        /// Copied `amax_substitute`; empty when the bounds of the rows are used.
        const std::vector<double> &amax_substitute() const noexcept { return amax_substitute_; }
        std::size_t idx_s_start() const noexcept { return idx_s_start_; }
        std::size_t idx_s_final() const noexcept { return idx_s_final_; }
        Boundary3 boundary() const noexcept { return boundary_; }
        StationaryBounds num_stationary_max() const noexcept { return num_stationary_max_; }
        StationaryBounds num_stationary() const noexcept { return num_stationary_; }
        double a_linearization_floor() const noexcept { return a_linearization_floor_; }
        std::optional<double> path_regularity_tol() const noexcept { return path_regularity_tol_; }
        std::size_t s_len() const noexcept { return a_linearization_.size(); }

        /// Return a TOPP3 problem with the same stations and reference data and no objective list.
        ///
        /// The result keeps `input`, `a_linearization`, `b_linearization`,
        /// `amax_substitute`, the boundary values, the stationary bounds,
        /// `a_linearization_floor` and `path_regularity_tol`, so that the
        /// solvers of `copp::solver::topp3::Problem` can solve it. The call
        /// neither solves nor changes the rows.
        ///
        /// @return The TOPP3 problem on the same `input`.
        /// @throws copp::Error if the problem no longer fits the current rows,
        /// or `input` refers to a moved-from or destroyed object.
        copp::solver::topp3::Problem as_topp3_problem() const;

    private:
        ProblemInput input_;
        std::vector<Objective> objectives_;
        std::vector<double> a_linearization_;
        std::vector<double> b_linearization_;
        std::vector<double> amax_substitute_;
        std::size_t idx_s_start_ = 0;
        std::size_t idx_s_final_ = 0;
        Boundary3 boundary_;
        StationaryBounds num_stationary_max_;
        StationaryBounds num_stationary_;
        double a_linearization_floor_ = 1.0e-10;
        std::optional<double> path_regularity_tol_;
    };

    /// Solve COPP3-SOCP and return an accepted third-order profile.
    ///
    /// Non-accepted Clarabel statuses are surfaced as `copp::Error` unless the
    /// provided `clarabel::Options` explicitly allows them.
    COPP_API Profile3rd solve(const Problem &problem, const clarabel::Options &options = {});
    inline Expected<Profile3rd> solve(
        const Problem &problem,
        const clarabel::Options &options,
        NoThrowTag)
    {
        return detail::expected_from([&] { return solve(problem, options); });
    }
    inline Expected<Profile3rd> solve(const Problem &problem, NoThrowTag tag)
    {
        return solve(problem, clarabel::Options{}, tag);
    }

    /// Solve COPP3-SOCP and always return Clarabel diagnostics.
    ///
    /// The returned `Result::profile` is optional. Raw `x/z/s` vectors and
    /// solver status are still available when a profile is not accepted.
    COPP_API Result solve_expert(const Problem &problem, const clarabel::Options &options = {});
    inline Expected<Result> solve_expert(
        const Problem &problem,
        const clarabel::Options &options,
        NoThrowTag)
    {
        return detail::expected_from([&] { return solve_expert(problem, options); });
    }
    inline Expected<Result> solve_expert(const Problem &problem, NoThrowTag tag)
    {
        return solve_expert(problem, clarabel::Options{}, tag);
    }

    using ScpOptions = copp::solver::topp3::ScpOptions;
    using ScpResult = copp::solver::topp3::ScpResult;

} // namespace copp::solver::copp3_socp
