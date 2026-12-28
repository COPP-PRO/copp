#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <vector>

#include "copp/clarabel.hpp"
#include "copp/core.hpp"
#include "copp/objective.hpp"
#include "copp/robot.hpp"

namespace copp::solver::copp2_socp
{

    /// COPP2-SOCP problem descriptor.
    ///
    /// The problem borrows its `ProblemInput`, a path instance with its
    /// constraints or constraints alone, and owns a copy of the objective
    /// descriptors. Keep the referenced objects for as long as the problem
    /// is used: once one of them is destroyed or assigned to, solver calls
    /// on the problem throw `copp::Error`, as `ProblemInput` describes.
    /// Construction validates the closed station interval, boundary values,
    /// and objective vector lengths against the current rows.
    ///
    /// Torque objectives (`ThermalEnergy`, `TotalVariationTorque`) need the
    /// torque coefficients of the stations. With a path instance they come
    /// from the dynamics of its robot, which must have dynamics: attach
    /// `copp::PointMass` for @f$\boldsymbol{\tau} = \ddot{\boldsymbol{q}}@f$.
    /// With constraints alone, give the coefficients through
    /// `ProblemInput::with_torque_coefficients`. Otherwise these objectives
    /// are rejected.
    class COPP_API Problem
    {
    public:
        /// Describe a COPP2 problem on the stations
        /// from `idx_s_interval.idx_s_start` through `idx_s_interval.idx_s_final` (inclusive).
        ///
        /// @param input A path instance with its constraints, as
        /// `copp::ProblemInput{instance, constraints}`, or constraints alone; borrowed.
        /// @param objectives Objective terms; copied.
        /// @param idx_s_interval Closed station-id interval of the problem.
        /// @param a_boundary Values of @f$a = \dot{s}^2@f$ at both ends.
        /// @param path_regularity_tol Tolerance of the path regularity check:
        /// finite and not negative, or infinite to skip the check.
        /// `std::nullopt` (default) uses the tolerance of the path instance;
        /// without a path instance there is no check.
        /// @throws copp::Error if the interval, the boundary, the objectives,
        /// or the path regularity is invalid, the path instance of `input`
        /// does not have the stations of the problem, the tolerance is invalid
        /// while there is a path instance, an objective uses torque and
        /// `input` has neither a path instance nor torque coefficients, the
        /// torque coefficients do not cover the stations, or `input` refers to
        /// a moved-from or destroyed object.
        Problem(
            ProblemInput input,
            std::vector<Objective> objectives,
            IndexInterval idx_s_interval,
            Boundary2 a_boundary = {},
            std::optional<double> path_regularity_tol = std::nullopt);

        /// Same as the vector overload, with the objectives in a brace list.
        Problem(
            ProblemInput input,
            std::initializer_list<Objective> objectives,
            IndexInterval idx_s_interval,
            Boundary2 a_boundary = {},
            std::optional<double> path_regularity_tol = std::nullopt);

        /// The rows the problem reads.
        ProblemInput input() const noexcept { return input_; }
        const std::vector<Objective> &objectives() const noexcept { return objectives_; }
        IndexInterval idx_s_interval() const noexcept { return idx_s_interval_; }
        Boundary2 a_boundary() const noexcept { return a_boundary_; }
        std::optional<double> path_regularity_tol() const noexcept { return path_regularity_tol_; }
        std::size_t s_len() const noexcept { return s_len_; }

    private:
        ProblemInput input_;
        std::vector<Objective> objectives_;
        IndexInterval idx_s_interval_;
        Boundary2 a_boundary_;
        std::optional<double> path_regularity_tol_;
        std::size_t s_len_ = 0;
    };

    /// Expert COPP2-SOCP result with raw Clarabel diagnostics.
    ///
    /// `a` contains a profile only when the Clarabel status was accepted by the
    /// provided options. The raw `x`, `z`, and `s` vectors are always copied from
    /// Clarabel when the solve itself succeeds. `objective_value` is populated
    /// only when `a` is populated; `objective_terms` contains per-objective
    /// unweighted values in objective-list order.
    struct Result
    {
        std::optional<std::vector<double>> a;
        std::vector<double> x;
        std::vector<double> z;
        std::vector<double> s;
        clarabel::SolverStatus solver_status = clarabel::SolverStatus::Unsolved;
        double obj_val = 0.0;
        double obj_val_dual = 0.0;
        double solve_time = 0.0;
        std::uint32_t iterations = 0;
        double r_prim = 0.0;
        double r_dual = 0.0;
        clarabel::LinearSolverInfo linsolver;
        std::optional<double> objective_value;
        std::vector<double> objective_terms;

        bool has_a() const noexcept { return a.has_value(); }
    };

    /// Solve COPP2-SOCP and return an accepted node profile `a(s)`.
    ///
    /// This is the normal production API. Non-accepted Clarabel statuses are
    /// converted into `copp::Error`. Use `solve_expert` to inspect diagnostics
    /// even when no profile is accepted.
    COPP_API std::vector<double> solve(
        const Problem &problem,
        const clarabel::Options &options = {});
    inline Expected<std::vector<double>> solve(
        const Problem &problem,
        const clarabel::Options &options,
        NoThrowTag)
    {
        return detail::expected_from([&] { return solve(problem, options); });
    }
    inline Expected<std::vector<double>> solve(const Problem &problem, NoThrowTag tag)
    {
        return solve(problem, clarabel::Options{}, tag);
    }

    /// Solve COPP2-SOCP and always return Clarabel diagnostics.
    COPP_API Result solve_expert(
        const Problem &problem,
        const clarabel::Options &options = {});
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

} // namespace copp::solver::copp2_socp
