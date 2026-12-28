#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "copp/clarabel.hpp"
#include "copp/core.hpp"
#include "copp/interpolation.hpp"
#include "copp/robot.hpp"

namespace copp::solver::topp3
{

    /// Upper bounds on stationary interval counts at the start and end.
    ///
    /// Counts refer to intervals. For example, `both(1)` allows one stationary interval at each end.
    struct StationaryBounds
    {
        std::size_t start = 1;
        std::size_t end = 1;

        static constexpr StationaryBounds both(std::size_t value) noexcept
        {
            return StationaryBounds{value, value};
        }
    };

    /// TOPP3 problem.
    ///
    /// Supply a path instance with its constraints or constraints alone through `ProblemInput`. Keep the referenced objects alive. Destroying or assigning to one of them makes subsequent solves throw `copp::Error`.
    ///
    /// The problem copies `a_linearization`, one reference squared parameter speed per station. Its length sets the station count. If you supply `b_linearization`, use `a` and `b` from the same feasible third-order profile. Interval accelerations from TOPP2 are not valid here.
    ///
    /// A nonempty `amax_substitute` replaces the upper bound on squared parameter speed at each station without changing the original constraints. Read `idx_s_final` for the final station index.
    ///
    /// @code
    /// auto profile = copp::solver::topp3_socp::solve(problem, options);
    /// copp::solver::topp3::Problem refined{
    ///     {instance, constraints}, profile.a, 0, boundary, 1, 1.0e-10, profile.b};
    /// @endcode
    class COPP_API Problem
    {
    public:
        /// Construct a third-order problem.
        ///
        /// @param input A path instance with its constraints, as
        /// `copp::ProblemInput{instance, constraints}`, or constraints alone; borrowed.
        /// @param a_linearization Reference squared parameter speeds, one per station.
        /// @param idx_s_start Global station id of `a_linearization[0]`.
        /// @param boundary Endpoint values for @f$a = \dot{s}^2@f$ and @f$b = \ddot{s}@f$.
        /// @param num_stationary_max Upper bounds for inferred stationary
        /// boundary intervals.
        /// @param a_linearization_floor Positive lower bound on reference values.
        /// @param b_linearization Optional reference accelerations @f$b = \ddot{s}@f$. Empty by default. Otherwise, supply as many values as in `a_linearization`. The values are copied.
        /// @param amax_substitute Optional first-order upper bounds
        /// @f$a_k \le a_k^{\max}@f$ that replace those of the rows on the
        /// stations of the problem. Empty (default) keeps the bounds of the
        /// rows; non-empty must have one value per station, the same length as
        /// `a_linearization`, with no `NaN` or negative value. The values are
        /// copied.
        /// @param path_regularity_tol Tolerance of the path regularity check:
        /// finite and not negative, or infinite to skip the check.
        /// `std::nullopt` (default) uses the tolerance of the path instance;
        /// without a path instance there is no check.
        /// @throws copp::Error if the interval, boundary, reference, or
        /// `amax_substitute` is invalid, the path instance of `input` does not
        /// have the stations of the problem, the path is not regular or the
        /// tolerance is invalid while there is a path instance, or `input`
        /// refers to a moved-from or destroyed object.
        Problem(
            ProblemInput input,
            Span<const double> a_linearization,
            std::size_t idx_s_start = 0,
            Boundary3 boundary = {},
            StationaryBounds num_stationary_max = {},
            double a_linearization_floor = 1.0e-10,
            Span<const double> b_linearization = {},
            Span<const double> amax_substitute = {},
            std::optional<double> path_regularity_tol = std::nullopt);

        /// Same as the main constructor, with the same stationary bound at
        /// both ends.
        Problem(
            ProblemInput input,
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

    private:
        ProblemInput input_;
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

    /// Expert third-order Clarabel result.
    ///
    /// `profile` is populated only when the solver status was accepted by the
    /// provided options. Raw Clarabel vectors and linear-solver metadata are
    /// copied whenever the solve itself succeeds. COPP3 fills
    /// `objective_value/objective_terms`; TOPP3 leaves them empty.
    ///
    /// Use normal `solve` APIs when only the accepted profile matters; use
    /// `solve_expert` when diagnostics, solver status, or objective breakdowns
    /// are part of the workflow.
    struct Result
    {
        std::optional<Profile3rd> profile;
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

        bool has_profile() const noexcept { return profile.has_value(); }
    };

    /// Settings of sequential convex programming (SCP), the outer iteration
    /// that `copp::solver::scp::Solver` runs.
    ///
    /// `max_iterations` limits the number of third-order solves per call, including the first. Each solver has separate iteration settings.
    ///
    /// Set `objective_rel_tol` to check the relative change in the objective between
    /// successive solves. The run stops after `consecutive_hits` consecutive changes
    /// within tolerance or after `max_iterations` solves. Neither condition guarantees optimality.
    ///
    /// The values are checked when a run starts: a run with
    /// `max_iterations` or `consecutive_hits` zero, or with
    /// `objective_rel_tol` negative or not finite, throws `copp::Error` with
    /// `copp::Status::invalid_input`.
    struct ScpOptions
    {
        /// Largest number of third-order solves, at least one. The default
        /// does a single solve.
        std::size_t max_iterations = 1;
        /// Relative tolerance of the objective change, finite and not
        /// negative; `0.0` asks for equal objective values. `std::nullopt`
        /// turns this stopping rule off, and the run does `max_iterations`
        /// solves.
        std::optional<double> objective_rel_tol = 1.0e-4;
        /// Number of hits in a row that stops the run, at least one. It has
        /// no effect when `objective_rel_tol` is `std::nullopt`.
        std::size_t consecutive_hits = 1;
        /// Use the initial reference as the upper bound on squared parameter speed throughout this call.
        ///
        /// When `true`, the reference replaces the original upper bounds. Check that `a_ref` is suitable, as higher values can relax speed limits. The original constraints remain unchanged.
        bool amax_substitute = false;
    };

    /// Why an SCP run stopped; neither reason proves that the profile is
    /// optimal.
    enum class ScpStopReason
    {
        /// The run did `ScpOptions::max_iterations` third-order solves.
        IterationLimit = 0,
        /// The objective changed by at most `ScpOptions::objective_rel_tol`
        /// in `ScpOptions::consecutive_hits` comparisons in a row.
        ObjectiveTolerance = 1,
    };

    /// The result of an SCP run.
    ///
    /// When a solve of the run fails, the run throws `copp::Error`; it never
    /// returns the profile of an earlier solve instead.
    struct ScpResult
    {
        /// Profile of the last third-order solve.
        Profile3rd profile;
        /// Number of third-order solves, without the TOPP2-RA solve that
        /// creates a missing reference.
        std::size_t iterations = 0;
        /// Why the run stopped.
        ScpStopReason stop_reason = ScpStopReason::IterationLimit;
    };

} // namespace copp::solver::topp3
