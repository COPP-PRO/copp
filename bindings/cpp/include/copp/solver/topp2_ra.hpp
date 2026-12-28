#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "copp/core.hpp"
#include "copp/robot.hpp"

namespace copp::solver::topp2_ra
{

    /// Numerical tolerances and logging options for TOPP2.
    ///
    /// Default values
    ///
    /// - `lp_feas_tol = 1e-8`
    /// - `a_cmp_abs_tol = 1e-8`
    /// - `a_cmp_rel_tol = 1e-8`
    /// - `verbosity = Verbosity::Silent`
    struct Options
    {
        double lp_feas_tol = 1.0e-8;
        double a_cmp_abs_tol = 1.0e-8;
        double a_cmp_rel_tol = 1.0e-8;
        Verbosity verbosity = Verbosity::Silent;
    };

    /// Squared parameter speed bounds at each station.
    ///
    /// The second-order state is @f$a = \left(\frac{\mathrm{d}s}{\mathrm{d}t}\right)^2@f$.
    ///
    /// At local index `k`, the bounds are `a_min[k] <= a[k] <= a_max[k]`.
    /// Index 0 corresponds to the first station of the planning interval.
    struct ReachSet
    {
        std::vector<double> a_max;
        std::vector<double> a_min;

        std::size_t len() const noexcept { return a_max.size(); }
        bool empty() const noexcept { return a_max.empty(); }
    };

    /// TOPP2 problem descriptor.
    ///
    /// This object is a non-owning descriptor over its `ProblemInput`: a path
    /// instance with its constraints, or constraints alone. Keep the
    /// referenced `PathInstance` and `Constraints` objects for as long as the
    /// problem is used: once one of them is destroyed or assigned to, solver
    /// calls on the problem throw `copp::Error`, as `ProblemInput` describes.
    /// Construction validates the closed station interval and boundary values
    /// against the current rows, and with a path instance checks that the
    /// path is regular enough.
    class COPP_API Problem
    {
    public:
        /// Describe a TOPP2 problem on the stations
        /// from `idx_s_interval.idx_s_start` through `idx_s_interval.idx_s_final` (inclusive).
        ///
        /// @param input A path instance with its constraints, as
        /// `copp::ProblemInput{instance, constraints}`, or constraints alone; borrowed.
        /// @param idx_s_interval Closed station-id interval of the problem.
        /// @param a_boundary Values of @f$a = \dot{s}^2@f$ at both ends.
        /// @param path_regularity_tol Tolerance of the path regularity check:
        /// finite and not negative, or infinite to skip the check.
        /// `std::nullopt` (default) uses the tolerance of the path instance;
        /// without a path instance there is no check.
        /// @throws copp::Error if the interval, the boundary, or the path
        /// regularity is invalid, the path instance of `input` does not have
        /// the stations of the problem, the tolerance is invalid while there
        /// is a path instance, or `input` refers to a moved-from or destroyed
        /// object.
        Problem(
            ProblemInput input,
            IndexInterval idx_s_interval,
            Boundary2 a_boundary = {},
            std::optional<double> path_regularity_tol = std::nullopt);

        /// The rows the problem reads.
        ProblemInput input() const noexcept { return input_; }
        IndexInterval idx_s_interval() const noexcept { return idx_s_interval_; }
        Boundary2 a_boundary() const noexcept { return a_boundary_; }
        std::optional<double> path_regularity_tol() const noexcept { return path_regularity_tol_; }
        std::size_t s_len() const noexcept { return s_len_; }

    private:
        ProblemInput input_;
        IndexInterval idx_s_interval_;
        Boundary2 a_boundary_;
        std::optional<double> path_regularity_tol_;
        std::size_t s_len_ = 0;
    };

    /// Query squared speed bounds for the specified terminal state.
    ///
    /// @param problem Borrowed problem descriptor.
    /// @param options Numeric tolerances and verbosity.
    /// @return Lower and upper bounds on `a` at each station.
    /// @throws copp::Error if the query fails.
    COPP_API ReachSet reach_set_backward(const Problem &problem, const Options &options = {});
    inline Expected<ReachSet> reach_set_backward(
        const Problem &problem,
        const Options &options,
        NoThrowTag)
    {
        return detail::expected_from([&] { return reach_set_backward(problem, options); });
    }
    inline Expected<ReachSet> reach_set_backward(const Problem &problem, NoThrowTag tag)
    {
        return reach_set_backward(problem, Options{}, tag);
    }

    /// Query squared speed bounds for both endpoint conditions.
    ///
    /// The result gives the upper and lower bounds at each station. Use `solve` for a single profile.
    COPP_API ReachSet reach_set_bidirectional(const Problem &problem, const Options &options = {});
    inline Expected<ReachSet> reach_set_bidirectional(
        const Problem &problem,
        const Options &options,
        NoThrowTag)
    {
        return detail::expected_from([&] { return reach_set_bidirectional(problem, options); });
    }
    inline Expected<ReachSet> reach_set_bidirectional(const Problem &problem, NoThrowTag tag)
    {
        return reach_set_bidirectional(problem, Options{}, tag);
    }

    /// Compute a minimum-time TOPP2 profile.
    ///
    /// Returns the node profile @f$a(s) = \left(\frac{\mathrm{d}s}{\mathrm{d}t}\right)^2@f$ over the problem's closed
    /// station interval.
    ///
    /// @code
    /// copp::solver::topp2_ra::Problem problem{
    ///     {instance, constraints},
    ///     copp::IndexInterval{0, s.size() - 1},
    ///     copp::Boundary2{0.0, 0.0},
    /// };
    /// auto a = copp::solver::topp2_ra::solve(problem);
    /// @endcode
    COPP_API std::vector<double> solve(const Problem &problem, const Options &options = {});
    inline Expected<std::vector<double>> solve(
        const Problem &problem,
        const Options &options,
        NoThrowTag)
    {
        return detail::expected_from([&] { return solve(problem, options); });
    }
    inline Expected<std::vector<double>> solve(const Problem &problem, NoThrowTag tag)
    {
        return solve(problem, Options{}, tag);
    }

} // namespace copp::solver::topp2_ra
