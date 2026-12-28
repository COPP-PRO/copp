#pragma once

#include "copp/clarabel.hpp"
#include "copp/interpolation.hpp"
#include "copp/solver/topp2_ra.hpp"
#include "copp/solver/topp3.hpp"

namespace copp::solver::topp3_socp
{

    using Problem = copp::solver::topp3::Problem;
    using Result = copp::solver::topp3::Result;

    /// Solve the TOPP3-SOCP problem and return the accepted third-order profile.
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

    /// Solve TOPP3-SOCP and always return Clarabel diagnostics.
    ///
    /// TOPP3 expert results leave COPP objective diagnostics empty because no
    /// COPP objective list is part of the problem.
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

} // namespace copp::solver::topp3_socp
