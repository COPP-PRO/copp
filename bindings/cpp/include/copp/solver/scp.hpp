#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "copp/clarabel.hpp"
#include "copp/core.hpp"
#include "copp/interpolation.hpp"
#include "copp/objective.hpp"
#include "copp/robot.hpp"
#include "copp/solver/topp3.hpp"

namespace copp::solver::scp
{

    using ScpOptions = copp::solver::topp3::ScpOptions;
    using ScpResult = copp::solver::topp3::ScpResult;
    using ScpStopReason = copp::solver::topp3::ScpStopReason;
    using StationaryBounds = copp::solver::topp3::StationaryBounds;

    /// A third-order solver for a whole station interval that keeps its
    /// reference profile and its last result between solves.
    ///
    /// `ScpOptions::max_iterations` defaults to 1, so each call performs one
    /// third-order solve. Raise this limit to iterate around each new profile.
    /// If you omit `a_ref`, the first call computes it with TOPP2-RA and keeps it.
    /// With `update_reference = true`, a successful call saves the returned `a`
    /// as the reference for the next call. Otherwise the reference stays unchanged.
    ///
    /// `ScpResult` contains the profile, the number of third-order solves and the stop reason.
    /// Retrieve the last successful result with `result()`. For a single step,
    /// pass `a_linearization` to `copp::solver::topp3::Problem`
    /// or `copp::solver::copp3_socp::Problem`.
    ///
    /// The solver borrows its `ProblemInput` and reads the rows at every
    /// solve: rows changed between solves are used by the next one. Keep the
    /// referenced `PathInstance` and `Constraints` objects for as long as the
    /// solver is used: once one of them is destroyed or assigned to, every
    /// solve throws `copp::Error`, as `ProblemInput` describes.
    ///
    /// <b>Torque objectives need a path instance whose robot has dynamics.</b>
    /// `Objective::ThermalEnergy` and `Objective::TotalVariationTorque` read
    /// the joint torques, so construct the solver on `copp::ProblemInput{instance, constraints}`,
    /// and attach dynamics to the robot with `Robot::with_dynamics`:
    /// `copp::PointMass` for @f$\boldsymbol{\tau} = \ddot{\boldsymbol{q}}@f$.
    /// Each COPP3 solve computes the torque coefficients once from these
    /// dynamics. Otherwise the solver throws `copp::Error`: when it is
    /// constructed with such an objective, or when a solve names one.
    /// Coefficients given with `ProblemInput::with_torque_coefficients` are
    /// not supported. Time and linear objectives need no robot.
    ///
    /// The solver is a value: a copy has the settings, the reference and the
    /// last result of the original and solves on its own.
    ///
    /// @code
    /// copp::solver::scp::Solver solver(copp::ProblemInput{instance, constraints},
    ///                                  copp::IndexInterval{0, s.size() - 1});
    /// const copp::solver::scp::ScpResult fast = solver.topp3_socp({}, {}, true);
    /// copp::solver::scp::ScpOptions refine;
    /// refine.max_iterations = 5;
    /// const copp::solver::scp::ScpResult smooth = solver.copp3_socp({}, refine);
    /// @endcode
    class COPP_API Solver
    {
    public:
        /// Create a solver and check its settings on the current rows.
        ///
        /// @param input A path instance with its constraints, as
        /// `copp::ProblemInput{instance, constraints}`, or constraints alone; borrowed. Torque
        /// objectives need the path instance, and its robot needs dynamics.
        /// @param idx_s_interval Station ids of the first and the last
        /// station, both included.
        /// @param boundary Values of @f$a = \dot{s}^2@f$ and
        /// @f$b = \ddot{s}@f$ at the first and the last station.
        /// @param num_stationary_max Upper bounds of the number of station
        /// intervals next to an end at rest, @f$a = b = 0@f$.
        /// @param objectives Default objectives for COPP3. A call may supply its own list.
        /// Station indices start at the first station of the planning interval.
        /// @param a_ref Initial reference of @f$a@f$: one finite value per
        /// station, nonnegative. Empty by default. The solver copies the array.
        /// @param a_linearization_floor Positive lower bound on reference values.
        /// @param path_regularity_tol Tolerance of the path regularity check:
        /// finite and not negative, or infinite to skip the check.
        /// `std::nullopt` (default) uses the tolerance of the path instance;
        /// without a path instance there is no check.
        /// @throws copp::Error if the stations are not in the rows, a
        /// boundary value or `a_ref` is invalid, `a_linearization_floor` is
        /// not positive and finite, `path_regularity_tol` is negative or
        /// `NaN`, an objective does not fit the interval, a torque objective
        /// meets constraints alone or a robot without dynamics, or `input`
        /// carries torque coefficients given by hand or refers to a
        /// moved-from or destroyed object.
        Solver(
            ProblemInput input,
            IndexInterval idx_s_interval,
            Boundary3 boundary = {},
            StationaryBounds num_stationary_max = {},
            std::vector<Objective> objectives = {Objective::Time(1.0)},
            Span<const double> a_ref = {},
            double a_linearization_floor = 1.0e-10,
            std::optional<double> path_regularity_tol = std::nullopt);

        /// Solve with TOPP3-LP and keep the result.
        ///
        /// @param options Options of every Clarabel solve.
        /// @param options_scp Settings of the outer iteration; the default
        /// does a single third-order solve.
        /// @param update_reference Whether the `a` of the profile becomes the
        /// reference of the next solve.
        /// @return The result of the run: the profile of its last third-order
        /// solve, the number of third-order solves, and why the run stopped.
        /// @throws copp::Error if an option is invalid, the rows no longer fit
        /// the solver, the path instance does not match the constraints, the
        /// path is not regular, reference generation or a third-order solve fails, or a
        /// solve does not end with a status that `options` accepts. The solver
        /// then keeps its last result, and any reference already generated.
        ScpResult topp3_lp(
            const clarabel::Options &options = {},
            const ScpOptions &options_scp = {},
            bool update_reference = false);

        /// Minimize time with TOPP3-SOCP and keep the result.
        ///
        /// @param options Options of every Clarabel solve.
        /// @param options_scp Settings of the outer iteration.
        /// @param update_reference Whether the `a` of the profile becomes the
        /// reference of the next solve.
        /// @return The result of the run.
        /// @throws copp::Error on the conditions of `topp3_lp`.
        ScpResult topp3_socp(
            const clarabel::Options &options = {},
            const ScpOptions &options_scp = {},
            bool update_reference = false);

        /// Minimize the objectives of the solver with COPP3-SOCP and keep the
        /// result.
        ///
        /// @param options Options of every Clarabel solve.
        /// @param options_scp Settings of the outer iteration.
        /// @param update_reference Whether the `a` of the profile becomes the
        /// reference of the next solve.
        /// @return The result of the run.
        /// @throws copp::Error on the conditions of `topp3_lp`.
        ScpResult copp3_socp(
            const clarabel::Options &options = {},
            const ScpOptions &options_scp = {},
            bool update_reference = false);

        /// Minimize `objectives` with COPP3-SOCP, for this solve only, and
        /// keep the result.
        ///
        /// @param objectives Objectives of this solve, in place of those of
        /// the solver.
        /// @param options Options of every Clarabel solve.
        /// @param options_scp Settings of the outer iteration.
        /// @param update_reference Whether the `a` of the profile becomes the
        /// reference of the next solve.
        /// @return The result of the run.
        /// @throws copp::Error on the conditions of `topp3_lp`, if an
        /// objective does not fit the interval, or a torque objective meets
        /// constraints alone or a robot without dynamics.
        ScpResult copp3_socp(
            const std::vector<Objective> &objectives,
            const clarabel::Options &options = {},
            const ScpOptions &options_scp = {},
            bool update_reference = false);


        /// The rows the solver reads.
        ProblemInput input() const noexcept { return input_; }
        /// Station ids of the first and the last station.
        IndexInterval idx_s_interval() const noexcept { return idx_s_interval_; }
        Boundary3 boundary() const noexcept { return boundary_; }
        StationaryBounds num_stationary_max() const noexcept { return num_stationary_max_; }
        /// Objectives of the COPP3 solves that bring none of their own.
        const std::vector<Objective> &objectives() const noexcept { return objectives_; }
        /// The reference that the next solve starts from; empty before the
        /// first solve when none was given.
        const std::vector<double> &a_ref() const noexcept { return a_ref_; }
        double a_linearization_floor() const noexcept { return a_linearization_floor_; }
        std::optional<double> path_regularity_tol() const noexcept { return path_regularity_tol_; }
        /// The result of the last successful solve; empty before it.
        const std::optional<ScpResult> &result() const noexcept { return result_; }
        /// The profile of the last successful solve; null before it.
        const Profile3rd *profile() const noexcept { return result_ ? &result_->profile : nullptr; }
        /// Number of stations.
        std::size_t s_len() const noexcept
        {
            return idx_s_interval_.idx_s_final - idx_s_interval_.idx_s_start + 1;
        }

    private:
        ScpResult run_clarabel(
            std::uint8_t kind,
            const std::vector<Objective> *objectives,
            const clarabel::Options &options,
            const ScpOptions &options_scp,
            bool update_reference);

        ProblemInput input_;
        IndexInterval idx_s_interval_;
        Boundary3 boundary_;
        StationaryBounds num_stationary_max_;
        std::vector<Objective> objectives_;
        std::vector<double> a_ref_;
        double a_linearization_floor_ = 1.0e-10;
        std::optional<double> path_regularity_tol_;
        std::optional<ScpResult> result_;
    };

} // namespace copp::solver::scp
