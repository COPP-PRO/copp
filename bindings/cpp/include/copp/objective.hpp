#pragma once

#include <initializer_list>
#include <utility>
#include <vector>

#include "copp/core.hpp"

namespace copp
{

    /// Objective kinds accepted by COPP optimization solvers.
    ///
    /// COPP2-SOCP and COPP3-SOCP support all four objective types.
    enum class ObjectiveKind
    {
        Time = 0,
        Linear = 1,
        ThermalEnergy = 2,
        TotalVariationTorque = 3,
    };

    /// An objective with its own weights and coefficient data.
    ///
    /// This class only stores weights and coefficient vectors. Validation is
    /// performed when a solver `Problem` is constructed, because the expected
    /// vector lengths depend on robot dimension and the chosen station interval.
    class Objective
    {
    public:
        /// Select the traversal time objective.
        ///
        /// @param weight Finite nonnegative weight.
        static Objective Time(double weight = 1.0)
        {
            return Objective(ObjectiveKind::Time, weight, {}, {}, {});
        }

        /// Set a linear objective. The coefficient vectors are copied.
        ///
        /// @param weight Finite nonnegative weight.
        /// @param alpha One finite coefficient per station for squared parameter speed `a`.
        /// @param beta Finite coefficients for parameter acceleration `b`, one per interval
        /// for COPP2 and one per station for COPP3.
        static Objective Linear(
            double weight,
            Span<const double> alpha,
            Span<const double> beta)
        {
            return Objective(
                ObjectiveKind::Linear,
                weight,
                copy_span(alpha),
                copy_span(beta),
                {});
        }

        static Objective Linear(
            double weight,
            std::initializer_list<double> alpha,
            std::initializer_list<double> beta)
        {
            return Linear(weight, Span<const double>(alpha.begin(), alpha.size()),
                          Span<const double>(beta.begin(), beta.size()));
        }

        /// Set the thermal energy objective.
        ///
        /// @param weight Finite nonnegative weight.
        /// @param normalize One finite nonnegative normalization factor per torque component.
        /// The objective stores a copy of the vector.
        static Objective ThermalEnergy(double weight, Span<const double> normalize)
        {
            return Objective(
                ObjectiveKind::ThermalEnergy,
                weight,
                {},
                {},
                copy_span(normalize));
        }

        static Objective ThermalEnergy(double weight, std::initializer_list<double> normalize)
        {
            return ThermalEnergy(
                weight,
                Span<const double>(normalize.begin(), normalize.size()));
        }

        /// Set the total variation of torque objective.
        ///
        /// Supported by COPP2-SOCP and COPP3-SOCP.
        ///
        /// @param weight Finite nonnegative weight.
        /// @param normalize One finite nonnegative normalization factor per torque component.
        /// The objective stores a copy of the vector.
        static Objective TotalVariationTorque(double weight, Span<const double> normalize)
        {
            return Objective(
                ObjectiveKind::TotalVariationTorque,
                weight,
                {},
                {},
                copy_span(normalize));
        }

        static Objective TotalVariationTorque(double weight, std::initializer_list<double> normalize)
        {
            return TotalVariationTorque(
                weight,
                Span<const double>(normalize.begin(), normalize.size()));
        }

        ObjectiveKind kind() const noexcept { return kind_; }
        double weight() const noexcept { return weight_; }

        Span<const double> alpha() const noexcept
        {
            return Span<const double>(alpha_.data(), alpha_.size());
        }

        Span<const double> beta() const noexcept
        {
            return Span<const double>(beta_.data(), beta_.size());
        }

        Span<const double> normalize() const noexcept
        {
            return Span<const double>(normalize_.data(), normalize_.size());
        }

    private:
        Objective(
            ObjectiveKind kind,
            double weight,
            std::vector<double> alpha,
            std::vector<double> beta,
            std::vector<double> normalize)
            : kind_(kind),
              weight_(weight),
              alpha_(std::move(alpha)),
              beta_(std::move(beta)),
              normalize_(std::move(normalize)) {}

        static std::vector<double> copy_span(Span<const double> values)
        {
            if (values.empty())
            {
                return {};
            }
            detail::check_span_non_null(values.data(), values.size());
            return std::vector<double>(values.data(), values.data() + values.size());
        }

        ObjectiveKind kind_ = ObjectiveKind::Time;
        double weight_ = 1.0;
        std::vector<double> alpha_;
        std::vector<double> beta_;
        std::vector<double> normalize_;
    };

    /// Functions for constructing objectives.
    ///
    /// Example:
    /// ```cpp
    /// auto objectives = std::vector<copp::Objective>{
    ///     copp::objective::Time(1.0),
    ///     copp::objective::ThermalEnergy(0.1, {1.0, 1.0}),
    /// };
    /// ```
    namespace objective
    {
        inline Objective Time(double weight = 1.0)
        {
            return Objective::Time(weight);
        }

        inline Objective Linear(
            double weight,
            Span<const double> alpha,
            Span<const double> beta)
        {
            return Objective::Linear(weight, alpha, beta);
        }

        inline Objective Linear(
            double weight,
            std::initializer_list<double> alpha,
            std::initializer_list<double> beta)
        {
            return Objective::Linear(weight, alpha, beta);
        }

        inline Objective ThermalEnergy(double weight, Span<const double> normalize)
        {
            return Objective::ThermalEnergy(weight, normalize);
        }

        inline Objective ThermalEnergy(double weight, std::initializer_list<double> normalize)
        {
            return Objective::ThermalEnergy(weight, normalize);
        }

        inline Objective TotalVariationTorque(double weight, Span<const double> normalize)
        {
            return Objective::TotalVariationTorque(weight, normalize);
        }

        inline Objective TotalVariationTorque(
            double weight,
            std::initializer_list<double> normalize)
        {
            return Objective::TotalVariationTorque(weight, normalize);
        }
    } // namespace objective

} // namespace copp
