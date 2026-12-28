#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "copp/core.hpp"
#include "copp/interpolation.hpp"
#include "copp/path.hpp"

namespace copp
{

    class Bound;
    class Constraints;
    class LimitSet;
    class PathInstance;
    class ProblemInput;
    class Robot;
    class Space;
    class TorqueCoefficients;

    namespace detail
    {
        /// Shared state of a function bound: the user function and the lock
        /// that serializes calls into it. Defined by the implementation.
        struct BoundFunctionState;

        /// Private access to the function of a `Bound`, for the implementation.
        struct BoundAccess;

        /// Private access to the parts of a `Space`, for the implementation.
        struct SpaceAccess;

        /// Shares of the private bridge handles a `ProblemInput` refers to.
        ///
        /// All three are null when an object the input refers to was
        /// moved-from or no longer exists. Otherwise `instance` and `torque`
        /// always name a handle: an empty one where the input has no path
        /// instance or no torque coefficients.
        struct ProblemInputShares
        {
            std::shared_ptr<const void> rows;
            std::shared_ptr<const void> instance;
            std::shared_ptr<const void> torque;
        };

        /// Share the private bridge handles a `ProblemInput` refers to.
        ///
        /// This is an implementation hook for solver facade translation units.
        /// Public users pass a path instance and constraints to solver problem
        /// constructors instead of calling this function.
        ProblemInputShares lock_problem_input(const ProblemInput &input) noexcept;
    } // namespace detail

    /// Inverse dynamics of a robot: the joint torques needed for a motion.
    ///
    /// The callback evaluates
    /// @f$\boldsymbol{\tau} = \boldsymbol{M}(\boldsymbol{q}) \ddot{\boldsymbol{q}}
    /// + \boldsymbol{C}(\boldsymbol{q}, \dot{\boldsymbol{q}}) \dot{\boldsymbol{q}}
    /// + \boldsymbol{g}(\boldsymbol{q})
    /// + \boldsymbol{f}(\boldsymbol{q}, \operatorname{sgn}(\dot{\boldsymbol{q}}))@f$
    /// for one robot state and must overwrite every entry of `tau`.
    /// @f$\boldsymbol{C}(\boldsymbol{q}, \dot{\boldsymbol{q}})@f$ must satisfy
    /// @f$\boldsymbol{C}(\boldsymbol{q}, \lambda \dot{\boldsymbol{q}}) = \lambda \boldsymbol{C}(\boldsymbol{q}, \dot{\boldsymbol{q}})@f$,
    /// and the sign function must map zero and near-zero velocities to `0`,
    /// for example `abs(dq[i]) <= 1e-16`.
    ///
    /// The friction @f$\boldsymbol{f}@f$ may only be Coulomb friction, or no
    /// friction (@f$\boldsymbol{f} = \boldsymbol{0}@f$). Coulomb friction may
    /// depend on the joint positions and on the direction of each joint
    /// velocity, but not on the size of the velocity, and it is zero for a joint
    /// whose velocity is zero. It may be asymmetric: for example @f$f_i@f$ is
    /// @f$f_i^{+}(\boldsymbol{q})@f$, @f$-f_i^{-}(\boldsymbol{q})@f$, or
    /// @f$0@f$ when @f$\dot{q}_i > 0@f$, @f$\dot{q}_i < 0@f$, or
    /// @f$\dot{q}_i = 0@f$, respectively, where the magnitudes @f$f_i^{+}@f$
    /// and @f$f_i^{-}@f$ of the two directions may differ. Viscous friction,
    /// such as @f$\boldsymbol{D} \dot{\boldsymbol{q}}@f$, and any other friction
    /// that changes with the size of the velocity are not supported: the library
    /// does not detect them, and torque limits and torque objectives then use
    /// wrong torques.
    ///
    /// The callback may run when generating torque constraints, calling
    /// `PathInstance::torque_coefficients` or constructing or solving a COPP problem
    /// with a path instance and a torque objective. Inputs are valid only during the call.
    /// Throw `copp::Error` or another `std::exception` to report a failure: the
    /// operation that called the dynamics then throws `copp::Error` with the
    /// message of the original exception.
    ///
    /// @param q Joint positions, `dim` entries.
    /// @param dq Joint velocities, `dim` entries.
    /// @param ddq Joint accelerations, `dim` entries.
    /// @param tau Output joint torques or forces, `dim` entries.
    ///
    /// @code
    /// copp::InverseDynamics dynamics = [](auto q, auto dq, auto ddq, auto tau) {
    ///     for (std::size_t i = 0; i < tau.size(); ++i) {
    ///         // Coulomb friction: 0.12 forward, 0.08 backward, zero at rest.
    ///         const double friction = dq[i] > 1e-16 ? 0.12 : (dq[i] < -1e-16 ? -0.08 : 0.0);
    ///         tau[i] = ddq[i] + friction + std::sin(q[i]);
    ///     }
    /// };
    /// @endcode
    using InverseDynamics = std::function<void(
        Span<const double> q,
        Span<const double> dq,
        Span<const double> ddq,
        Span<double> tau)>;

    /// Alias matching callback terminology across language bindings.
    using InverseDynamicsCallback = InverseDynamics;

    /// Dynamics with a unit point mass for each coordinate.
    ///
    /// Torque equals acceleration, @f$\boldsymbol{\tau} = \ddot{\boldsymbol{q}}@f$.
    ///
    /// Use `Robot::with_dynamics` to attach this model for torque limits or objectives.
    ///
    /// @code
    /// copp::Robot robot = copp::Robot(2).with_dynamics(copp::PointMass(2));
    /// @endcode
    class PointMass
    {
    public:
        /// Point masses for `dim` coordinates.
        explicit PointMass(std::size_t dim) noexcept : dim_(dim) {}

        /// Number of coordinates.
        std::size_t dim() const noexcept { return dim_; }

    private:
        std::size_t dim_;
    };

    /// Evaluate the bound on each component at path parameter `s`.
    ///
    /// Write the bound @f$b_i(s)@f$ of component @f$i@f$ to `out[i]`.
    ///
    /// `out` has one entry per component and holds `NaN` on entry; an entry
    /// left unwritten is an error. Throw `copp::Error` or another
    /// `std::exception` to report a failure: the operation that evaluated the
    /// bound then throws `copp::Error` with the message of the original
    /// exception.
    using BoundFunction = std::function<void(double s, Span<double> out)>;

    /// Handle of a space of a robot.
    ///
    /// Every robot has the configuration space, returned by `Robot::config()`:
    /// the coordinates the robot drives, such as joints or machine axes, along
    /// which the path is planned. Limits name the space they bound, and a path
    /// is given in a space.
    ///
    /// A handle is a small copyable value. It is valid only with the robot that
    /// created it; using it with another robot is an error. A
    /// default-constructed handle names no space: an operation given one throws
    /// `copp::Error`.
    class Space
    {
    public:
        /// A handle that names no space. Get a handle of a space from its
        /// robot, for example with `Robot::config()`.
        constexpr Space() noexcept = default;

        /// Whether two handles name the same space of the same robot.
        friend constexpr bool operator==(Space lhs, Space rhs) noexcept
        {
            return lhs.robot_ == rhs.robot_ && lhs.index_ == rhs.index_ &&
                   lhs.components_ == rhs.components_;
        }

        /// Whether two handles name different spaces.
        friend constexpr bool operator!=(Space lhs, Space rhs) noexcept { return !(lhs == rhs); }

    private:
        constexpr Space(std::uint64_t robot, std::size_t index, std::size_t components) noexcept
            : robot_(robot), index_(index), components_(components) {}

        std::uint64_t robot_ = 0;
        std::size_t index_ = 0;
        std::size_t components_ = 0;

        friend struct detail::SpaceAccess;
    };

    /// Values of one bound, for every component and every station.
    ///
    /// A bound gives the value @f$b_i(s)@f$ for component @f$i@f$ at the path
    /// parameter @f$s@f$. Upper values must be positive and lower values
    /// negative. An infinite value means no limit. The same bound can be used for multiple paths.
    ///
    /// | Kind | Factory | Value |
    /// |---|---|---|
    /// | `Kind::constant` | `Bound::constant(b)` | @f$b_i(s) = b@f$ |
    /// | `Kind::per_component` | `Bound::per_component(values)` | @f$b_i(s) = b_i@f$, one value per component |
    /// | `Kind::per_station` | `Bound::per_station(values)` | one value per component and per station of a path instance |
    /// | `Kind::piecewise` | `Bound::piecewise(breaks, values)` | constant on each segment of @f$s@f$, the same for every component |
    /// | `Kind::function` | `Bound::function(f)` | @f$b_i(s)@f$ written by `f(s, out)` |
    ///
    /// Plain values convert into a bound: a `double` into a constant bound, a
    /// `std::vector<double>` into a per-component bound, and a `copp::Matrix`
    /// into a per-station bound, so `copp::KinematicLimits{}.with_component_velocity(1.0, -1.0)`
    /// works. A brace list does not convert: write
    /// `std::vector<double>{1.0, 2.0}` or `copp::Bound::per_component({1.0, 2.0})`.
    ///
    /// A bound is checked when the limit that holds it is added to a
    /// `LimitSet`; the factories never throw for bad values. Copies of a
    /// function bound share the function and the lock that serializes calls
    /// into it; state that the function captures by reference must stay valid
    /// while a limit set holds the bound.
    class COPP_API Bound
    {
    public:
        /// Kind of a bound.
        enum class Kind
        {
            /// The same value for every component and every `s`.
            constant,
            /// One value per component, the same for every `s`.
            per_component,
            /// One value per component and per station of a path instance.
            per_station,
            /// A piecewise-constant function of `s`, the same for every
            /// component.
            piecewise,
            /// Any function of `s`.
            function,
        };

        /// A constant bound; same as `Bound::constant(value)`.
        Bound(double value) noexcept : value_(value) {}

        /// A per-component bound; same as `Bound::per_component(values)`.
        Bound(std::vector<double> values) noexcept
            : kind_(Kind::per_component), values_(std::move(values)) {}

        /// A per-station bound; same as `Bound::per_station(values)`.
        Bound(Matrix values) noexcept
            : kind_(Kind::per_station), station_values_(std::move(values)) {}

        /// The same value for every component and every `s`.
        ///
        /// The bound is @f$b_i(s) = b@f$.
        static Bound constant(double value) noexcept { return Bound(value); }

        /// One value per component, the same for every `s`.
        ///
        /// The bound is @f$b_i(s) = b_i@f$.
        static Bound per_component(std::vector<double> values) noexcept
        {
            return Bound(std::move(values));
        }

        /// One value per component and per station of a path instance.
        ///
        /// `values` is a @f$k \times n@f$ matrix, with @f$k@f$ the number of
        /// components and @f$n@f$ the number of stations. Column @f$j@f$ holds
        /// the values at station @f$j@f$ of the instance, counted from 0. A
        /// bound with one component takes a @f$1 \times n@f$ matrix.
        ///
        /// Such a limit fits only path instances with @f$n@f$ stations and is
        /// an error on any other. To limit a part of a longer path, use a path
        /// instance on just these stations, see `Constraints::add_limits`.
        static Bound per_station(Matrix values) noexcept { return Bound(std::move(values)); }

        /// A bound that is constant on each segment of the path parameter.
        ///
        /// With breaks @f$s_0 < s_1 < \dots < s_m@f$ and values
        /// @f$v_0, \dots, v_{m-1}@f$, the bound is @f$v_j@f$ for
        /// @f$s_j \le s \le s_{j+1}@f$, the same for every component. At an
        /// interior break @f$s_j@f$ both neighboring values hold, so the
        /// stricter one applies: the smaller for an upper bound and the larger
        /// for a lower bound. A station outside @f$[s_0, s_m]@f$ is an error.
        /// An infinite value leaves its segment unbounded.
        ///
        /// Adding the limit fails when there are fewer than two breaks, the
        /// breaks are not finite or not strictly increasing, the number of
        /// values is not one less than the number of breaks, or a value is
        /// `NaN`.
        ///
        /// @param breaks The `m + 1` breaks @f$s_0 < \dots < s_m@f$.
        /// @param values The `m` values @f$v_0, \dots, v_{m-1}@f$, one per segment.
        static Bound piecewise(std::vector<double> breaks, std::vector<double> values) noexcept
        {
            Bound bound(std::move(values));
            bound.kind_ = Kind::piecewise;
            bound.breaks_ = std::move(breaks);
            return bound;
        }

        /// Any function of `s`; see `BoundFunction`.
        ///
        /// @throws copp::Error if `function` is empty.
        static Bound function(BoundFunction function);

        /// Kind of the bound.
        Kind kind() const noexcept { return kind_; }

        /// Value of a constant bound; `0` for other kinds.
        double value() const noexcept { return kind_ == Kind::constant ? value_ : 0.0; }

        /// Values of a per-component or piecewise bound; empty for other kinds.
        const std::vector<double> &values() const noexcept { return values_; }

        /// Values of a per-station bound, one column per station; empty for
        /// other kinds.
        const Matrix &station_values() const noexcept { return station_values_; }

        /// Breaks of a piecewise bound; empty for other kinds.
        const std::vector<double> &breaks() const noexcept { return breaks_; }

    private:
        Kind kind_ = Kind::constant;
        double value_ = 0.0;
        std::vector<double> values_;
        Matrix station_values_;
        std::vector<double> breaks_;
        std::shared_ptr<detail::BoundFunctionState> function_;

        friend struct detail::BoundAccess;
    };

    /// Upper and lower values of a two-sided bound.
    ///
    /// It bounds a value @f$c@f$ from both sides,
    /// @f$c^{\min} \le c \le c^{\max}@f$, with @f$c^{\max}@f$ from `max` and
    /// @f$c^{\min}@f$ from `min`. The two need not be symmetric.
    ///
    /// @code
    /// copp::SignedBound velocity{std::vector<double>{1.0, 2.0}, -1.0};
    /// auto torque = copp::SignedBound::symmetric(10.0);
    /// @endcode
    struct SignedBound
    {
        /// Upper value; must be positive.
        Bound max;

        /// Lower value; must be negative.
        Bound min;

        /// Symmetric bounds with a positive constant `limit`.
        ///
        /// The interval is @f$[-\mathrm{limit}, \mathrm{limit}]@f$.
        static SignedBound symmetric(double limit) noexcept
        {
            return SignedBound{Bound(limit), Bound(-limit)};
        }
    };

    /// Kinematic limits on a space of a robot: bounds on the velocity,
    /// acceleration, and jerk of each of its coordinates.
    ///
    /// Kinematic means velocity, acceleration, and jerk, as opposed to forces
    /// and torques, which `TorqueLimits` bound. Pass the limits to
    /// `LimitSet::add_kinematic`, together with the space they bound.
    ///
    /// In the configuration space the velocity is
    /// @f$\boldsymbol{r} = \dot{\boldsymbol{q}} = \boldsymbol{q}' \dot{s}@f$,
    /// and the fields bound each joint or axis:
    ///
    /// | Field | Definition | Bound |
    /// |---|---|---|
    /// | `component_velocity` | @f$r_i@f$, component @f$i@f$ of @f$\boldsymbol{r}@f$ | @f$v_i^{\min} \le r_i \le v_i^{\max}@f$ |
    /// | `component_acceleration` | @f$\dot r_i@f$ | @f$a_i^{\min} \le \dot r_i \le a_i^{\max}@f$ |
    /// | `component_jerk` | @f$\ddot r_i@f$ | @f$j_i^{\min} \le \ddot r_i \le j_i^{\max}@f$ |
    ///
    /// Each bound is a constant, one value per component, one value per
    /// component and station, a piecewise table in @f$s@f$, or a function of
    /// @f$s@f$; see `Bound`.
    ///
    /// Every field is optional; the builder methods set them. The jerk field
    /// needs third derivatives of the path.
    ///
    /// @code
    /// auto limits = copp::KinematicLimits{}
    ///                   .with_component_velocity(1.0, -1.0)
    ///                   .with_component_acceleration(std::vector<double>{2.0, 3.0}, -2.0);
    /// limit_set.add_kinematic(robot.config(), limits);
    /// @endcode
    struct KinematicLimits
    {
        /// Upper and lower bounds on velocity components.
        ///
        /// The bounds satisfy @f$v_i^{\min} \le r_i \le v_i^{\max}@f$.
        std::optional<SignedBound> component_velocity;

        /// Upper and lower bounds on acceleration components.
        ///
        /// The bounds satisfy @f$a_i^{\min} \le \dot r_i \le a_i^{\max}@f$.
        std::optional<SignedBound> component_acceleration;

        /// Upper and lower bounds on jerk components.
        ///
        /// The bounds satisfy @f$j_i^{\min} \le \ddot r_i \le j_i^{\max}@f$. Third derivatives of the path are required.
        std::optional<SignedBound> component_jerk;

        /// Set the upper and lower bounds on velocity components.
        ///
        /// In `component_velocity`, `max` specifies @f$v_i^{\max}@f$ and `min` specifies @f$v_i^{\min}@f$.
        KinematicLimits &with_component_velocity(Bound max, Bound min) &
        {
            component_velocity = SignedBound{std::move(max), std::move(min)};
            return *this;
        }

        /// Set `component_velocity` on a temporary and return it.
        KinematicLimits with_component_velocity(Bound max, Bound min) &&
        {
            with_component_velocity(std::move(max), std::move(min));
            return std::move(*this);
        }

        /// Set the upper and lower bounds on acceleration components.
        ///
        /// In `component_acceleration`, `max` specifies @f$a_i^{\max}@f$ and `min` specifies @f$a_i^{\min}@f$.
        KinematicLimits &with_component_acceleration(Bound max, Bound min) &
        {
            component_acceleration = SignedBound{std::move(max), std::move(min)};
            return *this;
        }

        /// Set `component_acceleration` on a temporary and return it.
        KinematicLimits with_component_acceleration(Bound max, Bound min) &&
        {
            with_component_acceleration(std::move(max), std::move(min));
            return std::move(*this);
        }

        /// Set the upper and lower bounds on jerk components.
        ///
        /// In `component_jerk`, `max` specifies @f$j_i^{\max}@f$ and `min` specifies @f$j_i^{\min}@f$.
        KinematicLimits &with_component_jerk(Bound max, Bound min) &
        {
            component_jerk = SignedBound{std::move(max), std::move(min)};
            return *this;
        }

        /// Set `component_jerk` on a temporary and return it.
        KinematicLimits with_component_jerk(Bound max, Bound min) &&
        {
            with_component_jerk(std::move(max), std::move(min));
            return std::move(*this);
        }
    };

    /// Torque limits on the joints of a robot.
    ///
    /// The torque bound gives
    /// @f$\tau_i^{\min} \le \tau_i \le \tau_i^{\max}@f$ for each joint @f$i@f$,
    /// with one value per joint. The torque comes from the dynamics of the
    /// robot, so the robot needs dynamics when the limits become constraint
    /// rows; attach `PointMass` for
    /// @f$\boldsymbol{\tau} = \ddot{\boldsymbol{q}}@f$. Pass the limits to
    /// `LimitSet::add_dynamic`.
    struct TorqueLimits
    {
        /// Upper and lower bounds on joint torques.
        ///
        /// The bounds satisfy @f$\tau_i^{\min} \le \tau_i \le \tau_i^{\max}@f$.
        std::optional<SignedBound> torque;

        /// Set the upper and lower bounds on joint torques.
        ///
        /// In `torque`, `max` specifies @f$\tau_i^{\max}@f$ and `min` specifies @f$\tau_i^{\min}@f$.
        TorqueLimits &with_torque(Bound max, Bound min) &
        {
            torque = SignedBound{std::move(max), std::move(min)};
            return *this;
        }

        /// Set `torque` on a temporary and return it.
        TorqueLimits with_torque(Bound max, Bound min) &&
        {
            with_torque(std::move(max), std::move(min));
            return std::move(*this);
        }
    };

    /// Limits in physical terms: how fast a machine, a tool, or a process may
    /// move.
    ///
    /// A set holds any number of limits. `add_kinematic` bounds the motion in
    /// one space of the robot, and `add_dynamic` bounds the torque. Limits may
    /// overlap: each one gives its own constraint rows, so the stricter limit
    /// holds.
    ///
    /// Bound at least the velocity and the acceleration of every joint.
    /// Without acceleration or torque limits, the speed jumps between
    /// neighboring stations, for example from rest to full speed. When no
    /// limit bounds the motion at some station, the solver throws
    /// `copp::Error`.
    ///
    /// A set belongs to one robot, but it knows no path and no station, so it
    /// serves any number of paths of this robot. It becomes constraint rows on
    /// the stations of a `PathInstance` in one of two ways:
    ///
    /// - `PathInstance::generate_constraints` creates the `Constraints` of one
    ///   path;
    /// - `Constraints::add_limits` adds rows to existing constraints, for new
    ///   stations after the last one or for stations that are there already.
    ///
    /// The values of a limit may be any kind of `Bound`: a constant, one value
    /// per component, a piecewise-constant function of @f$s@f$, any function
    /// of @f$s@f$, or a matrix with one column per station. A matrix fits only
    /// a path instance with as many stations as it has columns.
    ///
    /// Mistakes are reported as early as they can be known:
    ///
    /// - When a limit is added: a space of another robot, a wrong number of
    ///   values, an upper value that is not positive, a lower value that is
    ///   not negative, or `NaN`.
    /// - When the set becomes constraint rows: a piecewise bound that does not
    ///   cover the stations, a matrix without one column per station, or a
    ///   wrong value from a function of @f$s@f$.
    ///
    /// A set does not refer to its `Robot` object and stays valid after the
    /// robot is destroyed. A copy holds the same limits; function bounds are
    /// shared with the copy. Every method of a moved-from set throws
    /// `copp::Error`.
    ///
    /// @code
    /// copp::Robot robot(2);
    /// copp::PathInstance instance = robot.track(robot.config(), path, s);
    ///
    /// copp::LimitSet limits(robot);
    /// limits.add_kinematic(robot.config(),
    ///                      copp::KinematicLimits{}.with_component_velocity(
    ///                          std::vector<double>{1.0, 2.0},
    ///                          std::vector<double>{-1.0, -2.0}))
    ///     .add_dynamic(copp::TorqueLimits{}.with_torque(5.0, -5.0));
    /// copp::Constraints constraints = instance.generate_constraints(limits);
    /// @endcode
    class COPP_API LimitSet
    {
    public:
        /// A set without limits, for the paths of `robot`.
        ///
        /// @throws copp::Error if `robot` is moved-from.
        explicit LimitSet(const Robot &robot);

        /// Copy the limits of `other`. Function bounds are shared.
        ///
        /// @throws copp::Error if `other` is moved-from.
        LimitSet(const LimitSet &other);

        /// Replace the limits held by a copy of those of `other`.
        ///
        /// @throws copp::Error if `other` is moved-from.
        LimitSet &operator=(const LimitSet &other);

        /// Take over the set `other`, which becomes moved-from.
        LimitSet(LimitSet &&other) noexcept;

        /// Release the limits held and take over those of `other`, which
        /// becomes moved-from.
        LimitSet &operator=(LimitSet &&other) noexcept;

        /// Release the limits.
        ~LimitSet();

        /// Bound the motion in `space`.
        ///
        /// @return `*this` for chaining.
        /// @throws copp::Error if `space` belongs to another robot or names no
        /// space, a bound has the wrong number of values, an upper value is not
        /// positive, a lower value is not negative, or a value is `NaN`. The
        /// set is then unchanged.
        LimitSet &add_kinematic(Space space, const KinematicLimits &limits);

        /// Bound the torque that the dynamics of the robot give.
        ///
        /// The robot needs dynamics when the rows are generated, not yet when
        /// the limit is added; see `PointMass`.
        ///
        /// @return `*this` for chaining.
        /// @throws copp::Error if the bound does not have one value per joint,
        /// an upper value is not positive, a lower value is not negative, or a
        /// value is `NaN`. The set is then unchanged.
        LimitSet &add_dynamic(const TorqueLimits &limits);

        /// Whether the set has no limits.
        bool is_empty() const;

    private:
        struct Impl;

        std::unique_ptr<Impl> impl_;

        friend class Constraints;
        friend class PathInstance;
    };

    /// Torque coefficients on consecutive stations.
    ///
    /// At station @f$s_k@f$ the joint torque is affine in
    /// @f$a_k = \dot{s}_k^2@f$ and @f$b_k = \ddot{s}_k@f$:
    ///
    /// @f[
    /// \boldsymbol{\tau}_k = \boldsymbol{A}_k a_k + \boldsymbol{B}_k b_k + \boldsymbol{G}_k.
    /// @f]
    ///
    /// In `a()`, `b()`, and `g()`, column `j` holds @f$\boldsymbol{A}_k@f$,
    /// @f$\boldsymbol{B}_k@f$, and @f$\boldsymbol{G}_k@f$, where
    /// `k = idx_s_start() + j` is the station id.
    ///
    /// COPP problems compute the coefficients from the robot dynamics when
    /// their input has a `PathInstance`. When the input is a `Constraints`
    /// alone and an objective uses torque, pass the coefficients to
    /// `ProblemInput::with_torque_coefficients`, for example the ones
    /// `PathInstance::torque_coefficients` returns.
    ///
    /// The object is copyable. Every method of a moved-from object throws
    /// `copp::Error`.
    ///
    /// @code
    /// // Two joints on the stations 0, 1, and 2: one column per station.
    /// auto a = copp::Matrix::from_rows({{1.0, 1.0, 1.0}, {0.5, 0.5, 0.5}});
    /// auto b = copp::Matrix::from_rows({{2.0, 2.0, 2.0}, {1.0, 1.0, 1.0}});
    /// copp::Matrix g(2, 3);
    /// copp::TorqueCoefficients coefficients(0, a.view(), b.view(), g.view());
    /// @endcode
    class COPP_API TorqueCoefficients
    {
    public:
        /// Construct torque coefficients for consecutive stations.
        ///
        /// The station range is @f$[\mathtt{idx\_s\_start},\mathtt{idx\_s\_start}+\mathtt{a.cols()})@f$.
        ///
        /// The values are copied.
        ///
        /// @throws copp::Error if the three matrices differ in shape, have no
        /// rows, or hold a value that is not finite.
        TorqueCoefficients(std::size_t idx_s_start, MatrixView a, MatrixView b, MatrixView g);

        /// Copy the coefficients of `other`.
        ///
        /// @throws copp::Error if `other` is moved-from.
        TorqueCoefficients(const TorqueCoefficients &other);

        /// Replace the coefficients held by a copy of those of `other`.
        ///
        /// @throws copp::Error if `other` is moved-from.
        TorqueCoefficients &operator=(const TorqueCoefficients &other);

        /// Take over the coefficients of `other`, which becomes moved-from.
        TorqueCoefficients(TorqueCoefficients &&other) noexcept;

        /// Release the coefficients held and take over those of `other`, which
        /// becomes moved-from.
        TorqueCoefficients &operator=(TorqueCoefficients &&other) noexcept;

        /// Release the coefficients.
        ~TorqueCoefficients();

        /// Station id of the first column.
        std::size_t idx_s_start() const;

        /// Number of stations covered.
        std::size_t len() const;

        /// Whether no station is covered.
        bool is_empty() const;

        /// Number of joints, the row count of each matrix.
        std::size_t dim() const;

        /// Torque coefficients for squared parameter speed, one column per station.
        ///
        /// Column @f$k@f$ contains the coefficients @f$\boldsymbol{A}_k@f$ of @f$a_k@f$.
        Matrix a() const;

        /// Torque coefficients for parameter acceleration, one column per station.
        ///
        /// Column @f$k@f$ contains the coefficients @f$\boldsymbol{B}_k@f$ of @f$b_k@f$.
        Matrix b() const;

        /// Constant torque terms, one column per station.
        ///
        /// Column @f$k@f$ contains @f$\boldsymbol{G}_k@f$.
        Matrix g() const;

    private:
        struct Impl;

        explicit TorqueCoefficients(std::unique_ptr<Impl> impl) noexcept;

        std::unique_ptr<Impl> impl_;

        friend class PathInstance;
        friend class ProblemInput;
    };

    /// Path derivatives returned by `PathInstance::eval`.
    ///
    /// Every matrix has shape `(dim, s.size())`, one column per value of `s`,
    /// with derivatives taken with respect to the path parameter @f$s@f$.
    struct InstanceDerivatives
    {
        /// Positions `q(s)`.
        Matrix q;

        /// First derivatives `q'(s)`.
        Matrix dq;

        /// Second derivatives `q''(s)`.
        Matrix ddq;

        /// Third derivatives `q'''(s)`; absent when the path
        /// gives only second derivatives.
        std::optional<Matrix> dddq;
    };

    /// Constraint rows on a grid of stations: what the solvers read.
    ///
    /// A `Constraints` object holds stations and three families of rows, with
    /// @f$a = \dot{s}^2@f$, @f$b = \ddot{s}@f$, and
    /// @f$c = \frac{\mathrm{d}b}{\mathrm{d}s}@f$ at each station:
    ///
    /// | Family | Row |
    /// |---|---|
    /// | First-order | @f$0 \le a \le a^{\max}@f$ |
    /// | Second-order | @f$A a + B b \le M@f$ |
    /// | Third-order | @f$\sqrt{a} (A a + B b + C c + D) \le M@f$ |
    ///
    /// The rows come from limits or are written by hand:
    ///
    /// - `PathInstance::generate_constraints` creates the rows of one path
    ///   from a `LimitSet`;
    /// - `add_limits` adds the rows of a limit set, for new stations after the
    ///   last one or for stations that are there already;
    /// - `append_s`, `add_constraint_1st`, `add_constraint_2nd`, and
    ///   `add_constraint_3rd` write the stations and rows of your own model.
    ///
    /// The rows refer to neither a path instance nor a limit set. Solver
    /// problems take them through `ProblemInput`, together with their path
    /// instance or alone.
    ///
    /// The object is move-only. Every method of a moved-from object throws
    /// `copp::Error`.
    ///
    /// @code
    /// copp::Constraints constraints(3);
    /// constraints.append_s(std::vector<double>{0.0, 0.5, 1.0})
    ///            .add_constraint_1st(std::vector<double>{1.0, 1.0, 1.0}, 0);
    /// copp::solver::topp2_ra::Problem problem{constraints, copp::IndexInterval{0, 2}};
    /// @endcode
    class COPP_API Constraints
    {
    public:
        /// Create empty constraint rows with room for `capacity` stations.
        ///
        /// `capacity == 0` selects a default; the rows grow as needed either
        /// way. The first station added gets the station id 0.
        ///
        /// @throws copp::Error if the capacity cannot be allocated.
        explicit Constraints(std::size_t capacity = 0);

        /// Take over the rows of `other`, which becomes moved-from.
        Constraints(Constraints &&other) noexcept;

        /// Release the rows held and take over those of `other`, which becomes
        /// moved-from.
        Constraints &operator=(Constraints &&other) noexcept;

        /// Release the rows.
        ~Constraints();

        Constraints(const Constraints &) = delete;
        Constraints &operator=(const Constraints &) = delete;

        /// Number of stations.
        std::size_t len() const;

        /// Alias for `len()`, useful for STL-style code.
        std::size_t size() const;

        /// Number of stations the rows hold without growing.
        std::size_t capacity() const;

        /// Whether there are no stations.
        bool is_empty() const;

        /// Station id of the first station held.
        std::size_t idx_s_start() const;

        /// Station id one past the last station held: the id that the next
        /// station gets.
        std::size_t idx_s_end() const;

        /// Half-open range of the stored station IDs.
        ///
        /// The endpoints of @f$[\mathtt{first},\mathtt{second})@f$ are `idx_s_start()` and `idx_s_end()`.
        std::pair<std::size_t, std::size_t> idx_s_range() const;

        /// Path parameter values for the specified stations.
        ///
        /// The station range is @f$[\mathtt{idx\_s\_from},\mathtt{idx\_s\_to})@f$.
        std::vector<double> s_values(std::size_t idx_s_from, std::size_t idx_s_to) const;

        /// Upper bounds on squared parameter speed at the specified stations.
        ///
        /// Return the first-order bounds @f$a^{\max}@f$ for station IDs in @f$[\mathtt{idx\_s\_from},\mathtt{idx\_s\_to})@f$.
        std::vector<double> amax_values(std::size_t idx_s_from, std::size_t idx_s_to) const;

        /// Value of the station with id `idx_s`.
        double s_value(std::size_t idx_s) const;

        /// Upper bound on squared parameter speed at station `idx_s`.
        ///
        /// This is the first-order bound @f$a^{\max}@f$.
        double amax_value(std::size_t idx_s) const;

        /// Add the rows of `limits` on the stations of `instance`.
        ///
        /// The station ids of `instance` choose between two uses:
        ///
        /// - They start right after the last station: the stations are added,
        ///   with their rows. Online planning grows one `Constraints` in this
        ///   way, batch by batch, and each batch brings its own limits. Number
        ///   a batch with `PathInstance::with_idx_s_start` and `idx_s_end()`;
        ///   new constraints start at station id 0.
        /// - They name stations that exist, at the same path parameters: these
        ///   stations get more rows, and the stricter limit holds. Use a short
        ///   path instance to limit only a part of a path.
        ///
        /// A problem whose stations come from several batches takes the
        /// constraints alone, see `ProblemInput`.
        ///
        /// @code
        /// // Two batches of 50 stations, each with its own limits.
        /// copp::Constraints constraints;
        /// for (std::size_t batch = 0; batch < 2; ++batch) {
        ///     copp::Span<const double> stations(s.data() + 50 * batch, 50);
        ///     copp::PathInstance instance = robot.track(robot.config(), path, stations)
        ///                                       .with_idx_s_start(constraints.idx_s_end());
        ///     const double speed = batch == 0 ? 1.0 : 0.5;
        ///     copp::LimitSet limits(robot);
        ///     limits.add_kinematic(robot.config(),
        ///                          copp::KinematicLimits{}
        ///                              .with_component_velocity(speed, -speed)
        ///                              .with_component_acceleration(2.0, -2.0));
        ///     constraints.add_limits(limits, instance);
        /// }
        ///
        /// // A further limit on the stations 60 to 69 only.
        /// copp::PathInstance part =
        ///     robot.track(robot.config(), path, copp::Span<const double>(s.data() + 60, 10))
        ///         .with_idx_s_start(60);
        /// copp::LimitSet slow(robot);
        /// slow.add_kinematic(robot.config(),
        ///                    copp::KinematicLimits{}.with_component_velocity(0.2, -0.2));
        /// constraints.add_limits(slow, part);
        ///
        /// // Drop the first 30 stations. The others keep their ids.
        /// constraints.pop_front_n(30);
        /// @endcode
        ///
        /// @return `*this` for chaining.
        /// @throws copp::Error if the station ids of `instance` do neither, a
        /// path parameter of an existing station differs, the parameters of new
        /// stations do not increase from the last one, `limits` belongs to
        /// another robot, a piecewise bound does not cover the stations, a
        /// per-station bound does not have one column per station of
        /// `instance`, a bound function gives `NaN` or a value with the wrong
        /// sign, a jerk limit meets a path without third derivatives, a torque
        /// limit meets a robot without dynamics, or the dynamics fail. The
        /// constraints are then unchanged.
        Constraints &add_limits(const LimitSet &limits, const PathInstance &instance);

        /// Append strictly increasing stations.
        ///
        /// The first new value must be greater than the last station held. The
        /// new stations get the next station ids and no rows; their first-order
        /// bound starts at @f$a^{\max} = +\infty@f$.
        ///
        /// @param s New station values in strictly increasing order.
        /// @return `*this` for chaining.
        /// @throws copp::Error if a value is not finite or the order is wrong.
        Constraints &append_s(Span<const double> s);

        /// Remove every station and row.
        ///
        /// If `keep_idx_s` is true, later stations continue the station ids;
        /// otherwise the ids restart at zero.
        Constraints &clear(bool keep_idx_s = false);

        /// Remove `n_cols` stations from the front.
        Constraints &pop_front_n(std::size_t n_cols);

        /// Remove `n_cols` stations from the back.
        Constraints &pop_back_n(std::size_t n_cols);

        /// Remove front stations until the first station held has id `idx_s_cut`.
        Constraints &pop_front_until(std::size_t idx_s_cut);

        /// Remove the back stations with an id of `idx_s_cut` or more: the
        /// stations held then end before `idx_s_cut`.
        Constraints &pop_back_until(std::size_t idx_s_cut);

        /// Add or tighten the upper bounds on squared parameter speed from a vector.
        ///
        /// The first-order constraint is @f$a_k \le a_k^{\max}@f$.
        ///
        /// `amax[j]` bounds the station with id `idx_s + j`; each stored bound
        /// becomes the minimum of the old and the new value.
        ///
        /// @param amax Upper bounds on @f$a = \dot{s}^2@f$, one per station.
        /// @param idx_s Station id of `amax[0]`.
        Constraints &add_constraint_1st(Span<const double> amax, std::size_t idx_s);

        /// Add or tighten first-order bounds from an `R x N` matrix.
        ///
        /// Each column is reduced to its minimum before it tightens the bound
        /// of its station.
        Constraints &add_constraint_1st(MatrixView amax, std::size_t idx_s);

        /// Append second-order rows.
        ///
        /// For every station column, each row reads
        /// @f$A a + B b \le M@f$ with @f$a = \dot{s}^2@f$ and
        /// @f$b = \ddot{s}@f$. If `is_negative` is true, the row is stored
        /// with its sign flipped; this is how lower bounds are represented.
        ///
        /// @param acc_a Coefficients @f$A@f$ of @f$a@f$.
        /// @param acc_b Coefficients @f$B@f$ of @f$b@f$.
        /// @param acc_max Right-hand sides @f$M@f$.
        /// @param idx_s Station id of the first column.
        /// @param is_negative Whether to store the sign-flipped lower-bound row.
        Constraints &add_constraint_2nd(
            MatrixView acc_a,
            MatrixView acc_b,
            MatrixView acc_max,
            std::size_t idx_s,
            bool is_negative = false);

        /// Append third-order rows.
        ///
        /// For every station column, each row reads
        /// @f$\sqrt{a} (A a + B b + C c + D) \le M@f$ with
        /// @f$c = \frac{\mathrm{d}b}{\mathrm{d}s}@f$.
        ///
        /// @param jerk_a Coefficients @f$A@f$ of @f$a@f$.
        /// @param jerk_b Coefficients @f$B@f$ of @f$b@f$.
        /// @param jerk_c Coefficients @f$C@f$ of @f$c@f$.
        /// @param jerk_d Constant terms @f$D@f$.
        /// @param jerk_max Right-hand sides @f$M@f$.
        /// @param idx_s Station id of the first column.
        /// @param is_negative Whether to store the sign-flipped lower-bound row.
        Constraints &add_constraint_3rd(
            MatrixView jerk_a,
            MatrixView jerk_b,
            MatrixView jerk_c,
            MatrixView jerk_d,
            MatrixView jerk_max,
            std::size_t idx_s,
            bool is_negative = false);

        /// Maximum TOPP2 constraint violation of a node profile.
        ///
        /// `a` holds @f$a = \dot{s}^2@f$ on consecutive stations starting at
        /// `idx_s_start`. The second-order check covers both ends of each interval.
        ///
        /// @param a Node profile to check.
        /// @param idx_s_start Station id of `a[0]`.
        /// @return `std::array<double, 2>{exceed_1st, exceed_2nd}`, each `<= 0` when feasible and
        /// positive (the violation) when violated. The first-order term covers
        /// @f$0 \le a_k \le a_k^{\max}@f$. Both entries are `NaN` when the
        /// stations are not held or `b` cannot be reconstructed from `a`.
        /// A solver meets active limits only within its tolerance, so compare
        /// the entries of a solved profile with a small positive tolerance
        /// rather than with `0`.
        std::array<double, 2> exceed_topp2(Span<const double> a, std::size_t idx_s_start = 0) const;

        /// Maximum TOPP3 constraint violation of a node profile `(a, b)`.
        ///
        /// The third-order check covers both ends of each interval except the stationary intervals at either end.
        /// Check the final profile after any adjustments such as `Profile3rd::force_positive_a`.
        ///
        /// @param a Node profile @f$a = \dot{s}^2@f$.
        /// @param b Node profile @f$b = \ddot{s}@f$, same length as `a`.
        /// @param num_stationary_start Stationary intervals at the start.
        /// @param num_stationary_end Stationary intervals at the end.
        /// @param idx_s_start Station id of `a[0]`.
        /// @return `std::array<double, 3>{exceed_1st, exceed_2nd, exceed_3rd}`, each `<= 0` when
        /// feasible and positive when violated. All entries are `NaN` when the
        /// stations are not held, `a` and `b` differ in length, fewer than two
        /// stations are given, or `a` or `b` holds a non-finite value.
        /// A solver meets active limits only within its tolerance, so compare
        /// the entries of a solved profile with a small positive tolerance
        /// rather than with `0`.
        std::array<double, 3> exceed_topp3(
            Span<const double> a,
            Span<const double> b,
            std::size_t num_stationary_start,
            std::size_t num_stationary_end,
            std::size_t idx_s_start = 0) const;

        /// `exceed_topp3` for an owned third-order profile.
        std::array<double, 3> exceed_topp3(const Profile3rd &profile, std::size_t idx_s_start = 0) const;

    private:
        struct Impl;

        explicit Constraints(std::unique_ptr<Impl> impl) noexcept;

        std::unique_ptr<Impl> impl_;

        friend class PathInstance;
        friend class ProblemInput;
    };

    /// A path of a robot on a grid of stations.
    ///
    /// `Robot::track` associates a path with a robot and stations at path parameters @f$s@f$.
    /// Use `eval` to request path data.
    ///
    /// Pass a `LimitSet` to `generate_constraints` to obtain path constraints.
    /// Use `Constraints::add_limits` for additional limits. A path instance can be used with multiple limit sets.
    ///
    /// Give a solver problem the instance and its rows as a pair, as in
    /// `Problem problem{copp::ProblemInput{instance, constraints}, ...}`; see `ProblemInput`. The
    /// problem checks that the path is regular enough to be time-parameterized,
    /// and takes the torque coefficients of COPP objectives from the instance.
    ///
    /// The instance shares the robot model and the path: it stays valid after
    /// the `Robot` and `Path` objects are destroyed. The stations of an
    /// instance never change. For online planning, create one instance per
    /// batch of stations, and number them with `with_idx_s_start`.
    ///
    /// The object is move-only. Every method of a moved-from instance throws
    /// `copp::Error`.
    class COPP_API PathInstance
    {
    public:
        /// Take over the instance `other`, which becomes moved-from.
        PathInstance(PathInstance &&other) noexcept;

        /// Release the instance held and take over `other`, which becomes
        /// moved-from.
        PathInstance &operator=(PathInstance &&other) noexcept;

        /// Release the instance, its share of the robot model, and its share of
        /// the path.
        ~PathInstance();

        PathInstance(const PathInstance &) = delete;
        PathInstance &operator=(const PathInstance &) = delete;

        /// Number the stations from `idx_s_start` on, instead of from 0.
        ///
        /// Station ids say where the path lies within a longer one, whose
        /// `Constraints` grow batch by batch: `Constraints::add_limits` puts
        /// the rows at these ids. For the batch after the last one, pass
        /// `Constraints::idx_s_end()`.
        ///
        /// The instance moves into the call and comes back with the new ids;
        /// nothing is copied. Call it on the result of `Robot::track`, or on
        /// `std::move(instance)`. This instance is moved-from afterwards, also
        /// when the call throws.
        ///
        /// @throws copp::Error if the station ids exceed the range of
        /// `std::size_t`.
        PathInstance with_idx_s_start(std::size_t idx_s_start) &&;

        /// Set the tolerance of the path regularity check that solver problems
        /// run.
        ///
        /// Use a finite nonnegative tolerance (default `0.2`), or `+infinity` to skip the check.
        ///
        /// The instance moves into the call and comes back with the new
        /// tolerance, as in `with_idx_s_start`.
        ///
        /// @throws copp::Error if `tol` is negative or `NaN`.
        PathInstance with_path_regularity_tol(double tol) &&;

        /// Number of coordinates of the robot.
        std::size_t dim() const;

        /// The space the path is given in.
        Space source() const;

        /// The path parameters of the stations, in increasing order.
        std::vector<double> s() const;

        /// Number of stations, at least one.
        std::size_t len() const;

        /// Alias for `len()`, useful for STL-style code.
        std::size_t size() const;

        /// Station id of the first station: 0, unless `with_idx_s_start` set
        /// another one.
        std::size_t idx_s_start() const;

        /// Tolerance of the path regularity check that solver problems run.
        double path_regularity_tol() const;

        /// Compute torque coefficients from the robot dynamics for the specified stations.
        ///
        /// The station range is @f$[\mathtt{idx\_s\_start},\mathtt{idx\_s\_start}+\mathtt{len})@f$.
        ///
        /// A solver problem given the instance takes them by itself. Call this
        /// when a COPP problem is built from `Constraints` alone and an
        /// objective uses torque; pass the result to
        /// `ProblemInput::with_torque_coefficients`. Coefficients that a torque
        /// limit computed are copied from the instance; the others are computed
        /// from the robot dynamics.
        ///
        /// @throws copp::Error if the robot has no dynamics, a station is not in
        /// the instance, or the dynamics fail at a station.
        TorqueCoefficients torque_coefficients(std::size_t idx_s_start, std::size_t len) const;

        /// Evaluate the path in `space` at the supplied values of `s`, including path derivatives.
        ///
        /// Each matrix of the result has one row per coordinate of `space` and
        /// one column per value of `s`.
        ///
        /// For example, after solving, evaluate the configuration space on a
        /// time grid to get the commands of every axis. `s` needs no order. A
        /// continuous path is evaluated anywhere in its range; derivatives
        /// given to `Robot::track` are read only at their stations. The result
        /// has no third derivatives when the path gives only second
        /// derivatives.
        ///
        /// @throws copp::Error if `space` belongs to another robot or names no
        /// space, a value of `s` is outside the path or not a station of given
        /// derivatives, or evaluation fails.
        InstanceDerivatives eval(Space space, Span<const double> s) const;

        /// Check the path regularity required for a problem of the specified `order`.
        ///
        /// The station range is @f$[\mathtt{idx\_s\_start},\mathtt{idx\_s\_start}+\mathtt{s\_len})@f$.
        ///
        /// A second-order problem needs @f$\boldsymbol{q} \in C^1@f$
        /// (continuous @f$\boldsymbol{q}'@f$, bounded @f$\boldsymbol{q}''@f$);
        /// a third-order problem also needs @f$\boldsymbol{q} \in C^2@f$.
        /// The @f$C^2@f$ check requires @f$\boldsymbol{q}'''@f$. Without it, only @f$C^1@f$ is checked.
        /// Solver problems use `path_regularity_tol()`.
        ///
        /// @param idx_s_start Station id of the first station to check.
        /// @param s_len Number of stations to check.
        /// @param order Order of the problem, `2` or `3`.
        /// @param tol Tolerance of the check; `path_regularity_tol()` when
        /// omitted.
        /// @throws copp::Error if `order` is not 2 or 3, `tol` is negative or
        /// `NaN`, the stations are not in the instance, or an interval fails;
        /// the message names the interval and the remedy.
        void check_path_regularity(
            std::size_t idx_s_start,
            std::size_t s_len,
            std::uint8_t order = 2,
            std::optional<double> tol = std::nullopt) const;

        /// Generate constraints for this path instance using the supplied limits.
        ///
        /// The result retains the station indices and is independent of the instance and the limits.
        /// Pass `copp::ProblemInput{instance, constraints}` to include the path regularity check.
        /// Use `Constraints::add_limits` to add limits or append another path segment.
        ///
        /// @throws copp::Error under the conditions listed for `Constraints::add_limits`.
        Constraints generate_constraints(const LimitSet &limits) const;

    private:
        struct Impl;

        explicit PathInstance(std::unique_ptr<Impl> impl) noexcept;

        std::unique_ptr<Impl> impl_;

        friend class Constraints;
        friend class ProblemInput;
        friend class Robot;
    };

    /// A robot model: its configuration space and its dynamics.
    ///
    /// The model describes the machine; a path describes where it goes, and
    /// limits describe how fast it may move.
    ///
    /// - The constructors create a robot with `dim` coordinates, with the
    ///   given inverse dynamics or with none. Torque limits and torque
    ///   objectives need dynamics: `with_dynamics` attaches them before the
    ///   first path instance, `PointMass` for
    ///   @f$\boldsymbol{\tau} = \ddot{\boldsymbol{q}}@f$.
    /// - `track` puts a path on a grid of stations and returns a
    ///   `PathInstance`. The instance shares the robot model.
    /// - A `LimitSet` holds the limits, each in one space of the robot, and
    ///   serves any number of paths of this robot.
    ///   `PathInstance::generate_constraints` turns it into the constraint
    ///   rows of a path, which the solvers read.
    ///
    /// The object is move-only, and the model is never copied. Every method of
    /// a moved-from robot throws `copp::Error`.
    ///
    /// @code
    /// copp::Robot robot(2);
    /// copp::PathInstance instance = robot.track(robot.config(), path, s);
    ///
    /// copp::LimitSet limits(robot);
    /// limits.add_kinematic(robot.config(),
    ///                      copp::KinematicLimits{}
    ///                          .with_component_velocity(1.0, -1.0)
    ///                          .with_component_acceleration(2.0, -2.0));
    /// copp::Constraints constraints = instance.generate_constraints(limits);
    ///
    /// copp::solver::topp2_ra::Problem problem{
    ///     {instance, constraints}, copp::IndexInterval{0, s.size() - 1}};
    /// auto a = copp::solver::topp2_ra::solve(problem);
    /// @endcode
    class COPP_API Robot
    {
    public:
        /// Create a robot with `dim` coordinates and no dynamics.
        ///
        /// @throws copp::Error if `dim` is zero or too large.
        explicit Robot(std::size_t dim);

        /// Create a robot with `dim` coordinates and the given inverse
        /// dynamics.
        ///
        /// The robot owns the callback for its whole life, and so does every
        /// path instance of it; state the callback captures by reference must
        /// outlive them.
        ///
        /// @throws copp::Error if `dim` is zero or too large, or
        /// `inverse_dynamics` is empty.
        Robot(std::size_t dim, InverseDynamics inverse_dynamics);

        /// Take over the robot `other`, which becomes moved-from.
        Robot(Robot &&other) noexcept;

        /// Release the robot held and take over `other`, which becomes
        /// moved-from.
        Robot &operator=(Robot &&other) noexcept;

        /// Release this handle of the robot model. Path instances of the robot
        /// keep the model alive.
        ~Robot();

        Robot(const Robot &) = delete;
        Robot &operator=(const Robot &) = delete;

        /// Replace the dynamics of the robot.
        ///
        /// The robot moves into the call and comes back with the dynamics
        /// attached; nothing is copied. The handles of its spaces and its
        /// limit sets stay valid for the robot that comes back. Call it on a
        /// temporary, or on `std::move(robot)`. This robot is moved-from
        /// afterwards, also when the call throws.
        ///
        /// Replace the dynamics before the first path instance: the method
        /// throws while a `PathInstance` of the robot exists. The robot that
        /// comes back owns the callback as the robot of
        /// `Robot(dim, inverse_dynamics)` does.
        ///
        /// @code
        /// copp::Robot robot = copp::Robot(2).with_dynamics(dynamics);
        /// @endcode
        ///
        /// @throws copp::Error if `inverse_dynamics` is empty, or a path
        /// instance of the robot exists.
        Robot with_dynamics(InverseDynamics inverse_dynamics) &&;

        /// Replace the robot dynamics with a unit point mass per coordinate.
        ///
        /// Torque equals acceleration, @f$\boldsymbol{\tau} = \ddot{\boldsymbol{q}}@f$.
        ///
        /// It moves the robot as the overload with a callback does: call it
        /// on a temporary, or on `std::move(robot)`, before the first path
        /// instance; the handles of its spaces and its limit sets stay valid
        /// for the robot that comes back.
        ///
        /// @code
        /// copp::Robot robot = copp::Robot(2).with_dynamics(copp::PointMass(2));
        /// @endcode
        ///
        /// @throws copp::Error if `point_mass.dim()` differs from `dim()`, or a
        /// path instance of the robot exists.
        Robot with_dynamics(PointMass point_mass) &&;

        /// Number of coordinates of the configuration space.
        std::size_t dim() const;

        /// Whether the robot has dynamics, from its constructor or from
        /// `with_dynamics`, a `PointMass` included. Torque limits and torque
        /// objectives need them.
        bool has_inverse_dynamics() const;

        /// The configuration space: the coordinates the robot drives.
        Space config() const;

        /// Evaluate a continuous path at the stations `s`.
        ///
        /// Supply `path` in `space`. The instance shares the robot model and `path`.
        /// Pass a `LimitSet` to `PathInstance::generate_constraints` to obtain constraints for these stations.
        ///
        /// @throws copp::Error if `space` belongs to another robot or names no
        /// space, `s` is empty or not strictly increasing, the path does not
        /// cover `s` or has the wrong dimension, or path evaluation fails.
        PathInstance track(Space space, const Path &path, Span<const double> s) const;

        /// Create a path instance from coordinates and derivatives supplied at stations `s`.
        ///
        /// Each matrix has shape `(dim, s.size())`, one column per station:
        /// @f$\boldsymbol{q}@f$, @f$\boldsymbol{q}'@f$, @f$\boldsymbol{q}''@f$,
        /// and optionally @f$\boldsymbol{q}'''@f$, with derivatives taken with
        /// respect to @f$s@f$. Jerk limits need `dddq`. The values are copied.
        ///
        /// @throws copp::Error on the same conditions as the path overload, or
        /// when a matrix has the wrong shape.
        PathInstance track(
            Space space,
            MatrixView q,
            MatrixView dq,
            MatrixView ddq,
            std::optional<MatrixView> dddq,
            Span<const double> s) const;

    private:
        struct Impl;

        explicit Robot(std::unique_ptr<Impl> impl) noexcept;

        std::unique_ptr<Impl> impl_;

        friend class LimitSet;
    };

    /// Input of a solver problem: the constraint rows, and the path and robot
    /// behind them when there are any.
    ///
    /// `ProblemInput` is a non-owning view. Every solver `Problem` constructor
    /// takes one. Pass a `PathInstance` and its `Constraints` as a pair in
    /// braces, or the `Constraints` alone:
    ///
    /// @code
    /// copp::solver::topp2_ra::Problem on_path{{instance, constraints}, copp::IndexInterval{0, n - 1}};
    /// copp::solver::topp2_ra::Problem on_rows{constraints, copp::IndexInterval{0, n - 1}};
    /// @endcode
    ///
    /// The path instance of a pair must cover the stations of the problem,
    /// with equal station ids at equal path parameters.
    ///
    /// | Input | Path regularity check | Torque coefficients |
    /// |---|---|---|
    /// | `copp::ProblemInput{instance, constraints}` | yes | from the robot dynamics by default |
    /// | `constraints` | no | from `with_torque_coefficients` |
    ///
    /// The `Constraints` alone serve rows written by hand, and problems whose
    /// stations come from several path instances. In the second case:
    ///
    /// - check each instance with `PathInstance::check_path_regularity`. It
    ///   does not look across two instances, so make sure yourself that the
    ///   path goes on smoothly from one to the next;
    /// - for torque objectives, join the matrices of
    ///   `PathInstance::torque_coefficients` of the instances in one
    ///   `TorqueCoefficients`, and pass it to `with_torque_coefficients`.
    ///
    /// Keep the referenced objects for as long as the problem is used. Moving
    /// an object to another one keeps the view valid. Once an object is
    /// destroyed or assigned to, or the instance is moved into
    /// `PathInstance::with_idx_s_start` or
    /// `PathInstance::with_path_regularity_tol`, `valid()` is false and every
    /// solver call on the problem throws `copp::Error`. A temporary does not
    /// convert.
    class COPP_API ProblemInput
    {
    public:
        /// View a path instance and the constraint rows on its stations.
        ProblemInput(const PathInstance &instance, const Constraints &constraints) noexcept;

        /// View constraint rows alone.
        ProblemInput(const Constraints &constraints) noexcept;

        /// A temporary does not convert: the problem would outlive it.
        ProblemInput(PathInstance &&, const Constraints &) = delete;

        /// A temporary does not convert: the problem would outlive it.
        ProblemInput(const PathInstance &, Constraints &&) = delete;

        /// A temporary does not convert: the problem would outlive it.
        ProblemInput(PathInstance &&, Constraints &&) = delete;

        /// A temporary does not convert: the problem would outlive it.
        ProblemInput(Constraints &&) = delete;

        /// Return a view with explicit torque coefficients for a single solve.
        /// These take precedence over coefficients from the robot dynamics.
        ///
        /// The coefficients must cover all stations in the planning range and
        /// remain alive while the problem borrows them. Single solves without
        /// torque objectives do not read them.
        ///
        /// Constructing `scp::Solver` with explicit torque coefficients
        /// throws `copp::Error` regardless of the objective.
        ///
        /// @code
        /// copp::solver::copp2_socp::Problem problem{
        ///     copp::ProblemInput(constraints).with_torque_coefficients(coefficients),
        ///     {copp::Objective::ThermalEnergy(1.0, normalize)},
        ///     copp::IndexInterval{0, n - 1}};
        /// @endcode
        ProblemInput with_torque_coefficients(const TorqueCoefficients &coefficients) const noexcept;

        /// A temporary does not convert: the problem would outlive it.
        ProblemInput with_torque_coefficients(TorqueCoefficients &&) const = delete;

        /// Whether every object the view refers to still exists.
        ///
        /// False when an object was already moved-from when the view was made,
        /// and after an object is destroyed or assigned to, or the instance is
        /// moved into `PathInstance::with_idx_s_start` or
        /// `PathInstance::with_path_regularity_tol`.
        bool valid() const noexcept
        {
            return !rows_.expired() && (!has_instance_ || !instance_.expired()) &&
                   (!has_torque_ || !torque_.expired());
        }

    private:
        std::weak_ptr<const void> rows_;
        std::weak_ptr<const void> instance_;
        std::weak_ptr<const void> torque_;
        bool has_instance_ = false;
        bool has_torque_ = false;

        friend detail::ProblemInputShares detail::lock_problem_input(
            const ProblemInput &input) noexcept;
    };

} // namespace copp
