#include "copp/robot.hpp"

// Robot, path instance, limit set, constraints, and torque coefficients facade
// implementation.
//
// `Robot` owns an opaque Rust `RobotHandle`, which shares one robot model with
// every path instance created from it. `PathInstance` owns an `InstanceHandle`,
// `LimitSet` a `LimitSetHandle`, `Constraints` a `RowsHandle`, and
// `TorqueCoefficients` a `TorqueHandle`; `ProblemInput` refers to them weakly
// for the solver facades. Every call shares the handle it works on, so that a
// user callback may destroy the object the call started from. Limits cross the
// bridge one bound at a time through a `LimitsBridge`. This file keeps the
// public classes small and hides all generated cxx types behind PIMPL/opaque
// handles.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "rust/cxx.h"
#include "copp/detail/robot_bridge.hpp"
#include "copp/src/ffi/cpp/mod.rs.h"
#include "internal_handles.hpp"

namespace copp::detail
{

    // One user bound function, shared by every copy of its `copp::Bound` and
    // by the bridge objects created from them.
    struct BoundFunctionState
    {
        explicit BoundFunctionState(BoundFunction function_in) : function(std::move(function_in)) {}

        BoundFunction function;
        std::mutex mutex;
        std::atomic<std::thread::id> owner{};
    };

    struct BoundAccess
    {
        static const std::shared_ptr<BoundFunctionState> &state(const Bound &bound) noexcept
        {
            return bound.function_;
        }

        static void set_function(Bound &bound, std::shared_ptr<BoundFunctionState> state) noexcept
        {
            bound.kind_ = Bound::Kind::function;
            bound.function_ = std::move(state);
        }
    };

    struct SpaceAccess
    {
        static Space from_bridge(const bridge::SpaceBridge &space) noexcept
        {
            return Space(space.robot, space.index, space.components);
        }

        static bridge::SpaceBridge to_bridge(Space space) noexcept
        {
            return bridge::SpaceBridge{space.robot_, space.index_, space.components_};
        }
    };

} // namespace copp::detail

namespace
{

    // Bridge ids of the `LimitsBridge` fields and bound sides.
    constexpr std::uint8_t kFieldComponentVelocity = 0;
    constexpr std::uint8_t kFieldComponentAcceleration = 1;
    constexpr std::uint8_t kFieldComponentJerk = 2;
    constexpr std::uint8_t kFieldTorque = 3;
    constexpr std::uint8_t kSideMax = 0;
    constexpr std::uint8_t kSideMin = 1;

    // Borrow a C++ one-dimensional view for the duration of one bridge call.
    rust::Slice<const double> to_rust_slice(copp::Span<const double> values)
    {
        copp::detail::check_rust_slice_bounds(values.data(), values.size());
        static const double empty = 0.0;
        return rust::Slice<const double>(values.empty() ? &empty : values.data(), values.size());
    }

    // Borrow the exact backing span covered by a strided matrix view. Rust uses
    // the accompanying MatrixDescriptor to interpret layout and leading stride.
    rust::Slice<const double> to_rust_slice(copp::MatrixView values, const char *name)
    {
        const std::size_t storage = copp::detail::checked_matrix_view_storage_size(values, name);
        static const double empty = 0.0;
        return rust::Slice<const double>(storage == 0 ? &empty : values.data(), storage);
    }

    void check_station_samples_finite(copp::Span<const double> s)
    {
        copp::detail::check_span_non_null(s.data(), s.size());
        for (std::size_t i = 0; i < s.size(); ++i)
        {
            if (!std::isfinite(s[i]))
            {
                throw copp::Error(copp::Status::invalid_input, "station samples must be finite");
            }
        }
    }

    // Bridge id of a matrix layout.
    std::uint8_t layout_id(copp::MatrixLayout layout)
    {
        switch (layout)
        {
        case copp::MatrixLayout::ColumnMajor:
            return 0;
        case copp::MatrixLayout::RowMajor:
            return 1;
        default:
            throw copp::Error(copp::Status::invalid_input, "unsupported MatrixLayout");
        }
    }

    // Convert public C++ matrix metadata into the private cxx bridge descriptor.
    copp::bridge::MatrixDescriptor to_bridge(copp::MatrixView values)
    {
        return copp::bridge::MatrixDescriptor{
            values.rows(),
            values.cols(),
            values.leading_dim(),
            layout_id(values.layout()),
        };
    }

    [[noreturn]] void throw_bridge_error(const rust::Error &error)
    {
        std::string message(error.what());
        const copp::Status status = copp::detail::status_from_bridge_message(message);
        throw copp::Error(status, std::move(message));
    }

    // Run a bridge operation whose Rust `Result` is surfaced by cxx as
    // `rust::Error`; the public facade rethrows it as `copp::Error`.
    template <typename Fn>
    void call_void(Fn &&fn)
    {
        try
        {
            fn();
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    // Same as call_void, but preserves the successful return value.
    template <typename Fn>
    auto call_value(Fn &&fn) -> decltype(fn())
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

    // Copy a Rust-owned vector result into the public C++ owned vector type.
    std::vector<double> copy_vec(const rust::Box<copp::bridge::VecF64Result> &values)
    {
        const auto slice = values->values();
        return std::vector<double>(slice.begin(), slice.end());
    }

    copp::Matrix matrix_from_slice(rust::Slice<const double> values, std::size_t rows, std::size_t cols)
    {
        return copp::Matrix(rows, cols, std::vector<double>(values.begin(), values.end()));
    }

    struct ScopedCallbackOwner
    {
        std::atomic<std::thread::id> &owner;

        ScopedCallbackOwner(std::atomic<std::thread::id> &owner_in, std::thread::id tid) noexcept
            : owner(owner_in)
        {
            owner.store(tid, std::memory_order_release);
        }

        ~ScopedCallbackOwner()
        {
            owner.store(std::thread::id{}, std::memory_order_release);
        }

        ScopedCallbackOwner(const ScopedCallbackOwner &) = delete;
        ScopedCallbackOwner &operator=(const ScopedCallbackOwner &) = delete;
    };

    // Plain-function trampoline avoids MSVC STL `std::function` static RTTI
    // descriptors referencing internal `copp::bridge` types.
    void invoke_inverse_dynamics(
        void *ctx,
        copp::Span<const double> q,
        copp::Span<const double> dq,
        copp::Span<const double> ddq,
        copp::Span<double> tau)
    {
        (*static_cast<const copp::InverseDynamics *>(ctx))(q, dq, ddq, tau);
    }

    // Wrap the inverse dynamics of a robot with `dim` coordinates for the
    // bridge, which takes over the callback.
    std::unique_ptr<copp::bridge::CppInverseDynamics> make_inverse_dynamics(
        std::size_t dim,
        copp::InverseDynamics inverse_dynamics)
    {
        if (!inverse_dynamics)
        {
            throw copp::Error(copp::Status::invalid_input, "inverse_dynamics callback is empty");
        }
        auto ctx = copp::detail::make_erased_shared<copp::InverseDynamics>(std::move(inverse_dynamics));
        return std::make_unique<copp::bridge::CppInverseDynamics>(
            dim,
            std::move(ctx),
            &invoke_inverse_dynamics);
    }

    // Send one bound to the bridge limits under `field` and `side`.
    void put_bound(
        copp::bridge::LimitsBridge &limits,
        std::uint8_t field,
        std::uint8_t side,
        const copp::Bound &bound)
    {
        switch (bound.kind())
        {
        case copp::Bound::Kind::constant:
            call_void([&]
                      { limits.set_constant(field, side, bound.value()); });
            return;
        case copp::Bound::Kind::per_component:
            call_void([&]
                      { limits.set_per_component(field, side, to_rust_slice(bound.values())); });
            return;
        case copp::Bound::Kind::per_station:
        {
            const copp::MatrixView values = bound.station_values().view();
            const auto data = to_rust_slice(values, "bound");
            call_void([&]
                      { limits.set_per_station(field, side, data, to_bridge(values)); });
            return;
        }
        case copp::Bound::Kind::piecewise:
            call_void([&]
                      { limits.set_piecewise(
                            field,
                            side,
                            to_rust_slice(bound.breaks()),
                            to_rust_slice(bound.values())); });
            return;
        case copp::Bound::Kind::function:
        {
            auto function = std::make_unique<copp::bridge::CppBoundFunction>(
                copp::detail::BoundAccess::state(bound));
            call_void([&]
                      { limits.set_function(field, side, std::move(function)); });
            return;
        }
        }
        throw copp::Error(copp::Status::invalid_input, "unsupported Bound kind");
    }

    void put_signed_bound(
        copp::bridge::LimitsBridge &limits,
        std::uint8_t field,
        const std::optional<copp::SignedBound> &bound)
    {
        if (!bound)
        {
            return;
        }
        put_bound(limits, field, kSideMax, bound->max);
        put_bound(limits, field, kSideMin, bound->min);
    }

    rust::Box<copp::bridge::LimitsBridge> to_bridge(const copp::KinematicLimits &limits)
    {
        auto out = copp::bridge::limits_new();
        put_signed_bound(*out, kFieldComponentVelocity, limits.component_velocity);
        put_signed_bound(*out, kFieldComponentAcceleration, limits.component_acceleration);
        put_signed_bound(*out, kFieldComponentJerk, limits.component_jerk);
        return out;
    }

    rust::Box<copp::bridge::LimitsBridge> to_bridge(const copp::TorqueLimits &limits)
    {
        auto out = copp::bridge::limits_new();
        put_signed_bound(*out, kFieldTorque, limits.torque);
        return out;
    }

    // Borrowed derivative matrices of `Robot::track`.
    struct DerivativeViews
    {
        rust::Slice<const double> q;
        copp::bridge::MatrixDescriptor q_desc;
        rust::Slice<const double> dq;
        copp::bridge::MatrixDescriptor dq_desc;
        rust::Slice<const double> ddq;
        copp::bridge::MatrixDescriptor ddq_desc;
        bool has_dddq;
        rust::Slice<const double> dddq;
        copp::bridge::MatrixDescriptor dddq_desc;
    };

    DerivativeViews derivative_views(
        copp::MatrixView q,
        copp::MatrixView dq,
        copp::MatrixView ddq,
        const std::optional<copp::MatrixView> &dddq)
    {
        const copp::MatrixView third = dddq.value_or(copp::MatrixView{});
        return DerivativeViews{
            to_rust_slice(q, "q"),
            to_bridge(q),
            to_rust_slice(dq, "dq"),
            to_bridge(dq),
            to_rust_slice(ddq, "ddq"),
            to_bridge(ddq),
            dddq.has_value(),
            to_rust_slice(third, "dddq"),
            to_bridge(third),
        };
    }

    // Share the bridge handle behind a public object for one call, with a
    // public-facing error for moved-from objects. Every `Impl` keeps its
    // handle in `handle`.
    template <typename ImplPtr>
    auto checked(const ImplPtr &impl, const char *object)
    {
        if (!impl)
        {
            throw copp::Error(copp::Status::invalid_input, std::string(object) + " object has been moved from");
        }
        return impl->handle.share();
    }

    // The empty handles that stand for "no path instance" and "no torque
    // coefficients" in a `ProblemInputBridge`. They live until the process
    // ends, so no static destructor runs Rust code; a share of one owns
    // nothing.
    std::shared_ptr<const copp::bridge::InstanceHandle> no_instance() noexcept
    {
        static const copp::bridge::InstanceHandle *const handle =
            copp::bridge::instance_none().into_raw();
        return std::shared_ptr<const copp::bridge::InstanceHandle>(std::shared_ptr<void>(), handle);
    }

    std::shared_ptr<const copp::bridge::TorqueHandle> no_torque() noexcept
    {
        static const copp::bridge::TorqueHandle *const handle =
            copp::bridge::torque_none().into_raw();
        return std::shared_ptr<const copp::bridge::TorqueHandle>(std::shared_ptr<void>(), handle);
    }

} // namespace

namespace copp::bridge
{

    CppInverseDynamics::CppInverseDynamics(
        std::size_t dim,
        std::shared_ptr<void> ctx,
        InvokeFn invoke)
        : dim_(dim), ctx_(std::move(ctx)), invoke_(invoke)
    {
        if (dim_ == 0)
        {
            throw copp::Error(copp::Status::invalid_input, "inverse_dynamics dimension must be positive");
        }
        if (!ctx_ || invoke_ == nullptr)
        {
            throw copp::Error(copp::Status::invalid_input, "inverse_dynamics callback is empty");
        }
    }

    std::size_t CppInverseDynamics::dim() const noexcept
    {
        return dim_;
    }

    void CppInverseDynamics::inverse_dynamics(
        rust::Slice<const double> q,
        rust::Slice<const double> dq,
        rust::Slice<const double> ddq,
        rust::Slice<double> tau) const
    {
        if (q.size() != dim_ || dq.size() != dim_ || ddq.size() != dim_ || tau.size() != dim_)
        {
            throw copp::Error(copp::Status::invalid_input, "inverse_dynamics buffer shape mismatch");
        }

        const auto self_tid = std::this_thread::get_id();
        if (owner_tid_.load(std::memory_order_acquire) == self_tid)
        {
            throw std::runtime_error("reentrant callback invocation");
        }
        std::lock_guard<std::mutex> lock(mutex_);
        ScopedCallbackOwner owner_guard(owner_tid_, self_tid);
        std::fill(tau.begin(), tau.end(), std::numeric_limits<double>::quiet_NaN());
        try
        {
            invoke_(
                ctx_.get(),
                copp::Span<const double>(q.data(), q.size()),
                copp::Span<const double>(dq.data(), dq.size()),
                copp::Span<const double>(ddq.data(), ddq.size()),
                copp::Span<double>(tau.data(), tau.size()));
        }
        catch (const std::exception &)
        {
            throw;
        }
        catch (...)
        {
            throw std::runtime_error("C++ callback threw a non-std::exception");
        }
        for (const double value : tau)
        {
            if (!std::isfinite(value))
            {
                throw copp::Error(
                    copp::Status::invalid_input,
                    "inverse_dynamics callback wrote non-finite or missing torque values");
            }
        }
    }

    CppBoundFunction::CppBoundFunction(std::shared_ptr<copp::detail::BoundFunctionState> state)
        : state_(std::move(state))
    {
        if (!state_ || !state_->function)
        {
            throw copp::Error(copp::Status::invalid_input, "bound function is empty");
        }
    }

    void CppBoundFunction::evaluate(double s, rust::Slice<double> out) const
    {
        auto &state = *state_;
        const auto self_tid = std::this_thread::get_id();
        if (state.owner.load(std::memory_order_acquire) == self_tid)
        {
            throw std::runtime_error("reentrant callback invocation");
        }
        std::lock_guard<std::mutex> lock(state.mutex);
        ScopedCallbackOwner owner_guard(state.owner, self_tid);
        try
        {
            state.function(s, copp::Span<double>(out.data(), out.size()));
        }
        catch (const std::exception &)
        {
            throw;
        }
        catch (...)
        {
            throw std::runtime_error("C++ callback threw a non-std::exception");
        }
    }

} // namespace copp::bridge

namespace copp
{

    // -------------------------------------------------------------------------
    // Bound
    // -------------------------------------------------------------------------

    Bound Bound::function(BoundFunction callback)
    {
        if (!callback)
        {
            throw Error(Status::invalid_input, "Bound::function: the function is empty");
        }
        Bound bound(0.0);
        detail::BoundAccess::set_function(
            bound,
            detail::make_erased_shared<detail::BoundFunctionState>(std::move(callback)));
        return bound;
    }

    // -------------------------------------------------------------------------
    // Private state of the public classes: one shared bridge handle each.
    // -------------------------------------------------------------------------

    struct LimitSet::Impl
    {
        explicit Impl(rust::Box<bridge::LimitSetHandle> &&handle_in) : handle(std::move(handle_in)) {}

        detail::SharedHandle<bridge::LimitSetHandle> handle;
    };

    struct TorqueCoefficients::Impl
    {
        explicit Impl(rust::Box<bridge::TorqueHandle> &&handle_in) : handle(std::move(handle_in)) {}

        detail::SharedHandle<bridge::TorqueHandle> handle;
    };

    struct Constraints::Impl
    {
        explicit Impl(rust::Box<bridge::RowsHandle> &&handle_in) : handle(std::move(handle_in)) {}

        detail::SharedHandle<bridge::RowsHandle> handle;
    };

    struct PathInstance::Impl
    {
        explicit Impl(rust::Box<bridge::InstanceHandle> &&handle_in) : handle(std::move(handle_in)) {}

        detail::SharedHandle<bridge::InstanceHandle> handle;
    };

    struct Robot::Impl
    {
        explicit Impl(rust::Box<bridge::RobotHandle> &&handle_in)
            : dim(handle_in->dim()), handle(std::move(handle_in))
        {
        }

        std::size_t dim = 0;
        detail::SharedHandle<bridge::RobotHandle> handle;
    };

    // -------------------------------------------------------------------------
    // LimitSet
    // -------------------------------------------------------------------------

    LimitSet::LimitSet(const Robot &robot)
        : impl_(std::make_unique<Impl>(bridge::limit_set_new(*checked(robot.impl_, "Robot"))))
    {
    }

    LimitSet::LimitSet(const LimitSet &other)
        : impl_(std::make_unique<Impl>(call_value([&]
                                                  { return checked(other.impl_, "LimitSet")->duplicate(); })))
    {
    }

    LimitSet &LimitSet::operator=(const LimitSet &other)
    {
        if (this != &other)
        {
            LimitSet copy(other);
            impl_ = std::move(copy.impl_);
        }
        return *this;
    }

    LimitSet::LimitSet(LimitSet &&) noexcept = default;

    LimitSet &LimitSet::operator=(LimitSet &&) noexcept = default;

    LimitSet::~LimitSet() = default;

    LimitSet &LimitSet::add_kinematic(Space space, const KinematicLimits &limits)
    {
        const auto handle = checked(impl_, "LimitSet");
        auto bridge_limits = to_bridge(limits);
        call_void([&]
                  { handle->add_kinematic(
                        detail::SpaceAccess::to_bridge(space),
                        std::move(bridge_limits)); });
        return *this;
    }

    LimitSet &LimitSet::add_dynamic(const TorqueLimits &limits)
    {
        const auto handle = checked(impl_, "LimitSet");
        auto bridge_limits = to_bridge(limits);
        call_void([&]
                  { handle->add_dynamic(std::move(bridge_limits)); });
        return *this;
    }

    bool LimitSet::is_empty() const
    {
        const auto handle = checked(impl_, "LimitSet");
        return call_value([&]
                          { return handle->is_empty(); });
    }

    // -------------------------------------------------------------------------
    // TorqueCoefficients
    // -------------------------------------------------------------------------

    TorqueCoefficients::TorqueCoefficients(
        std::size_t idx_s_start,
        MatrixView a,
        MatrixView b,
        MatrixView g)
    {
        const auto a_data = to_rust_slice(a, "a");
        const auto b_data = to_rust_slice(b, "b");
        const auto g_data = to_rust_slice(g, "g");
        impl_ = std::make_unique<Impl>(call_value([&]
                                                  { return bridge::torque_coefficients_new(
                                                        idx_s_start,
                                                        a_data,
                                                        to_bridge(a),
                                                        b_data,
                                                        to_bridge(b),
                                                        g_data,
                                                        to_bridge(g)); }));
    }

    TorqueCoefficients::TorqueCoefficients(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

    TorqueCoefficients::TorqueCoefficients(const TorqueCoefficients &other)
        : impl_(std::make_unique<Impl>(checked(other.impl_, "TorqueCoefficients")->duplicate()))
    {
    }

    TorqueCoefficients &TorqueCoefficients::operator=(const TorqueCoefficients &other)
    {
        if (this != &other)
        {
            TorqueCoefficients copy(other);
            impl_ = std::move(copy.impl_);
        }
        return *this;
    }

    TorqueCoefficients::TorqueCoefficients(TorqueCoefficients &&) noexcept = default;

    TorqueCoefficients &TorqueCoefficients::operator=(TorqueCoefficients &&) noexcept = default;

    TorqueCoefficients::~TorqueCoefficients() = default;

    std::size_t TorqueCoefficients::idx_s_start() const
    {
        return checked(impl_, "TorqueCoefficients")->idx_s_start();
    }

    std::size_t TorqueCoefficients::len() const
    {
        return checked(impl_, "TorqueCoefficients")->len();
    }

    bool TorqueCoefficients::is_empty() const { return len() == 0; }

    std::size_t TorqueCoefficients::dim() const
    {
        return checked(impl_, "TorqueCoefficients")->dim();
    }

    Matrix TorqueCoefficients::a() const
    {
        const auto handle = checked(impl_, "TorqueCoefficients");
        return matrix_from_slice(handle->a(), handle->dim(), handle->len());
    }

    Matrix TorqueCoefficients::b() const
    {
        const auto handle = checked(impl_, "TorqueCoefficients");
        return matrix_from_slice(handle->b(), handle->dim(), handle->len());
    }

    Matrix TorqueCoefficients::g() const
    {
        const auto handle = checked(impl_, "TorqueCoefficients");
        return matrix_from_slice(handle->g(), handle->dim(), handle->len());
    }

    // -------------------------------------------------------------------------
    // Constraints
    // -------------------------------------------------------------------------

    Constraints::Constraints(std::size_t capacity)
        : impl_(std::make_unique<Impl>(call_value([&]
                                                  { return bridge::constraints_new(capacity); })))
    {
    }

    Constraints::Constraints(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

    Constraints::Constraints(Constraints &&) noexcept = default;

    Constraints &Constraints::operator=(Constraints &&) noexcept = default;

    Constraints::~Constraints() = default;

    std::size_t Constraints::len() const
    {
        const auto rows = checked(impl_, "Constraints");
        return call_value([&]
                          { return rows->len(); });
    }

    std::size_t Constraints::size() const { return len(); }

    std::size_t Constraints::capacity() const
    {
        const auto rows = checked(impl_, "Constraints");
        return call_value([&]
                          { return rows->capacity(); });
    }

    bool Constraints::is_empty() const
    {
        const auto rows = checked(impl_, "Constraints");
        return call_value([&]
                          { return rows->is_empty(); });
    }

    std::size_t Constraints::idx_s_start() const
    {
        const auto rows = checked(impl_, "Constraints");
        return call_value([&]
                          { return rows->idx_s_start(); });
    }

    std::size_t Constraints::idx_s_end() const
    {
        const auto rows = checked(impl_, "Constraints");
        return call_value([&]
                          { return rows->idx_s_end(); });
    }

    std::pair<std::size_t, std::size_t> Constraints::idx_s_range() const
    {
        const auto rows = checked(impl_, "Constraints");
        return call_value([&]
                          { return std::pair<std::size_t, std::size_t>{
                                rows->idx_s_start(),
                                rows->idx_s_end()}; });
    }

    std::vector<double> Constraints::s_values(std::size_t idx_s_from, std::size_t idx_s_to) const
    {
        const auto rows = checked(impl_, "Constraints");
        auto result = call_value([&]
                                 { return rows->s_values(idx_s_from, idx_s_to); });
        return copy_vec(result);
    }

    std::vector<double> Constraints::amax_values(std::size_t idx_s_from, std::size_t idx_s_to) const
    {
        const auto rows = checked(impl_, "Constraints");
        auto result = call_value([&]
                                 { return rows->amax_values(idx_s_from, idx_s_to); });
        return copy_vec(result);
    }

    double Constraints::s_value(std::size_t idx_s) const
    {
        const auto rows = checked(impl_, "Constraints");
        return call_value([&]
                          { return rows->s_value(idx_s); });
    }

    double Constraints::amax_value(std::size_t idx_s) const
    {
        const auto rows = checked(impl_, "Constraints");
        return call_value([&]
                          { return rows->amax_value(idx_s); });
    }

    Constraints &Constraints::add_limits(const LimitSet &limits, const PathInstance &instance)
    {
        const auto rows = checked(impl_, "Constraints");
        const auto limits_handle = checked(limits.impl_, "LimitSet");
        const auto instance_handle = checked(instance.impl_, "PathInstance");
        call_void([&]
                  { rows->add_limits(*limits_handle, *instance_handle); });
        return *this;
    }

    Constraints &Constraints::append_s(Span<const double> s)
    {
        const auto rows = checked(impl_, "Constraints");
        check_station_samples_finite(s);
        call_void([&]
                  { rows->append_s(to_rust_slice(s)); });
        return *this;
    }

    Constraints &Constraints::clear(bool keep_idx_s)
    {
        const auto rows = checked(impl_, "Constraints");
        call_void([&]
                  { rows->clear_constraints(keep_idx_s); });
        return *this;
    }

    Constraints &Constraints::pop_front_n(std::size_t n_cols)
    {
        const auto rows = checked(impl_, "Constraints");
        call_void([&]
                  { rows->pop_front_n(n_cols); });
        return *this;
    }

    Constraints &Constraints::pop_back_n(std::size_t n_cols)
    {
        const auto rows = checked(impl_, "Constraints");
        call_void([&]
                  { rows->pop_back_n(n_cols); });
        return *this;
    }

    Constraints &Constraints::pop_front_until(std::size_t idx_s_cut)
    {
        const auto rows = checked(impl_, "Constraints");
        call_void([&]
                  { rows->pop_front_until(idx_s_cut); });
        return *this;
    }

    Constraints &Constraints::pop_back_until(std::size_t idx_s_cut)
    {
        const auto rows = checked(impl_, "Constraints");
        call_void([&]
                  { rows->pop_back_until(idx_s_cut); });
        return *this;
    }

    Constraints &Constraints::add_constraint_1st(Span<const double> amax, std::size_t idx_s)
    {
        const auto rows = checked(impl_, "Constraints");
        call_void([&]
                  { rows->add_constraint_1st_vector(to_rust_slice(amax), idx_s); });
        return *this;
    }

    Constraints &Constraints::add_constraint_1st(MatrixView amax, std::size_t idx_s)
    {
        const auto rows = checked(impl_, "Constraints");
        const auto amax_data = to_rust_slice(amax, "amax");
        call_void([&]
                  { rows->add_constraint_1st_matrix(amax_data, to_bridge(amax), idx_s); });
        return *this;
    }

    Constraints &Constraints::add_constraint_2nd(
        MatrixView acc_a,
        MatrixView acc_b,
        MatrixView acc_max,
        std::size_t idx_s,
        bool is_negative)
    {
        const auto rows = checked(impl_, "Constraints");
        const auto acc_a_data = to_rust_slice(acc_a, "acc_a");
        const auto acc_b_data = to_rust_slice(acc_b, "acc_b");
        const auto acc_max_data = to_rust_slice(acc_max, "acc_max");
        call_void([&]
                  { rows->add_constraint_2nd(
                        acc_a_data,
                        to_bridge(acc_a),
                        acc_b_data,
                        to_bridge(acc_b),
                        acc_max_data,
                        to_bridge(acc_max),
                        idx_s,
                        is_negative); });
        return *this;
    }

    Constraints &Constraints::add_constraint_3rd(
        MatrixView jerk_a,
        MatrixView jerk_b,
        MatrixView jerk_c,
        MatrixView jerk_d,
        MatrixView jerk_max,
        std::size_t idx_s,
        bool is_negative)
    {
        const auto rows = checked(impl_, "Constraints");
        const auto jerk_a_data = to_rust_slice(jerk_a, "jerk_a");
        const auto jerk_b_data = to_rust_slice(jerk_b, "jerk_b");
        const auto jerk_c_data = to_rust_slice(jerk_c, "jerk_c");
        const auto jerk_d_data = to_rust_slice(jerk_d, "jerk_d");
        const auto jerk_max_data = to_rust_slice(jerk_max, "jerk_max");
        call_void([&]
                  { rows->add_constraint_3rd(
                        jerk_a_data,
                        to_bridge(jerk_a),
                        jerk_b_data,
                        to_bridge(jerk_b),
                        jerk_c_data,
                        to_bridge(jerk_c),
                        jerk_d_data,
                        to_bridge(jerk_d),
                        jerk_max_data,
                        to_bridge(jerk_max),
                        idx_s,
                        is_negative); });
        return *this;
    }

    std::array<double, 2> Constraints::exceed_topp2(Span<const double> a, std::size_t idx_s_start) const
    {
        const auto rows = checked(impl_, "Constraints");
        const auto exceed = call_value([&]
                                       { return rows->exceed_topp2(idx_s_start, to_rust_slice(a)); });
        return {exceed.exceed_1order, exceed.exceed_2order};
    }

    std::array<double, 3> Constraints::exceed_topp3(
        Span<const double> a,
        Span<const double> b,
        std::size_t num_stationary_start,
        std::size_t num_stationary_end,
        std::size_t idx_s_start) const
    {
        const auto rows = checked(impl_, "Constraints");
        const auto exceed = call_value([&]
                                       { return rows->exceed_topp3(
                                             idx_s_start,
                                             to_rust_slice(a),
                                             to_rust_slice(b),
                                             num_stationary_start,
                                             num_stationary_end); });
        return {exceed.exceed_1order, exceed.exceed_2order, exceed.exceed_3order};
    }

    std::array<double, 3> Constraints::exceed_topp3(const Profile3rd &profile, std::size_t idx_s_start) const
    {
        return exceed_topp3(
            profile.a,
            profile.b,
            profile.num_stationary_start,
            profile.num_stationary_end,
            idx_s_start);
    }

    // -------------------------------------------------------------------------
    // PathInstance
    // -------------------------------------------------------------------------

    PathInstance::PathInstance(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

    PathInstance::PathInstance(PathInstance &&) noexcept = default;

    PathInstance &PathInstance::operator=(PathInstance &&) noexcept = default;

    PathInstance::~PathInstance() = default;

    PathInstance PathInstance::with_idx_s_start(std::size_t idx_s_start) &&
    {
        (void)checked(impl_, "PathInstance");
        // The handle moves into the bridge call, which keeps it also when it
        // fails: this object is moved-from either way, unless a running call
        // still uses the handle.
        auto taken = impl_->handle.take("PathInstance");
        impl_.reset();
        auto handle = call_value([&]
                                 { return bridge::instance_with_idx_s_start(
                                       std::move(taken),
                                       idx_s_start); });
        return PathInstance(std::make_unique<Impl>(std::move(handle)));
    }

    PathInstance PathInstance::with_path_regularity_tol(double tol) &&
    {
        (void)checked(impl_, "PathInstance");
        auto taken = impl_->handle.take("PathInstance");
        impl_.reset();
        auto handle = call_value([&]
                                 { return bridge::instance_with_path_regularity_tol(
                                       std::move(taken),
                                       tol); });
        return PathInstance(std::make_unique<Impl>(std::move(handle)));
    }

    std::size_t PathInstance::dim() const
    {
        const auto handle = checked(impl_, "PathInstance");
        return call_value([&]
                          { return handle->dim(); });
    }

    Space PathInstance::source() const
    {
        const auto handle = checked(impl_, "PathInstance");
        return detail::SpaceAccess::from_bridge(call_value([&]
                                                           { return handle->source(); }));
    }

    std::vector<double> PathInstance::s() const
    {
        const auto handle = checked(impl_, "PathInstance");
        const auto values = call_value([&]
                                       { return handle->s(); });
        return std::vector<double>(values.begin(), values.end());
    }

    std::size_t PathInstance::len() const
    {
        const auto handle = checked(impl_, "PathInstance");
        return call_value([&]
                          { return handle->s().size(); });
    }

    std::size_t PathInstance::size() const { return len(); }

    std::size_t PathInstance::idx_s_start() const
    {
        const auto handle = checked(impl_, "PathInstance");
        return call_value([&]
                          { return handle->idx_s_start(); });
    }

    double PathInstance::path_regularity_tol() const
    {
        const auto handle = checked(impl_, "PathInstance");
        return call_value([&]
                          { return handle->path_regularity_tol(); });
    }

    TorqueCoefficients PathInstance::torque_coefficients(std::size_t idx_s_start, std::size_t len) const
    {
        const auto handle = checked(impl_, "PathInstance");
        auto coefficients = call_value([&]
                                       { return handle->torque_coefficients(idx_s_start, len); });
        return TorqueCoefficients(std::make_unique<TorqueCoefficients::Impl>(std::move(coefficients)));
    }

    InstanceDerivatives PathInstance::eval(Space space, Span<const double> s) const
    {
        const auto handle = checked(impl_, "PathInstance");
        auto result = call_value([&]
                                 { return handle->eval(
                                       detail::SpaceAccess::to_bridge(space),
                                       to_rust_slice(s)); });
        const std::size_t n_rows = result->rows();
        const std::size_t n_cols = result->cols();
        InstanceDerivatives out{
            matrix_from_slice(result->q(), n_rows, n_cols),
            matrix_from_slice(result->dq(), n_rows, n_cols),
            matrix_from_slice(result->ddq(), n_rows, n_cols),
            std::nullopt,
        };
        if (result->has_dddq())
        {
            out.dddq = matrix_from_slice(result->dddq(), n_rows, n_cols);
        }
        return out;
    }

    void PathInstance::check_path_regularity(
        std::size_t idx_s_start,
        std::size_t s_len,
        std::uint8_t order,
        std::optional<double> tol) const
    {
        const auto handle = checked(impl_, "PathInstance");
        const double resolved_tol = tol.has_value() ? *tol : path_regularity_tol();
        call_void([&]
                  { handle->check_path_regularity(idx_s_start, s_len, order, resolved_tol); });
    }

    Constraints PathInstance::generate_constraints(const LimitSet &limits) const
    {
        const auto handle = checked(impl_, "PathInstance");
        const auto limits_handle = checked(limits.impl_, "LimitSet");
        auto rows = call_value([&]
                               { return handle->generate_constraints(*limits_handle); });
        return Constraints(std::make_unique<Constraints::Impl>(std::move(rows)));
    }

    // -------------------------------------------------------------------------
    // Robot
    // -------------------------------------------------------------------------

    Robot::Robot(std::size_t dim)
        : impl_(std::make_unique<Impl>(call_value([&]
                                                  { return bridge::robot_new(dim); })))
    {
    }

    Robot::Robot(std::size_t dim, InverseDynamics inverse_dynamics)
    {
        auto callback = make_inverse_dynamics(dim, std::move(inverse_dynamics));
        impl_ = std::make_unique<Impl>(call_value([&]
                                                  { return bridge::robot_new_with_inverse_dynamics(
                                                        std::move(callback)); }));
    }

    Robot::Robot(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

    Robot::Robot(Robot &&) noexcept = default;

    Robot &Robot::operator=(Robot &&) noexcept = default;

    Robot::~Robot() = default;

    Robot Robot::with_dynamics(InverseDynamics inverse_dynamics) &&
    {
        (void)checked(impl_, "Robot");
        // The handle moves into the bridge call, which releases it also when
        // it fails: this object is moved-from either way, unless a running
        // call still uses the handle.
        const std::size_t dim = impl_->dim;
        auto taken = impl_->handle.take("Robot");
        impl_.reset();
        auto callback = make_inverse_dynamics(dim, std::move(inverse_dynamics));
        auto handle = call_value([&]
                                 { return bridge::robot_with_inverse_dynamics(
                                       std::move(taken),
                                       std::move(callback)); });
        return Robot(std::make_unique<Impl>(std::move(handle)));
    }

    Robot Robot::with_dynamics(PointMass point_mass) &&
    {
        (void)checked(impl_, "Robot");
        // As above: the handle moves into the bridge call, which releases it
        // also when it fails.
        auto taken = impl_->handle.take("Robot");
        impl_.reset();
        auto handle = call_value([&]
                                 { return bridge::robot_with_point_mass(
                                       std::move(taken),
                                       point_mass.dim()); });
        return Robot(std::make_unique<Impl>(std::move(handle)));
    }

    std::size_t Robot::dim() const
    {
        (void)checked(impl_, "Robot");
        return impl_->dim;
    }

    bool Robot::has_inverse_dynamics() const
    {
        return checked(impl_, "Robot")->has_inverse_dynamics();
    }

    Space Robot::config() const
    {
        return detail::SpaceAccess::from_bridge(checked(impl_, "Robot")->config());
    }

    PathInstance Robot::track(Space space, const Path &path, Span<const double> s) const
    {
        const auto robot = checked(impl_, "Robot");
        const auto path_state = detail::lock_path_state(path);
        auto instance = call_value([&]
                                   { return robot->track_path(
                                         detail::SpaceAccess::to_bridge(space),
                                         *path_state->path,
                                         to_rust_slice(s)); });
        return PathInstance(std::make_unique<PathInstance::Impl>(std::move(instance)));
    }

    PathInstance Robot::track(
        Space space,
        MatrixView q,
        MatrixView dq,
        MatrixView ddq,
        std::optional<MatrixView> dddq,
        Span<const double> s) const
    {
        const auto robot = checked(impl_, "Robot");
        const auto views = derivative_views(q, dq, ddq, dddq);
        auto instance = call_value([&]
                                   { return robot->track_derivatives(
                                         detail::SpaceAccess::to_bridge(space),
                                         views.q,
                                         views.q_desc,
                                         views.dq,
                                         views.dq_desc,
                                         views.ddq,
                                         views.ddq_desc,
                                         views.has_dddq,
                                         views.dddq,
                                         views.dddq_desc,
                                         to_rust_slice(s)); });
        return PathInstance(std::make_unique<PathInstance::Impl>(std::move(instance)));
    }

    // -------------------------------------------------------------------------
    // ProblemInput
    // -------------------------------------------------------------------------

    ProblemInput::ProblemInput(const PathInstance &instance, const Constraints &constraints) noexcept
        : rows_(constraints.impl_ ? constraints.impl_->handle.share() : nullptr),
          instance_(instance.impl_ ? instance.impl_->handle.share() : nullptr),
          has_instance_(true)
    {
    }

    ProblemInput::ProblemInput(const Constraints &constraints) noexcept
        : rows_(constraints.impl_ ? constraints.impl_->handle.share() : nullptr)
    {
    }

    ProblemInput ProblemInput::with_torque_coefficients(const TorqueCoefficients &coefficients) const noexcept
    {
        ProblemInput out = *this;
        out.torque_ = coefficients.impl_ ? coefficients.impl_->handle.share() : nullptr;
        out.has_torque_ = true;
        return out;
    }

    namespace detail
    {

        ProblemInputShares lock_problem_input(const ProblemInput &input) noexcept
        {
            ProblemInputShares out{input.rows_.lock(), no_instance(), no_torque()};
            if (input.has_instance_)
            {
                out.instance = input.instance_.lock();
            }
            if (input.has_torque_)
            {
                out.torque = input.torque_.lock();
            }
            if (!out.rows || !out.instance || !out.torque)
            {
                return ProblemInputShares{};
            }
            return out;
        }

    } // namespace detail

} // namespace copp
