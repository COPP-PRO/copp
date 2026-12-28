#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "rust/cxx.h"
#include "copp/robot.hpp"

namespace copp::bridge
{

// Private owner passed to Rust through `cxx::UniquePtr`.
//
// The Rust robot model owns this object for its whole life and calls back into
// it whenever torque limits or torque objectives need inverse dynamics. The
// mutex keeps user-captured callback state safe when Rust evaluates
// constraints in parallel.
//
// This type is not part of the public C++ API; users provide
// `copp::InverseDynamics`, and `copp::Robot` wraps it in this bridge object.
class CppInverseDynamics final
{
public:
    using InvokeFn = void (*)(
        void *ctx,
        copp::Span<const double> q,
        copp::Span<const double> dq,
        copp::Span<const double> ddq,
        copp::Span<double> tau);

    // `dim` is the expected length of `q`, `dq`, `ddq`, and `tau`.
    CppInverseDynamics(std::size_t dim, std::shared_ptr<void> ctx, InvokeFn invoke);

    std::size_t dim() const noexcept;

    // Evaluate one robot state. The implementation validates all slice lengths
    // before calling the user callback and translates C++ exceptions through cxx.
    void inverse_dynamics(
        rust::Slice<const double> q,
        rust::Slice<const double> dq,
        rust::Slice<const double> ddq,
        rust::Slice<double> tau) const;

private:
    std::size_t dim_ = 0;
    std::shared_ptr<void> ctx_;
    InvokeFn invoke_ = nullptr;
    mutable std::mutex mutex_;
    mutable std::atomic<std::thread::id> owner_tid_{};
};

// Private owner of one function bound, passed to Rust through `cxx::UniquePtr`.
//
// Rust calls `evaluate` whenever a limit that holds the bound becomes
// constraint rows on a station. Copies of a public `copp::Bound` share one
// state, whose mutex serializes calls into the user function; a call that
// re-enters the same function on the same thread fails instead of deadlocking.
class CppBoundFunction final
{
public:
    explicit CppBoundFunction(std::shared_ptr<copp::detail::BoundFunctionState> state);

    // Fill `out`, one value per component, with the bound at `s`. C++
    // exceptions are translated through cxx.
    void evaluate(double s, rust::Slice<double> out) const;

private:
    std::shared_ptr<copp::detail::BoundFunctionState> state_;
};

} // namespace copp::bridge
