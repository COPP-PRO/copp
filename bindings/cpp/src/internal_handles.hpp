#pragma once

#include <memory>
#include <string>
#include <utility>

#include "rust/cxx.h"
#include "copp/path.hpp"
#include "copp/robot.hpp"
#include "copp/src/ffi/cpp/mod.rs.h"

namespace copp::detail
{

    struct PathState
    {
        explicit PathState(rust::Box<bridge::PathHandle> &&path_in)
            : path(std::move(path_in))
        {
        }

        rust::Box<bridge::PathHandle> path;
    };

    std::shared_ptr<PathState> lock_path_state(const Path &path);
    const void *path_state_handle(const std::shared_ptr<PathState> &state) noexcept;

    template <typename T>
    void delete_erased(void *ptr) noexcept
    {
        delete static_cast<T *>(ptr);
    }

    // Type-erase shared_ptr control blocks so standard-library RTTI descriptors
    // do not retain internal helper type names in stripped release binaries.
    template <typename T, typename... Args>
    std::shared_ptr<T> make_erased_shared(Args &&...args)
    {
        auto raw = std::make_unique<T>(std::forward<Args>(args)...);
        T *ptr = raw.get();
        std::shared_ptr<void> owner(static_cast<void *>(raw.release()), &delete_erased<T>);
        return std::shared_ptr<T>(std::move(owner), ptr);
    }

    // A bridge handle behind a shared owner. A call shares the handle for as
    // long as it runs, so that the handle stays alive even when a user
    // callback destroys the object the call started from. The owner takes the
    // handle back only while no call shares it.
    template <typename Handle>
    class SharedHandle
    {
    public:
        explicit SharedHandle(rust::Box<Handle> &&handle)
            : owner_(make_erased_shared<rust::Box<Handle>>(std::move(handle)))
        {
        }

        // A share of the handle for one call, or for a weak reference.
        std::shared_ptr<const Handle> share() const noexcept
        {
            return std::shared_ptr<const Handle>(owner_, &**owner_);
        }

        // Take the handle back, which ends every weak reference to it; throws
        // `copp::Error` while a running call shares it.
        rust::Box<Handle> take(const char *object)
        {
            if (owner_.use_count() != 1)
            {
                throw Error(Status::invalid_input, std::string(object) + " object is used by a running call");
            }
            rust::Box<Handle> out = std::move(*owner_);
            owner_.reset();
            return out;
        }

    private:
        std::shared_ptr<rust::Box<Handle>> owner_;
    };

    // The handles a solver problem reads, shared for the duration of one call.
    struct SharedProblemInput
    {
        std::shared_ptr<const bridge::RowsHandle> rows;
        std::shared_ptr<const bridge::InstanceHandle> instance;
        std::shared_ptr<const bridge::TorqueHandle> torque;

        // The bridge view of the shared handles; valid while this object is.
        bridge::ProblemInputBridge bridge() const noexcept
        {
            return bridge::ProblemInputBridge{*rows, *instance, *torque};
        }
    };

    // Share the handles a solver problem reads for one call, or throw
    // `copp::Error` with `message` when one of the objects behind them no
    // longer exists.
    inline SharedProblemInput share_problem_input(const ProblemInput &input, const char *message)
    {
        const ProblemInputShares shares = lock_problem_input(input);
        if (!shares.rows)
        {
            throw Error(Status::invalid_input, message);
        }
        return SharedProblemInput{
            std::static_pointer_cast<const bridge::RowsHandle>(shares.rows),
            std::static_pointer_cast<const bridge::InstanceHandle>(shares.instance),
            std::static_pointer_cast<const bridge::TorqueHandle>(shares.torque),
        };
    }

} // namespace copp::detail
