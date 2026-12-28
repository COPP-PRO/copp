#include "copp/core.hpp"

// Tiny core facade functions that still need the generated bridge header.
// Most core types are header-only value/view utilities; `version()` crosses
// into Rust so the C++ facade reports the same crate version as other bindings.

#include "rust/cxx.h"
#include "copp/src/ffi/cpp/mod.rs.h"

namespace copp
{
    namespace
    {
        bool has_prefix_before_colon(
            const std::string &message,
            std::size_t colon_pos,
            const char *suffix) noexcept
        {
            const std::size_t suffix_len = std::char_traits<char>::length(suffix);
            return colon_pos >= suffix_len &&
                   message.compare(colon_pos - suffix_len, suffix_len, suffix) == 0;
        }
    } // namespace

    Status classify_bridge_error_message(const std::string &message) noexcept
    {
        const std::size_t colon = message.find(": ");
        if (colon != std::string::npos)
        {
            if (has_prefix_before_colon(message, colon, " reported an infeasibility"))
            {
                return Status::infeasible;
            }
            if (has_prefix_before_colon(message, colon, " reported an unboundedness"))
            {
                return Status::unbounded;
            }
            if (has_prefix_before_colon(
                    message,
                    colon,
                    " reported an error in Clarabel solver") ||
                has_prefix_before_colon(message, colon, " reported an error"))
            {
                return Status::solver_error;
            }
        }

        if (message.find(" reported a failure in Clarabel solver with status ") !=
            std::string::npos)
        {
            return Status::solver_error;
        }

        return Status::invalid_input;
    }

    std::string version()
    {
        const auto value = ::copp::bridge::version();
        return std::string(value.data(), value.size());
    }

} // namespace copp
