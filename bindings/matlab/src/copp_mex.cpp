#include "mex.hpp"
#include "mexAdapter.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "copp/copp.h"

class MexFunction;

extern "C" CoppStatus matlab_path_evaluator_2nd_callback(void *user_data,
                                                          std::size_t dim,
                                                          std::size_t n,
                                                          const double *s,
                                                          double *q,
                                                          double *dq,
                                                          double *ddq);

extern "C" CoppStatus matlab_path_evaluator_3rd_callback(void *user_data,
                                                          std::size_t dim,
                                                          std::size_t n,
                                                          const double *s,
                                                          double *q,
                                                          double *dq,
                                                          double *ddq,
                                                          double *dddq);
extern "C" CoppStatus matlab_inverse_dynamics_callback(void *user_data,
                                                       std::size_t dim,
                                                       const double *q,
                                                       const double *dq,
                                                       const double *ddq,
                                                       double *tau);
extern "C" CoppStatus matlab_bound_callback(void *user_data, double s, double *out, std::size_t len);

namespace
{
    using matlab::data::Array;
    using matlab::data::ArrayFactory;
    using matlab::data::ArrayType;
    using matlab::data::CharArray;
    using matlab::data::MATLABString;
    using matlab::data::TypedArray;
    using matlab::mex::ArgumentList;

    enum class ValuePolicy
    {
        // Inputs such as s, q, dq, ddq, and solver boundary values must be
        // finite because Rust core validation is intentionally not duplicated
        // at every low-level C ABI boundary.
        FiniteOnly,

        // Limit upper/lower bounds may use +Inf/-Inf for open bounds, but NaN
        // is never meaningful and is rejected before reaching the C ABI.
        AllowInfinity,

        // exceed_topp2 / exceed_topp3 document returning NaN on non-finite
        // profile inputs instead of throwing InvalidArgument.
        AllowNonFinite,
    };

    enum class HandleKind
    {
        // Native CoppPath handle owned by the MEX registry.
        Path,

        // Native CoppRobot handle owned by the MEX registry.
        Robot,

        // Native CoppPathInstance handle owned by the MEX registry.
        PathInstance,

        // Native CoppConstraints handle owned by the MEX registry.
        Constraints,

        // Native CoppLimitSet handle owned by the MEX registry.
        LimitSet,

        // Native CoppScpSolver handle owned by the MEX registry.
        ScpSolver,
    };

    struct HandleBorrowState
    {
        // Active callback / native execution borrow count. Stored behind a
        // shared_ptr so creating new handles inside MATLAB callbacks (which may
        // rehash handles_) can never invalidate borrow guards on the stack.
        std::uint32_t active_borrows = 0;

        // True while Rust holds an exclusive &mut borrow on the native handle.
        bool exclusive_borrow = false;

        // Active callback recursion depth on this handle; blocks shared-borrow
        // solver re-entry inside callbacks so recursive copp2 calls cannot stack overflow.
        std::uint32_t callback_depth = 0;
    };

    class ScopedHandleCallbackDepth
    {
    public:
        explicit ScopedHandleCallbackDepth(std::shared_ptr<HandleBorrowState> state) noexcept
            : state_(std::move(state))
        {
            if (state_)
            {
                ++state_->callback_depth;
            }
        }

        ScopedHandleCallbackDepth(const ScopedHandleCallbackDepth &) = delete;
        ScopedHandleCallbackDepth &operator=(const ScopedHandleCallbackDepth &) = delete;

        ~ScopedHandleCallbackDepth()
        {
            if (state_ && state_->callback_depth > 0)
            {
                --state_->callback_depth;
            }
        }

    private:
        std::shared_ptr<HandleBorrowState> state_;
    };

    class ScopedHandleBorrow
    {
    public:
        ScopedHandleBorrow() noexcept = default;

        ScopedHandleBorrow(std::shared_ptr<HandleBorrowState> state, bool exclusive) noexcept
            : state_(std::move(state)), exclusive_(exclusive)
        {
            if (state_)
            {
                ++state_->active_borrows;
                if (exclusive_)
                {
                    state_->exclusive_borrow = true;
                }
            }
        }

        ScopedHandleBorrow(ScopedHandleBorrow &&other) noexcept
            : state_(std::move(other.state_)), exclusive_(other.exclusive_)
        {
            other.exclusive_ = false;
        }

        ScopedHandleBorrow &operator=(ScopedHandleBorrow &&other) noexcept
        {
            if (this != &other)
            {
                reset();
                state_ = std::move(other.state_);
                exclusive_ = other.exclusive_;
                other.exclusive_ = false;
            }
            return *this;
        }
        ScopedHandleBorrow(const ScopedHandleBorrow &) = delete;
        ScopedHandleBorrow &operator=(const ScopedHandleBorrow &) = delete;

        ~ScopedHandleBorrow()
        {
            reset();
        }

    private:
        void reset() noexcept
        {
            if (state_)
            {
                if (exclusive_)
                {
                    state_->exclusive_borrow = false;
                }
                --state_->active_borrows;
                state_.reset();
                exclusive_ = false;
            }
        }

        std::shared_ptr<HandleBorrowState> state_;
        bool exclusive_ = false;
    };

    struct BorrowedHandle
    {
        void *ptr = nullptr;
        std::size_t dim = 0;
        ScopedHandleBorrow guard;
    };

    struct CallbackContext
    {
        // Back-pointer into this live MEX gateway, used by C callbacks to call
        // MATLAB function handles through MATLABEngine::feval.
        MexFunction *owner;

        // Borrow state of the handle that the MATLAB callback was given to.
        // Path instances that share the callback see through it that the
        // callback is running.
        std::shared_ptr<HandleBorrowState> borrow_state;

        CallbackContext(MexFunction *owner_, std::shared_ptr<HandleBorrowState> borrow_state_)
            : owner(owner_),
              borrow_state(std::move(borrow_state_))
        {
        }
    };

    struct PathCallbackContext : CallbackContext
    {
        // MATLAB evaluator callbacks are kept alive here for as long as the
        // native CoppPath, or a path instance that shares it, may call the C
        // callback/user_data pair.
        Array evaluator_2nd;
        Array evaluator_3rd;
        bool has_evaluator_2nd;
        bool has_evaluator_3rd;

        PathCallbackContext(
            MexFunction *owner_,
            std::shared_ptr<HandleBorrowState> borrow_state_,
            Array evaluator_2nd_,
            Array evaluator_3rd_,
            bool has_evaluator_2nd_,
            bool has_evaluator_3rd_)
            : CallbackContext(owner_, std::move(borrow_state_)),
              evaluator_2nd(std::move(evaluator_2nd_)),
              evaluator_3rd(std::move(evaluator_3rd_)),
              has_evaluator_2nd(has_evaluator_2nd_),
              has_evaluator_3rd(has_evaluator_3rd_)
        {
        }
    };

    struct RobotDynamicsCallbackContext : CallbackContext
    {
        // MATLAB inverse-dynamics callback retained for as long as the native
        // CoppRobot, or a path instance that shares it, may call the C
        // callback/user_data pair. A path instance calls it when it turns
        // torque limits into constraint rows and for torque objectives.
        Array callback;

        RobotDynamicsCallbackContext(
            MexFunction *owner_,
            std::shared_ptr<HandleBorrowState> borrow_state_,
            Array callback_)
            : CallbackContext(owner_, std::move(borrow_state_)),
              callback(std::move(callback_))
        {
        }
    };

    struct BoundCallbackContext : CallbackContext
    {
        // MATLAB function of a function bound. The limit set that holds the
        // limit calls the C callback/user_data pair whenever it turns the
        // limit into constraint rows on the stations of a path instance, so
        // this context lives as long as that limit set and its copies.
        Array callback;

        BoundCallbackContext(
            MexFunction *owner_,
            std::shared_ptr<HandleBorrowState> borrow_state_,
            Array callback_)
            : CallbackContext(owner_, std::move(borrow_state_)),
              callback(std::move(callback_))
        {
        }
    };

    struct HandleEntry
    {
        // Runtime type tag used to reject an id of the wrong kind, such as a
        // Robot id where a PathInstance id is expected.
        HandleKind kind;

        // Opaque native pointer. It is freed only through free_entry().
        void *ptr;

        // Cached immutable dimension for Robot/Path/PathInstance handles when
        // known at creation time, enabling lock/alias-free dimension queries.
        std::size_t dim = 0;

        // Heap-allocated borrow state immune to handles_ container rehashing.
        std::shared_ptr<HandleBorrowState> borrow_state = std::make_shared<HandleBorrowState>();

        // MATLAB callback contexts that the native handle may call through C
        // callback/user_data pairs: path evaluators, inverse dynamics, and
        // function bounds. A path instance shares its robot and its path, so
        // its entry holds their contexts too, and they outlive the Robot and
        // Path handles. A limit set holds the contexts of its function bounds.
        std::vector<std::shared_ptr<CallbackContext>> callbacks;
    };

    struct NumericMatrix
    {
        // Column-major double copy of a MATLAB numeric matrix.
        //
        // The Data API may receive single or double arrays. We normalize to
        // double so C ABI calls can always receive CoppMatrixViewF64. MATLAB's
        // iteration order preserves column-major logical order for ordinary
        // arrays, matching CoppMatrixViewF64 with leading_dim = rows.
        std::vector<double> values;

        // Logical row and column count exposed to the C ABI.
        std::size_t rows = 0;
        std::size_t cols = 0;

        CoppMatrixViewF64 view() const
        {
            return CoppMatrixViewF64{
                values.empty() ? nullptr : values.data(),
                rows,
                cols,
                COPP_MATRIX_LAYOUT_COLUMN_MAJOR,
                rows,
            };
        }
    };

    struct PathDerivativeInputs
    {
        // Sampled path derivatives with respect to s, dim-by-N each. dddq is
        // 0-by-0 when the caller has no third derivative.
        NumericMatrix q;
        NumericMatrix dq;
        NumericMatrix ddq;
        NumericMatrix dddq;
    };

    struct LimitStorage
    {
        // Values of the bounds of one limit call. The CoppBound slices point
        // into these buffers until the C ABI call returns; std::deque keeps
        // earlier buffers in place while later ones are added.
        std::deque<std::vector<double>> buffers;

        // Contexts of the function bounds of the call. The limit set that
        // holds the limit adopts them once the call succeeds.
        std::vector<std::shared_ptr<CallbackContext>> callbacks;
    };

    struct ObjectiveStorage
    {
        // Temporary borrowed objective descriptors for one solver call.
        //
        // The descriptor slices point into alpha/beta/normalize below, so this
        // storage object must stay alive until the C ABI solve returns.
        std::vector<double> alpha;
        std::vector<double> beta;
        std::vector<double> normalize;
        std::vector<CoppObjective> objectives;
    };

    bool vec_f64_non_empty(const CoppVecF64 &v) noexcept
    {
        return v.data != nullptr || v.len != 0 || v.capacity != 0;
    }

    bool vec_usize_non_empty(const CoppVecUsize &v) noexcept
    {
        return v.data != nullptr || v.len != 0 || v.capacity != 0;
    }

    bool matrix_f64_non_empty(const CoppMatrixF64 &m) noexcept
    {
        return m.data != nullptr || m.rows != 0 || m.cols != 0 || m.capacity != 0;
    }

    bool profile_3rd_non_empty(const CoppProfile3rd &p) noexcept
    {
        return vec_f64_non_empty(p.a) || vec_f64_non_empty(p.b);
    }

    class CoppVecGuard
    {
    public:
        // Owned C ABI vector result. The destructor releases the buffer exactly
        // once with copp_vec_f64_free, skipping empty guards so error paths
        // preserve copp_last_error_message().
        CoppVecF64 value{nullptr, 0, 0};

        ~CoppVecGuard()
        {
            if (vec_f64_non_empty(value))
            {
                copp_vec_f64_free(value);
            }
        }

        CoppVecGuard() = default;
        CoppVecGuard(const CoppVecGuard &) = delete;
        CoppVecGuard &operator=(const CoppVecGuard &) = delete;
    };

    class CoppMatrixGuard
    {
    public:
        // Owned C ABI matrix result. The destructor releases the native buffer
        // exactly once after it has been copied into a MATLAB array.
        CoppMatrixF64 value{nullptr, 0, 0, 0};

        ~CoppMatrixGuard()
        {
            if (matrix_f64_non_empty(value))
            {
                copp_matrix_f64_free(value);
            }
        }

        CoppMatrixGuard() = default;
        CoppMatrixGuard(const CoppMatrixGuard &) = delete;
        CoppMatrixGuard &operator=(const CoppMatrixGuard &) = delete;
    };

    class CoppReachSet2Guard
    {
    public:
        // Owned TOPP2 reach-set result with paired a_max/a_min buffers.
        CoppReachSet2Result value{{nullptr, 0, 0}, {nullptr, 0, 0}};

        ~CoppReachSet2Guard()
        {
            if (vec_f64_non_empty(value.a_max) || vec_f64_non_empty(value.a_min))
            {
                copp_reach_set2_result_free(value);
            }
        }

        CoppReachSet2Guard() = default;
        CoppReachSet2Guard(const CoppReachSet2Guard &) = delete;
        CoppReachSet2Guard &operator=(const CoppReachSet2Guard &) = delete;
    };

    class Copp2SocpResultGuard
    {
    public:
        // Owned expert SOCP result. The C ABI writes an empty result before
        // solving, so skipping empty guards preserves TLS last_error on unwind.
        Copp2SocpResult value{};

        ~Copp2SocpResultGuard()
        {
            if (vec_f64_non_empty(value.a) || vec_f64_non_empty(value.x) ||
                vec_f64_non_empty(value.z) || vec_f64_non_empty(value.s) ||
                vec_f64_non_empty(value.objective_terms))
            {
                copp2_socp_result_free(value);
            }
        }

        Copp2SocpResultGuard() = default;
        Copp2SocpResultGuard(const Copp2SocpResultGuard &) = delete;
        Copp2SocpResultGuard &operator=(const Copp2SocpResultGuard &) = delete;
    };

    class CoppProfile3rdGuard
    {
    public:
        // Owned third-order profile result. Both a and b are freed together.
        CoppProfile3rd value{{nullptr, 0, 0}, {nullptr, 0, 0}, 0, 0};

        ~CoppProfile3rdGuard()
        {
            if (profile_3rd_non_empty(value))
            {
                copp_profile_3rd_free(value);
            }
        }

        CoppProfile3rdGuard() = default;
        CoppProfile3rdGuard(const CoppProfile3rdGuard &) = delete;
        CoppProfile3rdGuard &operator=(const CoppProfile3rdGuard &) = delete;
    };

    class Copp3SocpResultGuard
    {
    public:
        Copp3SocpResult value{};

        ~Copp3SocpResultGuard()
        {
            if (profile_3rd_non_empty(value.profile) || vec_f64_non_empty(value.x) ||
                vec_f64_non_empty(value.z) || vec_f64_non_empty(value.s) ||
                vec_f64_non_empty(value.objective_terms))
            {
                copp3_socp_result_free(value);
            }
        }

        Copp3SocpResultGuard() = default;
        Copp3SocpResultGuard(const Copp3SocpResultGuard &) = delete;
        Copp3SocpResultGuard &operator=(const Copp3SocpResultGuard &) = delete;
    };

    class CoppSmoothingReportGuard
    {
    public:
        // Owned waypoint-fitting report. The C ABI writes an empty report for
        // non-fitted paths, and skipping empty guards preserves TLS last_error.
        CoppSmoothingReport value{};

        ~CoppSmoothingReportGuard()
        {
            if (vec_usize_non_empty(value.axes) || vec_f64_non_empty(value.max_errors))
            {
                copp_smoothing_report_free(value);
            }
        }

        CoppSmoothingReportGuard() = default;
        CoppSmoothingReportGuard(const CoppSmoothingReportGuard &) = delete;
        CoppSmoothingReportGuard &operator=(const CoppSmoothingReportGuard &) = delete;
    };

    const char *safe_cstr(const char *value)
    {
        return value == nullptr ? "" : value;
    }

    constexpr std::size_t kClarabelSettingsArgCount = 39;
    constexpr std::size_t kClarabelOptionsArgCount = 6 + kClarabelSettingsArgCount;

    const double *slice_data(const std::vector<double> &values)
    {
        return values.empty() ? nullptr : values.data();
    }

    bool is_vector_shape(const Array &array)
    {
        const auto dims = array.getDimensions();
        if (dims.empty())
        {
            return true;
        }
        if (dims.size() == 1)
        {
            return true;
        }
        if (dims.size() == 2)
        {
            return (dims[0] == 0 && dims[1] == 0) || dims[0] == 1 || dims[1] == 1;
        }
        return false;
    }

    std::uint32_t make_instance_tag(const void *self_ptr) noexcept
    {
        std::uint64_t seed = 0x9e3779b97f4a7c15ULL;
        try
        {
            std::random_device rd;
            seed ^= (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
        }
        catch (...)
        {
        }
        const auto now = static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        seed ^= now ^ reinterpret_cast<std::uintptr_t>(self_ptr);
        seed ^= seed >> 33;
        seed *= 0xff51afd7ed558ccdULL;
        seed ^= seed >> 33;
        const std::uint32_t tag = static_cast<std::uint32_t>(seed ^ (seed >> 32));
        return tag == 0 ? 1U : tag;
    }

    std::string lower_ascii(std::string value)
    {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return value;
    }

    const char *kind_name(HandleKind kind)
    {
        switch (kind)
        {
        case HandleKind::Path:
            return "Path";
        case HandleKind::Robot:
            return "Robot";
        case HandleKind::PathInstance:
            return "PathInstance";
        case HandleKind::Constraints:
            return "Constraints";
        case HandleKind::LimitSet:
            return "LimitSet";
        case HandleKind::ScpSolver:
            return "ScpSolver";
        }
        return "unknown";
    }

    std::string u16_to_utf8(const std::u16string &input)
    {
        std::string out;
        out.reserve(input.size());
        for (std::size_t i = 0; i < input.size(); ++i)
        {
            std::uint32_t cp = static_cast<std::uint16_t>(input[i]);
            if (cp >= 0xD800u && cp <= 0xDBFFu)
            {
                if (i + 1 < input.size())
                {
                    const std::uint32_t low = static_cast<std::uint16_t>(input[i + 1]);
                    if (low >= 0xDC00u && low <= 0xDFFFu)
                    {
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                        ++i;
                    }
                    else
                    {
                        cp = 0xFFFDu;
                    }
                }
                else
                {
                    cp = 0xFFFDu;
                }
            }
            else if (cp >= 0xDC00u && cp <= 0xDFFFu)
            {
                cp = 0xFFFDu;
            }

            if (cp <= 0x7Fu)
            {
                out.push_back(static_cast<char>(cp));
            }
            else if (cp <= 0x7FFu)
            {
                out.push_back(static_cast<char>(0xC0u | ((cp >> 6u) & 0x1Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
            else if (cp <= 0xFFFFu)
            {
                out.push_back(static_cast<char>(0xE0u | ((cp >> 12u) & 0x0Fu)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
            else
            {
                out.push_back(static_cast<char>(0xF0u | ((cp >> 18u) & 0x07u)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        }
        return out;
    }

    std::u16string utf8_to_u16(const std::string &input)
    {
        std::u16string out;
        out.reserve(input.size());
        const auto append_cp = [&out](std::uint32_t cp) {
            if (cp <= 0xFFFFu)
            {
                out.push_back(static_cast<char16_t>(cp));
            }
            else
            {
                cp -= 0x10000u;
                out.push_back(static_cast<char16_t>(0xD800u + (cp >> 10u)));
                out.push_back(static_cast<char16_t>(0xDC00u + (cp & 0x3FFu)));
            }
        };
        const std::size_t n = input.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            const std::uint8_t b0 = static_cast<std::uint8_t>(input[i]);
            if (b0 <= 0x7Fu)
            {
                out.push_back(static_cast<char16_t>(b0));
            }
            else if ((b0 & 0xE0u) == 0xC0u)
            {
                if (i + 1 < n)
                {
                    const std::uint8_t b1 = static_cast<std::uint8_t>(input[i + 1]);
                    if ((b1 & 0xC0u) == 0x80u)
                    {
                        const std::uint32_t cp =
                            (static_cast<std::uint32_t>(b0 & 0x1Fu) << 6u) |
                            static_cast<std::uint32_t>(b1 & 0x3Fu);
                        if (cp >= 0x80u)
                        {
                            append_cp(cp);
                            ++i;
                            continue;
                        }
                    }
                }
                append_cp(0xFFFDu);
            }
            else if ((b0 & 0xF0u) == 0xE0u)
            {
                if (i + 2 < n)
                {
                    const std::uint8_t b1 = static_cast<std::uint8_t>(input[i + 1]);
                    const std::uint8_t b2 = static_cast<std::uint8_t>(input[i + 2]);
                    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u)
                    {
                        const std::uint32_t cp =
                            (static_cast<std::uint32_t>(b0 & 0x0Fu) << 12u) |
                            (static_cast<std::uint32_t>(b1 & 0x3Fu) << 6u) |
                            static_cast<std::uint32_t>(b2 & 0x3Fu);
                        if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu))
                        {
                            append_cp(cp);
                            i += 2;
                            continue;
                        }
                    }
                }
                append_cp(0xFFFDu);
            }
            else if ((b0 & 0xF8u) == 0xF0u)
            {
                if (i + 3 < n)
                {
                    const std::uint8_t b1 = static_cast<std::uint8_t>(input[i + 1]);
                    const std::uint8_t b2 = static_cast<std::uint8_t>(input[i + 2]);
                    const std::uint8_t b3 = static_cast<std::uint8_t>(input[i + 3]);
                    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u)
                    {
                        const std::uint32_t cp =
                            (static_cast<std::uint32_t>(b0 & 0x07u) << 18u) |
                            (static_cast<std::uint32_t>(b1 & 0x3Fu) << 12u) |
                            (static_cast<std::uint32_t>(b2 & 0x3Fu) << 6u) |
                            static_cast<std::uint32_t>(b3 & 0x3Fu);
                        if (cp >= 0x10000u && cp <= 0x10FFFFu)
                        {
                            append_cp(cp);
                            i += 3;
                            continue;
                        }
                    }
                }
                append_cp(0xFFFDu);
            }
            else
            {
                append_cp(0xFFFDu);
            }
        }
        return out;
    }

} // namespace

// Private MEX gateway for the MATLAB package.
//
// MATLAB users should call package functions and classes such as
// copp.Robot, copp.Path, copp.LimitSet, copp.PathInstance,
// and copp.solver.topp2_ra.solve. Those
// wrappers call this single internal gateway with command strings. The command
// strings form the private MATLAB-to-MEX contract:
//
//   version
//       Return the native library version string.
//   last_error
//       Return the current native last-error status and detail message.
//   clarabel_default_options
//       Return shared Clarabel defaults as MATLAB scalars.
//   is_valid, release
//       Inspect or release MEX-registry handles.
//   path_from_line_segment, path_from_polyline_legs
//   path_from_waypoints, path_dim, path_s_range
//       Construct and query native CoppPath handles.
//   path_from_waypoints_fitting, path_smoothing_report
//       Construct tolerance-fitted waypoint paths and read their report.
//   path_from_evaluator_2nd, path_from_evaluator_3rd
//       Construct callback-backed native CoppPath handles.
//   path_evaluate_q, path_evaluate_up_to_2nd, path_evaluate_up_to_3rd
//       Evaluate native CoppPath handles and copy derivative matrices.
//   robot_create, robot_dim, robot_config
//       Construct and query native CoppRobot models.
//   robot_track_path, robot_track_derivatives
//       Track a path with a robot, creating a native CoppPathInstance.
//   instance_dim, instance_len, instance_s, instance_idx_s_start,
//   instance_set_idx_s_start, instance_source, instance_eval,
//   instance_path_regularity_tol, instance_set_path_regularity_tol,
//   instance_check_path_regularity, instance_generate_constraints, instance_torque_coefficients
//       Query and evaluate path instances, and turn limit sets into
//       constraint rows on their stations. The setters run only on a path
//       instance that track has just created.
//   limit_set_create, limit_set_add_kinematic, limit_set_add_dynamic,
//   limit_set_is_empty, limit_set_clone
//       Collect limits in native CoppLimitSet handles.
//   constraints_create, constraints_add_limits, constraints_append_s,
//   constraints_add_raw_1st, constraints_add_raw_2nd, constraints_add_raw_3rd,
//   constraints_clear, constraints_pop_front_n, constraints_pop_back_n,
//   constraints_pop_front_until, constraints_pop_back_until
//       Build native CoppConstraints handles from limit sets or raw rows.
//   constraints_len, constraints_is_empty, constraints_idx_s_range,
//   constraints_s_values, constraints_amax_values, constraints_exceed_topp2,
//   constraints_exceed_topp3
//       Query the rows of a constraints handle.
//   topp2_ra_solve
//       Solve TOPP2-RA over constraint rows, optionally with the path
//       instance behind them. Every solver takes the problem input as
//       [instance_id, constraints_id], with instance_id zero for none.
//   reach_set2_backward, reach_set2_bidirectional
//       Compute second-order reachable intervals.
//   copp2_socp_solve, copp2_socp_solve_expert
//       Solve COPP2 over borrowed rows and an objective list.
//   topp3_lp_solve, topp3_socp_solve, topp3_lp_solve_expert,
//   topp3_socp_solve_expert
//       Solve TOPP3 Clarabel problems over borrowed rows.
//   copp3_socp_solve, copp3_socp_solve_expert
//       Solve COPP3 over borrowed rows and an objective list.
//   a_to_b_topp2, s_to_t_topp2, t_to_s_topp2_uniform, t_to_s_topp2_samples
//   s_to_t_topp3, t_to_s_topp3_uniform, t_to_s_topp3_samples
//       Convert and sample second- and third-order profiles.
//   force_positive_a_3rd
//       Attempt local repairs of interpolated a(s) on a copy of the profile.
//   scp_solver_*
//       Solve a third-order problem over a whole station interval by
//       sequential convex programming; see scp.inc.
//
// All native resources are owned by this MEX instance. MATLAB receives only
// uint64 registry ids, never raw pointers.
class MexFunction : public matlab::mex::Function
{
public:
    MexFunction() : matlab_(getEngine()), instance_tag_(make_instance_tag(this))
    {
    }

    ~MexFunction() override
    {
        for (auto &item : handles_)
        {
            free_entry(item.second);
        }
        handles_.clear();
    }

    void operator()(ArgumentList outputs, ArgumentList inputs) override
    {
        try
        {
            dispatch_command(outputs, inputs);
        }
        catch (const matlab::engine::MATLABException &)
        {
            throw;
        }
        catch (const std::exception &error)
        {
            const char *what = error.what();
            throw_error(
                "copp:NativeError",
                (what != nullptr && what[0] != '\0') ? std::string(what)
                                                     : std::string("Unexpected native exception in COPP MEX gateway."));
        }
        catch (...)
        {
            throw_error("copp:NativeError", "Unknown native exception in COPP MEX gateway.");
        }
    }

    void dispatch_command(ArgumentList &outputs, ArgumentList &inputs)
    {
        ScopedErrorFrame error_frame(error_stack_);
        if (inputs.empty())
        {
            throw_error("copp:InvalidArgument", "Missing MEX command.");
        }

        const std::string command = command_string(inputs[0]);
        if (command == "version")
        {
            version(outputs, inputs);
            return;
        }
        if (command == "last_error")
        {
            last_error(outputs, inputs);
            return;
        }
        if (command == "clarabel_default_options")
        {
            clarabel_default_options(outputs, inputs);
            return;
        }
        if (command == "is_valid")
        {
            is_valid(outputs, inputs);
            return;
        }
        if (command == "release")
        {
            release(outputs, inputs);
            return;
        }
        if (command == "clear_all")
        {
            clear_all(outputs, inputs);
            return;
        }
        if (command == "path_from_line_segment")
        {
            ensure_mex_pinned();
            path_from_line_segment(outputs, inputs);
            return;
        }
        if (command == "path_from_polyline_legs")
        {
            ensure_mex_pinned();
            path_from_polyline_legs(outputs, inputs);
            return;
        }
        if (command == "path_from_waypoints")
        {
            ensure_mex_pinned();
            path_from_waypoints(outputs, inputs);
            return;
        }
        if (command == "path_from_waypoints_fitting")
        {
            ensure_mex_pinned();
            path_from_waypoints_fitting(outputs, inputs);
            return;
        }
        if (command == "path_smoothing_report")
        {
            ensure_mex_pinned();
            path_smoothing_report(outputs, inputs);
            return;
        }
        if (command == "path_from_evaluator_2nd")
        {
            ensure_mex_pinned();
            path_from_evaluator_2nd(outputs, inputs);
            return;
        }
        if (command == "path_from_evaluator_3rd")
        {
            ensure_mex_pinned();
            path_from_evaluator_3rd(outputs, inputs);
            return;
        }
        if (command == "path_dim")
        {
            ensure_mex_pinned();
            path_dim(outputs, inputs);
            return;
        }
        if (command == "path_s_range")
        {
            ensure_mex_pinned();
            path_s_range(outputs, inputs);
            return;
        }
        if (command == "path_evaluate_q")
        {
            ensure_mex_pinned();
            path_evaluate_q(outputs, inputs);
            return;
        }
        if (command == "path_evaluate_up_to_2nd")
        {
            ensure_mex_pinned();
            path_evaluate_up_to_2nd(outputs, inputs);
            return;
        }
        if (command == "path_evaluate_up_to_3rd")
        {
            ensure_mex_pinned();
            path_evaluate_up_to_3rd(outputs, inputs);
            return;
        }
        if (command == "robot_create")
        {
            ensure_mex_pinned();
            robot_create(outputs, inputs);
            return;
        }
        if (command == "robot_dim")
        {
            ensure_mex_pinned();
            robot_dim(outputs, inputs);
            return;
        }
        if (command == "robot_config")
        {
            ensure_mex_pinned();
            robot_config(outputs, inputs);
            return;
        }
        if (command == "robot_track_path")
        {
            ensure_mex_pinned();
            robot_track_path(outputs, inputs);
            return;
        }
        if (command == "robot_track_derivatives")
        {
            ensure_mex_pinned();
            robot_track_derivatives(outputs, inputs);
            return;
        }
        if (command == "instance_dim")
        {
            ensure_mex_pinned();
            instance_dim(outputs, inputs);
            return;
        }
        if (command == "instance_len")
        {
            ensure_mex_pinned();
            instance_len(outputs, inputs);
            return;
        }
        if (command == "instance_s")
        {
            ensure_mex_pinned();
            instance_s(outputs, inputs);
            return;
        }
        if (command == "instance_idx_s_start")
        {
            ensure_mex_pinned();
            instance_idx_s_start(outputs, inputs);
            return;
        }
        if (command == "instance_set_idx_s_start")
        {
            ensure_mex_pinned();
            instance_set_idx_s_start(outputs, inputs);
            return;
        }
        if (command == "instance_source")
        {
            ensure_mex_pinned();
            instance_source(outputs, inputs);
            return;
        }
        if (command == "instance_torque_coefficients")
        {
            ensure_mex_pinned();
            instance_torque_coefficients(outputs, inputs);
            return;
        }
        if (command == "instance_generate_constraints")
        {
            ensure_mex_pinned();
            instance_generate_constraints(outputs, inputs);
            return;
        }
        if (command == "instance_eval")
        {
            ensure_mex_pinned();
            instance_eval(outputs, inputs);
            return;
        }
        if (command == "instance_path_regularity_tol")
        {
            ensure_mex_pinned();
            instance_path_regularity_tol(outputs, inputs);
            return;
        }
        if (command == "instance_set_path_regularity_tol")
        {
            ensure_mex_pinned();
            instance_set_path_regularity_tol(outputs, inputs);
            return;
        }
        if (command == "instance_check_path_regularity")
        {
            ensure_mex_pinned();
            instance_check_path_regularity(outputs, inputs);
            return;
        }
        if (command == "limit_set_create")
        {
            ensure_mex_pinned();
            limit_set_create(outputs, inputs);
            return;
        }
        if (command == "limit_set_add_kinematic")
        {
            ensure_mex_pinned();
            limit_set_add_kinematic(outputs, inputs);
            return;
        }
        if (command == "limit_set_add_dynamic")
        {
            ensure_mex_pinned();
            limit_set_add_dynamic(outputs, inputs);
            return;
        }
        if (command == "limit_set_is_empty")
        {
            ensure_mex_pinned();
            limit_set_is_empty(outputs, inputs);
            return;
        }
        if (command == "limit_set_clone")
        {
            ensure_mex_pinned();
            limit_set_clone(outputs, inputs);
            return;
        }
        if (command == "constraints_create")
        {
            ensure_mex_pinned();
            constraints_create(outputs, inputs);
            return;
        }
        if (command == "constraints_add_limits")
        {
            ensure_mex_pinned();
            constraints_add_limits(outputs, inputs);
            return;
        }
        if (command == "constraints_append_s")
        {
            ensure_mex_pinned();
            constraints_append_s(outputs, inputs);
            return;
        }
        if (command == "constraints_add_raw_1st")
        {
            ensure_mex_pinned();
            constraints_add_raw_1st(outputs, inputs);
            return;
        }
        if (command == "constraints_add_raw_2nd")
        {
            ensure_mex_pinned();
            constraints_add_raw_2nd(outputs, inputs);
            return;
        }
        if (command == "constraints_add_raw_3rd")
        {
            ensure_mex_pinned();
            constraints_add_raw_3rd(outputs, inputs);
            return;
        }
        if (command == "constraints_clear")
        {
            ensure_mex_pinned();
            constraints_clear(outputs, inputs);
            return;
        }
        if (command == "constraints_pop_front_n")
        {
            ensure_mex_pinned();
            constraints_pop_n(outputs, inputs, true);
            return;
        }
        if (command == "constraints_pop_back_n")
        {
            ensure_mex_pinned();
            constraints_pop_n(outputs, inputs, false);
            return;
        }
        if (command == "constraints_pop_front_until")
        {
            ensure_mex_pinned();
            constraints_pop_until(outputs, inputs, true);
            return;
        }
        if (command == "constraints_pop_back_until")
        {
            ensure_mex_pinned();
            constraints_pop_until(outputs, inputs, false);
            return;
        }
        if (command == "constraints_len")
        {
            ensure_mex_pinned();
            constraints_len(outputs, inputs);
            return;
        }
        if (command == "constraints_is_empty")
        {
            ensure_mex_pinned();
            constraints_is_empty(outputs, inputs);
            return;
        }
        if (command == "constraints_idx_s_range")
        {
            ensure_mex_pinned();
            constraints_idx_s_range(outputs, inputs);
            return;
        }
        if (command == "constraints_s_values")
        {
            ensure_mex_pinned();
            constraints_values(outputs, inputs, false);
            return;
        }
        if (command == "constraints_amax_values")
        {
            ensure_mex_pinned();
            constraints_values(outputs, inputs, true);
            return;
        }
        if (command == "constraints_exceed_topp2")
        {
            ensure_mex_pinned();
            constraints_exceed_topp2(outputs, inputs);
            return;
        }
        if (command == "constraints_exceed_topp3")
        {
            ensure_mex_pinned();
            constraints_exceed_topp3(outputs, inputs);
            return;
        }
        if (command == "topp2_ra_solve")
        {
            ensure_mex_pinned();
            topp2_ra_solve(outputs, inputs);
            return;
        }
        if (command == "reach_set2_backward")
        {
            ensure_mex_pinned();
            reach_set2(outputs, inputs, false);
            return;
        }
        if (command == "reach_set2_bidirectional")
        {
            ensure_mex_pinned();
            reach_set2(outputs, inputs, true);
            return;
        }
        if (command == "copp2_socp_solve")
        {
            ensure_mex_pinned();
            copp2_socp_solve(outputs, inputs);
            return;
        }
        if (command == "copp2_socp_solve_expert")
        {
            ensure_mex_pinned();
            copp2_socp_solve_expert(outputs, inputs);
            return;
        }
        if (command == "copp3_socp_solve")
        {
            ensure_mex_pinned();
            copp3_socp_solve(outputs, inputs);
            return;
        }
        if (command == "copp3_socp_solve_expert")
        {
            ensure_mex_pinned();
            copp3_socp_solve_expert(outputs, inputs);
            return;
        }
        if (command == "a_to_b_topp2")
        {
            ensure_mex_pinned();
            a_to_b_topp2(outputs, inputs);
            return;
        }
        if (command == "s_to_t_topp2")
        {
            ensure_mex_pinned();
            s_to_t_topp2(outputs, inputs);
            return;
        }
        if (command == "t_to_s_topp2_uniform")
        {
            ensure_mex_pinned();
            t_to_s_topp2_uniform(outputs, inputs);
            return;
        }
        if (command == "t_to_s_topp2_samples")
        {
            ensure_mex_pinned();
            t_to_s_topp2_samples(outputs, inputs);
            return;
        }
        if (command == "topp3_lp_solve")
        {
            ensure_mex_pinned();
            topp3_solve(outputs, inputs, false);
            return;
        }
        if (command == "topp3_socp_solve")
        {
            ensure_mex_pinned();
            topp3_solve(outputs, inputs, true);
            return;
        }
        if (command == "topp3_lp_solve_expert")
        {
            ensure_mex_pinned();
            topp3_solve_expert(outputs, inputs, false);
            return;
        }
        if (command == "topp3_socp_solve_expert")
        {
            ensure_mex_pinned();
            topp3_solve_expert(outputs, inputs, true);
            return;
        }
        if (command == "s_to_t_topp3")
        {
            ensure_mex_pinned();
            s_to_t_topp3(outputs, inputs);
            return;
        }
        if (command == "t_to_s_topp3_uniform")
        {
            ensure_mex_pinned();
            t_to_s_topp3_uniform(outputs, inputs);
            return;
        }
        if (command == "t_to_s_topp3_samples")
        {
            ensure_mex_pinned();
            t_to_s_topp3_samples(outputs, inputs);
            return;
        }
        if (command == "force_positive_a_3rd")
        {
            ensure_mex_pinned();
            force_positive_a_3rd(outputs, inputs);
            return;
        }

        if (dispatch_scp(command, outputs, inputs))
        {
            return;
        }

        throw_error("copp:InvalidArgument", "Unknown MEX command: " + command + ".");
    }

    CoppStatus evaluate_callback_2nd(PathCallbackContext *context,
                                     std::size_t dim,
                                     std::size_t n,
                                     const double *s,
                                     double *q,
                                     double *dq,
                                     double *ddq) noexcept
    {
        try
        {
            if (context == nullptr || !context->has_evaluator_2nd)
            {
                return callback_error(COPP_STATUS_INVALID_ARGUMENT, "MATLAB second-order path evaluator is not available.");
            }
            ScopedHandleBorrow borrow_guard(context->borrow_state, false);
            ScopedHandleCallbackDepth handle_cb_depth(context->borrow_state);
            clear_current_error_frame();
            Array evaluator = context->evaluator_2nd;
            const auto results = call_matlab_evaluator(std::move(evaluator), 3, n, s);
            clear_current_error_frame();
            if (results.size() != 3)
            {
                return callback_error_literal(COPP_STATUS_INVALID_SHAPE, "MATLAB second-order path evaluator must return q, dq, and ddq.");
            }
            return copy_callback_2nd_results(results, dim, n, q, dq, ddq);
        }
        catch (const matlab::engine::MATLABException &error)
        {
            return record_matlab_callback_exception(
                COPP_STATUS_SOLVER_OTHER,
                "MATLAB second-order path evaluator failed: ",
                error);
        }
        catch (const std::bad_alloc &)
        {
            clear_current_error_frame();
            return callback_error_literal(COPP_STATUS_ALLOCATION_FAILED, "MATLAB second-order path evaluator exhausted memory.");
        }
        catch (const std::exception &error)
        {
            clear_current_error_frame();
            try
            {
                return callback_error(COPP_STATUS_SOLVER_OTHER, std::string("MATLAB second-order path evaluator failed: ") + error.what());
            }
            catch (...)
            {
                return callback_error_literal(COPP_STATUS_SOLVER_OTHER, "MATLAB second-order path evaluator failed.");
            }
        }
        catch (...)
        {
            clear_current_error_frame();
            return callback_error_literal(COPP_STATUS_SOLVER_OTHER, "MATLAB second-order path evaluator failed with an unknown error.");
        }
    }

    CoppStatus evaluate_callback_3rd(PathCallbackContext *context,
                                     std::size_t dim,
                                     std::size_t n,
                                     const double *s,
                                     double *q,
                                     double *dq,
                                     double *ddq,
                                     double *dddq) noexcept
    {
        try
        {
            if (context == nullptr || !context->has_evaluator_3rd)
            {
                return callback_error(COPP_STATUS_INVALID_ARGUMENT, "MATLAB third-order path evaluator is not available.");
            }
            ScopedHandleBorrow borrow_guard(context->borrow_state, false);
            ScopedHandleCallbackDepth handle_cb_depth(context->borrow_state);
            clear_current_error_frame();
            Array evaluator = context->evaluator_3rd;
            const auto results = call_matlab_evaluator(std::move(evaluator), 4, n, s);
            clear_current_error_frame();
            if (results.size() != 4)
            {
                return callback_error_literal(COPP_STATUS_INVALID_SHAPE, "MATLAB third-order path evaluator must return q, dq, ddq, and dddq.");
            }
            CoppStatus status = copy_callback_2nd_results(results, dim, n, q, dq, ddq);
            if (status != COPP_STATUS_OK)
            {
                return status;
            }
            return copy_callback_matrix(results[3], "dddq", dim, n, dddq);
        }
        catch (const matlab::engine::MATLABException &error)
        {
            return record_matlab_callback_exception(
                COPP_STATUS_SOLVER_OTHER,
                "MATLAB third-order path evaluator failed: ",
                error);
        }
        catch (const std::bad_alloc &)
        {
            clear_current_error_frame();
            return callback_error_literal(COPP_STATUS_ALLOCATION_FAILED, "MATLAB third-order path evaluator exhausted memory.");
        }
        catch (const std::exception &error)
        {
            clear_current_error_frame();
            try
            {
                return callback_error(COPP_STATUS_SOLVER_OTHER, std::string("MATLAB third-order path evaluator failed: ") + error.what());
            }
            catch (...)
            {
                return callback_error_literal(COPP_STATUS_SOLVER_OTHER, "MATLAB third-order path evaluator failed.");
            }
        }
        catch (...)
        {
            clear_current_error_frame();
            return callback_error_literal(COPP_STATUS_SOLVER_OTHER, "MATLAB third-order path evaluator failed with an unknown error.");
        }
    }

    CoppStatus evaluate_inverse_dynamics_callback(RobotDynamicsCallbackContext *context,
                                                  std::size_t dim,
                                                  const double *q,
                                                  const double *dq,
                                                  const double *ddq,
                                                  double *tau) noexcept
    {
        try
        {
            if (context == nullptr)
            {
                return callback_error(COPP_STATUS_INVALID_ARGUMENT, "MATLAB inverse-dynamics callback is not available.");
            }
            if (dim > 0 && (q == nullptr || dq == nullptr || ddq == nullptr || tau == nullptr))
            {
                return callback_error(COPP_STATUS_INVALID_ARGUMENT, "MATLAB inverse-dynamics callback received a null state buffer.");
            }

            ScopedHandleBorrow borrow_guard(context->borrow_state, false);
            ScopedHandleCallbackDepth handle_cb_depth(context->borrow_state);
            clear_current_error_frame();
            Array callback = context->callback;
            std::vector<Array> args;
            args.reserve(4);
            args.emplace_back(std::move(callback));
            args.emplace_back(factory_.createArray<double>({dim, 1}, q, q + dim));
            args.emplace_back(factory_.createArray<double>({dim, 1}, dq, dq + dim));
            args.emplace_back(factory_.createArray<double>({dim, 1}, ddq, ddq + dim));

            const auto results = matlab_->feval(u"feval", 1, std::move(args));
            clear_current_error_frame();
            if (results.size() != 1)
            {
                return callback_error_literal(COPP_STATUS_INVALID_SHAPE, "MATLAB inverse-dynamics callback must return tau.");
            }

            const auto values = copy_real_vector(results[0], "tau", ValuePolicy::FiniteOnly);
            if (values.size() != dim)
            {
                return callback_error_literal(COPP_STATUS_INVALID_SHAPE, "MATLAB inverse-dynamics callback tau must have length dim.");
            }
            std::copy(values.begin(), values.end(), tau);
            return COPP_STATUS_OK;
        }
        catch (const matlab::engine::MATLABException &error)
        {
            return record_matlab_callback_exception(
                COPP_STATUS_ROBOT_DYNAMICS_ERROR,
                "MATLAB inverse-dynamics callback failed: ",
                error);
        }
        catch (const std::bad_alloc &)
        {
            clear_current_error_frame();
            return callback_error_literal(COPP_STATUS_ALLOCATION_FAILED, "MATLAB inverse-dynamics callback exhausted memory.");
        }
        catch (const std::exception &error)
        {
            clear_current_error_frame();
            try
            {
                return callback_error(COPP_STATUS_ROBOT_DYNAMICS_ERROR, std::string("MATLAB inverse-dynamics callback failed: ") + error.what());
            }
            catch (...)
            {
                return callback_error_literal(COPP_STATUS_ROBOT_DYNAMICS_ERROR, "MATLAB inverse-dynamics callback failed.");
            }
        }
        catch (...)
        {
            clear_current_error_frame();
            return callback_error_literal(COPP_STATUS_ROBOT_DYNAMICS_ERROR, "MATLAB inverse-dynamics callback failed with an unknown error.");
        }
    }

    CoppStatus evaluate_bound_callback(BoundCallbackContext *context,
                                       double s,
                                       double *out,
                                       std::size_t len) noexcept
    {
        try
        {
            if (context == nullptr)
            {
                return callback_error(COPP_STATUS_INVALID_ARGUMENT, "MATLAB bound function is not available.");
            }
            if (len > 0 && out == nullptr)
            {
                return callback_error(COPP_STATUS_NULL_POINTER, "MATLAB bound function received a null output buffer.");
            }

            ScopedHandleBorrow borrow_guard(context->borrow_state, false);
            ScopedHandleCallbackDepth handle_cb_depth(context->borrow_state);
            clear_current_error_frame();
            Array callback = context->callback;
            std::vector<Array> args;
            args.reserve(2);
            args.emplace_back(std::move(callback));
            args.emplace_back(factory_.createScalar(s));

            const auto results = matlab_->feval(u"feval", 1, std::move(args));
            clear_current_error_frame();
            if (results.size() != 1)
            {
                return callback_error_literal(COPP_STATUS_INVALID_SHAPE, "MATLAB bound function must return one value per component.");
            }
            switch (results[0].getType())
            {
            case ArrayType::DOUBLE:
                return copy_bound_values<double>(results[0], len, out);
            case ArrayType::SINGLE:
                return copy_bound_values<float>(results[0], len, out);
            case ArrayType::SPARSE_DOUBLE:
                return callback_error_literal(COPP_STATUS_INVALID_ARGUMENT, "MATLAB bound function must return a dense (non-sparse) real double or single vector; convert with full(...).");
            default:
                return callback_error_literal(COPP_STATUS_INVALID_ARGUMENT, "MATLAB bound function must return a real double or single vector.");
            }
        }
        catch (const matlab::engine::MATLABException &error)
        {
            return record_matlab_callback_exception(
                COPP_STATUS_INVALID_ARGUMENT,
                "MATLAB bound function failed: ",
                error);
        }
        catch (const std::bad_alloc &)
        {
            clear_current_error_frame();
            return callback_error_literal(COPP_STATUS_ALLOCATION_FAILED, "MATLAB bound function exhausted memory.");
        }
        catch (const std::exception &error)
        {
            clear_current_error_frame();
            try
            {
                return callback_error(COPP_STATUS_INVALID_ARGUMENT, std::string("MATLAB bound function failed: ") + error.what());
            }
            catch (...)
            {
                return callback_error_literal(COPP_STATUS_INVALID_ARGUMENT, "MATLAB bound function failed.");
            }
        }
        catch (...)
        {
            clear_current_error_frame();
            return callback_error_literal(COPP_STATUS_INVALID_ARGUMENT, "MATLAB bound function failed with an unknown error.");
        }
    }

#include "scp.inc"

private:
    struct PendingCallbackError
    {
        bool active = false;
        std::string identifier;
        std::string message;
    };

    struct PendingErrorFrame
    {
        std::string reentrant_error;
        PendingCallbackError callback_error;
    };

    class ScopedErrorFrame
    {
    public:
        explicit ScopedErrorFrame(std::vector<PendingErrorFrame> &stack)
            : stack_(stack)
        {
            stack_.emplace_back();
        }

        ScopedErrorFrame(const ScopedErrorFrame &) = delete;
        ScopedErrorFrame &operator=(const ScopedErrorFrame &) = delete;

        ~ScopedErrorFrame()
        {
            if (!stack_.empty())
            {
                stack_.pop_back();
            }
        }

    private:
        std::vector<PendingErrorFrame> &stack_;
    };

    ArrayFactory factory_;
    std::shared_ptr<matlab::engine::MATLABEngine> matlab_;

    // Registry from MATLAB-visible uint64 ids to native handles. Each live
    // entry holds one mexLock count so MATLAB cannot clear the MEX file while
    // native resources still exist.
    std::unordered_map<std::uint64_t, HandleEntry> handles_;

    // Monotonic 32-bit sequence source mixed with an instance tag into uint64
    // handle ids so stale/fabricated ids are rejected across reloads.
    std::uint64_t next_handle_id_ = 1;
    std::uint32_t instance_tag_ = 1;

    // One-time lock preventing `clear mex` from unloading this native binary
    // after worker threads or static state have been initialized.
    bool mex_pinned_ = false;

    void ensure_mex_pinned()
    {
        if (!mex_pinned_)
        {
            mexLock();
            mex_pinned_ = true;
        }
    }

    // Per-MEX-invocation stack preserving uncaught copp:ReentrantHandleAccess
    // and MATLABException details across noexcept C callback boundaries without
    // cross-talk from nested or cleanup MEX calls.
    std::vector<PendingErrorFrame> error_stack_;

    void clear_current_error_frame() noexcept
    {
        if (!error_stack_.empty())
        {
            error_stack_.back().reentrant_error.clear();
            error_stack_.back().callback_error = {};
        }
    }

    bool eval_matlab_predicate(const char16_t *predicate, std::vector<Array> args)
    {
        auto results = matlab_->feval(predicate, 1, std::move(args));
        if (results.size() != 1 ||
            results[0].getType() != ArrayType::LOGICAL ||
            results[0].getNumberOfElements() != 1)
        {
            return false;
        }
        TypedArray<bool> flag = std::move(results[0]);
        return *flag.begin();
    }

    // Whether `dynamics` is "point_mass", which copp.Robot passes for a
    // copp.PointMass: the library then computes the torques itself.
    bool is_point_mass_marker(const Array &dynamics)
    {
        if (dynamics.getType() != ArrayType::MATLAB_STRING || dynamics.getNumberOfElements() != 1)
        {
            return false;
        }
        TypedArray<MATLABString> strings = dynamics;
        const MATLABString first = *strings.begin();
        return first.has_value() && *first == u"point_mass";
    }

    void require_callable(const Array &callback, const std::string &name)
    {
        // feval accepts a function handle or an object with an feval method.
        const bool callable =
            !callback.isEmpty() &&
            eval_matlab_predicate(u"isscalar", {callback}) &&
            (eval_matlab_predicate(u"isa", {callback, create_utf8_scalar("function_handle")}) ||
             (eval_matlab_predicate(u"isobject", {callback}) &&
              eval_matlab_predicate(u"ismethod", {callback, create_utf8_scalar("feval")})));
        if (!callable)
        {
            throw_error(
                "copp:InvalidArgument",
                name + " must be a scalar function handle or callable object.");
        }
    }

    TypedArray<MATLABString> create_utf8_scalar(const std::string &utf8)
    {
        return factory_.createScalar(utf8_to_u16(utf8));
    }

    [[noreturn]] void throw_error(const std::string &identifier,
                                  const std::string &message,
                                  bool record_reentrant = true)
    {
        if (record_reentrant &&
            identifier == "copp:ReentrantHandleAccess" &&
            error_stack_.size() >= 2)
        {
            error_stack_[error_stack_.size() - 2].reentrant_error = message;
        }
        matlab_->feval(u"error", 0, std::vector<Array>{
            create_utf8_scalar(identifier),
            create_utf8_scalar("%s"),
            create_utf8_scalar(message),
        });
        throw std::runtime_error(message);
    }

    [[noreturn]] void throw_reentrant_handle_error()
    {
        throw_error(
            "copp:ReentrantHandleAccess",
            "Cannot modify or release a COPP handle while its MATLAB callback is executing");
    }

    void require_input_count(ArgumentList &inputs, std::size_t expected, const std::string &name)
    {
        if (inputs.size() != expected)
        {
            std::ostringstream message;
            message << name << " expects " << expected << " MEX inputs including the command.";
            throw_error("copp:InvalidArgument", message.str());
        }
    }

    void require_output_count_at_most(ArgumentList &outputs, std::size_t max_count, const std::string &name)
    {
        if (outputs.size() > max_count)
        {
            std::ostringstream message;
            message << name << " returns at most " << max_count << " output(s).";
            throw_error("copp:InvalidArgument", message.str());
        }
    }

    void require_output_count_at_least(ArgumentList &outputs, std::size_t min_count, const std::string &name)
    {
        if (outputs.size() < min_count)
        {
            std::ostringstream message;
            message << name << " requires at least " << min_count << " output(s).";
            throw_error("copp:InvalidArgument", message.str());
        }
    }

    std::string command_string(Array input)
    {
        if (input.getType() == ArrayType::CHAR)
        {
            CharArray chars = std::move(input);
            std::u16string u16;
            u16.reserve(chars.getNumberOfElements());
            for (const char16_t ch : chars)
            {
                u16.push_back(ch);
            }
            return u16_to_utf8(u16);
        }
        if (input.getType() == ArrayType::MATLAB_STRING)
        {
            TypedArray<MATLABString> strings = std::move(input);
            if (strings.getNumberOfElements() != 1)
            {
                throw_error("copp:InvalidArgument", "MEX command must be a char vector or string scalar.");
            }
            const MATLABString first = *strings.begin();
            if (!first.has_value())
            {
                throw_error("copp:InvalidArgument", "MEX command must not be <missing>.");
            }
            return u16_to_utf8(*first);
        }
        throw_error("copp:InvalidArgument", "MEX command must be a char vector or string scalar.");
        return {};
    }

    void validate_numeric_value(double value, const std::string &name, ValuePolicy policy)
    {
        if (policy == ValuePolicy::AllowNonFinite)
        {
            return;
        }
        if (std::isnan(value))
        {
            throw_error("copp:InvalidArgument", name + " must not contain NaN.");
        }
        if (policy == ValuePolicy::FiniteOnly && !std::isfinite(value))
        {
            throw_error("copp:InvalidArgument", name + " must contain only finite values.");
        }
    }

    template <typename T>
    std::vector<double> copy_numeric_vector(Array input, const std::string &name, ValuePolicy policy)
    {
        if (!is_vector_shape(input))
        {
            throw_error("copp:InvalidArgument", name + " must be a vector.");
        }

        TypedArray<T> typed = std::move(input);
        std::vector<double> values;
        values.reserve(typed.getNumberOfElements());
        for (const auto value : typed)
        {
            const double as_double = static_cast<double>(value);
            validate_numeric_value(as_double, name, policy);
            values.push_back(as_double);
        }
        return values;
    }

    std::vector<double> copy_real_vector(Array input, const std::string &name, ValuePolicy policy = ValuePolicy::FiniteOnly)
    {
        switch (input.getType())
        {
        case ArrayType::DOUBLE:
            return copy_numeric_vector<double>(std::move(input), name, policy);
        case ArrayType::SINGLE:
            return copy_numeric_vector<float>(std::move(input), name, policy);
        case ArrayType::SPARSE_DOUBLE:
            throw_error("copp:InvalidArgument", name + " must be a dense (non-sparse) real double or single vector; convert with full(...).");
        default:
            throw_error("copp:InvalidArgument", name + " must be a real double or single vector.");
        }
    }

    template <typename T>
    NumericMatrix copy_numeric_matrix(Array input, const std::string &name, ValuePolicy policy)
    {
        const auto dims = input.getDimensions();
        if (dims.size() > 2)
        {
            throw_error("copp:InvalidArgument", name + " must be a 2-D matrix.");
        }

        NumericMatrix matrix;
        matrix.rows = dims.empty() ? 0 : dims[0];
        matrix.cols = dims.size() < 2 ? 1 : dims[1];

        TypedArray<T> typed = std::move(input);
        matrix.values.reserve(typed.getNumberOfElements());
        for (const auto value : typed)
        {
            const double as_double = static_cast<double>(value);
            validate_numeric_value(as_double, name, policy);
            matrix.values.push_back(as_double);
        }
        return matrix;
    }

    NumericMatrix copy_real_matrix(Array input, const std::string &name, ValuePolicy policy = ValuePolicy::FiniteOnly)
    {
        switch (input.getType())
        {
        case ArrayType::DOUBLE:
            return copy_numeric_matrix<double>(std::move(input), name, policy);
        case ArrayType::SINGLE:
            return copy_numeric_matrix<float>(std::move(input), name, policy);
        case ArrayType::SPARSE_DOUBLE:
            throw_error("copp:InvalidArgument", name + " must be a dense (non-sparse) real double or single matrix; convert with full(...).");
        default:
            throw_error("copp:InvalidArgument", name + " must be a real double or single matrix.");
        }
    }

    double copy_real_scalar(Array input, const std::string &name, ValuePolicy policy)
    {
        const auto values = copy_real_vector(std::move(input), name, policy);
        if (values.size() != 1)
        {
            throw_error("copp:InvalidArgument", name + " must be a scalar.");
        }
        return values[0];
    }

    double copy_real_scalar(Array input, const std::string &name)
    {
        return copy_real_scalar(std::move(input), name, ValuePolicy::FiniteOnly);
    }

    // Set the path regularity tolerance of a problem from the last argument of
    // a solve. An empty value keeps the tolerance of the path instance; the
    // MATLAB descriptor checked that a value is a nonnegative scalar, and Inf
    // skips the check.
    template <typename Problem>
    void set_path_regularity_tol(Problem &problem, Array input)
    {
        if (input.isEmpty())
        {
            return;
        }
        problem.has_path_regularity_tol = 1;
        problem.path_regularity_tol =
            copy_real_scalar(std::move(input), "path_regularity_tol", ValuePolicy::AllowInfinity);
    }

    std::size_t double_to_size_t(double value, const std::string &name, const std::string &error_msg)
    {
        constexpr double kUsizeExclusiveUpper = 18446744073709551616.0;
        const bool out_of_range = sizeof(std::size_t) >= 8
            ? (value >= kUsizeExclusiveUpper)
            : (value > static_cast<double>(std::numeric_limits<std::size_t>::max()));
        if (value < 0.0 || !std::isfinite(value) || out_of_range || std::floor(value) != value)
        {
            throw_error("copp:InvalidArgument", name + error_msg);
        }
        return static_cast<std::size_t>(value);
    }

    std::size_t copy_size_scalar(Array input, const std::string &name)
    {
        const double value = copy_real_scalar(std::move(input), name);
        return double_to_size_t(value, name, " must be a nonnegative integer.");
    }

    std::uint32_t copy_u32_scalar(Array input, const std::string &name)
    {
        const std::size_t value = copy_size_scalar(std::move(input), name);
        if (value > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
        {
            throw_error("copp:InvalidArgument", name + " is too large for a uint32 option.");
        }
        return static_cast<std::uint32_t>(value);
    }

    std::vector<std::size_t> copy_size_vector(Array input, const std::string &name)
    {
        const auto values = copy_real_vector(std::move(input), name, ValuePolicy::FiniteOnly);
        std::vector<std::size_t> out;
        out.reserve(values.size());
        for (const double value : values)
        {
            out.push_back(double_to_size_t(value, name, " must contain nonnegative integers."));
        }
        return out;
    }

    bool copy_bool_scalar(Array input, const std::string &name)
    {
        if (input.getType() == ArrayType::LOGICAL)
        {
            TypedArray<bool> typed = std::move(input);
            if (typed.getNumberOfElements() != 1)
            {
                throw_error("copp:InvalidArgument", name + " must be a scalar.");
            }
            for (const bool v : typed)
            {
                return v;
            }
            return false;
        }
        const std::size_t value = copy_size_scalar(std::move(input), name);
        if (value > 1)
        {
            throw_error("copp:InvalidArgument", name + " must be true or false.");
        }
        return value != 0;
    }

    std::uint64_t copy_handle_id(Array input, const std::string &name)
    {
        if (input.getType() != ArrayType::UINT64)
        {
            throw_error("copp:InvalidArgument", name + " must be a uint64 native handle id.");
        }

        TypedArray<std::uint64_t> typed = std::move(input);
        if (typed.getNumberOfElements() != 1)
        {
            throw_error("copp:InvalidArgument", name + " must be a scalar uint64 native handle id.");
        }
        for (const auto value : typed)
        {
            return value;
        }
        return 0;
    }

    std::string last_error_detail()
    {
        std::size_t len = 0;
        const CoppStatus len_status = copp_last_error_message_copy(nullptr, 0, &len);
        if (len_status != COPP_STATUS_OK || len == 0)
        {
            return safe_cstr(copp_last_error_message());
        }

        std::vector<char> buffer(len + 1, '\0');
        const CoppStatus copy_status = copp_last_error_message_copy(buffer.data(), buffer.size(), nullptr);
        if (copy_status != COPP_STATUS_OK)
        {
            return safe_cstr(copp_last_error_message());
        }
        return std::string(buffer.data(), len);
    }

    std::string status_identifier(CoppStatus status)
    {
        const int code = static_cast<int>(status);
        if (code >= 200 && code < 300)
        {
            return "copp:ConstraintError";
        }
        if (code >= 300 && code < 400)
        {
            return "copp:PathError";
        }
        if (code >= 400 && code < 500)
        {
            return "copp:SolverError";
        }
        if (code >= 500 && code < 600)
        {
            return "copp:RobotDynamicsError";
        }
        if (status == COPP_STATUS_NULL_POINTER ||
            status == COPP_STATUS_INVALID_LENGTH ||
            status == COPP_STATUS_INVALID_SHAPE ||
            status == COPP_STATUS_INVALID_ARGUMENT)
        {
            return "copp:InvalidArgument";
        }
        return "copp:NativeError";
    }

    std::string status_message(CoppStatus status)
    {
        const std::string summary = safe_cstr(copp_status_message(status));
        std::string detail = last_error_detail();
        std::ostringstream message;
        message << summary;
        if (!detail.empty() && detail != summary)
        {
            message << ": " << detail;
        }
        std::string text = message.str();
        return text;
    }

    [[noreturn]] void throw_status(CoppStatus status)
    {
        if (!error_stack_.empty())
        {
            PendingErrorFrame frame = std::move(error_stack_.back());
            clear_current_error_frame();
            if (!frame.reentrant_error.empty())
            {
                throw_error("copp:ReentrantHandleAccess", frame.reentrant_error);
            }
            if (frame.callback_error.active)
            {
                const std::string identifier =
                    (!frame.callback_error.identifier.empty() &&
                     frame.callback_error.identifier.find(':') != std::string::npos)
                        ? frame.callback_error.identifier
                        : status_identifier(status);
                throw_error(identifier, frame.callback_error.message, false);
            }
        }
        throw_error(status_identifier(status), status_message(status), false);
    }

    CoppStatus record_matlab_callback_exception(CoppStatus status,
                                                const char *prefix,
                                                const matlab::engine::MATLABException &error) noexcept
    {
        try
        {
            std::string message = u16_to_utf8(error.getMessageText());
            if (message.empty())
            {
                message = safe_cstr(error.what());
            }
            if (message.empty())
            {
                message = "MATLAB callback raised an exception without a message.";
            }
            const std::string identifier = error.getMessageID();
            if (!error_stack_.empty())
            {
                PendingErrorFrame &frame = error_stack_.back();
                const bool is_reentrant =
                    identifier == "copp:ReentrantHandleAccess" ||
                    (identifier.empty() && !frame.reentrant_error.empty() &&
                     message == frame.reentrant_error);
                if (is_reentrant)
                {
                    if (frame.reentrant_error.empty())
                    {
                        frame.reentrant_error = message;
                    }
                }
                else
                {
                    frame.reentrant_error.clear();
                    frame.callback_error = PendingCallbackError{true, identifier, message};
                }
            }
            std::string formatted = prefix != nullptr ? std::string(prefix) : std::string();
            if (!identifier.empty())
            {
                formatted += "[" + identifier + "] ";
            }
            formatted += message;
            return callback_error(status, formatted);
        }
        catch (...)
        {
            clear_current_error_frame();
            return callback_error_literal(status, "MATLAB callback failed.");
        }
    }

    static CoppStatus callback_error_literal(CoppStatus status, const char *message) noexcept
    {
        copp_set_last_error_message(status, message);
        return status;
    }

    static CoppStatus callback_error(CoppStatus status, const std::string &message)
    {
        copp_set_last_error_message_n(status, message.data(), message.size());
        return status;
    }

    std::vector<Array> call_matlab_evaluator(Array evaluator,
                                             std::size_t output_count,
                                             std::size_t n,
                                             const double *s)
    {
        if (n > 0 && s == nullptr)
        {
            throw std::runtime_error("native path evaluator received a null s buffer.");
        }

        std::vector<Array> args;
        args.reserve(2);
        args.emplace_back(std::move(evaluator));
        if (n == 0)
        {
            args.emplace_back(factory_.createArray<double>({1, 0}));
        }
        else
        {
            args.emplace_back(factory_.createArray<double>({1, n}, s, s + n));
        }
        return matlab_->feval(u"feval", output_count, std::move(args));
    }

    template <typename T>
    CoppStatus copy_callback_numeric_matrix(Array input,
                                            const std::string &name,
                                            std::size_t expected_rows,
                                            std::size_t expected_cols,
                                            double *out)
    {
        const auto dims = input.getDimensions();
        if (dims.size() > 2)
        {
            return callback_error(COPP_STATUS_INVALID_SHAPE, "MATLAB path evaluator output " + name + " must be a 2-D matrix.");
        }

        const std::size_t rows = dims.empty() ? 0 : dims[0];
        const std::size_t cols = dims.size() < 2 ? 1 : dims[1];
        if (rows != expected_rows || cols != expected_cols)
        {
            std::ostringstream message;
            message << "MATLAB path evaluator output " << name
                    << " has shape " << rows << "-by-" << cols
                    << "; expected " << expected_rows << "-by-" << expected_cols << ".";
            return callback_error(COPP_STATUS_INVALID_SHAPE, message.str());
        }

        const std::size_t count = expected_rows * expected_cols;
        if (count > 0 && out == nullptr)
        {
            return callback_error(COPP_STATUS_NULL_POINTER, "native path evaluator received a null output buffer.");
        }

        TypedArray<T> typed = std::move(input);
        std::size_t index = 0;
        for (const auto value : typed)
        {
            const double as_double = static_cast<double>(value);
            if (!std::isfinite(as_double))
            {
                return callback_error(COPP_STATUS_INVALID_ARGUMENT, "MATLAB path evaluator output " + name + " must contain only finite values.");
            }
            out[index++] = as_double;
        }

        if (index != count)
        {
            std::ostringstream message;
            message << "MATLAB path evaluator output " << name
                    << " contained " << index << " elements; expected " << count << ".";
            return callback_error(COPP_STATUS_INVALID_SHAPE, message.str());
        }
        return COPP_STATUS_OK;
    }

    template <typename T>
    CoppStatus copy_bound_values(Array input, std::size_t len, double *out)
    {
        // One value per component. Infinity leaves a component unbounded;
        // NaN is rejected here so the error names the bound function.
        if (!is_vector_shape(input) || input.getNumberOfElements() != len)
        {
            std::ostringstream message;
            message << "MATLAB bound function must return a vector with " << len
                    << " values, one per component.";
            return callback_error(COPP_STATUS_INVALID_SHAPE, message.str());
        }

        TypedArray<T> typed = std::move(input);
        std::size_t index = 0;
        for (const auto value : typed)
        {
            const double as_double = static_cast<double>(value);
            if (std::isnan(as_double))
            {
                return callback_error(COPP_STATUS_INVALID_ARGUMENT, "MATLAB bound function returned NaN; return Inf to leave a component unbounded.");
            }
            out[index++] = as_double;
        }
        return COPP_STATUS_OK;
    }

    CoppStatus copy_callback_matrix(Array input,
                                    const std::string &name,
                                    std::size_t expected_rows,
                                    std::size_t expected_cols,
                                    double *out)
    {
        switch (input.getType())
        {
        case ArrayType::DOUBLE:
            return copy_callback_numeric_matrix<double>(std::move(input), name, expected_rows, expected_cols, out);
        case ArrayType::SINGLE:
            return copy_callback_numeric_matrix<float>(std::move(input), name, expected_rows, expected_cols, out);
        default:
            return callback_error(COPP_STATUS_INVALID_ARGUMENT, "MATLAB path evaluator output " + name + " must be a real double or single matrix.");
        }
    }

    CoppStatus copy_callback_2nd_results(const std::vector<Array> &results,
                                         std::size_t dim,
                                         std::size_t n,
                                         double *q,
                                         double *dq,
                                         double *ddq)
    {
        CoppStatus status = copy_callback_matrix(results[0], "q", dim, n, q);
        if (status != COPP_STATUS_OK)
        {
            return status;
        }
        status = copy_callback_matrix(results[1], "dq", dim, n, dq);
        if (status != COPP_STATUS_OK)
        {
            return status;
        }
        return copy_callback_matrix(results[2], "ddq", dim, n, ddq);
    }

    Array matrix_output(const CoppMatrixF64 &matrix)
    {
        const std::size_t count = matrix.rows * matrix.cols;
        if (count == 0)
        {
            return factory_.createArray<double>({matrix.rows, matrix.cols});
        }
        return factory_.createArray<double>({matrix.rows, matrix.cols}, matrix.data, matrix.data + count);
    }

    Array usize_column_vector_output(const CoppVecUsize &vec)
    {
        std::vector<double> values;
        values.reserve(vec.len);
        for (std::size_t i = 0; i < vec.len; ++i)
        {
            values.push_back(static_cast<double>(vec.data[i]));
        }
        return factory_.createArray<double>({vec.len, 1}, values.data(), values.data() + values.size());
    }

    HandleKind parse_kind(Array input)
    {
        const std::string kind = lower_ascii(command_string(std::move(input)));
        if (kind == "path")
        {
            return HandleKind::Path;
        }
        if (kind == "robot")
        {
            return HandleKind::Robot;
        }
        if (kind == "pathinstance" || kind == "path_instance")
        {
            return HandleKind::PathInstance;
        }
        if (kind == "constraints")
        {
            return HandleKind::Constraints;
        }
        if (kind == "limitset" || kind == "limit_set")
        {
            return HandleKind::LimitSet;
        }
        if (kind == "scpsolver" || kind == "scp_solver")
        {
            return HandleKind::ScpSolver;
        }
        throw_error("copp:InvalidArgument", "Unknown native handle kind.");
    }

    CoppPathOutOfRangeMode parse_out_of_range_mode(Array input)
    {
        const std::string mode = lower_ascii(command_string(std::move(input)));
        if (mode == "error")
        {
            return COPP_PATH_OUT_OF_RANGE_MODE_ERROR;
        }
        if (mode == "clamp")
        {
            return COPP_PATH_OUT_OF_RANGE_MODE_CLAMP;
        }
        throw_error("copp:InvalidArgument", "out_of_range_mode must be 'error' or 'clamp'.");
    }

    CoppPathParametrization parse_parametrization(Array input)
    {
        const std::string mode = lower_ascii(command_string(std::move(input)));
        if (mode == "uniform")
        {
            return COPP_PATH_PARAMETRIZATION_UNIFORM;
        }
        throw_error("copp:InvalidArgument", "parametrization must be 'uniform'.");
    }

    CoppVerbosity parse_verbosity(Array input)
    {
        const std::string verbosity = lower_ascii(command_string(std::move(input)));
        if (verbosity == "silent")
        {
            return COPP_VERBOSITY_SILENT;
        }
        if (verbosity == "summary")
        {
            return COPP_VERBOSITY_SUMMARY;
        }
        if (verbosity == "debug")
        {
            return COPP_VERBOSITY_DEBUG;
        }
        if (verbosity == "trace")
        {
            return COPP_VERBOSITY_TRACE;
        }
        throw_error("copp:InvalidArgument", "verbosity must be 'silent', 'summary', 'debug', or 'trace'.");
    }

    CoppClarabelDirectSolveMethod parse_direct_solve_method(Array input)
    {
        const std::string method = lower_ascii(command_string(std::move(input)));
        if (method == "auto")
        {
            return COPP_CLARABEL_DIRECT_SOLVE_METHOD_AUTO;
        }
        if (method == "qdldl")
        {
            return COPP_CLARABEL_DIRECT_SOLVE_METHOD_QDLDL;
        }
        if (method == "faer")
        {
            return COPP_CLARABEL_DIRECT_SOLVE_METHOD_FAER;
        }
        if (method == "mkl")
        {
            return COPP_CLARABEL_DIRECT_SOLVE_METHOD_MKL;
        }
        if (method == "panua" || method == "panua_pardiso")
        {
            return COPP_CLARABEL_DIRECT_SOLVE_METHOD_PANUA;
        }
        throw_error("copp:InvalidArgument", "direct_solve_method must be 'auto', 'qdldl', 'faer', 'mkl', or 'panua'.");
    }

    CoppObjectiveKind parse_objective_kind(std::size_t code)
    {
        switch (code)
        {
        case 0:
            return COPP_OBJECTIVE_KIND_TIME;
        case 1:
            return COPP_OBJECTIVE_KIND_LINEAR;
        case 2:
            return COPP_OBJECTIVE_KIND_THERMAL_ENERGY;
        case 3:
            return COPP_OBJECTIVE_KIND_TOTAL_VARIATION_TORQUE;
        default:
            throw_error("copp:InvalidArgument", "Unknown objective kind code.");
        }
    }

    CoppSliceF64 vector_slice(const std::vector<double> &values, std::size_t offset, std::size_t len)
    {
        return CoppSliceF64{
            len == 0 ? nullptr : values.data() + offset,
            len,
        };
    }

    Array struct_field(const Array &input, const std::string &field, const std::string &name)
    {
        if (input.getType() != ArrayType::STRUCT || input.getNumberOfElements() != 1)
        {
            throw_error("copp:InvalidArgument", name + " must be a scalar struct.");
        }
        const matlab::data::StructArray structs(input);
        for (const auto &field_name : structs.getFieldNames())
        {
            if (static_cast<std::string>(field_name) == field)
            {
                return structs[0][field];
            }
        }
        throw_error("copp:InvalidArgument", name + " has no field " + field + ".");
    }

    CoppSpace copy_space(const Array &input)
    {
        // Mirrors copp.Space: the key of the robot, the position of the
        // space among the spaces of the robot, and the number of components.
        // The C functions check that the space belongs to the robot.
        CoppSpace space{};
        space.robot = copy_handle_id(struct_field(input, "robot", "space"), "space robot");
        space.index = copy_size_scalar(struct_field(input, "index", "space"), "space index");
        space.components = copy_size_scalar(struct_field(input, "components", "space"), "space components");
        return space;
    }

    Array space_output(const CoppSpace &space)
    {
        matlab::data::StructArray out = factory_.createStructArray({1, 1}, {"robot", "index", "components"});
        out[0]["robot"] = factory_.createScalar(space.robot);
        out[0]["index"] = factory_.createScalar(static_cast<double>(space.index));
        out[0]["components"] = factory_.createScalar(static_cast<double>(space.components));
        return out;
    }

    CoppBound copy_bound(const Array &input,
                         const std::string &name,
                         LimitStorage &storage,
                         const std::shared_ptr<HandleBorrowState> &borrow_state)
    {
        // Mirrors copp.Bound: kind, values, breaks, fn, and matrix.
        const std::size_t kind = copy_size_scalar(struct_field(input, "kind", name), name + " kind");
        switch (kind)
        {
        case COPP_BOUND_KIND_CONSTANT:
            return copp_bound_constant(
                copy_real_scalar(struct_field(input, "values", name), name, ValuePolicy::AllowInfinity));
        case COPP_BOUND_KIND_PER_COMPONENT:
        {
            storage.buffers.push_back(
                copy_real_vector(struct_field(input, "values", name), name, ValuePolicy::AllowInfinity));
            const std::vector<double> &values = storage.buffers.back();
            return copp_bound_per_component(slice_data(values), values.size());
        }
        case COPP_BOUND_KIND_PIECEWISE:
        {
            storage.buffers.push_back(copy_real_vector(struct_field(input, "breaks", name), name + " breaks"));
            const std::vector<double> &breaks = storage.buffers.back();
            storage.buffers.push_back(
                copy_real_vector(struct_field(input, "values", name), name + " values", ValuePolicy::AllowInfinity));
            const std::vector<double> &values = storage.buffers.back();
            return copp_bound_piecewise(slice_data(breaks), breaks.size(), slice_data(values), values.size());
        }
        case COPP_BOUND_KIND_FUNCTION:
        {
            auto context = std::make_shared<BoundCallbackContext>(this, borrow_state, struct_field(input, "fn", name));
            const CoppBound bound = copp_bound_function(matlab_bound_callback, context.get());
            storage.callbacks.push_back(std::move(context));
            return bound;
        }
        case COPP_BOUND_KIND_PER_STATION:
        {
            // A MATLAB matrix is stored by columns, as the view expects.
            NumericMatrix matrix =
                copy_real_matrix(struct_field(input, "matrix", name), name, ValuePolicy::AllowInfinity);
            storage.buffers.push_back(std::move(matrix.values));
            const std::vector<double> &values = storage.buffers.back();
            return copp_bound_per_station(
                COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(slice_data(values), matrix.rows, matrix.cols));
        }
        default:
            throw_error("copp:InvalidArgument", name + " has an unknown bound kind.");
        }
    }

    CoppSignedBound copy_signed_bound(const Array &input,
                                      const std::string &name,
                                      LimitStorage &storage,
                                      const std::shared_ptr<HandleBorrowState> &borrow_state)
    {
        // An empty array sets no limit: both sides stay COPP_BOUND_KIND_NONE.
        if (input.isEmpty())
        {
            return copp_signed_bound(copp_bound_none(), copp_bound_none());
        }
        const CoppBound max = copy_bound(struct_field(input, "max", name), name + " max", storage, borrow_state);
        const CoppBound min = copy_bound(struct_field(input, "min", name), name + " min", storage, borrow_state);
        return copp_signed_bound(max, min);
    }

    CoppKinematicLimits copy_kinematic_limits(const Array &input,
                                              LimitStorage &storage,
                                              const std::shared_ptr<HandleBorrowState> &borrow_state)
    {
        CoppKinematicLimits limits{};
        limits.component_velocity = copy_signed_bound(
            struct_field(input, "component_velocity", "limits"), "component_velocity", storage, borrow_state);
        limits.component_acceleration = copy_signed_bound(
            struct_field(input, "component_acceleration", "limits"), "component_acceleration", storage, borrow_state);
        limits.component_jerk = copy_signed_bound(
            struct_field(input, "component_jerk", "limits"), "component_jerk", storage, borrow_state);
        return limits;
    }

    PathDerivativeInputs copy_path_derivatives(ArgumentList inputs, std::size_t offset)
    {
        PathDerivativeInputs d{
            copy_real_matrix(inputs[offset], "q"),
            copy_real_matrix(inputs[offset + 1], "dq"),
            copy_real_matrix(inputs[offset + 2], "ddq"),
            copy_real_matrix(inputs[offset + 3], "dddq"),
        };
        if (d.q.rows != d.dq.rows || d.q.rows != d.ddq.rows ||
            d.q.cols != d.dq.cols || d.q.cols != d.ddq.cols)
        {
            throw_error("copp:InvalidArgument", "q, dq, and ddq must have the same shape.");
        }
        if (d.dddq.values.empty())
        {
            d.dddq.rows = 0;
            d.dddq.cols = 0;
        }
        else if (d.dddq.rows != d.q.rows || d.dddq.cols != d.q.cols)
        {
            throw_error("copp:InvalidArgument", "dddq must be empty or have the shape of q.");
        }
        return d;
    }

    ObjectiveStorage copy_objectives(Array kinds_input,
                                     Array weights_input,
                                     Array alpha_lengths_input,
                                     Array beta_lengths_input,
                                     Array normalize_lengths_input,
                                     Array alpha_data_input,
                                     Array beta_data_input,
                                     Array normalize_data_input)
    {
        const auto kinds = copy_size_vector(std::move(kinds_input), "objective_kinds");
        const auto weights = copy_real_vector(std::move(weights_input), "objective_weights", ValuePolicy::FiniteOnly);
        const auto alpha_lengths = copy_size_vector(std::move(alpha_lengths_input), "objective_alpha_lengths");
        const auto beta_lengths = copy_size_vector(std::move(beta_lengths_input), "objective_beta_lengths");
        const auto normalize_lengths = copy_size_vector(std::move(normalize_lengths_input), "objective_normalize_lengths");

        const std::size_t count = kinds.size();
        if (count == 0)
        {
            throw_error("copp:InvalidArgument", "objectives must not be empty.");
        }
        if (weights.size() != count ||
            alpha_lengths.size() != count ||
            beta_lengths.size() != count ||
            normalize_lengths.size() != count)
        {
            throw_error("copp:InvalidArgument", "objective metadata arrays must have the same length.");
        }

        ObjectiveStorage storage;
        storage.alpha = copy_real_vector(std::move(alpha_data_input), "objective_alpha_data", ValuePolicy::FiniteOnly);
        storage.beta = copy_real_vector(std::move(beta_data_input), "objective_beta_data", ValuePolicy::FiniteOnly);
        storage.normalize = copy_real_vector(std::move(normalize_data_input), "objective_normalize_data", ValuePolicy::FiniteOnly);
        storage.objectives.reserve(count);

        std::size_t alpha_offset = 0;
        std::size_t beta_offset = 0;
        std::size_t normalize_offset = 0;
        for (std::size_t i = 0; i < count; ++i)
        {
            validate_numeric_value(weights[i], "objective_weights", ValuePolicy::FiniteOnly);
            if (weights[i] < 0.0)
            {
                throw_error("copp:InvalidArgument", "objective weights must be nonnegative.");
            }

            const std::size_t alpha_len = alpha_lengths[i];
            const std::size_t beta_len = beta_lengths[i];
            const std::size_t normalize_len = normalize_lengths[i];
            if (alpha_offset > storage.alpha.size() ||
                alpha_len > storage.alpha.size() - alpha_offset ||
                beta_offset > storage.beta.size() ||
                beta_len > storage.beta.size() - beta_offset ||
                normalize_offset > storage.normalize.size() ||
                normalize_len > storage.normalize.size() - normalize_offset)
            {
                throw_error("copp:InvalidArgument", "objective payload lengths exceed the provided payload data.");
            }

            storage.objectives.push_back(CoppObjective{
                parse_objective_kind(kinds[i]),
                weights[i],
                vector_slice(storage.alpha, alpha_offset, alpha_len),
                vector_slice(storage.beta, beta_offset, beta_len),
                vector_slice(storage.normalize, normalize_offset, normalize_len),
            });

            alpha_offset += alpha_len;
            beta_offset += beta_len;
            normalize_offset += normalize_len;
        }

        if (alpha_offset != storage.alpha.size() ||
            beta_offset != storage.beta.size() ||
            normalize_offset != storage.normalize.size())
        {
            throw_error("copp:InvalidArgument", "objective payload data contains unused trailing values.");
        }

        return storage;
    }

    static void free_raw_handle(HandleKind kind, void *ptr) noexcept
    {
        if (ptr == nullptr)
        {
            return;
        }
        switch (kind)
        {
        case HandleKind::Path:
            copp_path_free(static_cast<CoppPath *>(ptr));
            break;
        case HandleKind::Robot:
            copp_robot_free(static_cast<CoppRobot *>(ptr));
            break;
        case HandleKind::PathInstance:
            copp_path_instance_free(static_cast<CoppPathInstance *>(ptr));
            break;
        case HandleKind::Constraints:
            copp_constraints_free(static_cast<CoppConstraints *>(ptr));
            break;
        case HandleKind::LimitSet:
            copp_limit_set_free(static_cast<CoppLimitSet *>(ptr));
            break;
        case HandleKind::ScpSolver:
            copp_scp_solver_free(static_cast<CoppScpSolver *>(ptr));
            break;
        }
    }

    void free_entry(HandleEntry &entry)
    {
        if (entry.ptr == nullptr)
        {
            return;
        }
        free_raw_handle(entry.kind, entry.ptr);
        entry.ptr = nullptr;
        entry.callbacks.clear();
    }

    std::uint64_t store_handle(HandleKind kind,
                               void *ptr,
                               std::size_t dim = 0,
                               std::shared_ptr<HandleBorrowState> borrow_state = nullptr,
                               std::vector<std::shared_ptr<CallbackContext>> callbacks = {})
    {
        // Adopt a newly-created native pointer and return the MATLAB registry
        // id that will own it. On success, the MEX file is locked until the id
        // is released.
        if (ptr == nullptr)
        {
            throw_error("copp:NativeError", "Native constructor returned a null handle.");
        }
        struct RawHandleGuard
        {
            HandleKind kind;
            void *ptr;
            ~RawHandleGuard()
            {
                free_raw_handle(kind, ptr);
            }
        } raw_guard{kind, ptr};

        if (!borrow_state)
        {
            borrow_state = std::make_shared<HandleBorrowState>();
        }

        if (next_handle_id_ == 0 ||
            next_handle_id_ > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
        {
            throw_error("copp:ResourceExhausted", "Native handle registry exhausted.");
        }
        const std::uint32_t seq = static_cast<std::uint32_t>(next_handle_id_++);
        const std::uint64_t id =
            (static_cast<std::uint64_t>(instance_tag_) << 32) | static_cast<std::uint64_t>(seq);
        const auto entry = handles_.emplace(
            id,
            HandleEntry{
                kind,
                nullptr,
                dim,
                std::move(borrow_state),
                {},
            });
        if (!entry.second)
        {
            throw_error("copp:ResourceExhausted", "Native handle registry exhausted.");
        }
        const auto it = entry.first;
        it->second.ptr = ptr;
        raw_guard.ptr = nullptr;
        it->second.callbacks = std::move(callbacks);
        try
        {
            mexLock();
            return id;
        }
        catch (...)
        {
            free_entry(it->second);
            handles_.erase(it);
            throw;
        }
    }

    TypedArray<std::uint64_t> store_handle_scalar(
        HandleKind kind,
        void *ptr,
        std::size_t dim = 0,
        std::shared_ptr<HandleBorrowState> borrow_state = nullptr,
        std::vector<std::shared_ptr<CallbackContext>> callbacks = {})
    {
        const std::uint64_t id = store_handle(
            kind, ptr, dim, std::move(borrow_state), std::move(callbacks));
        try
        {
            return factory_.createScalar(id);
        }
        catch (...)
        {
            release_handle(id);
            throw;
        }
    }

    HandleEntry *find_entry(std::uint64_t id)
    {
        const auto it = handles_.find(id);
        return it == handles_.end() ? nullptr : &it->second;
    }

    static std::uint32_t entry_active_borrows(const HandleEntry &entry) noexcept
    {
        return entry.borrow_state ? entry.borrow_state->active_borrows : 0;
    }

    static bool entry_callback_running(const HandleEntry &entry) noexcept
    {
        // True while a MATLAB callback of this handle runs, or one that it
        // shares: a path instance calls the callbacks of its robot and paths.
        if (entry.borrow_state && entry.borrow_state->callback_depth > 0)
        {
            return true;
        }
        for (const auto &callback : entry.callbacks)
        {
            if (callback->borrow_state && callback->borrow_state->callback_depth > 0)
            {
                return true;
            }
        }
        return false;
    }

    HandleEntry *checked_entry(std::uint64_t id, HandleKind kind)
    {
        // Validate existence and runtime type before any C ABI call. This is
        // the main guard against stale ids and cross-kind misuse.
        HandleEntry *entry = find_entry(id);
        if (entry == nullptr || entry->ptr == nullptr)
        {
            throw_error("copp:InvalidHandle", "Native handle is not valid.");
        }
        if (entry->kind != kind)
        {
            std::ostringstream message;
            message << "Native handle is a " << kind_name(entry->kind)
                    << ", not a " << kind_name(kind) << ".";
            throw_error("copp:InvalidHandle", message.str());
        }
        return entry;
    }

    BorrowedHandle borrow_const_handle(std::uint64_t id, HandleKind kind, bool allow_during_callback = false)
    {
        HandleEntry *entry = checked_entry(id, kind);
        if ((entry->borrow_state && entry->borrow_state->exclusive_borrow) ||
            (!allow_during_callback && entry_callback_running(*entry)))
        {
            throw_reentrant_handle_error();
        }
        return BorrowedHandle{
            entry->ptr,
            entry->dim,
            ScopedHandleBorrow(entry->borrow_state, false),
        };
    }

    BorrowedHandle borrow_mutable_handle(std::uint64_t id, HandleKind kind)
    {
        HandleEntry *entry = checked_entry(id, kind);
        if (entry_active_borrows(*entry) > 0)
        {
            throw_reentrant_handle_error();
        }
        return BorrowedHandle{
            entry->ptr,
            entry->dim,
            ScopedHandleBorrow(entry->borrow_state, true),
        };
    }

    using TorquePtr = std::unique_ptr<CoppTorqueCoefficients, decltype(&copp_torque_coefficients_free)>;

    struct BorrowedRows
    {
        // Input of a solver call: the constraint rows, and the path instance
        // behind them or null.
        const CoppPathInstance *instance = nullptr;
        const CoppConstraints *constraints = nullptr;
        ScopedHandleBorrow instance_guard;
        ScopedHandleBorrow constraints_guard;
        TorquePtr torque{nullptr, copp_torque_coefficients_free};
    };

    BorrowedRows borrow_problem(Array input)
    {
        // A problem passes [instance_id, constraints_id], with instance_id
        // zero when it has no path instance. A solver may call the MATLAB
        // callbacks of the instance, so it cannot run inside one of them.
        if (input.getType() != ArrayType::UINT64 || input.getNumberOfElements() != 2)
        {
            throw_error("copp:InvalidArgument", "The problem input must be two uint64 native handle ids.");
        }
        const TypedArray<std::uint64_t> typed = std::move(input);
        const std::vector<std::uint64_t> ids(typed.begin(), typed.end());
        BorrowedRows rows;
        if (ids[0] != 0)
        {
            auto instance = borrow_const_handle(ids[0], HandleKind::PathInstance);
            rows.instance = static_cast<const CoppPathInstance *>(instance.ptr);
            rows.instance_guard = std::move(instance.guard);
        }
        auto constraints = borrow_const_handle(ids[1], HandleKind::Constraints);
        rows.constraints = static_cast<const CoppConstraints *>(constraints.ptr);
        rows.constraints_guard = std::move(constraints.guard);
        return rows;
    }

    BorrowedRows borrow_copp_problem(Array input)
    {
        if (input.getType() != ArrayType::STRUCT)
        {
            return borrow_problem(std::move(input));
        }

        // A problem with explicit torque coefficients carries its own matrices.
        // Keep their native copy alive until the solver returns.
        auto rows = borrow_problem(struct_field(input, "ids", "COPP input"));
        const auto first = copy_size_scalar(struct_field(input, "idx_s_start", "COPP input"), "idx_s_start");
        const auto a = copy_real_matrix(struct_field(input, "a", "COPP input"), "a");
        const auto b = copy_real_matrix(struct_field(input, "b", "COPP input"), "b");
        const auto g = copy_real_matrix(struct_field(input, "g", "COPP input"), "g");
        CoppTorqueCoefficients *coefficients = nullptr;
        const auto status = copp_torque_coefficients_create(first, a.view(), b.view(), g.view(), &coefficients);
        rows.torque.reset(coefficients);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        return rows;
    }

    static void append_callbacks(std::vector<std::shared_ptr<CallbackContext>> &to,
                                 const std::vector<std::shared_ptr<CallbackContext>> &from)
    {
        // An instance extended again and again along one path holds the
        // callbacks of that path once.
        for (const auto &callback : from)
        {
            if (std::find(to.begin(), to.end(), callback) == to.end())
            {
                to.push_back(callback);
            }
        }
    }

    void adopt_callbacks(std::uint64_t id, const std::vector<std::shared_ptr<CallbackContext>> &callbacks)
    {
        // Look the entry up again: MATLAB callbacks that ran during the native
        // call may have created handles and rehashed the registry. The handle
        // itself stayed borrowed, so it cannot have been released.
        HandleEntry *entry = find_entry(id);
        if (entry != nullptr)
        {
            append_callbacks(entry->callbacks, callbacks);
        }
    }

    bool release_handle(std::uint64_t id)
    {
        // Idempotent registry release used by MATLAB delete()/release().
        // Returns false for already-released handles so finalizers can stay
        // simple and safe.
        const auto it = handles_.find(id);
        if (it == handles_.end())
        {
            return false;
        }
        if (entry_active_borrows(it->second) > 0)
        {
            throw_reentrant_handle_error();
        }

        free_entry(it->second);
        handles_.erase(it);
        mexUnlock();
        return true;
    }

    void clear_all_handles()
    {
        for (const auto &item : handles_)
        {
            if (entry_active_borrows(item.second) > 0)
            {
                throw_reentrant_handle_error();
            }
        }
        const std::size_t count = handles_.size();
        for (auto &item : handles_)
        {
            free_entry(item.second);
        }
        handles_.clear();
        for (std::size_t i = 0; i < count; ++i)
        {
            mexUnlock();
        }
    }

    Array column_vector_output(const CoppVecF64 &vec)
    {
        if (vec.len == 0)
        {
            return factory_.createArray<double>({0, 1});
        }
        return factory_.createArray<double>({vec.len, 1}, vec.data, vec.data + vec.len);
    }

    void write_profile3rd_outputs(ArgumentList outputs, std::size_t offset, const CoppProfile3rd &profile)
    {
        outputs[offset] = column_vector_output(profile.a);
        outputs[offset + 1] = column_vector_output(profile.b);
        outputs[offset + 2] = factory_.createScalar(static_cast<double>(profile.num_stationary_start));
        outputs[offset + 3] = factory_.createScalar(static_cast<double>(profile.num_stationary_end));
    }

    void write_clarabel_options_outputs(ArgumentList outputs, const CoppClarabelOptions &options)
    {
        require_output_count_at_least(outputs, kClarabelOptionsArgCount, "clarabel_default_options");
        require_output_count_at_most(outputs, kClarabelOptionsArgCount, "clarabel_default_options");

        const CoppClarabelSettings &settings = options.clarabel_settings;
        outputs[0] = factory_.createScalar(static_cast<double>(options.verbosity));
        outputs[1] = factory_.createScalar(options.allow_almost_solved != 0);
        outputs[2] = factory_.createScalar(options.allow_max_iterations != 0);
        outputs[3] = factory_.createScalar(options.allow_max_time != 0);
        outputs[4] = factory_.createScalar(options.allow_callback_terminated != 0);
        outputs[5] = factory_.createScalar(options.allow_insufficient_progress != 0);
        outputs[6] = factory_.createScalar(static_cast<double>(settings.max_iter));
        outputs[7] = factory_.createScalar(settings.time_limit);
        outputs[8] = factory_.createScalar(settings.verbose != 0);
        outputs[9] = factory_.createScalar(settings.max_step_fraction);
        outputs[10] = factory_.createScalar(settings.tol_gap_abs);
        outputs[11] = factory_.createScalar(settings.tol_gap_rel);
        outputs[12] = factory_.createScalar(settings.tol_feas);
        outputs[13] = factory_.createScalar(settings.tol_infeas_abs);
        outputs[14] = factory_.createScalar(settings.tol_infeas_rel);
        outputs[15] = factory_.createScalar(settings.tol_ktratio);
        outputs[16] = factory_.createScalar(settings.reduced_tol_gap_abs);
        outputs[17] = factory_.createScalar(settings.reduced_tol_gap_rel);
        outputs[18] = factory_.createScalar(settings.reduced_tol_feas);
        outputs[19] = factory_.createScalar(settings.reduced_tol_infeas_abs);
        outputs[20] = factory_.createScalar(settings.reduced_tol_infeas_rel);
        outputs[21] = factory_.createScalar(settings.reduced_tol_ktratio);
        outputs[22] = factory_.createScalar(settings.equilibrate_enable != 0);
        outputs[23] = factory_.createScalar(static_cast<double>(settings.equilibrate_max_iter));
        outputs[24] = factory_.createScalar(settings.equilibrate_min_scaling);
        outputs[25] = factory_.createScalar(settings.equilibrate_max_scaling);
        outputs[26] = factory_.createScalar(settings.linesearch_backtrack_step);
        outputs[27] = factory_.createScalar(settings.min_switch_step_length);
        outputs[28] = factory_.createScalar(settings.min_terminate_step_length);
        outputs[29] = factory_.createScalar(static_cast<double>(settings.max_threads));
        outputs[30] = factory_.createScalar(settings.direct_kkt_solver != 0);
        outputs[31] = factory_.createScalar(static_cast<double>(settings.direct_solve_method));
        outputs[32] = factory_.createScalar(settings.static_regularization_enable != 0);
        outputs[33] = factory_.createScalar(settings.static_regularization_constant);
        outputs[34] = factory_.createScalar(settings.static_regularization_proportional);
        outputs[35] = factory_.createScalar(settings.dynamic_regularization_enable != 0);
        outputs[36] = factory_.createScalar(settings.dynamic_regularization_eps);
        outputs[37] = factory_.createScalar(settings.dynamic_regularization_delta);
        outputs[38] = factory_.createScalar(settings.iterative_refinement_enable != 0);
        outputs[39] = factory_.createScalar(settings.iterative_refinement_reltol);
        outputs[40] = factory_.createScalar(settings.iterative_refinement_abstol);
        outputs[41] = factory_.createScalar(static_cast<double>(settings.iterative_refinement_max_iter));
        outputs[42] = factory_.createScalar(settings.iterative_refinement_stop_ratio);
        outputs[43] = factory_.createScalar(settings.presolve_enable != 0);
        outputs[44] = factory_.createScalar(settings.input_sparse_dropzeros != 0);
    }

    void write_copp3_result_outputs(ArgumentList outputs, const Copp3SocpResult &result)
    {
        outputs[0] = factory_.createScalar(result.has_profile != 0);
        write_profile3rd_outputs(outputs, 1, result.profile);
        outputs[5] = column_vector_output(result.x);
        outputs[6] = column_vector_output(result.z);
        outputs[7] = column_vector_output(result.s);
        outputs[8] = factory_.createScalar(static_cast<double>(result.solver_status));
        outputs[9] = factory_.createScalar(result.obj_val);
        outputs[10] = factory_.createScalar(result.obj_val_dual);
        outputs[11] = factory_.createScalar(result.solve_time);
        outputs[12] = factory_.createScalar(static_cast<double>(result.iterations));
        outputs[13] = factory_.createScalar(result.r_prim);
        outputs[14] = factory_.createScalar(result.r_dual);
        outputs[15] = factory_.createScalar(result.objective_value);
        outputs[16] = column_vector_output(result.objective_terms);
        outputs[17] = factory_.createScalar(static_cast<double>(result.linsolver.method));
        outputs[18] = factory_.createScalar(static_cast<double>(result.linsolver.threads));
        outputs[19] = factory_.createScalar(result.linsolver.direct != 0);
        outputs[20] = factory_.createScalar(static_cast<double>(result.linsolver.nnz_a));
        outputs[21] = factory_.createScalar(static_cast<double>(result.linsolver.nnz_l));
    }

    void version(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 1, "version");
        require_output_count_at_least(outputs, 1, "version");
        require_output_count_at_most(outputs, 1, "version");
        outputs[0] = factory_.createScalar(std::string(safe_cstr(copp_version())));
    }

    void last_error(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 1, "last_error");
        require_output_count_at_least(outputs, 1, "last_error");
        require_output_count_at_most(outputs, 3, "last_error");

        const CoppStatus status = copp_last_error_code();
        outputs[0] = factory_.createScalar(static_cast<double>(status));
        if (outputs.size() >= 2)
        {
            outputs[1] = create_utf8_scalar(safe_cstr(copp_status_message(status)));
        }
        if (outputs.size() >= 3)
        {
            outputs[2] = create_utf8_scalar(last_error_detail());
        }
    }

    void clarabel_default_options(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 1, "clarabel_default_options");
        CoppClarabelOptions options;
        const CoppStatus status = copp_clarabel_default_options(&options);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        write_clarabel_options_outputs(outputs, options);
    }

    void is_valid(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "is_valid");
        require_output_count_at_least(outputs, 1, "is_valid");
        require_output_count_at_most(outputs, 1, "is_valid");

        const std::uint64_t id = copy_handle_id(inputs[1], "handle_id");
        const HandleKind kind = parse_kind(inputs[2]);
        const HandleEntry *entry = find_entry(id);
        outputs[0] = factory_.createScalar(entry != nullptr && entry->ptr != nullptr && entry->kind == kind);
    }

    void release(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "release");
        require_output_count_at_most(outputs, 1, "release");

        const std::uint64_t id = copy_handle_id(inputs[1], "handle_id");
        const bool released = release_handle(id);
        if (!outputs.empty())
        {
            outputs[0] = factory_.createScalar(released);
        }
    }

    void clear_all(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 1, "clear_all");
        require_output_count_at_most(outputs, 0, "clear_all");
        clear_all_handles();
    }

    void path_from_line_segment(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 6, "path_from_line_segment");
        require_output_count_at_least(outputs, 1, "path_from_line_segment");
        require_output_count_at_most(outputs, 1, "path_from_line_segment");
        const auto start = copy_real_vector(inputs[1], "start");
        const auto finish = copy_real_vector(inputs[2], "finish");
        CoppPath *path = nullptr;
        const CoppStatus status = copp_path_from_line_segment(
            CoppSliceF64{slice_data(start), start.size()},
            CoppSliceF64{slice_data(finish), finish.size()},
            copy_real_scalar(inputs[3], "s_min"), copy_real_scalar(inputs[4], "s_max"),
            parse_out_of_range_mode(inputs[5]), &path);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = store_handle_scalar(HandleKind::Path, path, start.size());
    }

    void path_from_polyline_legs(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "path_from_polyline_legs");
        require_output_count_at_least(outputs, 1, "path_from_polyline_legs");
        require_output_count_at_most(outputs, 1, "path_from_polyline_legs");
        const auto points = copy_real_matrix(inputs[1], "waypoints");
        if (points.rows == 0 || points.cols < 2)
        {
            throw_error("copp:InvalidArgument", "Expected at least two waypoint columns.");
        }
        const auto count = points.cols - 1;
        std::vector<CoppPath *> paths(count, nullptr);
        std::vector<std::uint64_t> ids(count, 0);
        const CoppStatus status = copp_path_from_polyline_legs(points.view(), paths.data(), count);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        try
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                // store_handle takes responsibility even if registration fails.
                ids[i] = store_handle(HandleKind::Path, std::exchange(paths[i], nullptr), points.rows);
            }
            outputs[0] = factory_.createArray<std::uint64_t>({count, 1}, ids.data(), ids.data() + count);
        }
        catch (...)
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                if (ids[i] != 0)
                {
                    release_handle(ids[i]);
                }
                else if (paths[i] != nullptr)
                {
                    copp_path_free(paths[i]);
                }
            }
            throw;
        }
    }

    void path_from_waypoints(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 9, "path_from_waypoints");
        require_output_count_at_least(outputs, 1, "path_from_waypoints");
        require_output_count_at_most(outputs, 1, "path_from_waypoints");

        const NumericMatrix waypoints = copy_real_matrix(inputs[1], "waypoints");
        if (waypoints.rows == 0 || waypoints.cols == 0)
        {
            throw_error("copp:InvalidArgument", "waypoints must be a non-empty dim-by-N matrix.");
        }

        const double s_min = copy_real_scalar(inputs[2], "s_min");
        const double s_max = copy_real_scalar(inputs[3], "s_max");
        const std::size_t order = copy_size_scalar(inputs[4], "order");
        const CoppPathOutOfRangeMode out_of_range_mode = parse_out_of_range_mode(inputs[5]);
        const NumericMatrix start_state = copy_real_matrix(inputs[6], "start_state");
        const NumericMatrix end_state = copy_real_matrix(inputs[7], "end_state");
        const CoppPathParametrization parametrization = parse_parametrization(inputs[8]);

        CoppPathOptions options;
        CoppStatus status = copp_path_default_options(s_min, s_max, &options);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        options.order = order;
        options.out_of_range_mode = out_of_range_mode;
        options.parametrization = parametrization;
        options.start_state = start_state.view();
        options.end_state = end_state.view();

        CoppPath *path = nullptr;
        status = copp_path_from_waypoints_interpolating(waypoints.view(), options, &path);
        if (status != COPP_STATUS_OK)
        {
            const std::string identifier = status_identifier(status);
            const std::string message = status_message(status);
            if (path != nullptr)
            {
                copp_path_free(path);
            }
            throw_error(identifier, message);
        }

        outputs[0] = store_handle_scalar(HandleKind::Path, path, waypoints.rows);
    }

    void path_from_waypoints_fitting(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 8, "path_from_waypoints_fitting");
        require_output_count_at_least(outputs, 1, "path_from_waypoints_fitting");
        require_output_count_at_most(outputs, 1, "path_from_waypoints_fitting");

        const NumericMatrix waypoints = copy_real_matrix(inputs[1], "waypoints");
        if (waypoints.rows == 0 || waypoints.cols == 0)
        {
            throw_error("copp:InvalidArgument", "waypoints must be a non-empty dim-by-N matrix.");
        }

        // A scalar tolerance is broadcast to every selected axis; a longer
        // vector is forwarded as tolerance_per_axis in the order of axes.
        const auto tolerance = copy_real_vector(inputs[2], "tolerance");
        if (tolerance.empty())
        {
            throw_error("copp:InvalidArgument", "tolerance must be a scalar or a vector with one entry per selected axis.");
        }
        const auto axes = copy_size_vector(inputs[3], "axes");
        const auto parameters = copy_real_vector(inputs[4], "parameters");
        const std::size_t max_refinements = copy_size_scalar(inputs[5], "max_refinements");
        const std::size_t max_segments = copy_size_scalar(inputs[6], "max_segments");
        const CoppPathOutOfRangeMode out_of_range_mode = parse_out_of_range_mode(inputs[7]);

        CoppSmoothingOptions options;
        CoppStatus status = copp_smoothing_default_options(&options);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        if (tolerance.size() == 1)
        {
            options.tolerance = tolerance[0];
        }
        else
        {
            options.tolerance_per_axis = CoppSliceF64{slice_data(tolerance), tolerance.size()};
        }
        options.axes = CoppSliceUsize{axes.empty() ? nullptr : axes.data(), axes.size()};
        options.parameters = CoppSliceF64{slice_data(parameters), parameters.size()};
        options.max_refinements = max_refinements;
        options.max_segments = max_segments;
        options.out_of_range_mode = out_of_range_mode;

        CoppPath *path = nullptr;
        status = copp_path_from_waypoints_fitting(waypoints.view(), options, &path);
        if (status != COPP_STATUS_OK)
        {
            const std::string identifier = status_identifier(status);
            const std::string message = status_message(status);
            if (path != nullptr)
            {
                copp_path_free(path);
            }
            throw_error(identifier, message);
        }

        outputs[0] = store_handle_scalar(HandleKind::Path, path, waypoints.rows);
    }

    void path_smoothing_report(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "path_smoothing_report");
        require_output_count_at_least(outputs, 8, "path_smoothing_report");
        require_output_count_at_most(outputs, 8, "path_smoothing_report");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::Path, true);
        const auto *path = static_cast<const CoppPath *>(borrowed.ptr);
        bool has_report = false;
        CoppSmoothingReportGuard report;
        const CoppStatus status = copp_path_smoothing_report(path, &has_report, &report.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        // axes are returned as native 0-based row indices; the MATLAB wrapper
        // converts them to 1-based row indices.
        outputs[0] = factory_.createScalar(has_report);
        outputs[1] = report.value.axes.len == 0
                         ? factory_.createArray<double>({0, 1})
                         : usize_column_vector_output(report.value.axes);
        outputs[2] = factory_.createScalar(static_cast<double>(report.value.segments));
        outputs[3] = factory_.createScalar(static_cast<double>(report.value.interpolated_segments));
        outputs[4] = factory_.createScalar(static_cast<double>(report.value.refinements));
        outputs[5] = factory_.createScalar(static_cast<double>(report.value.fitting_rows));
        outputs[6] = factory_.createScalar(static_cast<double>(report.value.checked_intervals));
        outputs[7] = column_vector_output(report.value.max_errors);
    }

    void path_from_evaluator_2nd(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 5, "path_from_evaluator_2nd");
        require_output_count_at_least(outputs, 1, "path_from_evaluator_2nd");
        require_output_count_at_most(outputs, 1, "path_from_evaluator_2nd");

        const std::size_t dim = copy_size_scalar(inputs[2], "dim");
        if (dim == 0)
        {
            throw_error("copp:InvalidArgument", "dim must be positive.");
        }
        const double s_min = copy_real_scalar(inputs[3], "s_min");
        const double s_max = copy_real_scalar(inputs[4], "s_max");

        auto borrow_state = std::make_shared<HandleBorrowState>();
        auto context = std::make_shared<PathCallbackContext>(
            this,
            borrow_state,
            inputs[1],
            inputs[1],
            true,
            false);

        CoppPath *path = nullptr;
        const CoppStatus status = copp_path_from_evaluator_2nd(
            dim,
            s_min,
            s_max,
            matlab_path_evaluator_2nd_callback,
            context.get(),
            &path);
        if (status != COPP_STATUS_OK)
        {
            if (path != nullptr)
            {
                copp_path_free(path);
            }
            throw_status(status);
        }

        outputs[0] = store_handle_scalar(
            HandleKind::Path, path, dim, std::move(borrow_state), {std::move(context)});
    }

    void path_from_evaluator_3rd(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 7, "path_from_evaluator_3rd");
        require_output_count_at_least(outputs, 1, "path_from_evaluator_3rd");
        require_output_count_at_most(outputs, 1, "path_from_evaluator_3rd");

        const bool has_evaluator_2nd = copy_size_scalar(inputs[3], "has_evaluator_2nd") != 0;
        const std::size_t dim = copy_size_scalar(inputs[4], "dim");
        if (dim == 0)
        {
            throw_error("copp:InvalidArgument", "dim must be positive.");
        }
        const double s_min = copy_real_scalar(inputs[5], "s_min");
        const double s_max = copy_real_scalar(inputs[6], "s_max");

        auto borrow_state = std::make_shared<HandleBorrowState>();
        auto context = std::make_shared<PathCallbackContext>(
            this,
            borrow_state,
            has_evaluator_2nd ? inputs[2] : inputs[1],
            inputs[1],
            has_evaluator_2nd,
            true);

        CoppPath *path = nullptr;
        const CoppStatus status = copp_path_from_evaluator_3rd(
            dim,
            s_min,
            s_max,
            has_evaluator_2nd ? matlab_path_evaluator_2nd_callback : nullptr,
            matlab_path_evaluator_3rd_callback,
            context.get(),
            &path);
        if (status != COPP_STATUS_OK)
        {
            if (path != nullptr)
            {
                copp_path_free(path);
            }
            throw_status(status);
        }

        outputs[0] = store_handle_scalar(
            HandleKind::Path, path, dim, std::move(borrow_state), {std::move(context)});
    }

    void path_dim(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "path_dim");
        require_output_count_at_least(outputs, 1, "path_dim");
        require_output_count_at_most(outputs, 1, "path_dim");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        const HandleEntry *entry = checked_entry(id, HandleKind::Path);
        if (entry->dim > 0)
        {
            outputs[0] = factory_.createScalar(static_cast<double>(entry->dim));
            return;
        }
        auto borrowed = borrow_const_handle(id, HandleKind::Path, true);
        const auto *path = static_cast<const CoppPath *>(borrowed.ptr);
        std::size_t dim = 0;
        const CoppStatus status = copp_path_dim(path, &dim);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(static_cast<double>(dim));
    }

    void path_s_range(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "path_s_range");
        require_output_count_at_least(outputs, 1, "path_s_range");
        require_output_count_at_most(outputs, 1, "path_s_range");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::Path, true);
        const auto *path = static_cast<const CoppPath *>(borrowed.ptr);
        double s_min = 0.0;
        double s_max = 0.0;
        const CoppStatus status = copp_path_s_range(path, &s_min, &s_max);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        const double values[2] = {s_min, s_max};
        outputs[0] = factory_.createArray<double>({1, 2}, values, values + 2);
    }

    void path_evaluate_q(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "path_evaluate_q");
        require_output_count_at_least(outputs, 1, "path_evaluate_q");
        require_output_count_at_most(outputs, 1, "path_evaluate_q");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::Path);
        const auto *path = static_cast<const CoppPath *>(borrowed.ptr);
        const auto s = copy_real_vector(inputs[2], "s");

        CoppMatrixGuard q;
        const CoppStatus status = copp_path_evaluate_q(
            path,
            CoppSliceF64{slice_data(s), s.size()},
            &q.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        outputs[0] = matrix_output(q.value);
    }

    void path_evaluate_up_to_2nd(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "path_evaluate_up_to_2nd");
        require_output_count_at_least(outputs, 3, "path_evaluate_up_to_2nd");
        require_output_count_at_most(outputs, 3, "path_evaluate_up_to_2nd");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::Path);
        const auto *path = static_cast<const CoppPath *>(borrowed.ptr);
        const auto s = copy_real_vector(inputs[2], "s");

        CoppMatrixGuard q;
        CoppMatrixGuard dq;
        CoppMatrixGuard ddq;
        const CoppStatus status = copp_path_evaluate_up_to_2nd(
            path,
            CoppSliceF64{slice_data(s), s.size()},
            &q.value,
            &dq.value,
            &ddq.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        outputs[0] = matrix_output(q.value);
        outputs[1] = matrix_output(dq.value);
        outputs[2] = matrix_output(ddq.value);
    }

    void path_evaluate_up_to_3rd(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "path_evaluate_up_to_3rd");
        require_output_count_at_least(outputs, 4, "path_evaluate_up_to_3rd");
        require_output_count_at_most(outputs, 4, "path_evaluate_up_to_3rd");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::Path);
        const auto *path = static_cast<const CoppPath *>(borrowed.ptr);
        const auto s = copy_real_vector(inputs[2], "s");

        CoppMatrixGuard q;
        CoppMatrixGuard dq;
        CoppMatrixGuard ddq;
        CoppMatrixGuard dddq;
        const CoppStatus status = copp_path_evaluate_up_to_3rd(
            path,
            CoppSliceF64{slice_data(s), s.size()},
            &q.value,
            &dq.value,
            &ddq.value,
            &dddq.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        outputs[0] = matrix_output(q.value);
        outputs[1] = matrix_output(dq.value);
        outputs[2] = matrix_output(ddq.value);
        outputs[3] = matrix_output(dddq.value);
    }

    void robot_create(ArgumentList outputs, ArgumentList inputs)
    {
        if (inputs.size() != 2 && inputs.size() != 3)
        {
            throw_error("copp:InvalidArgument", "robot_create expects 2 or 3 MEX inputs including the command.");
        }
        require_output_count_at_least(outputs, 1, "robot_create");
        require_output_count_at_most(outputs, 1, "robot_create");

        const std::size_t dim = copy_size_scalar(inputs[1], "dim");
        if (dim == 0)
        {
            throw_error("copp:InvalidArgument", "dim must be positive.");
        }

        // The dynamics are fixed for the life of the robot. Path instances
        // call them for torque limits and torque objectives, so the context
        // also outlives the Robot handle while instances exist.
        auto borrow_state = std::make_shared<HandleBorrowState>();
        std::vector<std::shared_ptr<CallbackContext>> callbacks;
        CoppInverseDynamicsFn inverse_dynamics = nullptr;
        void *inverse_dynamics_user_data = nullptr;
        if (inputs.size() == 3 && is_point_mass_marker(inputs[2]))
        {
            inverse_dynamics = copp_point_mass_dynamics;
        }
        else if (inputs.size() == 3)
        {
            require_callable(inputs[2], "inverse_dynamics callback");
            auto context = std::make_shared<RobotDynamicsCallbackContext>(this, borrow_state, inputs[2]);
            inverse_dynamics = matlab_inverse_dynamics_callback;
            inverse_dynamics_user_data = context.get();
            callbacks.push_back(std::move(context));
        }

        CoppRobot *robot = nullptr;
        const CoppStatus status = copp_robot_create(dim, inverse_dynamics, inverse_dynamics_user_data, &robot);
        if (status != COPP_STATUS_OK)
        {
            if (robot != nullptr)
            {
                copp_robot_free(robot);
            }
            throw_status(status);
        }
        outputs[0] = store_handle_scalar(
            HandleKind::Robot, robot, dim, std::move(borrow_state), std::move(callbacks));
    }

    void robot_dim(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "robot_dim");
        require_output_count_at_least(outputs, 1, "robot_dim");
        require_output_count_at_most(outputs, 1, "robot_dim");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        const HandleEntry *entry = checked_entry(id, HandleKind::Robot);
        if (entry->dim > 0)
        {
            outputs[0] = factory_.createScalar(static_cast<double>(entry->dim));
            return;
        }
        auto borrowed = borrow_const_handle(id, HandleKind::Robot, true);
        const auto *robot = static_cast<const CoppRobot *>(borrowed.ptr);
        std::size_t dim = 0;
        const CoppStatus status = copp_robot_dim(robot, &dim);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(static_cast<double>(dim));
    }

    void robot_config(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "robot_config");
        require_output_count_at_least(outputs, 1, "robot_config");
        require_output_count_at_most(outputs, 1, "robot_config");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::Robot, true);
        CoppSpace space{};
        const CoppStatus status = copp_robot_config(static_cast<const CoppRobot *>(borrowed.ptr), &space);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = space_output(space);
    }

    void robot_track_path(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 5, "robot_track_path");
        require_output_count_at_least(outputs, 1, "robot_track_path");
        require_output_count_at_most(outputs, 1, "robot_track_path");

        const auto robot_id = copy_handle_id(inputs[1], "robot_id");
        auto robot_borrowed = borrow_const_handle(robot_id, HandleKind::Robot);
        const auto *robot = static_cast<const CoppRobot *>(robot_borrowed.ptr);
        const CoppSpace space = copy_space(inputs[2]);
        const auto path_id = copy_handle_id(inputs[3], "path_id");
        auto path_borrowed = borrow_const_handle(path_id, HandleKind::Path);
        const auto *path = static_cast<const CoppPath *>(path_borrowed.ptr);
        const auto s = copy_real_vector(inputs[4], "s");

        // The instance shares the robot and the path, so it keeps their
        // MATLAB callbacks alive after the Robot and Path handles are released.
        std::vector<std::shared_ptr<CallbackContext>> callbacks = checked_entry(robot_id, HandleKind::Robot)->callbacks;
        append_callbacks(callbacks, checked_entry(path_id, HandleKind::Path)->callbacks);

        CoppPathInstance *instance = nullptr;
        const CoppStatus status = copp_robot_track_path(
            robot, space, path, CoppSliceF64{slice_data(s), s.size()}, &instance);
        if (status != COPP_STATUS_OK)
        {
            if (instance != nullptr)
            {
                copp_path_instance_free(instance);
            }
            throw_status(status);
        }
        outputs[0] = store_handle_scalar(
            HandleKind::PathInstance, instance, robot_borrowed.dim, nullptr, std::move(callbacks));
    }

    void robot_track_derivatives(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 8, "robot_track_derivatives");
        require_output_count_at_least(outputs, 1, "robot_track_derivatives");
        require_output_count_at_most(outputs, 1, "robot_track_derivatives");

        const auto robot_id = copy_handle_id(inputs[1], "robot_id");
        auto robot_borrowed = borrow_const_handle(robot_id, HandleKind::Robot);
        const auto *robot = static_cast<const CoppRobot *>(robot_borrowed.ptr);
        const CoppSpace space = copy_space(inputs[2]);
        const PathDerivativeInputs d = copy_path_derivatives(inputs, 3);
        const auto s = copy_real_vector(inputs[7], "s");
        std::vector<std::shared_ptr<CallbackContext>> callbacks = checked_entry(robot_id, HandleKind::Robot)->callbacks;

        CoppPathInstance *instance = nullptr;
        const CoppStatus status = copp_robot_track_derivatives(
            robot,
            space,
            d.q.view(),
            d.dq.view(),
            d.ddq.view(),
            d.dddq.view(),
            CoppSliceF64{slice_data(s), s.size()},
            &instance);
        if (status != COPP_STATUS_OK)
        {
            if (instance != nullptr)
            {
                copp_path_instance_free(instance);
            }
            throw_status(status);
        }
        outputs[0] = store_handle_scalar(
            HandleKind::PathInstance, instance, robot_borrowed.dim, nullptr, std::move(callbacks));
    }

    void instance_dim(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "instance_dim");
        require_output_count_at_least(outputs, 1, "instance_dim");
        require_output_count_at_most(outputs, 1, "instance_dim");

        // A path instance has the dimension of its robot, cached at creation.
        const auto id = copy_handle_id(inputs[1], "handle_id");
        const HandleEntry *entry = checked_entry(id, HandleKind::PathInstance);
        outputs[0] = factory_.createScalar(static_cast<double>(entry->dim));
    }

    void instance_len(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "instance_len");
        require_output_count_at_least(outputs, 1, "instance_len");
        require_output_count_at_most(outputs, 1, "instance_len");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::PathInstance, true);
        std::size_t len = 0;
        const CoppStatus status =
            copp_path_instance_len(static_cast<const CoppPathInstance *>(borrowed.ptr), &len);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(static_cast<double>(len));
    }

    void instance_s(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "instance_s");
        require_output_count_at_least(outputs, 1, "instance_s");
        require_output_count_at_most(outputs, 1, "instance_s");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::PathInstance, true);
        CoppVecGuard s;
        const CoppStatus status =
            copp_path_instance_s(static_cast<const CoppPathInstance *>(borrowed.ptr), &s.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = column_vector_output(s.value);
    }

    void instance_idx_s_start(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "instance_idx_s_start");
        require_output_count_at_least(outputs, 1, "instance_idx_s_start");
        require_output_count_at_most(outputs, 1, "instance_idx_s_start");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::PathInstance, true);
        std::size_t idx_s_start = 0;
        const CoppStatus status = copp_path_instance_idx_s_start(
            static_cast<const CoppPathInstance *>(borrowed.ptr), &idx_s_start);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(static_cast<double>(idx_s_start));
    }

    void instance_set_idx_s_start(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "instance_set_idx_s_start");
        require_output_count_at_most(outputs, 0, "instance_set_idx_s_start");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::PathInstance);
        const std::size_t idx_s_start = copy_size_scalar(inputs[2], "idx_s_start");
        const CoppStatus status =
            copp_path_instance_set_idx_s_start(static_cast<CoppPathInstance *>(borrowed.ptr), idx_s_start);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void instance_source(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "instance_source");
        require_output_count_at_least(outputs, 1, "instance_source");
        require_output_count_at_most(outputs, 1, "instance_source");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::PathInstance, true);
        CoppSpace space{};
        const CoppStatus status =
            copp_path_instance_source(static_cast<const CoppPathInstance *>(borrowed.ptr), &space);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = space_output(space);
    }

    void instance_torque_coefficients(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 4, "instance_torque_coefficients");
        require_output_count_at_least(outputs, 3, "instance_torque_coefficients");
        require_output_count_at_most(outputs, 3, "instance_torque_coefficients");

        auto instance = borrow_const_handle(copy_handle_id(inputs[1], "instance_id"), HandleKind::PathInstance);
        const auto first = copy_size_scalar(inputs[2], "idx_s_start");
        const auto len = copy_size_scalar(inputs[3], "len");
        CoppTorqueCoefficients *ptr = nullptr;
        const auto status = copp_path_instance_torque_coefficients(
            static_cast<const CoppPathInstance *>(instance.ptr), first, len, &ptr);
        TorquePtr coefficients(ptr, copp_torque_coefficients_free);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        CoppMatrixGuard a, b, g;
        const auto result = copp_torque_coefficients_matrices(coefficients.get(), &a.value, &b.value, &g.value);
        if (result != COPP_STATUS_OK)
        {
            throw_status(result);
        }
        outputs[0] = matrix_output(a.value);
        outputs[1] = matrix_output(b.value);
        outputs[2] = matrix_output(g.value);
    }

    void instance_generate_constraints(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "instance_generate_constraints");
        require_output_count_at_least(outputs, 1, "instance_generate_constraints");
        require_output_count_at_most(outputs, 1, "instance_generate_constraints");

        // Function bounds and the inverse dynamics run as MATLAB callbacks
        // here, so neither handle may be in use by one of them.
        auto instance = borrow_const_handle(copy_handle_id(inputs[1], "instance_id"), HandleKind::PathInstance);
        auto limits = borrow_const_handle(copy_handle_id(inputs[2], "limits_id"), HandleKind::LimitSet);
        CoppConstraints *constraints = nullptr;
        const CoppStatus status = copp_path_instance_generate_constraints(
            static_cast<const CoppPathInstance *>(instance.ptr),
            static_cast<const CoppLimitSet *>(limits.ptr),
            &constraints);
        if (status != COPP_STATUS_OK)
        {
            if (constraints != nullptr)
            {
                copp_constraints_free(constraints);
            }
            throw_status(status);
        }
        // The rows are plain numbers and call no MATLAB callbacks.
        outputs[0] = store_handle_scalar(HandleKind::Constraints, constraints);
    }

    void instance_eval(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 4, "instance_eval");
        require_output_count_at_least(outputs, 4, "instance_eval");
        require_output_count_at_most(outputs, 4, "instance_eval");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::PathInstance);
        const auto *instance = static_cast<const CoppPathInstance *>(borrowed.ptr);
        const CoppSpace space = copy_space(inputs[2]);
        const auto s = copy_real_vector(inputs[3], "s");

        CoppMatrixGuard q;
        CoppMatrixGuard dq;
        CoppMatrixGuard ddq;
        CoppMatrixGuard dddq;
        const CoppStatus status = copp_path_instance_eval(
            instance,
            space,
            CoppSliceF64{slice_data(s), s.size()},
            &q.value,
            &dq.value,
            &ddq.value,
            &dddq.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        outputs[0] = matrix_output(q.value);
        outputs[1] = matrix_output(dq.value);
        outputs[2] = matrix_output(ddq.value);
        outputs[3] = matrix_output(dddq.value);
    }

    void instance_path_regularity_tol(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "instance_path_regularity_tol");
        require_output_count_at_most(outputs, 1, "instance_path_regularity_tol");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::PathInstance, true);
        const auto *instance = static_cast<const CoppPathInstance *>(borrowed.ptr);
        double tol = 0.0;
        const CoppStatus status = copp_path_instance_path_regularity_tol(instance, &tol);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(tol);
    }

    void instance_set_path_regularity_tol(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "instance_set_path_regularity_tol");
        require_output_count_at_most(outputs, 0, "instance_set_path_regularity_tol");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::PathInstance);
        auto *instance = static_cast<CoppPathInstance *>(borrowed.ptr);
        const double tol = copy_real_scalar(inputs[2], "tol", ValuePolicy::AllowInfinity);
        const CoppStatus status = copp_path_instance_set_path_regularity_tol(instance, tol);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void instance_check_path_regularity(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 6, "instance_check_path_regularity");
        require_output_count_at_most(outputs, 0, "instance_check_path_regularity");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::PathInstance, true);
        const auto *instance = static_cast<const CoppPathInstance *>(borrowed.ptr);
        const std::size_t idx_s_start = copy_size_scalar(inputs[2], "idx_s_start");
        const std::size_t idx_s_final = copy_size_scalar(inputs[3], "idx_s_final");
        const std::size_t order_sz = copy_size_scalar(inputs[4], "order");
        const double tol = copy_real_scalar(inputs[5], "tol", ValuePolicy::AllowInfinity);
        const std::uint8_t order = order_sz > 255
                                       ? static_cast<std::uint8_t>(255)
                                       : static_cast<std::uint8_t>(order_sz);
        const CoppStatus status = copp_path_instance_check_path_regularity(
            instance, idx_s_start, idx_s_final, order, tol);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void limit_set_create(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "limit_set_create");
        require_output_count_at_least(outputs, 1, "limit_set_create");
        require_output_count_at_most(outputs, 1, "limit_set_create");

        const auto robot_id = copy_handle_id(inputs[1], "robot_id");
        auto robot = borrow_const_handle(robot_id, HandleKind::Robot, true);
        CoppLimitSet *limits = nullptr;
        const CoppStatus status = copp_limit_set_create(static_cast<const CoppRobot *>(robot.ptr), &limits);
        if (status != COPP_STATUS_OK)
        {
            if (limits != nullptr)
            {
                copp_limit_set_free(limits);
            }
            throw_status(status);
        }
        outputs[0] = store_handle_scalar(HandleKind::LimitSet, limits, robot.dim);
    }

    void limit_set_add_kinematic(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 4, "limit_set_add_kinematic");
        require_output_count_at_most(outputs, 0, "limit_set_add_kinematic");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::LimitSet);
        const CoppSpace space = copy_space(inputs[2]);
        LimitStorage storage;
        const CoppKinematicLimits limits = copy_kinematic_limits(
            inputs[3], storage, checked_entry(id, HandleKind::LimitSet)->borrow_state);
        const CoppStatus status =
            copp_limit_set_add_kinematic(static_cast<CoppLimitSet *>(borrowed.ptr), space, &limits);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        adopt_callbacks(id, storage.callbacks);
    }

    void limit_set_add_dynamic(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "limit_set_add_dynamic");
        require_output_count_at_most(outputs, 0, "limit_set_add_dynamic");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::LimitSet);
        LimitStorage storage;
        const CoppTorqueLimits torque{copy_signed_bound(
            inputs[2],
            "torque",
            storage,
            checked_entry(id, HandleKind::LimitSet)->borrow_state)};
        const CoppStatus status = copp_limit_set_add_dynamic(static_cast<CoppLimitSet *>(borrowed.ptr), &torque);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        adopt_callbacks(id, storage.callbacks);
    }

    void limit_set_is_empty(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "limit_set_is_empty");
        require_output_count_at_least(outputs, 1, "limit_set_is_empty");
        require_output_count_at_most(outputs, 1, "limit_set_is_empty");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::LimitSet, true);
        bool is_empty = true;
        const CoppStatus status =
            copp_limit_set_is_empty(static_cast<const CoppLimitSet *>(borrowed.ptr), &is_empty);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(is_empty);
    }

    void limit_set_clone(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "limit_set_clone");
        require_output_count_at_least(outputs, 1, "limit_set_clone");
        require_output_count_at_most(outputs, 1, "limit_set_clone");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_const_handle(id, HandleKind::LimitSet, true);
        CoppLimitSet *copy = nullptr;
        const CoppStatus status = copp_limit_set_clone(static_cast<const CoppLimitSet *>(borrowed.ptr), &copy);
        if (status != COPP_STATUS_OK)
        {
            if (copy != nullptr)
            {
                copp_limit_set_free(copy);
            }
            throw_status(status);
        }
        // The copy shares the function bounds of the original.
        const HandleEntry *entry = checked_entry(id, HandleKind::LimitSet);
        outputs[0] = store_handle_scalar(HandleKind::LimitSet, copy, entry->dim, nullptr, entry->callbacks);
    }

    void constraints_create(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "constraints_create");
        require_output_count_at_least(outputs, 1, "constraints_create");
        require_output_count_at_most(outputs, 1, "constraints_create");

        const std::size_t capacity = copy_size_scalar(inputs[1], "capacity");
        CoppConstraints *constraints = nullptr;
        const CoppStatus status = copp_constraints_create(capacity, &constraints);
        if (status != COPP_STATUS_OK)
        {
            if (constraints != nullptr)
            {
                copp_constraints_free(constraints);
            }
            throw_status(status);
        }
        outputs[0] = store_handle_scalar(HandleKind::Constraints, constraints);
    }

    void constraints_append_s(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "constraints_append_s");
        require_output_count_at_most(outputs, 0, "constraints_append_s");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::Constraints);
        auto *constraints = static_cast<CoppConstraints *>(borrowed.ptr);
        const auto s = copy_real_vector(inputs[2], "s");
        const CoppStatus status = copp_constraints_append_s(constraints, CoppSliceF64{slice_data(s), s.size()});
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void constraints_add_raw_1st(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 4, "constraints_add_raw_1st");
        require_output_count_at_most(outputs, 0, "constraints_add_raw_1st");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::Constraints);
        auto *constraints = static_cast<CoppConstraints *>(borrowed.ptr);
        const std::size_t idx_s = copy_size_scalar(inputs[2], "idx_s");
        const NumericMatrix amax = copy_real_matrix(inputs[3], "amax", ValuePolicy::AllowInfinity);

        const CoppStatus status = copp_constraints_add_raw_1st(constraints, idx_s, amax.view());
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void constraints_add_raw_2nd(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 6, "constraints_add_raw_2nd");
        require_output_count_at_most(outputs, 0, "constraints_add_raw_2nd");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::Constraints);
        auto *constraints = static_cast<CoppConstraints *>(borrowed.ptr);
        const std::size_t idx_s = copy_size_scalar(inputs[2], "idx_s");
        const NumericMatrix acc_a = copy_real_matrix(inputs[3], "acc_a");
        const NumericMatrix acc_b = copy_real_matrix(inputs[4], "acc_b");
        const NumericMatrix acc_max = copy_real_matrix(inputs[5], "acc_max", ValuePolicy::AllowInfinity);
        if (acc_a.rows != acc_b.rows || acc_a.cols != acc_b.cols ||
            acc_a.rows != acc_max.rows || acc_a.cols != acc_max.cols)
        {
            throw_error("copp:InvalidArgument", "acc_a, acc_b, and acc_max must have the same shape.");
        }

        const CoppStatus status = copp_constraints_add_raw_2nd(
            constraints, idx_s, acc_a.view(), acc_b.view(), acc_max.view());
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void constraints_add_raw_3rd(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 8, "constraints_add_raw_3rd");
        require_output_count_at_most(outputs, 0, "constraints_add_raw_3rd");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::Constraints);
        auto *constraints = static_cast<CoppConstraints *>(borrowed.ptr);
        const std::size_t idx_s = copy_size_scalar(inputs[2], "idx_s");
        const NumericMatrix jerk_a = copy_real_matrix(inputs[3], "jerk_a");
        const NumericMatrix jerk_b = copy_real_matrix(inputs[4], "jerk_b");
        const NumericMatrix jerk_c = copy_real_matrix(inputs[5], "jerk_c");
        const NumericMatrix jerk_d = copy_real_matrix(inputs[6], "jerk_d");
        const NumericMatrix jerk_max = copy_real_matrix(inputs[7], "jerk_max", ValuePolicy::AllowInfinity);
        if (jerk_a.rows != jerk_b.rows || jerk_a.cols != jerk_b.cols ||
            jerk_a.rows != jerk_c.rows || jerk_a.cols != jerk_c.cols ||
            jerk_a.rows != jerk_d.rows || jerk_a.cols != jerk_d.cols ||
            jerk_a.rows != jerk_max.rows || jerk_a.cols != jerk_max.cols)
        {
            throw_error("copp:InvalidArgument", "jerk_a, jerk_b, jerk_c, jerk_d, and jerk_max must have the same shape.");
        }

        const CoppStatus status = copp_constraints_add_raw_3rd(
            constraints,
            idx_s,
            jerk_a.view(),
            jerk_b.view(),
            jerk_c.view(),
            jerk_d.view(),
            jerk_max.view());
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void constraints_add_limits(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 4, "constraints_add_limits");
        require_output_count_at_most(outputs, 0, "constraints_add_limits");

        // Function bounds and the inverse dynamics run as MATLAB callbacks
        // here, so none of the handles may be in use by one of them.
        auto limits = borrow_const_handle(copy_handle_id(inputs[2], "limits_id"), HandleKind::LimitSet);
        auto instance = borrow_const_handle(copy_handle_id(inputs[3], "instance_id"), HandleKind::PathInstance);
        auto borrowed = borrow_mutable_handle(copy_handle_id(inputs[1], "handle_id"), HandleKind::Constraints);
        const CoppStatus status = copp_constraints_add_limits(
            static_cast<CoppConstraints *>(borrowed.ptr),
            static_cast<const CoppLimitSet *>(limits.ptr),
            static_cast<const CoppPathInstance *>(instance.ptr));
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void constraints_clear(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "constraints_clear");
        require_output_count_at_most(outputs, 0, "constraints_clear");

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::Constraints);
        auto *constraints = static_cast<CoppConstraints *>(borrowed.ptr);
        const bool keep_idx_s = copy_bool_scalar(inputs[2], "keep_idx_s");
        const CoppStatus status = copp_constraints_clear(constraints, keep_idx_s);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void constraints_pop_n(ArgumentList outputs, ArgumentList inputs, bool front)
    {
        const char *name = front ? "constraints_pop_front_n" : "constraints_pop_back_n";
        require_input_count(inputs, 3, name);
        require_output_count_at_most(outputs, 0, name);

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::Constraints);
        auto *constraints = static_cast<CoppConstraints *>(borrowed.ptr);
        const std::size_t n = copy_size_scalar(inputs[2], "n");
        const CoppStatus status = front
                                      ? copp_constraints_pop_front_n(constraints, n)
                                      : copp_constraints_pop_back_n(constraints, n);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void constraints_pop_until(ArgumentList outputs, ArgumentList inputs, bool front)
    {
        const char *name = front ? "constraints_pop_front_until" : "constraints_pop_back_until";
        require_input_count(inputs, 3, name);
        require_output_count_at_most(outputs, 0, name);

        const auto id = copy_handle_id(inputs[1], "handle_id");
        auto borrowed = borrow_mutable_handle(id, HandleKind::Constraints);
        auto *constraints = static_cast<CoppConstraints *>(borrowed.ptr);
        const std::size_t idx_s_cut = copy_size_scalar(inputs[2], "idx_s_cut");
        const CoppStatus status = front
                                      ? copp_constraints_pop_front_until(constraints, idx_s_cut)
                                      : copp_constraints_pop_back_until(constraints, idx_s_cut);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
    }

    void constraints_len(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "constraints_len");
        require_output_count_at_least(outputs, 1, "constraints_len");
        require_output_count_at_most(outputs, 1, "constraints_len");

        auto borrowed = borrow_const_handle(copy_handle_id(inputs[1], "handle_id"), HandleKind::Constraints, true);
        std::size_t len = 0;
        const CoppStatus status = copp_constraints_len(static_cast<const CoppConstraints *>(borrowed.ptr), &len);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(static_cast<double>(len));
    }

    void constraints_is_empty(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "constraints_is_empty");
        require_output_count_at_least(outputs, 1, "constraints_is_empty");
        require_output_count_at_most(outputs, 1, "constraints_is_empty");

        auto borrowed = borrow_const_handle(copy_handle_id(inputs[1], "handle_id"), HandleKind::Constraints, true);
        bool is_empty = true;
        const CoppStatus status =
            copp_constraints_is_empty(static_cast<const CoppConstraints *>(borrowed.ptr), &is_empty);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(is_empty);
    }

    void constraints_idx_s_range(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 2, "constraints_idx_s_range");
        require_output_count_at_least(outputs, 1, "constraints_idx_s_range");
        require_output_count_at_most(outputs, 1, "constraints_idx_s_range");

        auto borrowed = borrow_const_handle(copy_handle_id(inputs[1], "handle_id"), HandleKind::Constraints, true);
        const auto *constraints = static_cast<const CoppConstraints *>(borrowed.ptr);
        std::size_t idx_s_start = 0;
        std::size_t idx_s_end = 0;
        const CoppStatus status_start = copp_constraints_idx_s_start(constraints, &idx_s_start);
        if (status_start != COPP_STATUS_OK)
        {
            throw_status(status_start);
        }
        const CoppStatus status_end = copp_constraints_idx_s_end(constraints, &idx_s_end);
        if (status_end != COPP_STATUS_OK)
        {
            throw_status(status_end);
        }
        if (idx_s_end <= idx_s_start)
        {
            outputs[0] = factory_.createArray<double>({1, 2}, {1.0, 0.0});
        }
        else
        {
            outputs[0] = factory_.createArray<double>(
                {1, 2},
                {static_cast<double>(idx_s_start + 1), static_cast<double>(idx_s_end)});
        }
    }

    void constraints_values(ArgumentList outputs, ArgumentList inputs, bool amax)
    {
        const char *name = amax ? "constraints_amax_values" : "constraints_s_values";
        require_input_count(inputs, 4, name);
        require_output_count_at_least(outputs, 1, name);
        require_output_count_at_most(outputs, 1, name);

        auto borrowed = borrow_const_handle(copy_handle_id(inputs[1], "handle_id"), HandleKind::Constraints, true);
        const auto *constraints = static_cast<const CoppConstraints *>(borrowed.ptr);
        const std::size_t idx_s_from = copy_size_scalar(inputs[2], "idx_s_from");
        const std::size_t idx_s_to = copy_size_scalar(inputs[3], "idx_s_to");
        CoppVecGuard values;
        const CoppStatus status = amax
                                      ? copp_constraints_amax_vec(constraints, idx_s_from, idx_s_to, &values.value)
                                      : copp_constraints_s_vec(constraints, idx_s_from, idx_s_to, &values.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = column_vector_output(values.value);
    }

    void constraints_exceed_topp2(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 4, "constraints_exceed_topp2");
        require_output_count_at_least(outputs, 2, "constraints_exceed_topp2");
        require_output_count_at_most(outputs, 2, "constraints_exceed_topp2");

        auto borrowed = borrow_const_handle(copy_handle_id(inputs[1], "handle_id"), HandleKind::Constraints, true);
        const std::size_t idx_s_start = copy_size_scalar(inputs[2], "idx_s_start");
        const auto a = copy_real_vector(inputs[3], "a", ValuePolicy::AllowNonFinite);

        double exceed_1st = 0.0;
        double exceed_2nd = 0.0;
        const CoppStatus status = copp_constraints_exceed_topp2(
            static_cast<const CoppConstraints *>(borrowed.ptr),
            idx_s_start,
            CoppSliceF64{slice_data(a), a.size()},
            &exceed_1st,
            &exceed_2nd);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(exceed_1st);
        outputs[1] = factory_.createScalar(exceed_2nd);
    }

    void constraints_exceed_topp3(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 7, "constraints_exceed_topp3");
        require_output_count_at_least(outputs, 3, "constraints_exceed_topp3");
        require_output_count_at_most(outputs, 3, "constraints_exceed_topp3");

        auto borrowed = borrow_const_handle(copy_handle_id(inputs[1], "handle_id"), HandleKind::Constraints, true);
        const std::size_t idx_s_start = copy_size_scalar(inputs[2], "idx_s_start");
        const auto a = copy_real_vector(inputs[3], "a", ValuePolicy::AllowNonFinite);
        const auto b = copy_real_vector(inputs[4], "b", ValuePolicy::AllowNonFinite);
        const std::size_t num_stationary_start = copy_size_scalar(inputs[5], "num_stationary_start");
        const std::size_t num_stationary_end = copy_size_scalar(inputs[6], "num_stationary_end");

        double exceed_1st = 0.0;
        double exceed_2nd = 0.0;
        double exceed_3rd = 0.0;
        const CoppStatus status = copp_constraints_exceed_topp3(
            static_cast<const CoppConstraints *>(borrowed.ptr),
            idx_s_start,
            CoppSliceF64{slice_data(a), a.size()},
            CoppSliceF64{slice_data(b), b.size()},
            num_stationary_start,
            num_stationary_end,
            &exceed_1st,
            &exceed_2nd,
            &exceed_3rd);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = factory_.createScalar(exceed_1st);
        outputs[1] = factory_.createScalar(exceed_2nd);
        outputs[2] = factory_.createScalar(exceed_3rd);
    }

    void topp2_ra_solve(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 11, "topp2_ra_solve");
        require_output_count_at_least(outputs, 1, "topp2_ra_solve");
        require_output_count_at_most(outputs, 1, "topp2_ra_solve");

        const auto rows = borrow_problem(inputs[1]);
        const std::size_t idx_s_start = copy_size_scalar(inputs[2], "idx_s_start");
        const std::size_t idx_s_final = copy_size_scalar(inputs[3], "idx_s_final");
        const double a_start = copy_real_scalar(inputs[4], "a_start");
        const double a_final = copy_real_scalar(inputs[5], "a_final");
        const double lp_feas_tol = copy_real_scalar(inputs[6], "lp_feas_tol");
        const double a_cmp_abs_tol = copy_real_scalar(inputs[7], "a_cmp_abs_tol");
        const double a_cmp_rel_tol = copy_real_scalar(inputs[8], "a_cmp_rel_tol");
        const CoppVerbosity verbosity = parse_verbosity(inputs[9]);

        Topp2Problem problem{rows.instance, rows.constraints, idx_s_start, idx_s_final, a_start, a_final};
        set_path_regularity_tol(problem, inputs[10]);
        const Topp2RaOptions options{lp_feas_tol, a_cmp_abs_tol, a_cmp_rel_tol, verbosity};
        CoppVecGuard a;
        const CoppStatus status = topp2_ra(problem, options, &a.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = column_vector_output(a.value);
    }

    void reach_set2(ArgumentList outputs, ArgumentList inputs, bool bidirectional)
    {
        const char *name = bidirectional ? "reach_set2_bidirectional" : "reach_set2_backward";
        require_input_count(inputs, 11, name);
        require_output_count_at_least(outputs, 2, name);
        require_output_count_at_most(outputs, 2, name);

        const auto rows = borrow_problem(inputs[1]);
        const std::size_t idx_s_start = copy_size_scalar(inputs[2], "idx_s_start");
        const std::size_t idx_s_final = copy_size_scalar(inputs[3], "idx_s_final");
        const double a_start = copy_real_scalar(inputs[4], "a_start");
        const double a_final = copy_real_scalar(inputs[5], "a_final");
        const double lp_feas_tol = copy_real_scalar(inputs[6], "lp_feas_tol");
        const double a_cmp_abs_tol = copy_real_scalar(inputs[7], "a_cmp_abs_tol");
        const double a_cmp_rel_tol = copy_real_scalar(inputs[8], "a_cmp_rel_tol");
        const CoppVerbosity verbosity = parse_verbosity(inputs[9]);

        Topp2Problem problem{rows.instance, rows.constraints, idx_s_start, idx_s_final, a_start, a_final};
        set_path_regularity_tol(problem, inputs[10]);
        const Topp2RaOptions options{lp_feas_tol, a_cmp_abs_tol, a_cmp_rel_tol, verbosity};
        CoppReachSet2Guard reach;
        const CoppStatus status = bidirectional
                                      ? copp_reach_set2_bidirectional(problem, options, &reach.value)
                                      : copp_reach_set2_backward(problem, options, &reach.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        outputs[0] = column_vector_output(reach.value.a_max);
        outputs[1] = column_vector_output(reach.value.a_min);
    }

    void copp2_socp_solve(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 15 + kClarabelOptionsArgCount, "copp2_socp_solve");
        require_output_count_at_least(outputs, 1, "copp2_socp_solve");
        require_output_count_at_most(outputs, 1, "copp2_socp_solve");

        const auto rows = borrow_copp_problem(inputs[1]);
        const std::size_t idx_s_start = copy_size_scalar(inputs[2], "idx_s_start");
        const std::size_t idx_s_final = copy_size_scalar(inputs[3], "idx_s_final");
        const double a_start = copy_real_scalar(inputs[4], "a_start");
        const double a_final = copy_real_scalar(inputs[5], "a_final");

        ObjectiveStorage objectives = copy_objectives(
            inputs[6],
            inputs[7],
            inputs[8],
            inputs[9],
            inputs[10],
            inputs[11],
            inputs[12],
            inputs[13]);

        const CoppClarabelOptions options = copy_clarabel_options(inputs, 14);

        Copp2Problem problem{
            rows.instance,
            rows.constraints,
            idx_s_start,
            idx_s_final,
            a_start,
            a_final,
            objectives.objectives.data(),
            objectives.objectives.size(),
            rows.torque.get(),
        };
        set_path_regularity_tol(problem, inputs[14 + kClarabelOptionsArgCount]);

        CoppVecGuard a;
        const CoppStatus status = copp2_socp(problem, options, &a.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = column_vector_output(a.value);
    }

    void copp2_socp_solve_expert(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 15 + kClarabelOptionsArgCount, "copp2_socp_solve_expert");
        require_output_count_at_least(outputs, 19, "copp2_socp_solve_expert");
        require_output_count_at_most(outputs, 19, "copp2_socp_solve_expert");

        const auto rows = borrow_copp_problem(inputs[1]);
        const std::size_t idx_s_start = copy_size_scalar(inputs[2], "idx_s_start");
        const std::size_t idx_s_final = copy_size_scalar(inputs[3], "idx_s_final");
        const double a_start = copy_real_scalar(inputs[4], "a_start");
        const double a_final = copy_real_scalar(inputs[5], "a_final");

        ObjectiveStorage objectives = copy_objectives(
            inputs[6],
            inputs[7],
            inputs[8],
            inputs[9],
            inputs[10],
            inputs[11],
            inputs[12],
            inputs[13]);

        const CoppClarabelOptions options = copy_clarabel_options(inputs, 14);

        Copp2Problem problem{
            rows.instance,
            rows.constraints,
            idx_s_start,
            idx_s_final,
            a_start,
            a_final,
            objectives.objectives.data(),
            objectives.objectives.size(),
            rows.torque.get(),
        };
        set_path_regularity_tol(problem, inputs[14 + kClarabelOptionsArgCount]);

        Copp2SocpResultGuard result;
        const CoppStatus status = copp2_socp_expert(problem, options, &result.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        outputs[0] = factory_.createScalar(result.value.has_a != 0);
        outputs[1] = column_vector_output(result.value.a);
        outputs[2] = column_vector_output(result.value.x);
        outputs[3] = column_vector_output(result.value.z);
        outputs[4] = column_vector_output(result.value.s);
        outputs[5] = factory_.createScalar(static_cast<double>(result.value.solver_status));
        outputs[6] = factory_.createScalar(result.value.obj_val);
        outputs[7] = factory_.createScalar(result.value.obj_val_dual);
        outputs[8] = factory_.createScalar(result.value.solve_time);
        outputs[9] = factory_.createScalar(static_cast<double>(result.value.iterations));
        outputs[10] = factory_.createScalar(result.value.r_prim);
        outputs[11] = factory_.createScalar(result.value.r_dual);
        outputs[12] = factory_.createScalar(result.value.objective_value);
        outputs[13] = column_vector_output(result.value.objective_terms);
        outputs[14] = factory_.createScalar(static_cast<double>(result.value.linsolver.method));
        outputs[15] = factory_.createScalar(static_cast<double>(result.value.linsolver.threads));
        outputs[16] = factory_.createScalar(result.value.linsolver.direct != 0);
        outputs[17] = factory_.createScalar(static_cast<double>(result.value.linsolver.nnz_a));
        outputs[18] = factory_.createScalar(static_cast<double>(result.value.linsolver.nnz_l));
    }

    Topp3Problem copy_topp3_problem(ArgumentList inputs,
                                    std::size_t offset,
                                    std::vector<double> &a_linearization,
                                    std::vector<double> &b_linearization,
                                    std::vector<double> &amax_substitute,
                                    BorrowedRows &rows,
                                    bool with_objectives = false)
    {
        rows = with_objectives ? borrow_copp_problem(inputs[offset]) : borrow_problem(inputs[offset]);
        const std::size_t idx_s_start = copy_size_scalar(inputs[offset + 1], "idx_s_start");
        a_linearization = copy_real_vector(inputs[offset + 2], "a_linearization");
        const double a_start = copy_real_scalar(inputs[offset + 3], "a_start");
        const double a_final = copy_real_scalar(inputs[offset + 4], "a_final");
        const double b_start = copy_real_scalar(inputs[offset + 5], "b_start");
        const double b_final = copy_real_scalar(inputs[offset + 6], "b_final");
        const std::size_t num_stationary_max_start = copy_size_scalar(inputs[offset + 7], "num_stationary_max_start");
        const std::size_t num_stationary_max_end = copy_size_scalar(inputs[offset + 8], "num_stationary_max_end");
        const double a_linearization_floor = copy_real_scalar(inputs[offset + 9], "a_linearization_floor");
        // Empty b_linearization selects direct linearization; a non-empty
        // profile selects the native given-feasible adaptive anchoring.
        b_linearization = copy_real_vector(inputs[offset + 10], "b_linearization");
        // Empty amax_substitute keeps the first-order bounds of the rows; a
        // non-empty one replaces them on the stations of the problem.
        amax_substitute = copy_real_vector(inputs[offset + 11], "amax_substitute", ValuePolicy::AllowInfinity);

        return Topp3Problem{
            rows.instance,
            rows.constraints,
            idx_s_start,
            CoppSliceF64{slice_data(a_linearization), a_linearization.size()},
            a_start,
            a_final,
            b_start,
            b_final,
            num_stationary_max_start,
            num_stationary_max_end,
            a_linearization_floor,
            CoppSliceF64{slice_data(b_linearization), b_linearization.size()},
            CoppSliceF64{slice_data(amax_substitute), amax_substitute.size()},
        };
    }

    Copp3Problem copy_copp3_problem(ArgumentList inputs,
                                   std::size_t offset,
                                   std::vector<double> &a_linearization,
                                   std::vector<double> &b_linearization,
                                   std::vector<double> &amax_substitute,
                                   ObjectiveStorage &objectives,
                                   BorrowedRows &rows)
    {
        const Topp3Problem topp3 = copy_topp3_problem(
            inputs, offset, a_linearization, b_linearization, amax_substitute, rows, true);
        objectives = copy_objectives(
            inputs[offset + 12],
            inputs[offset + 13],
            inputs[offset + 14],
            inputs[offset + 15],
            inputs[offset + 16],
            inputs[offset + 17],
            inputs[offset + 18],
            inputs[offset + 19]);

        return Copp3Problem{
            topp3.instance,
            topp3.constraints,
            topp3.idx_s_start,
            topp3.a_linearization,
            topp3.a_start,
            topp3.a_final,
            topp3.b_start,
            topp3.b_final,
            topp3.num_stationary_max_start,
            topp3.num_stationary_max_end,
            topp3.a_linearization_floor,
            objectives.objectives.data(),
            objectives.objectives.size(),
            topp3.b_linearization,
            topp3.amax_substitute,
            rows.torque.get(),
        };
    }

    CoppClarabelOptions copy_clarabel_options(ArgumentList inputs, std::size_t offset)
    {
        CoppClarabelOptions options;
        CoppStatus status = copp_clarabel_default_options(&options);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        options.verbosity = parse_verbosity(inputs[offset]);
        options.allow_almost_solved = copy_bool_scalar(inputs[offset + 1], "allow_almost_solved");
        options.allow_max_iterations = copy_bool_scalar(inputs[offset + 2], "allow_max_iterations");
        options.allow_max_time = copy_bool_scalar(inputs[offset + 3], "allow_max_time");
        options.allow_callback_terminated = copy_bool_scalar(inputs[offset + 4], "allow_callback_terminated");
        options.allow_insufficient_progress = copy_bool_scalar(inputs[offset + 5], "allow_insufficient_progress");
        CoppClarabelSettings &settings = options.clarabel_settings;
        const std::size_t s = offset + 6;
        settings.max_iter = copy_u32_scalar(inputs[s], "max_iter");
        settings.time_limit = copy_real_scalar(inputs[s + 1], "time_limit", ValuePolicy::AllowInfinity);
        settings.verbose = copy_bool_scalar(inputs[s + 2], "verbose");
        settings.max_step_fraction = copy_real_scalar(inputs[s + 3], "max_step_fraction");
        settings.tol_gap_abs = copy_real_scalar(inputs[s + 4], "tol_gap_abs");
        settings.tol_gap_rel = copy_real_scalar(inputs[s + 5], "tol_gap_rel");
        settings.tol_feas = copy_real_scalar(inputs[s + 6], "tol_feas");
        settings.tol_infeas_abs = copy_real_scalar(inputs[s + 7], "tol_infeas_abs");
        settings.tol_infeas_rel = copy_real_scalar(inputs[s + 8], "tol_infeas_rel");
        settings.tol_ktratio = copy_real_scalar(inputs[s + 9], "tol_ktratio");
        settings.reduced_tol_gap_abs = copy_real_scalar(inputs[s + 10], "reduced_tol_gap_abs");
        settings.reduced_tol_gap_rel = copy_real_scalar(inputs[s + 11], "reduced_tol_gap_rel");
        settings.reduced_tol_feas = copy_real_scalar(inputs[s + 12], "reduced_tol_feas");
        settings.reduced_tol_infeas_abs = copy_real_scalar(inputs[s + 13], "reduced_tol_infeas_abs");
        settings.reduced_tol_infeas_rel = copy_real_scalar(inputs[s + 14], "reduced_tol_infeas_rel");
        settings.reduced_tol_ktratio = copy_real_scalar(inputs[s + 15], "reduced_tol_ktratio");
        settings.equilibrate_enable = copy_bool_scalar(inputs[s + 16], "equilibrate_enable");
        settings.equilibrate_max_iter = copy_u32_scalar(inputs[s + 17], "equilibrate_max_iter");
        settings.equilibrate_min_scaling = copy_real_scalar(inputs[s + 18], "equilibrate_min_scaling");
        settings.equilibrate_max_scaling = copy_real_scalar(inputs[s + 19], "equilibrate_max_scaling");
        settings.linesearch_backtrack_step = copy_real_scalar(inputs[s + 20], "linesearch_backtrack_step");
        settings.min_switch_step_length = copy_real_scalar(inputs[s + 21], "min_switch_step_length");
        settings.min_terminate_step_length = copy_real_scalar(inputs[s + 22], "min_terminate_step_length");
        settings.max_threads = copy_u32_scalar(inputs[s + 23], "max_threads");
        settings.direct_kkt_solver = copy_bool_scalar(inputs[s + 24], "direct_kkt_solver");
        settings.direct_solve_method = parse_direct_solve_method(inputs[s + 25]);
        settings.static_regularization_enable = copy_bool_scalar(inputs[s + 26], "static_regularization_enable");
        settings.static_regularization_constant = copy_real_scalar(inputs[s + 27], "static_regularization_constant");
        settings.static_regularization_proportional = copy_real_scalar(inputs[s + 28], "static_regularization_proportional");
        settings.dynamic_regularization_enable = copy_bool_scalar(inputs[s + 29], "dynamic_regularization_enable");
        settings.dynamic_regularization_eps = copy_real_scalar(inputs[s + 30], "dynamic_regularization_eps");
        settings.dynamic_regularization_delta = copy_real_scalar(inputs[s + 31], "dynamic_regularization_delta");
        settings.iterative_refinement_enable = copy_bool_scalar(inputs[s + 32], "iterative_refinement_enable");
        settings.iterative_refinement_reltol = copy_real_scalar(inputs[s + 33], "iterative_refinement_reltol");
        settings.iterative_refinement_abstol = copy_real_scalar(inputs[s + 34], "iterative_refinement_abstol");
        settings.iterative_refinement_max_iter = copy_u32_scalar(inputs[s + 35], "iterative_refinement_max_iter");
        settings.iterative_refinement_stop_ratio = copy_real_scalar(inputs[s + 36], "iterative_refinement_stop_ratio");
        settings.presolve_enable = copy_bool_scalar(inputs[s + 37], "presolve_enable");
        settings.input_sparse_dropzeros = copy_bool_scalar(inputs[s + 38], "input_sparse_dropzeros");
        return options;
    }

    void copp3_socp_solve(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 22 + kClarabelOptionsArgCount, "copp3_socp_solve");
        require_output_count_at_least(outputs, 4, "copp3_socp_solve");
        require_output_count_at_most(outputs, 4, "copp3_socp_solve");

        std::vector<double> a_linearization;
        std::vector<double> b_linearization;
        std::vector<double> amax_substitute;
        ObjectiveStorage objectives;
        BorrowedRows rows;
        Copp3Problem problem = copy_copp3_problem(
            inputs, 1, a_linearization, b_linearization, amax_substitute, objectives, rows);
        set_path_regularity_tol(problem, inputs[21 + kClarabelOptionsArgCount]);
        const CoppClarabelOptions options = copy_clarabel_options(inputs, 21);

        CoppProfile3rdGuard profile;
        const CoppStatus status = copp3_socp(problem, options, &profile.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        write_profile3rd_outputs(outputs, 0, profile.value);
    }

    void copp3_socp_solve_expert(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 22 + kClarabelOptionsArgCount, "copp3_socp_solve_expert");
        require_output_count_at_least(outputs, 22, "copp3_socp_solve_expert");
        require_output_count_at_most(outputs, 22, "copp3_socp_solve_expert");

        std::vector<double> a_linearization;
        std::vector<double> b_linearization;
        std::vector<double> amax_substitute;
        ObjectiveStorage objectives;
        BorrowedRows rows;
        Copp3Problem problem = copy_copp3_problem(
            inputs, 1, a_linearization, b_linearization, amax_substitute, objectives, rows);
        set_path_regularity_tol(problem, inputs[21 + kClarabelOptionsArgCount]);
        const CoppClarabelOptions options = copy_clarabel_options(inputs, 21);

        Copp3SocpResultGuard result;
        const CoppStatus status = copp3_socp_expert(problem, options, &result.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        write_copp3_result_outputs(outputs, result.value);
    }

    void a_to_b_topp2(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 3, "a_to_b_topp2");
        require_output_count_at_least(outputs, 1, "a_to_b_topp2");
        require_output_count_at_most(outputs, 1, "a_to_b_topp2");

        const auto s = copy_real_vector(inputs[1], "s");
        const auto a = copy_real_vector(inputs[2], "a");
        if (s.size() != a.size())
        {
            throw_error("copp:InvalidArgument", "s and a must have the same number of elements.");
        }

        CoppVecGuard b;
        const CoppStatus status = copp_a_to_b_2nd(
            CoppSliceF64{slice_data(s), s.size()},
            CoppSliceF64{slice_data(a), a.size()},
            &b.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = column_vector_output(b.value);
    }

    void s_to_t_topp2(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 4, "s_to_t_topp2");
        require_output_count_at_least(outputs, 1, "s_to_t_topp2");
        require_output_count_at_most(outputs, 2, "s_to_t_topp2");

        const auto s = copy_real_vector(inputs[1], "s");
        const auto a = copy_real_vector(inputs[2], "a");
        const double t0 = copy_real_scalar(inputs[3], "t0");

        if (s.size() != a.size())
        {
            throw_error("copp:InvalidArgument", "s and a must have the same number of elements.");
        }

        double t_final = 0.0;
        CoppVecGuard t_s;
        const CoppStatus status = copp_s_to_t_2nd(
            CoppSliceF64{slice_data(s), s.size()},
            CoppSliceF64{slice_data(a), a.size()},
            t0,
            &t_final,
            &t_s.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        outputs[0] = factory_.createScalar(t_final);
        if (outputs.size() >= 2)
        {
            outputs[1] = column_vector_output(t_s.value);
        }
    }

    void t_to_s_topp2_uniform(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 7, "t_to_s_topp2_uniform");
        require_output_count_at_least(outputs, 1, "t_to_s_topp2_uniform");
        require_output_count_at_most(outputs, 1, "t_to_s_topp2_uniform");

        const auto s = copy_real_vector(inputs[1], "s");
        const auto a = copy_real_vector(inputs[2], "a");
        const auto t_s = copy_real_vector(inputs[3], "t_s");
        const double t0 = copy_real_scalar(inputs[4], "t0");
        const double dt = copy_real_scalar(inputs[5], "dt");
        const bool include_final = copy_bool_scalar(inputs[6], "include_final");

        if (s.size() != a.size() || s.size() != t_s.size())
        {
            throw_error("copp:InvalidArgument", "s, a, and t_s must have the same number of elements.");
        }

        CoppVecGuard s_t;
        const CoppStatus status = copp_t_to_s_uniform_2nd(
            CoppSliceF64{slice_data(s), s.size()},
            CoppSliceF64{slice_data(a), a.size()},
            CoppSliceF64{slice_data(t_s), t_s.size()},
            t0,
            dt,
            include_final,
            &s_t.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = column_vector_output(s_t.value);
    }

    void t_to_s_topp2_samples(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 5, "t_to_s_topp2_samples");
        require_output_count_at_least(outputs, 1, "t_to_s_topp2_samples");
        require_output_count_at_most(outputs, 1, "t_to_s_topp2_samples");

        const auto s = copy_real_vector(inputs[1], "s");
        const auto a = copy_real_vector(inputs[2], "a");
        const auto t_s = copy_real_vector(inputs[3], "t_s");
        const auto t_sample = copy_real_vector(inputs[4], "t_sample");

        if (s.size() != a.size() || s.size() != t_s.size())
        {
            throw_error("copp:InvalidArgument", "s, a, and t_s must have the same number of elements.");
        }

        CoppVecGuard s_t;
        const CoppStatus status = copp_t_to_s_non_uniform_2nd(
            CoppSliceF64{slice_data(s), s.size()},
            CoppSliceF64{slice_data(a), a.size()},
            CoppSliceF64{slice_data(t_s), t_s.size()},
            CoppSliceF64{slice_data(t_sample), t_sample.size()},
            &s_t.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = column_vector_output(s_t.value);
    }

    void topp3_solve(ArgumentList outputs, ArgumentList inputs, bool socp)
    {
        const char *name = socp ? "topp3_socp_solve" : "topp3_lp_solve";
        require_input_count(inputs, 14 + kClarabelOptionsArgCount, name);
        require_output_count_at_least(outputs, 4, name);
        require_output_count_at_most(outputs, 4, name);

        std::vector<double> a_linearization;
        std::vector<double> b_linearization;
        std::vector<double> amax_substitute;
        BorrowedRows rows;
        Topp3Problem problem = copy_topp3_problem(
            inputs, 1, a_linearization, b_linearization, amax_substitute, rows);
        set_path_regularity_tol(problem, inputs[13 + kClarabelOptionsArgCount]);
        const CoppClarabelOptions options = copy_clarabel_options(inputs, 13);

        CoppProfile3rdGuard profile;
        const CoppStatus status = socp
                                      ? topp3_socp(problem, options, &profile.value)
                                      : topp3_lp(problem, options, &profile.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        write_profile3rd_outputs(outputs, 0, profile.value);
    }

    void topp3_solve_expert(ArgumentList outputs, ArgumentList inputs, bool socp)
    {
        const char *name = socp ? "topp3_socp_solve_expert" : "topp3_lp_solve_expert";
        require_input_count(inputs, 14 + kClarabelOptionsArgCount, name);
        require_output_count_at_least(outputs, 22, name);
        require_output_count_at_most(outputs, 22, name);

        std::vector<double> a_linearization;
        std::vector<double> b_linearization;
        std::vector<double> amax_substitute;
        BorrowedRows rows;
        Topp3Problem problem = copy_topp3_problem(
            inputs, 1, a_linearization, b_linearization, amax_substitute, rows);
        set_path_regularity_tol(problem, inputs[13 + kClarabelOptionsArgCount]);
        const CoppClarabelOptions options = copy_clarabel_options(inputs, 13);

        Copp3SocpResultGuard result;
        const CoppStatus status = socp
                                      ? topp3_socp_expert(problem, options, &result.value)
                                      : topp3_lp_expert(problem, options, &result.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        write_copp3_result_outputs(outputs, result.value);
    }

    void s_to_t_topp3(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 7, "s_to_t_topp3");
        require_output_count_at_least(outputs, 1, "s_to_t_topp3");
        require_output_count_at_most(outputs, 2, "s_to_t_topp3");

        const auto s = copy_real_vector(inputs[1], "s");
        const auto a = copy_real_vector(inputs[2], "a");
        const auto b = copy_real_vector(inputs[3], "b");
        const std::size_t num_stationary_start = copy_size_scalar(inputs[4], "num_stationary_start");
        const std::size_t num_stationary_end = copy_size_scalar(inputs[5], "num_stationary_end");
        const double t0 = copy_real_scalar(inputs[6], "t0");

        if (s.size() != a.size() || s.size() != b.size())
        {
            throw_error("copp:InvalidArgument", "s, profile.a, and profile.b must have the same number of elements.");
        }

        double t_final = 0.0;
        CoppVecGuard t_s;
        const CoppStatus status = copp_s_to_t_3rd(
            CoppSliceF64{slice_data(s), s.size()},
            CoppSliceF64{slice_data(a), a.size()},
            CoppSliceF64{slice_data(b), b.size()},
            num_stationary_start,
            num_stationary_end,
            t0,
            &t_final,
            &t_s.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        outputs[0] = factory_.createScalar(t_final);
        if (outputs.size() >= 2)
        {
            outputs[1] = column_vector_output(t_s.value);
        }
    }

    void t_to_s_topp3_uniform(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 10, "t_to_s_topp3_uniform");
        require_output_count_at_least(outputs, 1, "t_to_s_topp3_uniform");
        require_output_count_at_most(outputs, 1, "t_to_s_topp3_uniform");

        const auto s = copy_real_vector(inputs[1], "s");
        const auto a = copy_real_vector(inputs[2], "a");
        const auto b = copy_real_vector(inputs[3], "b");
        const std::size_t num_stationary_start = copy_size_scalar(inputs[4], "num_stationary_start");
        const std::size_t num_stationary_end = copy_size_scalar(inputs[5], "num_stationary_end");
        const auto t_s = copy_real_vector(inputs[6], "t_s");
        const double t0 = copy_real_scalar(inputs[7], "t0");
        const double dt = copy_real_scalar(inputs[8], "dt");
        const bool include_final = copy_bool_scalar(inputs[9], "include_final");

        if (s.size() != a.size() || s.size() != b.size() || s.size() != t_s.size())
        {
            throw_error("copp:InvalidArgument", "s, profile.a, profile.b, and t_s must have the same number of elements.");
        }

        CoppVecGuard s_t;
        const CoppStatus status = copp_t_to_s_uniform_3rd(
            CoppSliceF64{slice_data(s), s.size()},
            CoppSliceF64{slice_data(a), a.size()},
            CoppSliceF64{slice_data(b), b.size()},
            num_stationary_start,
            num_stationary_end,
            CoppSliceF64{slice_data(t_s), t_s.size()},
            t0,
            dt,
            include_final,
            &s_t.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = column_vector_output(s_t.value);
    }

    void t_to_s_topp3_samples(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 8, "t_to_s_topp3_samples");
        require_output_count_at_least(outputs, 1, "t_to_s_topp3_samples");
        require_output_count_at_most(outputs, 1, "t_to_s_topp3_samples");

        const auto s = copy_real_vector(inputs[1], "s");
        const auto a = copy_real_vector(inputs[2], "a");
        const auto b = copy_real_vector(inputs[3], "b");
        const std::size_t num_stationary_start = copy_size_scalar(inputs[4], "num_stationary_start");
        const std::size_t num_stationary_end = copy_size_scalar(inputs[5], "num_stationary_end");
        const auto t_s = copy_real_vector(inputs[6], "t_s");
        const auto t_sample = copy_real_vector(inputs[7], "t_sample");

        if (s.size() != a.size() || s.size() != b.size() || s.size() != t_s.size())
        {
            throw_error("copp:InvalidArgument", "s, profile.a, profile.b, and t_s must have the same number of elements.");
        }

        CoppVecGuard s_t;
        const CoppStatus status = copp_t_to_s_non_uniform_3rd(
            CoppSliceF64{slice_data(s), s.size()},
            CoppSliceF64{slice_data(a), a.size()},
            CoppSliceF64{slice_data(b), b.size()},
            num_stationary_start,
            num_stationary_end,
            CoppSliceF64{slice_data(t_s), t_s.size()},
            CoppSliceF64{slice_data(t_sample), t_sample.size()},
            &s_t.value);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }
        outputs[0] = column_vector_output(s_t.value);
    }

    void force_positive_a_3rd(ArgumentList outputs, ArgumentList inputs)
    {
        require_input_count(inputs, 7, "force_positive_a_3rd");
        require_output_count_at_least(outputs, 3, "force_positive_a_3rd");
        require_output_count_at_most(outputs, 3, "force_positive_a_3rd");

        // a and b are copied into MEX-owned buffers, adjusted in place by the
        // native helper, and returned as new MATLAB columns.
        const auto s = copy_real_vector(inputs[1], "s");
        auto a = copy_real_vector(inputs[2], "a");
        auto b = copy_real_vector(inputs[3], "b");
        const std::size_t num_stationary_start = copy_size_scalar(inputs[4], "num_stationary_start");
        const std::size_t num_stationary_end = copy_size_scalar(inputs[5], "num_stationary_end");
        const double a_min = copy_real_scalar(inputs[6], "a_min");

        bool succeeded = false;
        const CoppStatus status = copp_force_positive_a_3rd(
            CoppSliceF64{slice_data(s), s.size()},
            CoppSliceMutF64{a.empty() ? nullptr : a.data(), a.size()},
            CoppSliceMutF64{b.empty() ? nullptr : b.data(), b.size()},
            num_stationary_start,
            num_stationary_end,
            a_min,
            &succeeded);
        if (status != COPP_STATUS_OK)
        {
            throw_status(status);
        }

        outputs[0] = a.empty()
                         ? factory_.createArray<double>({0, 1})
                         : factory_.createArray<double>({a.size(), 1}, a.data(), a.data() + a.size());
        outputs[1] = b.empty()
                         ? factory_.createArray<double>({0, 1})
                         : factory_.createArray<double>({b.size(), 1}, b.data(), b.data() + b.size());
        outputs[2] = factory_.createScalar(succeeded);
    }
};

extern "C" CoppStatus matlab_path_evaluator_2nd_callback(void *user_data,
                                                          std::size_t dim,
                                                          std::size_t n,
                                                          const double *s,
                                                          double *q,
                                                          double *dq,
                                                          double *ddq)
{
    auto *context = static_cast<PathCallbackContext *>(user_data);
    if (context == nullptr || context->owner == nullptr)
    {
        copp_set_last_error_message(
            COPP_STATUS_INVALID_ARGUMENT,
            "MATLAB second-order path evaluator callback context is null.");
        return COPP_STATUS_INVALID_ARGUMENT;
    }
    return context->owner->evaluate_callback_2nd(context, dim, n, s, q, dq, ddq);
}

extern "C" CoppStatus matlab_path_evaluator_3rd_callback(void *user_data,
                                                          std::size_t dim,
                                                          std::size_t n,
                                                          const double *s,
                                                          double *q,
                                                          double *dq,
                                                          double *ddq,
                                                          double *dddq)
{
    auto *context = static_cast<PathCallbackContext *>(user_data);
    if (context == nullptr || context->owner == nullptr)
    {
        copp_set_last_error_message(
            COPP_STATUS_INVALID_ARGUMENT,
            "MATLAB third-order path evaluator callback context is null.");
        return COPP_STATUS_INVALID_ARGUMENT;
    }
    return context->owner->evaluate_callback_3rd(context, dim, n, s, q, dq, ddq, dddq);
}

extern "C" CoppStatus matlab_inverse_dynamics_callback(void *user_data,
                                                       std::size_t dim,
                                                       const double *q,
                                                       const double *dq,
                                                       const double *ddq,
                                                       double *tau)
{
    auto *context = static_cast<RobotDynamicsCallbackContext *>(user_data);
    if (context == nullptr || context->owner == nullptr)
    {
        copp_set_last_error_message(
            COPP_STATUS_INVALID_ARGUMENT,
            "MATLAB inverse-dynamics callback context is null.");
        return COPP_STATUS_INVALID_ARGUMENT;
    }
    return context->owner->evaluate_inverse_dynamics_callback(context, dim, q, dq, ddq, tau);
}

extern "C" CoppStatus matlab_bound_callback(void *user_data, double s, double *out, std::size_t len)
{
    auto *context = static_cast<BoundCallbackContext *>(user_data);
    if (context == nullptr || context->owner == nullptr)
    {
        copp_set_last_error_message(
            COPP_STATUS_INVALID_ARGUMENT,
            "MATLAB bound function callback context is null.");
        return COPP_STATUS_INVALID_ARGUMENT;
    }
    return context->owner->evaluate_bound_callback(context, s, out, len);
}
