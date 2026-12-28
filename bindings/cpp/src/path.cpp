#include "copp/path.hpp"

// Path facade implementation.
//
// This file is the C++ side of the private cxx bridge. Public headers expose
// `copp::Path` and callback types; this translation unit validates C++ views,
// converts them into bridge slices/descriptors, and copies Rust path evaluation
// results back into owned `copp::Matrix` objects.
//
// The key ownership rule is simple: user input buffers only need to live for the
// duration of the public call, while returned `Path` objects own their Rust-side
// path handles through RAII.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "rust/cxx.h"
#include "copp/detail/path_bridge.hpp"
#include "copp/src/ffi/cpp/mod.rs.h"
#include "internal_handles.hpp"

namespace
{

    rust::Slice<const double> to_rust_slice(copp::Span<const double> values)
    {
        copp::detail::check_rust_slice_bounds(values.data(), values.size());
        static const double empty = 0.0;
        return rust::Slice<const double>(values.empty() ? &empty : values.data(), values.size());
    }

    rust::Slice<const double> to_rust_slice(copp::MatrixView values, const char *name = "matrix")
    {
        const std::size_t storage = copp::detail::checked_matrix_view_storage_size(values, name);
        static const double empty = 0.0;
        return rust::Slice<const double>(storage == 0 ? &empty : values.data(), storage);
    }

    copp::MatrixView optional_state_view(const std::optional<copp::Matrix> &matrix)
    {
        if (!matrix)
        {
            return {};
        }
        return matrix->view();
    }

    std::string to_std_string(const rust::Error &error)
    {
        return std::string(error.what());
    }

    [[noreturn]] void throw_bridge_error(const rust::Error &error)
    {
        std::string message = to_std_string(error);
        const copp::Status status = copp::detail::status_from_bridge_message(message);
        throw copp::Error(status, std::move(message));
    }

    uint8_t to_bridge(copp::OutOfRangeMode mode)
    {
        switch (mode)
        {
        case copp::OutOfRangeMode::Error:
            return 0;
        case copp::OutOfRangeMode::Clamp:
            return 1;
        default:
            throw copp::Error(copp::Status::invalid_input, "unsupported OutOfRangeMode");
        }
    }

    uint8_t to_bridge(copp::Parametrization mode)
    {
        switch (mode)
        {
        case copp::Parametrization::Uniform:
            return 0;
        default:
            throw copp::Error(copp::Status::invalid_input, "unsupported Parametrization");
        }
    }

    copp::Matrix copy_to_column_major(copp::MatrixView view)
    {
        (void)copp::detail::checked_matrix_view_storage_size(view, "matrix");
        copp::Matrix matrix(view.rows(), view.cols());
        if (view.layout() == copp::MatrixLayout::ColumnMajor)
        {
            for (std::size_t col = 0; col < view.cols(); ++col)
            {
                const double *src = view.data() + col * view.leading_dim();
                for (std::size_t row = 0; row < view.rows(); ++row)
                {
                    matrix(row, col) = src[row];
                }
            }
            return matrix;
        }
        if (view.layout() != copp::MatrixLayout::RowMajor)
        {
            throw copp::Error(copp::Status::invalid_input, "unsupported MatrixLayout");
        }

        for (std::size_t row = 0; row < view.rows(); ++row)
        {
            const double *src = view.data() + row * view.leading_dim();
            for (std::size_t col = 0; col < view.cols(); ++col)
            {
                matrix(row, col) = src[col];
            }
        }
        return matrix;
    }

    void check_matrix_view_finite(copp::MatrixView view, const char *name)
    {
        (void)copp::detail::checked_matrix_view_storage_size(view, name, true);
        if (view.rows() == 0 || view.cols() == 0)
        {
            return;
        }
        if (view.layout() == copp::MatrixLayout::ColumnMajor)
        {
            for (std::size_t col = 0; col < view.cols(); ++col)
            {
                const double *src = view.data() + col * view.leading_dim();
                for (std::size_t row = 0; row < view.rows(); ++row)
                {
                    if (!std::isfinite(src[row]))
                    {
                        throw copp::Error(
                            copp::Status::invalid_input,
                            std::string(name) + " entries must be finite");
                    }
                }
            }
            return;
        }
        for (std::size_t row = 0; row < view.rows(); ++row)
        {
            const double *src = view.data() + row * view.leading_dim();
            for (std::size_t col = 0; col < view.cols(); ++col)
            {
                if (!std::isfinite(src[col]))
                {
                    throw copp::Error(
                        copp::Status::invalid_input,
                        std::string(name) + " entries must be finite");
                }
            }
        }
    }

    void check_matrix_view(copp::MatrixView view, const char *name)
    {
        (void)copp::detail::checked_matrix_view_storage_size(view, name, false);
    }

    void check_s_range(double s_min, double s_max, const char *name)
    {
        if (!std::isfinite(s_min) || !std::isfinite(s_max) || s_max <= s_min)
        {
            throw copp::Error(
                copp::Status::invalid_input,
                std::string(name) + " requires finite s_min < s_max");
        }
    }

    copp::Matrix make_matrix(std::size_t rows, std::size_t cols, rust::Slice<const double> data)
    {
        return copp::Matrix(rows, cols, std::vector<double>(data.begin(), data.end()));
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
    };

    std::unique_lock<std::mutex> try_enter_evaluator(
        std::mutex &mutex,
        std::atomic<std::thread::id> &owner_tid,
        std::thread::id self_tid)
    {
        if (owner_tid.load(std::memory_order_acquire) == self_tid)
        {
            throw std::runtime_error("reentrant callback invocation");
        }
        return std::unique_lock<std::mutex>(mutex);
    }

    void fill_nan(rust::Slice<double> slice) noexcept
    {
        std::fill(slice.begin(), slice.end(), std::numeric_limits<double>::quiet_NaN());
    }

    void check_finite_slice(rust::Slice<double> slice, const char *name)
    {
        for (const double value : slice)
        {
            if (!std::isfinite(value))
            {
                throw copp::Error(
                    copp::Status::invalid_input,
                    std::string("path evaluator callback wrote non-finite or missing values in `") +
                        name + "`");
            }
        }
    }

} // namespace

namespace copp
{

    namespace bridge
    {

        CppPathEvaluator2nd::CppPathEvaluator2nd(
            std::size_t dim,
            copp::PathEvaluator2nd evaluator)
            : dim_(dim), evaluator_(std::move(evaluator))
        {
            if (dim_ == 0)
            {
                throw copp::Error(copp::Status::invalid_input, "path evaluator dimension must be positive");
            }
            if (!evaluator_)
            {
                throw copp::Error(copp::Status::invalid_input, "path evaluator callback is empty");
            }
        }

        std::size_t CppPathEvaluator2nd::dim() const noexcept
        {
            return dim_;
        }

        void CppPathEvaluator2nd::evaluate_up_to_2nd(
            rust::Slice<const double> s,
            rust::Slice<double> q,
            rust::Slice<double> dq,
            rust::Slice<double> ddq) const
        {
            const std::size_t expected_len = dim_ * s.size();
            if (q.size() != expected_len || dq.size() != expected_len || ddq.size() != expected_len)
            {
                throw copp::Error(copp::Status::invalid_input, "path evaluator output buffer shape mismatch");
            }

            const auto self_tid = std::this_thread::get_id();
            std::unique_lock<std::mutex> lock = try_enter_evaluator(mutex_, owner_tid_, self_tid);
            ScopedCallbackOwner owner_guard(owner_tid_, self_tid);
            fill_nan(q);
            fill_nan(dq);
            fill_nan(ddq);
            try
            {
                evaluator_(
                    copp::Span<const double>(s.data(), s.size()),
                    copp::MatrixRef::column_major(q.data(), dim_, s.size()),
                    copp::MatrixRef::column_major(dq.data(), dim_, s.size()),
                    copp::MatrixRef::column_major(ddq.data(), dim_, s.size()));
            }
            catch (const std::exception &)
            {
                throw;
            }
            catch (...)
            {
                throw std::runtime_error("C++ callback threw a non-std::exception");
            }
            check_finite_slice(q, "q");
            check_finite_slice(dq, "dq");
            check_finite_slice(ddq, "ddq");
        }

        CppPathEvaluator3rd::CppPathEvaluator3rd(
            std::size_t dim,
            copp::PathEvaluator3rd evaluator)
            : dim_(dim), evaluator_(std::move(evaluator))
        {
            if (dim_ == 0)
            {
                throw copp::Error(copp::Status::invalid_input, "path evaluator dimension must be positive");
            }
            if (!evaluator_)
            {
                throw copp::Error(copp::Status::invalid_input, "path evaluator callback is empty");
            }
        }

        std::size_t CppPathEvaluator3rd::dim() const noexcept
        {
            return dim_;
        }

        void CppPathEvaluator3rd::evaluate_up_to_2nd(
            rust::Slice<const double> s,
            rust::Slice<double> q,
            rust::Slice<double> dq,
            rust::Slice<double> ddq) const
        {
            const std::size_t expected_len = dim_ * s.size();
            if (q.size() != expected_len || dq.size() != expected_len || ddq.size() != expected_len)
            {
                throw copp::Error(copp::Status::invalid_input, "path evaluator output buffer shape mismatch");
            }

            const auto self_tid = std::this_thread::get_id();
            std::vector<double> dddq(expected_len, std::numeric_limits<double>::quiet_NaN());
            std::unique_lock<std::mutex> lock = try_enter_evaluator(mutex_, owner_tid_, self_tid);
            ScopedCallbackOwner owner_guard(owner_tid_, self_tid);
            fill_nan(q);
            fill_nan(dq);
            fill_nan(ddq);
            try
            {
                evaluator_(
                    copp::Span<const double>(s.data(), s.size()),
                    copp::MatrixRef::column_major(q.data(), dim_, s.size()),
                    copp::MatrixRef::column_major(dq.data(), dim_, s.size()),
                    copp::MatrixRef::column_major(ddq.data(), dim_, s.size()),
                    copp::MatrixRef::column_major(dddq.data(), dim_, s.size()));
            }
            catch (const std::exception &)
            {
                throw;
            }
            catch (...)
            {
                throw std::runtime_error("C++ callback threw a non-std::exception");
            }
            check_finite_slice(q, "q");
            check_finite_slice(dq, "dq");
            check_finite_slice(ddq, "ddq");
        }

        void CppPathEvaluator3rd::evaluate_up_to_3rd(
            rust::Slice<const double> s,
            rust::Slice<double> q,
            rust::Slice<double> dq,
            rust::Slice<double> ddq,
            rust::Slice<double> dddq) const
        {
            const std::size_t expected_len = dim_ * s.size();
            if (q.size() != expected_len || dq.size() != expected_len || ddq.size() != expected_len ||
                dddq.size() != expected_len)
            {
                throw copp::Error(copp::Status::invalid_input, "path evaluator output buffer shape mismatch");
            }

            const auto self_tid = std::this_thread::get_id();
            std::unique_lock<std::mutex> lock = try_enter_evaluator(mutex_, owner_tid_, self_tid);
            ScopedCallbackOwner owner_guard(owner_tid_, self_tid);
            fill_nan(q);
            fill_nan(dq);
            fill_nan(ddq);
            fill_nan(dddq);
            try
            {
                evaluator_(
                    copp::Span<const double>(s.data(), s.size()),
                    copp::MatrixRef::column_major(q.data(), dim_, s.size()),
                    copp::MatrixRef::column_major(dq.data(), dim_, s.size()),
                    copp::MatrixRef::column_major(ddq.data(), dim_, s.size()),
                    copp::MatrixRef::column_major(dddq.data(), dim_, s.size()));
            }
            catch (const std::exception &)
            {
                throw;
            }
            catch (...)
            {
                throw std::runtime_error("C++ callback threw a non-std::exception");
            }
            check_finite_slice(q, "q");
            check_finite_slice(dq, "dq");
            check_finite_slice(ddq, "ddq");
            check_finite_slice(dddq, "dddq");
        }

    } // namespace bridge

    namespace
    {
        struct PathRegistry
        {
            std::mutex mutex;
            std::unordered_map<const void *, std::weak_ptr<detail::PathState>> entries;
        };

        PathRegistry &path_registry() noexcept
        {
            static auto *registry = new PathRegistry();
            return *registry;
        }
    } // namespace

    struct Path::Impl
    {
        explicit Impl(std::shared_ptr<detail::PathState> state_in)
            : state(std::move(state_in)),
              key(state ? static_cast<const void *>(&*state->path) : nullptr)
        {
            if (key != nullptr)
            {
                auto &reg = path_registry();
                std::lock_guard<std::mutex> lock(reg.mutex);
                reg.entries[key] = state;
            }
        }

        ~Impl()
        {
            if (key != nullptr)
            {
                auto &reg = path_registry();
                std::lock_guard<std::mutex> lock(reg.mutex);
                const auto it = reg.entries.find(key);
                if (it != reg.entries.end())
                {
                    auto locked = it->second.lock();
                    if (!locked || locked.get() == state.get())
                    {
                        reg.entries.erase(it);
                    }
                }
            }
            // `state` drops during member destruction outside `reg.mutex`.
        }

        Impl(const Impl &) = delete;
        Impl &operator=(const Impl &) = delete;

        std::shared_ptr<detail::PathState> state;
        const void *key = nullptr;
    };

    namespace detail
    {

        const void *path_handle(const Path &path) noexcept
        {
            return path.impl_ ? path.impl_->key : nullptr;
        }

        std::shared_ptr<PathState> lock_path_state(const Path &path)
        {
            const void *key = path_handle(path);
            if (key == nullptr)
            {
                throw Error(Status::invalid_input, "Path object has been moved from");
            }
            auto &reg = path_registry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            const auto it = reg.entries.find(key);
            if (it != reg.entries.end())
            {
                if (auto keep_alive = it->second.lock())
                {
                    return keep_alive;
                }
            }
            throw Error(Status::invalid_input, "Path object has been destroyed");
        }

        const void *path_state_handle(const std::shared_ptr<PathState> &state) noexcept
        {
            if (!state)
            {
                return nullptr;
            }
            return &*state->path;
        }

    } // namespace detail

    Path::Path(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

    Path::Path(Path &&) noexcept = default;

    Path &Path::operator=(Path &&) noexcept = default;

    Path::~Path() = default;

    Path Path::from_waypoints(
        std::initializer_list<std::initializer_list<double>> waypoints,
        SplineConfig config)
    {
        auto matrix = Matrix::from_columns(waypoints);
        return Path::from_waypoints(matrix.view(), config);
    }

    Path Path::from_waypoints_interpolating(
        std::initializer_list<std::initializer_list<double>> waypoints,
        SplineConfig config)
    {
        return Path::from_waypoints(waypoints, config);
    }

    Path Path::from_waypoints_interpolating(MatrixView waypoints, SplineConfig config)
    {
        return Path::from_waypoints(waypoints, config);
    }

    Path Path::from_waypoints_fitting(
        std::initializer_list<std::initializer_list<double>> waypoints,
        SmoothingConfig config)
    {
        auto matrix = Matrix::from_columns(waypoints);
        return Path::from_waypoints_fitting(matrix.view(), config);
    }

    Path Path::from_waypoints_fitting(MatrixView waypoints, SmoothingConfig config)
    {
        check_matrix_view(waypoints, "waypoints");
        check_matrix_view_finite(waypoints, "waypoints");
        if (config.parameters)
        {
            for (double value : *config.parameters)
            {
                if (!std::isfinite(value))
                {
                    throw Error(Status::invalid_input, "parameters entries must be finite");
                }
            }
        }

        Matrix owned;
        MatrixView bridge_view = waypoints;
        if (waypoints.layout() == MatrixLayout::RowMajor)
        {
            owned = copy_to_column_major(waypoints);
            bridge_view = owned.view();
        }
        else if (waypoints.layout() != MatrixLayout::ColumnMajor)
        {
            throw Error(Status::invalid_input, "unsupported MatrixLayout");
        }

        // `std::nullopt` and an explicit empty list are different requests;
        // the bridge flags keep them apart while the slices stay borrowed.
        const std::vector<std::size_t> no_axes;
        const std::vector<double> no_parameters;
        const auto &axes = config.axes ? *config.axes : no_axes;
        const auto &parameters = config.parameters ? *config.parameters : no_parameters;

        try
        {
            auto handle = bridge::path_from_waypoints_fitting(
                to_rust_slice(bridge_view),
                bridge::MatrixDescriptor{
                    bridge_view.rows(),
                    bridge_view.cols(),
                    bridge_view.leading_dim(),
                    uint8_t{0},
                },
                bridge::SmoothingConfigBridge{
                    config.tolerance,
                    config.axes.has_value(),
                    config.parameters.has_value(),
                    config.max_refinements,
                    config.max_segments,
                    to_bridge(config.out_of_range),
                },
                to_rust_slice(config.tolerance_per_axis),
                rust::Slice<const std::size_t>(axes.data(), axes.size()),
                to_rust_slice(parameters));
            return Path(std::make_unique<Impl>(detail::make_erased_shared<detail::PathState>(std::move(handle))));
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    Path Path::from_parametric(
        PathParametric parametric,
        double s_min,
        double s_max)
    {
        if (!parametric)
        {
            throw Error(Status::invalid_input, "parametric path callback is empty");
        }
        check_s_range(s_min, s_max, "Path::from_parametric");

        const double diff = s_max - s_min;
        const double s_probe = std::isfinite(diff) ? (s_min + 0.5 * diff) : (0.5 * s_min + 0.5 * s_max);
        std::vector<Jet3> probe;
        try
        {
            probe = parametric(Jet3::constant(s_probe));
        }
        catch (const Error &)
        {
            throw;
        }
        catch (const std::exception &error)
        {
            throw Error(
                Status::invalid_input,
                std::string("parametric path callback failed during dimension probe: ") + error.what());
        }
        catch (...)
        {
            throw Error(
                Status::invalid_input,
                "parametric path callback failed during dimension probe: C++ callback threw a non-std::exception");
        }
        const auto dim = probe.size();
        if (dim == 0)
        {
            throw Error(Status::invalid_input, "parametric path dimension must be positive");
        }

        return Path::from_parametric(
            dim,
            s_min,
            s_max,
            [parametric = std::move(parametric), dim](Jet3 s, Span<Jet3> q) {
                const auto values = parametric(s);
                if (values.size() != dim)
                {
                    throw Error(Status::invalid_input, "parametric path callback returned inconsistent dimension");
                }
                for (std::size_t i = 0; i < dim; ++i)
                {
                    q[i] = values[i];
                }
            });
    }

    Path Path::from_parametric(
        std::size_t dim,
        double s_min,
        double s_max,
        PathParametricWriter parametric)
    {
        if (dim == 0)
        {
            throw Error(Status::invalid_input, "parametric path dimension must be positive");
        }
        if (!parametric)
        {
            throw Error(Status::invalid_input, "parametric path callback is empty");
        }
        check_s_range(s_min, s_max, "Path::from_parametric");

        return Path::from_evaluator_3rd(
            dim,
            s_min,
            s_max,
            [dim, parametric = std::move(parametric)](Span<const double> samples,
                                                      MatrixRef q,
                                                      MatrixRef dq,
                                                      MatrixRef ddq,
                                                      MatrixRef dddq) {
                std::vector<Jet3> values(dim);
                const double nan = std::numeric_limits<double>::quiet_NaN();
                for (std::size_t j = 0; j < samples.size(); ++j)
                {
                    std::fill(values.begin(), values.end(), Jet3{nan, nan, nan, nan});
                    parametric(Jet3::seed(samples[j]), Span<Jet3>(values));
                    for (std::size_t i = 0; i < dim; ++i)
                    {
                        const auto value = values[i];
                        q(i, j) = value.v;
                        dq(i, j) = value.d1;
                        ddq(i, j) = value.d2;
                        dddq(i, j) = value.d3;
                    }
                }
            });
    }

    Path Path::from_evaluator_2nd(
        std::size_t dim,
        double s_min,
        double s_max,
        PathEvaluator2nd evaluator)
    {
        try
        {
            auto handle = bridge::path_from_evaluator_2nd(
                std::make_unique<bridge::CppPathEvaluator2nd>(dim, std::move(evaluator)),
                s_min,
                s_max);
            return Path(std::make_unique<Impl>(detail::make_erased_shared<detail::PathState>(std::move(handle))));
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    Path Path::from_evaluator_3rd(
        std::size_t dim,
        double s_min,
        double s_max,
        PathEvaluator3rd evaluator)
    {
        try
        {
            auto handle = bridge::path_from_evaluator_3rd(
                std::make_unique<bridge::CppPathEvaluator3rd>(dim, std::move(evaluator)),
                s_min,
                s_max);
            return Path(std::make_unique<Impl>(detail::make_erased_shared<detail::PathState>(std::move(handle))));
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    Path Path::from_line_segment(
        Span<const double> start,
        Span<const double> end,
        double s_min,
        double s_max,
        OutOfRangeMode out_of_range)
    {
        try
        {
            auto handle = bridge::path_from_line_segment(
                to_rust_slice(start),
                to_rust_slice(end),
                s_min,
                s_max,
                to_bridge(out_of_range));
            return Path(std::make_unique<Impl>(detail::make_erased_shared<detail::PathState>(std::move(handle))));
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    Path Path::from_line_segment(
        std::initializer_list<double> start,
        std::initializer_list<double> end,
        double s_min,
        double s_max,
        OutOfRangeMode out_of_range)
    {
        return Path::from_line_segment(
            Span<const double>(start.begin(), start.size()),
            Span<const double>(end.begin(), end.size()),
            s_min,
            s_max,
            out_of_range);
    }

    std::vector<Path> Path::from_polyline_legs(MatrixView waypoints)
    {
        check_matrix_view(waypoints, "waypoints");
        check_matrix_view_finite(waypoints, "waypoints");

        Matrix owned;
        MatrixView bridge_view = waypoints;
        if (waypoints.layout() == MatrixLayout::RowMajor)
        {
            owned = copy_to_column_major(waypoints);
            bridge_view = owned.view();
        }
        else if (waypoints.layout() != MatrixLayout::ColumnMajor)
        {
            throw Error(Status::invalid_input, "unsupported MatrixLayout");
        }

        try
        {
            auto list = bridge::path_from_polyline_legs(
                to_rust_slice(bridge_view),
                bridge::MatrixDescriptor{
                    bridge_view.rows(),
                    bridge_view.cols(),
                    bridge_view.leading_dim(),
                    uint8_t{0},
                });
            std::vector<Path> legs;
            legs.reserve(list->len());
            for (std::size_t index = 0; index < list->len(); ++index)
            {
                legs.push_back(Path(std::make_unique<Impl>(
                    detail::make_erased_shared<detail::PathState>(list->get(index)))));
            }
            return legs;
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    std::vector<Path> Path::from_polyline_legs(
        std::initializer_list<std::initializer_list<double>> waypoints)
    {
        auto matrix = Matrix::from_columns(waypoints);
        return Path::from_polyline_legs(matrix.view());
    }

    Path Path::from_waypoints(MatrixView waypoints, SplineConfig config)
    {
        check_matrix_view(waypoints, "waypoints");
        check_matrix_view_finite(waypoints, "waypoints");

        Matrix owned;
        MatrixView bridge_view = waypoints;
        if (waypoints.layout() == MatrixLayout::RowMajor)
        {
            owned = copy_to_column_major(waypoints);
            bridge_view = owned.view();
        }
        else if (waypoints.layout() != MatrixLayout::ColumnMajor)
        {
            throw Error(Status::invalid_input, "unsupported MatrixLayout");
        }

        const auto start_state = optional_state_view(config.start_state);
        const auto end_state = optional_state_view(config.end_state);
        check_matrix_view_finite(start_state, "start_state");
        check_matrix_view_finite(end_state, "end_state");

        try
        {
            auto handle = bridge::path_from_waypoints(
                to_rust_slice(bridge_view),
                bridge_view.rows(),
                bridge_view.cols(),
                bridge_view.leading_dim(),
                config.order,
                config.s_min,
                config.s_max,
                to_bridge(config.out_of_range),
                to_bridge(config.parametrization),
                to_rust_slice(start_state),
                start_state.rows(),
                start_state.cols(),
                start_state.leading_dim(),
                to_rust_slice(end_state),
                end_state.rows(),
                end_state.cols(),
                end_state.leading_dim());
            return Path(std::make_unique<Impl>(detail::make_erased_shared<detail::PathState>(std::move(handle))));
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    std::size_t Path::dim() const
    {
        const auto keep_alive = detail::lock_path_state(*this);
        return keep_alive->path->dim();
    }

    std::pair<double, double> Path::s_range() const
    {
        const auto keep_alive = detail::lock_path_state(*this);
        return {keep_alive->path->s_min(), keep_alive->path->s_max()};
    }

    PathDerivatives Path::evaluate_q(Span<const double> s) const
    {
        const auto keep_alive = detail::lock_path_state(*this);
        try
        {
            auto result = keep_alive->path->evaluate_q(to_rust_slice(s));
            return PathDerivatives{
                make_matrix(keep_alive->path->dim(), s.size(), result->q()),
                std::nullopt,
                std::nullopt,
                std::nullopt,
            };
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    PathDerivatives Path::evaluate_up_to_2nd(Span<const double> s) const
    {
        const auto keep_alive = detail::lock_path_state(*this);
        try
        {
            auto result = keep_alive->path->evaluate_up_to_2nd(to_rust_slice(s));
            const auto rows = keep_alive->path->dim();
            const auto cols = s.size();
            return PathDerivatives{
                make_matrix(rows, cols, result->q()),
                make_matrix(rows, cols, result->dq()),
                make_matrix(rows, cols, result->ddq()),
                std::nullopt,
            };
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    PathDerivatives Path::evaluate_up_to_3rd(Span<const double> s) const
    {
        const auto keep_alive = detail::lock_path_state(*this);
        try
        {
            auto result = keep_alive->path->evaluate_up_to_3rd(to_rust_slice(s));
            const auto rows = keep_alive->path->dim();
            const auto cols = s.size();
            return PathDerivatives{
                make_matrix(rows, cols, result->q()),
                make_matrix(rows, cols, result->dq()),
                make_matrix(rows, cols, result->ddq()),
                make_matrix(rows, cols, result->dddq()),
            };
        }
        catch (const rust::Error &error)
        {
            throw_bridge_error(error);
        }
    }

    std::optional<SmoothingReport> Path::smoothing_report() const
    {
        const auto keep_alive = detail::lock_path_state(*this);
        auto report = keep_alive->path->smoothing_report();
        if (!report->has_report())
        {
            return std::nullopt;
        }

        const auto axes = report->axes();
        const auto max_errors = report->max_errors();
        return SmoothingReport{
            std::vector<std::size_t>(axes.begin(), axes.end()),
            report->segments(),
            report->interpolated_segments(),
            report->refinements(),
            report->fitting_rows(),
            report->checked_intervals(),
            std::vector<double>(max_errors.begin(), max_errors.end()),
        };
    }

} // namespace copp
