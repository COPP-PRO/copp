#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_WIN32)
#if defined(COPP_CPP_BUILDING_LIBRARY)
#define COPP_API __declspec(dllexport)
#elif defined(COPP_CPP_SHARED) && COPP_CPP_SHARED
#define COPP_API __declspec(dllimport)
#else
#define COPP_API
#endif
#define COPP_EXCEPTION_API
#elif defined(__GNUC__) || defined(__clang__)
#define COPP_API __attribute__((visibility("default")))
#define COPP_EXCEPTION_API __attribute__((visibility("default")))
#else
#define COPP_API
#define COPP_EXCEPTION_API
#endif

#if defined(_WIN32) && defined(COPP_CPP_SHARED) && COPP_CPP_SHARED && !defined(COPP_CPP_BUILDING_LIBRARY)
#if defined(COPP_CPP_WINDOWS_ABI_MINGW) && COPP_CPP_WINDOWS_ABI_MINGW
#if defined(_MSC_VER)
#error "This shared C++ SDK (copp_cpp.dll) was built with the MinGW/GNU ABI and cannot be linked from MSVC toolchains. Use the C ABI SDK (copp.dll) or an MSVC-built C++ SDK instead."
#endif
#elif !defined(_MSC_VER)
#error "The prebuilt shared C++ SDK (copp_cpp.dll) is built with the MSVC ABI and cannot be linked from MinGW or Clang-GNU toolchains. Use the C ABI SDK (copp.dll) instead."
#endif
#endif

#if defined(_MSC_VER) && defined(COPP_CPP_SHARED) && COPP_CPP_SHARED && !defined(COPP_CPP_BUILDING_LIBRARY)
#if (defined(_ITERATOR_DEBUG_LEVEL) && _ITERATOR_DEBUG_LEVEL != 0) || defined(_DEBUG) || !defined(_DLL)
#error "The prebuilt shared C++ SDK (copp_cpp.dll) requires the MSVC Release dynamic CRT (/MD, _ITERATOR_DEBUG_LEVEL == 0, e.g. cmake --build ... --config Release). Linking it from Debug (/MDd) or static CRT (/MT) causes STL ABI mismatch and memory corruption. For Debug (/MDd) or zero-redistributable builds, use the C ABI SDK (copp.dll)."
#endif
#pragma detect_mismatch("COPP_CPP_MSVC_CRT", "MD_Release_IDL0")
#elif defined(_MSC_VER) && defined(COPP_CPP_BUILDING_LIBRARY) && defined(_DLL) && !defined(_DEBUG) && (!defined(_ITERATOR_DEBUG_LEVEL) || _ITERATOR_DEBUG_LEVEL == 0)
#pragma detect_mismatch("COPP_CPP_MSVC_CRT", "MD_Release_IDL0")
#endif

namespace copp
{

    /// Error categories reported by the C++ API.
    ///
    /// The exception `Error` retains a copy of the diagnostic message. `invalid_input` indicates an invalid argument or model.
    /// `infeasible` and `unbounded` describe the optimization problem. `solver_error` indicates a solver failure.
    /// `bridge_error` indicates a failure in the interface to the underlying library.
    enum class Status
    {
        ok = 0,
        invalid_input = 1,
        bridge_error = 2,
        infeasible = 4,
        unbounded = 5,
        solver_error = 6,
    };

    /// Alias for `Status` used when referring to machine-readable status codes.
    using StatusCode = Status;

    /// Solver diagnostic level.
    ///
    /// The default level `Silent` disables diagnostics. Higher levels add summary, debug and trace messages in turn.
    enum class Verbosity
    {
        Silent = 0,
        Summary = 1,
        Debug = 2,
        Trace = 3,
    };

    /// Return the version of the COPP library.
    ///
    /// @return A copy of the semantic version string.
    ///
    /// @code
    /// std::cout << "COPP version: " << copp::version() << "\n";
    /// @endcode
    COPP_API std::string version();

    /// Classify a library error message by `Status`.
    COPP_API Status classify_bridge_error_message(const std::string &message) noexcept;

    /// Closed station-index interval used by TOPP/COPP problem descriptors.
    ///
    /// Both endpoints are included. Global station IDs lie in
    /// @f$[\mathtt{idx\_s\_start},\mathtt{idx\_s\_final}]@f$.
    /// Local index `k` corresponds to station ID `idx_s_start + k`.
    struct IndexInterval
    {
        std::size_t idx_s_start = 0;
        std::size_t idx_s_final = 0;
    };

    /// Second-order endpoint boundary values.
    ///
    /// @f$a = \left(\frac{\mathrm{d}s}{\mathrm{d}t}\right)^2@f$; the pair encodes `a(idx_s_start)` and
    /// `a(idx_s_final)`.
    struct Boundary2
    {
        double a_start = 0.0;
        double a_final = 0.0;
    };

    /// Third-order endpoint boundary values.
    ///
    /// @f$a = \left(\frac{\mathrm{d}s}{\mathrm{d}t}\right)^2@f$ and @f$b = \frac{\mathrm{d}^2 s}{\mathrm{d}t^2}@f$. The four fields encode endpoint
    /// values at `idx_s_start` and the inferred final station.
    struct Boundary3
    {
        double a_start = 0.0;
        double a_final = 0.0;
        double b_start = 0.0;
        double b_final = 0.0;
    };

    /// Exception type thrown by the default C++ API.
    ///
    /// The exception owns the message returned by `what()`. It remains valid for the lifetime of the exception.
    class COPP_EXCEPTION_API Error : public std::runtime_error
    {
    public:
        Error(Status status, std::string message)
            : std::runtime_error(std::move(message)), status_(status) {}

        Status status() const noexcept { return status_; }

    private:
        Status status_;
    };

    /// Memory layout for borrowed matrix views.
    ///
    /// `Matrix` uses column-major storage. Some functions also accept row-major views and copy the data to column-major storage.
    enum class MatrixLayout
    {
        ColumnMajor,
        RowMajor,
    };

    /// Non-owning view of a contiguous one-dimensional array.
    ///
    /// `Span<T>` is the C++17 compatibility equivalent of `std::span<T>`. It does
    /// not allocate, copy, or own memory. The referenced data must remain alive for
    /// the duration of the call that consumes the span.
    ///
    /// Typical inputs are `std::vector<double>`, C arrays, or pointer/length pairs:
    ///
    /// @code
    /// std::vector<double> s{0.0, 0.5, 1.0};
    /// copp::Span<const double> view{s};
    /// auto raw_view = copp::Span<const double>(s.data(), s.size());
    /// @endcode
    ///
    /// @tparam T Element type. Use `const double` for most public inputs.
    template <typename T>
    class Span
    {
    public:
        using element_type = T;
        using pointer = T *;
        using reference = T &;

        constexpr Span() noexcept = default;

        constexpr Span(pointer data, std::size_t size) noexcept : data_(data), size_(size) {}

        template <std::size_t N>
        constexpr Span(element_type (&data)[N]) noexcept : data_(data), size_(N) {}

        template <
            typename Container,
            typename = decltype(std::declval<Container &>().data()),
            typename = decltype(std::declval<Container &>().size())>
        Span(Container &container) noexcept
            : data_(container.data()), size_(static_cast<std::size_t>(container.size())) {}

        template <
            typename Container,
            typename = decltype(std::declval<const Container &>().data()),
            typename = decltype(std::declval<const Container &>().size()),
            typename U = element_type,
            typename = typename std::enable_if<std::is_const<U>::value>::type>
        Span(const Container &container) noexcept
            : data_(container.data()), size_(static_cast<std::size_t>(container.size())) {}

        constexpr pointer data() const noexcept { return data_; }
        constexpr std::size_t size() const noexcept { return size_; }
        constexpr bool empty() const noexcept { return size_ == 0; }

        reference operator[](std::size_t index) const noexcept { return data_[index]; }

    private:
        pointer data_ = nullptr;
        std::size_t size_ = 0;
    };

    /// Non-owning view of a two-dimensional `double` matrix.
    ///
    /// `MatrixView` is for input only. It stores pointer, shape, layout, and
    /// leading dimension. It never owns memory. For column-major data,
    /// `leading_dim` is the physical stride between two adjacent columns. For
    /// row-major data, `leading_dim` is the physical stride between two adjacent
    /// rows.
    ///
    /// The logical element `(row, col)` is interpreted as:
    ///
    /// - column-major: `data[row + col * leading_dim]`
    /// - row-major: `data[col + row * leading_dim]`
    ///
    /// The caller owns the buffer. Functions that retain the data after returning make a copy.
    ///
    /// @code
    /// std::vector<double> values{
    ///     0.0, 0.0,
    ///     0.5, 0.25,
    ///     1.0, 1.0,
    /// };
    /// auto row_major = copp::MatrixView::row_major(values.data(), 3, 2);
    /// auto path = copp::Path::from_waypoints_interpolating(row_major);
    /// @endcode
    class MatrixView
    {
    public:
        constexpr MatrixView() noexcept = default;

        constexpr MatrixView(
            const double *data,
            std::size_t rows,
            std::size_t cols,
            MatrixLayout layout,
            std::size_t leading_dim) noexcept
            : data_(data), rows_(rows), cols_(cols), layout_(layout), leading_dim_(leading_dim) {}

        static constexpr MatrixView column_major(
            const double *data,
            std::size_t rows,
            std::size_t cols) noexcept
        {
            return MatrixView(data, rows, cols, MatrixLayout::ColumnMajor, rows);
        }

        static constexpr MatrixView strided_column_major(
            const double *data,
            std::size_t rows,
            std::size_t cols,
            std::size_t leading_dim) noexcept
        {
            return MatrixView(data, rows, cols, MatrixLayout::ColumnMajor, leading_dim);
        }

        static constexpr MatrixView row_major(
            const double *data,
            std::size_t rows,
            std::size_t cols) noexcept
        {
            return MatrixView(data, rows, cols, MatrixLayout::RowMajor, cols);
        }

        constexpr const double *data() const noexcept { return data_; }
        constexpr std::size_t rows() const noexcept { return rows_; }
        constexpr std::size_t cols() const noexcept { return cols_; }
        constexpr MatrixLayout layout() const noexcept { return layout_; }
        constexpr std::size_t leading_dim() const noexcept { return leading_dim_; }

        constexpr std::size_t storage_size() const noexcept
        {
            if (rows_ == 0 || cols_ == 0)
            {
                return 0;
            }
            constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
            if (layout_ == MatrixLayout::ColumnMajor)
            {
                const std::size_t span_cols = cols_ - 1;
                if (span_cols != 0 && leading_dim_ > (kMaxSize - rows_) / span_cols)
                {
                    return kMaxSize;
                }
                return leading_dim_ * span_cols + rows_;
            }
            const std::size_t span_rows = rows_ - 1;
            if (span_rows != 0 && leading_dim_ > (kMaxSize - cols_) / span_rows)
            {
                return kMaxSize;
            }
            return leading_dim_ * span_rows + cols_;
        }

    private:
        const double *data_ = nullptr;
        std::size_t rows_ = 0;
        std::size_t cols_ = 0;
        MatrixLayout layout_ = MatrixLayout::ColumnMajor;
        std::size_t leading_dim_ = 0;
    };

    /// Mutable column-major matrix view used by callback APIs.
    ///
    /// `MatrixRef` is a writable borrowed output buffer. It never owns memory. The
    /// current callback path uses column-major output buffers with shape
    /// `(rows x cols)` and storage index `row + col * leading_dim`.
    ///
    /// @code
    /// auto evaluator = [](copp::Span<const double> s,
    ///                     copp::MatrixRef q,
    ///                     copp::MatrixRef dq,
    ///                     copp::MatrixRef ddq) {
    ///     for (std::size_t j = 0; j < s.size(); ++j) {
    ///         q(0, j) = s[j];
    ///         dq(0, j) = 1.0;
    ///         ddq(0, j) = 0.0;
    ///     }
    /// };
    /// @endcode
    class MatrixRef
    {
    public:
        constexpr MatrixRef() noexcept = default;

        constexpr MatrixRef(
            double *data,
            std::size_t rows,
            std::size_t cols,
            std::size_t leading_dim) noexcept
            : data_(data), rows_(rows), cols_(cols), leading_dim_(leading_dim) {}

        static constexpr MatrixRef column_major(
            double *data,
            std::size_t rows,
            std::size_t cols) noexcept
        {
            return MatrixRef(data, rows, cols, rows);
        }

        static constexpr MatrixRef strided_column_major(
            double *data,
            std::size_t rows,
            std::size_t cols,
            std::size_t leading_dim) noexcept
        {
            return MatrixRef(data, rows, cols, leading_dim);
        }

        constexpr double *data() const noexcept { return data_; }
        constexpr std::size_t rows() const noexcept { return rows_; }
        constexpr std::size_t cols() const noexcept { return cols_; }
        constexpr std::size_t leading_dim() const noexcept { return leading_dim_; }

        double &operator()(std::size_t row, std::size_t col) const noexcept
        {
            return data_[row + col * leading_dim_];
        }

    private:
        double *data_ = nullptr;
        std::size_t rows_ = 0;
        std::size_t cols_ = 0;
        std::size_t leading_dim_ = 0;
    };

    namespace detail
    {
        inline void check_span_non_null(const void *data, std::size_t size)
        {
            if (data == nullptr && size != 0)
            {
                throw Error(Status::invalid_input, "null pointer with non-zero length");
            }
        }

        template <typename T>
        inline void check_rust_slice_bounds(const T *data, std::size_t size)
        {
            check_span_non_null(data, size);
            if (size == 0)
            {
                return;
            }
            if (size > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T))
            {
                throw Error(Status::invalid_input, "slice length exceeds PTRDIFF_MAX");
            }
            if ((reinterpret_cast<std::uintptr_t>(data) % alignof(T)) != 0)
            {
                throw Error(Status::invalid_input, "slice pointer is misaligned");
            }
        }

        inline std::size_t checked_matrix_elements(std::size_t rows, std::size_t cols)
        {
            constexpr std::size_t kMaxMatrixElements = std::size_t{1} << 29;
            if (cols != 0 &&
                (rows > std::numeric_limits<std::size_t>::max() / cols ||
                 rows * cols > kMaxMatrixElements))
            {
                throw Error(Status::invalid_input, "matrix dimensions overflow");
            }
            return rows * cols;
        }

        inline std::size_t checked_matrix_view_storage_size(
            MatrixView view,
            const char *name,
            bool allow_empty = true)
        {
            if (view.layout() != MatrixLayout::ColumnMajor &&
                view.layout() != MatrixLayout::RowMajor)
            {
                throw Error(Status::invalid_input, "unsupported MatrixLayout");
            }
            if (view.rows() == 0 || view.cols() == 0)
            {
                if (!allow_empty)
                {
                    throw Error(Status::invalid_input, std::string(name) + " must be non-empty");
                }
                return 0;
            }
            (void)checked_matrix_elements(view.rows(), view.cols());
            constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
            if (view.layout() == MatrixLayout::ColumnMajor)
            {
                if (view.leading_dim() < view.rows())
                {
                    throw Error(
                        Status::invalid_input,
                        std::string(name) + " leading dimension is smaller than rows");
                }
                const std::size_t span_cols = view.cols() - 1;
                if (span_cols != 0 &&
                    view.leading_dim() > (kMaxSize - view.rows()) / span_cols)
                {
                    throw Error(Status::invalid_input, "matrix dimensions overflow");
                }
                const std::size_t storage = view.leading_dim() * span_cols + view.rows();
                check_rust_slice_bounds(view.data(), storage);
                return storage;
            }
            else
            {
                if (view.leading_dim() < view.cols())
                {
                    throw Error(
                        Status::invalid_input,
                        std::string(name) + " leading dimension is smaller than cols");
                }
                const std::size_t span_rows = view.rows() - 1;
                if (span_rows != 0 &&
                    view.leading_dim() > (kMaxSize - view.cols()) / span_rows)
                {
                    throw Error(Status::invalid_input, "matrix dimensions overflow");
                }
                const std::size_t storage = view.leading_dim() * span_rows + view.cols();
                check_rust_slice_bounds(view.data(), storage);
                return storage;
            }
        }
    } // namespace detail

    /// Lightweight owned column-major matrix.
    ///
    /// `Matrix` stores data and dimensions without providing linear algebra operations.
    /// Element `matrix(row, col)` is stored at `row + col * rows()`.
    ///
    /// Eigen integration lives in `copp/eigen.hpp` as adapters over this storage
    /// rather than changing the core return type. This keeps the core API usable
    /// without Eigen while still making Eigen views cheap for common users.
    ///
    /// @code
    /// auto waypoints = copp::Matrix::from_columns({
    ///     {0.0, 0.0},
    ///     {0.5, 0.25},
    ///     {1.0, 1.0},
    /// });
    /// std::cout << waypoints(1, 2) << "\n"; // 1.0
    /// @endcode
    class Matrix
    {
    public:
        Matrix() = default;
        Matrix(const Matrix &) = default;
        Matrix &operator=(const Matrix &) = default;

        Matrix(Matrix &&other) noexcept
            : rows_(std::exchange(other.rows_, 0)),
              cols_(std::exchange(other.cols_, 0)),
              data_(std::move(other.data_))
        {
        }

        Matrix &operator=(Matrix &&other) noexcept
        {
            if (this != &other)
            {
                rows_ = std::exchange(other.rows_, 0);
                cols_ = std::exchange(other.cols_, 0);
                data_ = std::move(other.data_);
            }
            return *this;
        }

        Matrix(std::size_t rows, std::size_t cols)
            : rows_(rows), cols_(cols)
        {
            const std::size_t count = detail::checked_matrix_elements(rows, cols);
            try
            {
                data_.resize(count, 0.0);
            }
            catch (const std::bad_alloc &)
            {
                throw Error(Status::invalid_input, "matrix allocation failed");
            }
        }

        Matrix(std::size_t rows, std::size_t cols, std::vector<double> data)
            : rows_(rows), cols_(cols), data_(std::move(data))
        {
            const std::size_t expected = detail::checked_matrix_elements(rows_, cols_);
            if (data_.size() != expected)
            {
                throw Error(Status::invalid_input, "Matrix data length does not match shape");
            }
        }

        /// Build a matrix from row-major initializer-list notation.
        ///
        /// @param rows Outer list of matrix rows. Every row must have the same
        /// number of columns.
        /// @return An owned column-major `Matrix` containing the same logical
        /// values.
        /// @throws copp::Error if input is empty or not rectangular.
        ///
        /// @code
        /// auto matrix = copp::Matrix::from_rows({
        ///     {0.0, 0.5, 1.0},
        ///     {0.0, 0.25, 1.0},
        /// });
        /// @endcode
        static Matrix from_rows(std::initializer_list<std::initializer_list<double>> rows)
        {
            if (rows.size() == 0)
            {
                throw Error(Status::invalid_input, "Matrix::from_rows requires at least one row");
            }

            const std::size_t row_count = rows.size();
            const std::size_t col_count = rows.begin()->size();
            if (col_count == 0)
            {
                throw Error(Status::invalid_input, "Matrix::from_rows requires at least one column");
            }

            Matrix matrix(row_count, col_count);
            std::size_t row = 0;
            for (const auto &row_values : rows)
            {
                if (row_values.size() != col_count)
                {
                    throw Error(Status::invalid_input, "Matrix::from_rows requires rectangular input");
                }
                std::size_t col = 0;
                for (double value : row_values)
                {
                    matrix(row, col) = value;
                    ++col;
                }
                ++row;
            }
            return matrix;
        }

        /// Build a matrix from column-major initializer-list notation.
        ///
        /// This is convenient for waypoint paths because COPP represents
        /// waypoint matrices as `(dim x n_points)`, where each column is one
        /// waypoint:
        ///
        /// @param columns Outer list of waypoint columns. Every column must have
        /// the same dimension.
        /// @return An owned column-major `Matrix`.
        /// @throws copp::Error if input is empty or not rectangular.
        ///
        /// @code
        /// auto waypoints = copp::Matrix::from_columns({
        ///     {0.0, 0.0},
        ///     {0.5, 0.25},
        ///     {1.0, 1.0},
        /// });
        /// @endcode
        static Matrix from_columns(std::initializer_list<std::initializer_list<double>> columns)
        {
            if (columns.size() == 0)
            {
                throw Error(Status::invalid_input, "Matrix::from_columns requires at least one column");
            }

            const std::size_t col_count = columns.size();
            const std::size_t row_count = columns.begin()->size();
            if (row_count == 0)
            {
                throw Error(Status::invalid_input, "Matrix::from_columns requires at least one row");
            }

            Matrix matrix(row_count, col_count);
            std::size_t col = 0;
            for (const auto &col_values : columns)
            {
                if (col_values.size() != row_count)
                {
                    throw Error(Status::invalid_input, "Matrix::from_columns requires rectangular input");
                }
                std::size_t row = 0;
                for (double value : col_values)
                {
                    matrix(row, col) = value;
                    ++row;
                }
                ++col;
            }
            return matrix;
        }

        std::size_t rows() const noexcept { return rows_; }
        std::size_t cols() const noexcept { return cols_; }
        std::size_t size() const noexcept { return data_.size(); }
        bool empty() const noexcept { return data_.empty(); }

        double *data() noexcept { return data_.data(); }
        const double *data() const noexcept { return data_.data(); }

        std::vector<double> &values() noexcept { return data_; }
        const std::vector<double> &values() const noexcept { return data_; }

        MatrixView view() const
        {
            const std::size_t expected = detail::checked_matrix_elements(rows_, cols_);
            if (rows_ == 0 || cols_ == 0)
            {
                return MatrixView::column_major(nullptr, rows_, cols_);
            }
            if (data_.size() < expected)
            {
                throw Error(Status::invalid_input, "Matrix storage size does not match shape");
            }
            return MatrixView::column_major(data(), rows_, cols_);
        }

        double &operator()(std::size_t row, std::size_t col) noexcept
        {
            return data_[row + col * rows_];
        }

        double operator()(std::size_t row, std::size_t col) const noexcept
        {
            return data_[row + col * rows_];
        }

    private:
        std::size_t rows_ = 0;
        std::size_t cols_ = 0;
        std::vector<double> data_;
    };

    /// Lightweight error payload returned by no-throw APIs.
    ///
    /// `status` identifies the error category. `message` supplies the diagnostic text for logs or display.
    struct ErrorInfo
    {
        Status status = Status::ok;
        std::string message;
    };

    /// Small C++17 expected-like result used by no-throw overloads.
    ///
    /// The throwing API remains the primary surface. No-throw overloads take
    /// `copp::no_throw` as their final argument and return `Expected<T>`.
    /// They are implemented by catching exceptions from the normal API, so this
    /// is not a `-fno-exceptions` build mode.
    ///
    /// @code
    /// auto result = copp::Path::from_waypoints_interpolating({{0.0}, {1.0}}, copp::no_throw);
    /// if (!result) {
    ///     std::cerr << result.error().message << "\n";
    ///     return;
    /// }
    /// auto path = std::move(result).value();
    /// @endcode
    ///
    /// @tparam T Successful return type.
    template <typename T>
    class Expected
    {
    public:
        Expected(T value) : value_(std::move(value)) {}

        static Expected failure(Status status, std::string message)
        {
            Expected out;
            out.error_ = ErrorInfo{status, std::move(message)};
            return out;
        }

        bool has_value() const noexcept { return value_.has_value(); }
        explicit operator bool() const noexcept { return has_value(); }

        T &value() &
        {
            if (!value_)
            {
                throw Error(error_.status, error_.message);
            }
            return *value_;
        }

        const T &value() const &
        {
            if (!value_)
            {
                throw Error(error_.status, error_.message);
            }
            return *value_;
        }

        T &&value() &&
        {
            if (!value_)
            {
                throw Error(error_.status, error_.message);
            }
            return std::move(*value_);
        }

        const ErrorInfo &error() const noexcept { return error_; }

    private:
        Expected() = default;

        std::optional<T> value_;
        ErrorInfo error_;
    };

    namespace detail
    {
        inline Status status_from_bridge_message(const std::string &message) noexcept
        {
            return classify_bridge_error_message(message);
        }

        template <typename Fn>
        auto expected_from(Fn &&fn) -> Expected<typename std::decay<decltype(fn())>::type>
        {
            using T = typename std::decay<decltype(fn())>::type;
            try
            {
                return Expected<T>(fn());
            }
            catch (const Error &error)
            {
                return Expected<T>::failure(error.status(), error.what());
            }
            catch (const std::exception &error)
            {
                return Expected<T>::failure(Status::invalid_input, error.what());
            }
            catch (...)
            {
                return Expected<T>::failure(Status::bridge_error, "unknown C++ exception");
            }
        }
    } // namespace detail

    /// Tag object selecting no-throw overloads.
    ///
    /// Put `copp::no_throw` as the final argument. The function name remains the
    /// same as the throwing API, but the return type becomes `Expected<T>`.
    /// The binding still requires C++ exception support internally.
    struct NoThrowTag
    {
        explicit constexpr NoThrowTag() = default;
    };

    inline constexpr NoThrowTag no_throw{};

} // namespace copp
