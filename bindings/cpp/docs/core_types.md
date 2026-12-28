\page cpp_core_types Core Types

[`<copp/core.hpp>`](@ref core.hpp)

`copp::Matrix` owns its data. A `Span`, `MatrixView` or `MatrixRef` is a view. Copies of a view refer to the same memory. Keep the buffer alive while using a view. Reallocating the underlying storage invalidates existing views. For the objects a planning problem borrows, see @ref cpp_problem_input "problem inputs".

# `Span<T>`

`copp::Span<T>` provides a C++17-compatible subset of `std::span`. It borrows contiguous storage without allocating or copying data. Construct a view from a vector, a pointer and element count, or a fixed-size array.

```cpp
std::vector<double> s{0.0, 0.5, 1.0};
copp::Span<const double> from_vector{s};
copp::Span<const double> from_pointer{s.data(), s.size()};

double raw[] = {1.0, 2.0, 3.0};
copp::Span<const double> from_array{raw};
```

Unless documented otherwise, an input `Span` and its data need to remain valid only for the duration of the call.
Problem constructors copy the arrays they need,
so they accept temporary vectors.

# Matrices

[`copp::Matrix`](@ref copp::Matrix) uses column-major storage. Elements in each column are contiguous. Row and column indices start at zero.

```cpp
copp::Matrix m(2, 3);
m(0, 0) = 0.0;
m(1, 0) = 1.0;
double first_column_second_row = m(1, 0);
```

The offset of row @f$i@f$, column @f$j@f$ from the start of the matrix, measured in elements, is

@f[
\text{offset}(i, j) = i + j \cdot \text{rows}.
@f]

[`copp::MatrixView`](@ref copp::MatrixView) borrows an input matrix. Column-major data can usually be used directly. When a function requires contiguous columns, the C++ interface copies row-major data once into column-major storage.

The storage order preserves the meaning of the rows and columns. The following matrix has three rows and two columns. Each column supplies one three-dimensional point to the path interpolator.

```cpp
std::vector<double> row_major{
    0.0, 0.0,
    0.5, 0.25,
    1.0, 1.0,
};

auto view = copp::MatrixView::row_major(row_major.data(), 3, 2);
auto path = copp::Path::from_waypoints_interpolating(view);
```

A callback can write directly into the caller's matrix through [`copp::MatrixRef`](@ref copp::MatrixRef). This evaluator writes the position and its first two path derivatives for each sample in the corresponding column.

```cpp
auto evaluator = [](copp::Span<const double> s,
                    copp::MatrixRef q,
                    copp::MatrixRef dq,
                    copp::MatrixRef ddq) {
    for (std::size_t j = 0; j < s.size(); ++j) {
        q(0, j) = s[j];
        dq(0, j) = 1.0;
        ddq(0, j) = 0.0;
    }
};
```

## Initializer Helpers

[`Matrix::from_rows`](@ref copp::Matrix::from_rows) accepts one row at a time. The two rows below give the first and second coordinates of three points.

```cpp
auto table = copp::Matrix::from_rows({
    {0.0, 0.5, 1.0},
    {0.0, 0.25, 1.0},
});
```

Given the coordinate vector of each point, use [`Matrix::from_columns`](@ref copp::Matrix::from_columns) to construct the same matrix with one waypoint per column.

```cpp
auto waypoints = copp::Matrix::from_columns({
    {0.0, 0.0},
    {0.5, 0.25},
    {1.0, 1.0},
});
```

## Eigen Adapter

To enable them when building the COPP C++ library, install Eigen3 and configure the library with `-DCOPP_CPP_WITH_EIGEN=ON`. Linking the installed CMake target propagates the Eigen dependency and compile definitions to the application.

When Eigen support is enabled, `copp/eigen.hpp` provides adapters instead of
changing the core return type.  Solver outputs still return [`copp::Matrix`](@ref copp::Matrix), and
Eigen users can map or view the storage explicitly.

```cpp
#include <copp/eigen.hpp>

Eigen::MatrixXd q = Eigen::MatrixXd::Zero(2, 3);
auto view = copp::eigen::matrix_view(q);
```

This keeps the public ABI stable whether Eigen is present or disabled.

# Errors And No-Throw Calls

The primary C++ API throws `copp::Error`:

```cpp
try {
    auto path = copp::Path::from_waypoints_interpolating({{0.0}, {1.0}});
} catch (const copp::Error& error) {
    std::cerr << error.what() << "\n";
}
```

Some functions also provide a no-throw overload. Pass [`copp::no_throw`](@ref copp::no_throw) as the last argument to obtain a `copp::Expected<T>`. Check for success before reading the value or error.

```cpp
auto result = copp::Path::from_waypoints_interpolating({{0.0}, {1.0}}, copp::no_throw);
if (!result) {
    std::cerr << result.error().message << "\n";
    return;
}

auto path = std::move(result).value();
```

On failure, `error()` provides the error information. On success, `value()` gives access to the result of type `T`. The example uses `std::move` to extract the move-only `Path`.

# Ownership and Lifetimes

`Path`, `Robot`, `PathInstance`, `LimitSet`, `Constraints`, `TorqueCoefficients`, solver `Problem` objects, profiles, matrices and result structs manage resources through RAII. Returned vectors and matrices own their storage.

- <b>Moving and copying</b> `Path`, `Robot`, `PathInstance` and `Constraints` are move-only. `LimitSet` and `TorqueCoefficients` are copyable.
- <b>Sharing</b> A `PathInstance` created from a continuous path shares the underlying model and path with `Robot` and `Path`. The instance remains valid after both objects are destroyed. `LimitSet` and `Constraints` can also outlive the original robot.
- <b>Borrowing</b> `ProblemInput`, `Span`, `MatrixView`, `MatrixRef` and `Profile3rdRef` are borrowed views. A solver `Problem` borrows the supplied path instance, constraints and torque coefficients through `ProblemInput`. Keep those objects alive while using the problem. Solving with invalidated inputs throws `copp::Error`. See @ref cpp_problem_input "problem inputs" for the conditions that invalidate a view.

The C++ API is independent of the C ABI. C++ applications only need to link the C++ library.
