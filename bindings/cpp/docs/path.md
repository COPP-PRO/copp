\page cpp_path Paths

[`<copp/path.hpp>`](@ref path.hpp)

[`copp::Path`](@ref copp::Path) describes the geometry @f$\boldsymbol{q}(s)@f$. The path parameter @f$s@f$ specifies a position along the path. Speed planning determines the time law @f$s(t)@f$. Path evaluation returns derivatives with respect to @f$s@f$. Axis velocities also depend on the parameter speed through @f$\dot{\boldsymbol{q}}=\boldsymbol{q}'(s)\dot{s}@f$.

| Input and requirement | Constructor |
|---|---|
| Pass through every specified position | [`Path::from_waypoints_interpolating`](@ref copp::Path::from_waypoints_interpolating) |
| Smooth a dense polyline within specified tolerances | [`Path::from_waypoints_fitting`](@ref copp::Path::from_waypoints_fitting) |
| Evaluate a formula in the path parameter | [`Path::from_parametric`](@ref copp::Path::from_parametric) |
| Reuse a batch evaluator for positions and derivatives | [`Path::from_evaluator_2nd`](@ref copp::Path::from_evaluator_2nd) or [`Path::from_evaluator_3rd`](@ref copp::Path::from_evaluator_3rd) |
| Preserve straight legs and sharp corners with stops at the turns | [`Path::from_polyline_legs`](@ref copp::Path::from_polyline_legs) |

Interpolation preserves waypoint positions. A spline through a vertex can still round off the corner. If the contour allows smoothing, fit within tolerance before speed planning. To preserve a sharp corner, stop at the turn and plan each leg separately.

# Path Construction

## Waypoint Interpolation

[`Path::from_waypoints_interpolating`](@ref copp::Path::from_waypoints_interpolating) builds a spline through every waypoint. [`Path::from_waypoints`](@ref copp::Path::from_waypoints) is an equivalent alias. When passing coordinates directly, supply one point per inner initializer list.

```cpp
auto path = copp::Path::from_waypoints_interpolating({
    {0.0, 0.0},
    {0.5, 0.25},
    {1.0, 1.0},
});

auto range = path.s_range(); // {0.0, 1.0}
auto dim = path.dim();       // 2
```

To pass the same points in a matrix, use shape `(dim x n_points)` with one row per coordinate and one column per point.

```cpp
auto waypoints = copp::Matrix::from_columns({
    {0.0, 0.0},
    {0.5, 0.25},
    {1.0, 1.0},
});

auto path = copp::Path::from_waypoints_interpolating(waypoints.view());
```

The default settings of [`SplineConfig`](@ref copp::SplineConfig) are listed below.

- An `order` of `5` gives a quintic spline.
- Waypoint parameters are uniformly spaced on @f$[0,1]@f$.
- The out-of-range policy is [`OutOfRangeMode::Error`](@ref copp::OutOfRangeMode::Error).
- The first and second derivatives with respect to @f$s@f$ vanish at both ends.

For custom endpoint derivatives, [`start_state`](@ref copp::SplineConfig::start_state) and [`end_state`](@ref copp::SplineConfig::end_state) hold local Taylor coefficients at the start and end, respectively. With @f$N@f$ waypoints, the parameter step is @f$\displaystyle h=\frac{s_{\max}-s_{\min}}{N-1}@f$. For a quintic spline, put @f$h\boldsymbol{q}'@f$ in column 0 and @f$\displaystyle\frac{h^2}{2}\boldsymbol{q}''@f$ in column 1 of each matrix, using derivatives at the corresponding endpoint. The solver's boundary conditions specify the starting and ending speeds separately.

By default, an out-of-range query throws [`copp::Error`](@ref copp::Error) with status [`copp::Status::invalid_input`](@ref copp::Status::invalid_input). The message identifies the valid range, the sample index and its value. The [`copp::no_throw`](@ref copp::no_throw) overload returns the error.

This example sets a custom parameter range and selects [`OutOfRangeMode::Clamp`](@ref copp::OutOfRangeMode::Clamp) to evaluate out-of-range queries at the nearest endpoint.

```cpp
copp::SplineConfig config;
config.s_min = -1.0;
config.s_max = 1.0;
config.out_of_range = copp::OutOfRangeMode::Clamp;

auto path = copp::Path::from_waypoints_interpolating(waypoints.view(), config);
```

## Fitting Within Tolerance

To trigger an operation at a specific position, use [`Path::from_waypoints_interpolating`](@ref copp::Path::from_waypoints_interpolating) to pass through that point and look up its arrival time by path parameter after planning. If the path may deviate from intermediate waypoints, specify a smoothing tolerance for each axis.

[`Path::from_waypoints_fitting`](@ref copp::Path::from_waypoints_fitting) uses the polyline through the waypoints as the reference. The @f$C^4@f$ path preserves the endpoint positions on selected axes and passes through all waypoints on the other axes.

Each tolerance uses the units of its axis. Over every full segment of the reference polyline, compare the fitted and reference coordinates at the same parameter @f$s@f$. On each selected axis, the absolute difference must stay within that axis's tolerance.

[`SmoothingConfig`](@ref copp::SmoothingConfig) selects all axes by default with a tolerance of `1e-3` and uniform waypoint parameters on @f$[0,1]@f$. When [`tolerance_per_axis`](@ref copp::SmoothingConfig::tolerance_per_axis) is empty, all selected axes use [`tolerance`](@ref copp::SmoothingConfig::tolerance). Per-axis tolerances and reported error bounds both follow the order of `axes`. The following configuration sets separate tolerances for two axes and assigns a parameter to each point.

```cpp
copp::SmoothingConfig config;
config.axes = std::vector<std::size_t>{0, 1};
config.tolerance_per_axis = {1.0e-3, 1.0e-2}; // follows `axes` order
config.parameters = std::vector<double>{0.0, 0.3, 1.0}; // one per column

auto fitted = copp::Path::from_waypoints_fitting(waypoints.view(), config);

if (auto report = fitted.smoothing_report()) {
    // report->max_errors[i] <= tolerance of axis report->axes[i]
}
```

The default limits are 20 refinement passes and 20000 knot spans for the selected axes. An invalid configuration or a tolerance violation after either limit is reached raises [`copp::Error`](@ref copp::Error). The [`copp::no_throw`](@ref copp::no_throw) overload returns the error. Out-of-range queries report errors by default.

Fitting changes only the geometry. Derivatives of the fitted path are still taken with respect to `s`. [`smoothing_report()`](@ref copp::Path::smoothing_report) returns the fitting report for a fitted path and `std::nullopt` for interpolated, parametric and evaluator paths.

**API compatibility** The interpolation functions ([`from_waypoints_interpolating`](@ref copp::Path::from_waypoints_interpolating) and its alias [`from_waypoints`](@ref copp::Path::from_waypoints)) and the fitting function ([`from_waypoints_fitting`](@ref copp::Path::from_waypoints_fitting)) are provisional. Their names, signatures, configuration types and method selection interfaces may change in future versions.

## Parametric Equations and Automatic Differentiation

[`Path::from_parametric`](@ref copp::Path::from_parametric) accepts a callback for the coordinates as functions of `s`. The callback takes a `copp::Jet3` argument. Use arithmetic operators and COPP math functions for each coordinate expression.

```cpp
auto path = copp::Path::from_parametric(
    [](copp::Jet3 s) {
        return std::vector<copp::Jet3>{
            copp::sin(s),
            copp::cos(2.0 * s),
        };
    },
    0.0,
    1.0);

std::vector<double> samples{0.0, 0.5, 1.0};
auto out = path.evaluate_up_to_3rd(samples);
```

For tighter loops, avoid allocating a vector inside every callback invocation by
using the writer overload:

```cpp
auto path = copp::Path::from_parametric(
    2,
    0.0,
    1.0,
    [](copp::Jet3 s, copp::Span<copp::Jet3> q) {
        q[0] = copp::powi(s, 3);
        q[1] = copp::sin(s);
    });
```

Supported helpers include `sin`, `cos`, `exp`, `log`/`ln`, `sqrt`, and `powi`.

## Batch Evaluator Paths

If an external model supplies positions and derivatives, or analytic derivatives are available, evaluate multiple stations in one callback to reduce callback overhead. For `s[j]`, write @f$\boldsymbol{q}@f$, @f$\boldsymbol{q}'@f$ and @f$\boldsymbol{q}''@f$ into column `j` of `q`, `dq` and `ddq`, respectively.

The third-order evaluator must also write @f$\boldsymbol{q}'''@f$ into `dddq`. Jerk limits require this path derivative. The two callbacks below illustrate the second- and third-order interfaces.

<b>Second-order evaluator</b>

```cpp
auto path = copp::Path::from_evaluator_2nd(
    2,
    0.0,
    1.0,
    [](copp::Span<const double> s,
       copp::MatrixRef q,
       copp::MatrixRef dq,
       copp::MatrixRef ddq) {
        for (std::size_t j = 0; j < s.size(); ++j) {
            const double x = s[j];

            q(0, j) = x;
            dq(0, j) = 1.0;
            ddq(0, j) = 0.0;

            q(1, j) = x * x;
            dq(1, j) = 2.0 * x;
            ddq(1, j) = 2.0;
        }
    });
```

<b>Third-order evaluator</b>

```cpp
auto path = copp::Path::from_evaluator_3rd(
    1,
    0.0,
    1.0,
    [](copp::Span<const double> s,
       copp::MatrixRef q,
       copp::MatrixRef dq,
       copp::MatrixRef ddq,
       copp::MatrixRef dddq) {
        for (std::size_t j = 0; j < s.size(); ++j) {
            const double x = s[j];
            q(0, j) = x * x * x;
            dq(0, j) = 3.0 * x * x;
            ddq(0, j) = 6.0 * x;
            dddq(0, j) = 6.0;
        }
    });
```

The path owns the callback. Throw [`copp::Error`](@ref copp::Error) or another `std::exception` from the callback to report evaluation failure.

## Straight Legs

[`Path::from_line_segment`](@ref copp::Path::from_line_segment) constructs a straight line between two points with default parameter range @f$[0,1]@f$. [`Path::from_polyline_legs`](@ref copp::Path::from_polyline_legs) splits a polyline into separate straight segments parameterized by cumulative arc length. Leg @f$k@f$ spans @f$[s_k, s_{k+1}]@f$, with @f$s_0 = 0@f$.

Each leg has a constant first derivative and zero higher derivatives. The tangent changes at a corner or reversal. To preserve these points exactly, plan each leg separately from rest to rest.

```cpp
auto line = copp::Path::from_line_segment({0.0, 0.0}, {1.0, 0.5}); // s in [0, 1]

auto legs = copp::Path::from_polyline_legs({
    {0.0, 0.0},
    {3.0, 0.0},
    {3.0, 4.0},
});
// legs[0] covers s in [0, 3], legs[1] covers s in [3, 7].
```

# Batch Evaluation and Output Shapes

The vector `s` contains `N` query parameters. Position and derivative matrices use column-major storage with shape `(dim x N)`. Column `j` corresponds to `s[j]` and row `i` to coordinate `i`. The example reads the first coordinate and its first two derivatives at @f$s=0.5@f$.

```cpp
std::vector<double> samples{0.0, 0.5, 1.0};
auto out = path.evaluate_up_to_2nd(samples);

double q_axis0_at_mid = out.q(0, 1);
double dq_axis0_at_mid = out.dq.value()(0, 1);
double ddq_axis0_at_mid = out.ddq.value()(0, 1);
```

See @ref cpp_applications for complete planning programs.
