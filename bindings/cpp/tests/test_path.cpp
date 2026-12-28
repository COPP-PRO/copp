// Test purpose: cover all first-version C++ Path construction routes.
//
// The test checks waypoint splines, second-/third-order batch evaluators, and
// Jet3 parametric paths. It also verifies result matrix shapes and derivative
// availability (`evaluate_q`, `evaluate_up_to_2nd`, `evaluate_up_to_3rd`),
// and the exact straight legs of `from_line_segment` and `from_polyline_legs`.

#include <cmath>
#include <iostream>
#include <vector>

#include <copp/copp.hpp>

namespace
{
    bool near(double lhs, double rhs)
    {
        return std::abs(lhs - rhs) < 1.0e-10;
    }

    int fail(const char *message)
    {
        std::cerr << message << "\n";
        return 1;
    }
} // namespace

int main()
{
    auto path = copp::Path::from_waypoints({
        {0.0, 0.0},
        {0.5, 0.25},
        {1.0, 1.0},
    });
    if (path.dim() != 2)
    {
        return fail("unexpected path dimension");
    }
    const auto range = path.s_range();
    if (!near(range.first, 0.0) || !near(range.second, 1.0))
    {
        return fail("unexpected path range");
    }

    const std::vector<double> s{0.0, 0.5, 1.0};
    const auto out = path.evaluate_up_to_2nd(s);
    if (out.q.rows() != 2 || out.q.cols() != 3)
    {
        return fail("unexpected q shape");
    }
    if (!out.dq.has_value() || !out.ddq.has_value() || out.dddq.has_value())
    {
        return fail("unexpected derivative availability");
    }

    if (!near(out.q(0, 0), 0.0) || !near(out.q(1, 0), 0.0))
    {
        return fail("unexpected first waypoint");
    }
    if (!near(out.q(0, 1), 0.5) || !near(out.q(1, 1), 0.25))
    {
        return fail("unexpected middle waypoint");
    }
    if (!near(out.q(0, 2), 1.0) || !near(out.q(1, 2), 1.0))
    {
        return fail("unexpected final waypoint");
    }

    const auto q_only = path.evaluate_q(s);
    if (q_only.dq.has_value() || q_only.ddq.has_value() || q_only.dddq.has_value())
    {
        return fail("evaluate_q returned derivatives");
    }

    copp::SplineConfig boundary_config;
    boundary_config.order = 3;
    boundary_config.parametrization = copp::Parametrization::Uniform;
    boundary_config.start_state = copp::Matrix::from_columns({{2.0}});
    boundary_config.end_state = copp::Matrix::from_columns({{2.0}});
    auto boundary_path = copp::Path::from_waypoints({{0.0}, {1.0}}, boundary_config);
    const auto boundary_out = boundary_path.evaluate_up_to_2nd(std::vector<double>{0.0, 1.0});
    if (!near(boundary_out.dq.value()(0, 0), 2.0) || !near(boundary_out.dq.value()(0, 1), 2.0))
    {
        return fail("spline boundary derivative state was not applied");
    }

    auto evaluator_path = copp::Path::from_evaluator_2nd(
        2,
        0.0,
        1.0,
        [](copp::Span<const double> samples,
           copp::MatrixRef q,
           copp::MatrixRef dq,
           copp::MatrixRef ddq)
        {
            for (std::size_t j = 0; j < samples.size(); ++j)
            {
                const double x = samples[j];
                q(0, j) = x;
                dq(0, j) = 1.0;
                ddq(0, j) = 0.0;

                q(1, j) = x * x;
                dq(1, j) = 2.0 * x;
                ddq(1, j) = 2.0;
            }
        });

    const auto eval_out = evaluator_path.evaluate_up_to_2nd(s);
    if (!near(eval_out.q(0, 2), 1.0) || !near(eval_out.q(1, 2), 1.0))
    {
        return fail("unexpected evaluator q");
    }
    if (!near(eval_out.dq.value()(0, 2), 1.0) || !near(eval_out.dq.value()(1, 2), 2.0))
    {
        return fail("unexpected evaluator dq");
    }
    if (!near(eval_out.ddq.value()(0, 2), 0.0) || !near(eval_out.ddq.value()(1, 2), 2.0))
    {
        return fail("unexpected evaluator ddq");
    }

    auto evaluator3_path = copp::Path::from_evaluator_3rd(
        2,
        0.0,
        1.0,
        [](copp::Span<const double> samples,
           copp::MatrixRef q,
           copp::MatrixRef dq,
           copp::MatrixRef ddq,
           copp::MatrixRef dddq)
        {
            for (std::size_t j = 0; j < samples.size(); ++j)
            {
                const double x = samples[j];
                q(0, j) = x * x * x;
                dq(0, j) = 3.0 * x * x;
                ddq(0, j) = 6.0 * x;
                dddq(0, j) = 6.0;

                q(1, j) = x * x + 1.0;
                dq(1, j) = 2.0 * x;
                ddq(1, j) = 2.0;
                dddq(1, j) = 0.0;
            }
        });

    const auto eval3_out = evaluator3_path.evaluate_up_to_3rd(s);
    if (!eval3_out.dq.has_value() || !eval3_out.ddq.has_value() || !eval3_out.dddq.has_value())
    {
        return fail("third-order evaluator did not return all derivatives");
    }
    if (!near(eval3_out.q(0, 2), 1.0) || !near(eval3_out.q(1, 2), 2.0))
    {
        return fail("unexpected third-order evaluator q");
    }
    if (!near(eval3_out.dddq.value()(0, 2), 6.0) || !near(eval3_out.dddq.value()(1, 2), 0.0))
    {
        return fail("unexpected third-order evaluator dddq");
    }

    auto parametric_path = copp::Path::from_parametric(
        [](copp::Jet3 x)
        {
            return std::vector<copp::Jet3>{
                copp::powi(x, 3) + x,
                copp::sin(x),
            };
        },
        0.0,
        1.0);

    const auto parametric_out = parametric_path.evaluate_up_to_3rd(s);
    if (!near(parametric_out.q(0, 2), 2.0) || !near(parametric_out.dq.value()(0, 2), 4.0) ||
        !near(parametric_out.ddq.value()(0, 2), 6.0) || !near(parametric_out.dddq.value()(0, 2), 6.0))
    {
        return fail("unexpected vector parametric polynomial derivatives");
    }
    if (!near(parametric_out.q(1, 2), std::sin(1.0)) ||
        !near(parametric_out.dq.value()(1, 2), std::cos(1.0)) ||
        !near(parametric_out.ddq.value()(1, 2), -std::sin(1.0)) ||
        !near(parametric_out.dddq.value()(1, 2), -std::cos(1.0)))
    {
        return fail("unexpected vector parametric trigonometric derivatives");
    }

    auto writer_parametric_path = copp::Path::from_parametric(
        1,
        0.0,
        1.0,
        [](copp::Jet3 x, copp::Span<copp::Jet3> q)
        {
            q[0] = x * x + 1.0;
        });

    const auto writer_out = writer_parametric_path.evaluate_up_to_2nd(s);
    if (!near(writer_out.q(0, 2), 2.0) || !near(writer_out.dq.value()(0, 2), 2.0) ||
        !near(writer_out.ddq.value()(0, 2), 2.0))
    {
        return fail("unexpected writer parametric derivatives");
    }

    // Reentrant callback evaluation on the same thread must fail cleanly
    // with `copp::Error` instead of deadlocking on `CppPathEvaluator*::mutex_`.
    copp::Path *reentrant_path_ptr = nullptr;
    bool saw_inner_reentrant_error = false;
    auto reentrant_path = copp::Path::from_evaluator_2nd(
        1,
        0.0,
        1.0,
        [&](copp::Span<const double> samples,
            copp::MatrixRef q,
            copp::MatrixRef dq,
            copp::MatrixRef ddq)
        {
            if (reentrant_path_ptr != nullptr)
            {
                try
                {
                    (void)reentrant_path_ptr->evaluate_up_to_2nd(samples);
                }
                catch (const copp::Error &)
                {
                    saw_inner_reentrant_error = true;
                }
            }
            for (std::size_t j = 0; j < samples.size(); ++j)
            {
                q(0, j) = samples[j];
                dq(0, j) = 1.0;
                ddq(0, j) = 0.0;
            }
        });
    reentrant_path_ptr = &reentrant_path;
    (void)reentrant_path.evaluate_up_to_2nd(s);
    if (!saw_inner_reentrant_error)
    {
        return fail("expected reentrant Path::evaluate_up_to_2nd to throw copp::Error");
    }

    copp::Path *reentrant_path3_ptr = nullptr;
    auto reentrant_path3 = copp::Path::from_evaluator_3rd(
        1,
        0.0,
        1.0,
        [&](copp::Span<const double> samples,
            copp::MatrixRef q,
            copp::MatrixRef dq,
            copp::MatrixRef ddq,
            copp::MatrixRef dddq)
        {
            if (reentrant_path3_ptr != nullptr)
            {
                (void)reentrant_path3_ptr->evaluate_up_to_3rd(samples);
            }
            for (std::size_t j = 0; j < samples.size(); ++j)
            {
                q(0, j) = samples[j];
                dq(0, j) = 1.0;
                ddq(0, j) = 0.0;
                dddq(0, j) = 0.0;
            }
        });
    reentrant_path3_ptr = &reentrant_path3;
    bool outer_threw = false;
    try
    {
        (void)reentrant_path3.evaluate_up_to_3rd(s);
    }
    catch (const copp::Error &)
    {
        outer_threw = true;
    }
    if (!outer_threw)
    {
        return fail("expected uncaught reentrant 3rd-order path callback to propagate copp::Error");
    }

    // Non-std::exception throws in C++ callbacks must be caught and translated to copp::Error
    // instead of terminating the host process across the cxx bridge.
    {
        auto throwing2 = copp::Path::from_evaluator_2nd(
            1,
            0.0,
            1.0,
            [](copp::Span<const double>, copp::MatrixRef, copp::MatrixRef, copp::MatrixRef)
            {
                throw 42;
            });
        bool caught2 = false;
        try
        {
            (void)throwing2.evaluate_up_to_2nd(s);
        }
        catch (const copp::Error &err)
        {
            caught2 = std::string(err.what()).find("non-std::exception") != std::string::npos;
        }
        if (!caught2)
        {
            return fail("expected non-std::exception in 2nd-order callback to throw copp::Error");
        }

        auto throwing3 = copp::Path::from_evaluator_3rd(
            1,
            0.0,
            1.0,
            [](copp::Span<const double>,
               copp::MatrixRef,
               copp::MatrixRef,
               copp::MatrixRef,
               copp::MatrixRef)
            {
                throw 42;
            });
        bool caught3_2nd = false;
        try
        {
            (void)throwing3.evaluate_up_to_2nd(s);
        }
        catch (const copp::Error &err)
        {
            caught3_2nd = std::string(err.what()).find("non-std::exception") != std::string::npos;
        }
        bool caught3_3rd = false;
        try
        {
            (void)throwing3.evaluate_up_to_3rd(s);
        }
        catch (const copp::Error &err)
        {
            caught3_3rd = std::string(err.what()).find("non-std::exception") != std::string::npos;
        }
        if (!caught3_2nd || !caught3_3rd)
        {
            return fail("expected non-std::exception in 3rd-order callback to throw copp::Error");
        }

        bool caught_probe = false;
        try
        {
            (void)copp::Path::from_parametric(
                [](copp::Jet3) -> std::vector<copp::Jet3>
                {
                    throw 42;
                },
                0.0,
                1.0);
        }
        catch (const copp::Error &err)
        {
            caught_probe = std::string(err.what()).find("non-std::exception") != std::string::npos;
        }
        if (!caught_probe)
        {
            return fail("expected non-std::exception in from_parametric probe to throw copp::Error");
        }
    }

    // Large finite s ranges must not overflow the midpoint probe in Path::from_parametric.
    {
        double probed_s = 0.0;
        auto large_range = copp::Path::from_parametric(
            [&probed_s](copp::Jet3 x)
            {
                probed_s = x.v;
                return std::vector<copp::Jet3>{copp::Jet3::constant(1.0)};
            },
            1.0e308,
            1.5e308);
        if (!std::isfinite(probed_s) || probed_s < 1.0e308 || probed_s > 1.5e308)
        {
            return fail("Path::from_parametric midpoint probe overflowed on large finite s range");
        }
        if (large_range.dim() != 1)
        {
            return fail("unexpected dim for large-range parametric path");
        }
    }

    // Path evaluator callbacks that leave outputs unwritten (NaN prefill) or write NaN must throw copp::Error.
    {
        auto unwritten_2nd = copp::Path::from_evaluator_2nd(
            1,
            0.0,
            1.0,
            [](copp::Span<const double>, copp::MatrixRef, copp::MatrixRef, copp::MatrixRef) {});
        bool threw_nan = false;
        try
        {
            (void)unwritten_2nd.evaluate_up_to_2nd(s);
        }
        catch (const copp::Error &)
        {
            threw_nan = true;
        }
        if (!threw_nan)
        {
            return fail("expected unwritten/NaN 2nd-order path callback outputs to throw copp::Error");
        }

        auto unwritten_writer = copp::Path::from_parametric(
            2,
            0.0,
            1.0,
            [](copp::Jet3 param, copp::Span<copp::Jet3> out) {
                out[0] = param;
                // Intentionally leave out[1] unwritten to verify NaN prefill.
            });
        bool threw_writer_nan = false;
        try
        {
            (void)unwritten_writer.evaluate_up_to_3rd(s);
        }
        catch (const copp::Error &)
        {
            threw_writer_nan = true;
        }
        if (!threw_writer_nan)
        {
            return fail("expected unwritten PathParametricWriter axis to throw copp::Error");
        }
    }

    // Exact straight legs.
    {
        const std::vector<double> start{1.0, -1.0};
        const std::vector<double> end{3.0, 0.0};
        auto line = copp::Path::from_line_segment(start, end, 0.0, 2.0);
        const auto line_range = line.s_range();
        if (line.dim() != 2 || !near(line_range.first, 0.0) || !near(line_range.second, 2.0))
        {
            return fail("unexpected line segment shape");
        }
        // q(s) = start + s * (end - start) / 2 on [0, 2].
        const auto line_out = line.evaluate_up_to_3rd(std::vector<double>{0.0, 1.0, 2.0});
        if (!near(line_out.q(0, 1), 2.0) || !near(line_out.q(1, 1), -0.5) || !near(line_out.q(0, 2), 3.0) ||
            !near(line_out.dq.value()(0, 0), 1.0) || !near(line_out.dq.value()(1, 2), 0.5) ||
            !near(line_out.ddq.value()(0, 1), 0.0) || !near(line_out.dddq.value()(1, 1), 0.0))
        {
            return fail("unexpected line segment derivatives");
        }

        // List notation, the default range [0, 1], and both range policies.
        auto listed = copp::Path::from_line_segment({0.0}, {2.0});
        auto clamped = copp::Path::from_line_segment({0.0}, {2.0}, 0.0, 1.0, copp::OutOfRangeMode::Clamp);
        const std::vector<double> beyond{1.5};
        if (!near(listed.evaluate_q(std::vector<double>{0.25}).q(0, 0), 0.5) ||
            listed.evaluate_q(beyond, copp::no_throw).has_value() || !near(clamped.evaluate_q(beyond).q(0, 0), 2.0))
        {
            return fail("unexpected line segment range handling");
        }

        // Equal points, different lengths, no coordinates, and a bad range.
        if (copp::Path::from_line_segment(start, start, copp::no_throw).has_value() ||
            copp::Path::from_line_segment({0.0, 1.0}, {1.0}, copp::no_throw).has_value() ||
            copp::Path::from_line_segment(std::vector<double>{}, std::vector<double>{}, copp::no_throw).has_value() ||
            copp::Path::from_line_segment({0.0}, {1.0}, 1.0, 1.0, copp::OutOfRangeMode::Error, copp::no_throw)
                .has_value() ||
            copp::Path::from_line_segment({std::nan("")}, {1.0}, copp::no_throw).has_value())
        {
            return fail("invalid line segment accepted");
        }

        // One path per leg of the polyline (0, 0) -> (3, 0) -> (3, 4) -> (0, 0),
        // on the arc-length intervals [0, 3], [3, 7], and [7, 12].
        const auto corners = copp::Matrix::from_columns({{0.0, 0.0}, {3.0, 0.0}, {3.0, 4.0}, {0.0, 0.0}});
        const auto legs = copp::Path::from_polyline_legs(corners.view());
        const double bounds[] = {0.0, 3.0, 7.0, 12.0};
        if (legs.size() != 3)
        {
            return fail("unexpected number of polyline legs");
        }
        for (std::size_t k = 0; k < legs.size(); ++k)
        {
            const auto leg_range = legs[k].s_range();
            if (legs[k].dim() != 2 || !near(leg_range.first, bounds[k]) || !near(leg_range.second, bounds[k + 1]))
            {
                return fail("unexpected polyline leg range");
            }
        }
        const auto last = legs[2].evaluate_up_to_2nd(std::vector<double>{7.0, 9.5, 12.0});
        if (!near(last.q(0, 0), 3.0) || !near(last.q(1, 0), 4.0) || !near(last.q(0, 2), 0.0) ||
            !near(last.q(1, 2), 0.0) || !near(last.dq.value()(0, 1), -0.6) || !near(last.dq.value()(1, 1), -0.8) ||
            !near(last.ddq.value()(0, 1), 0.0))
        {
            return fail("unexpected polyline leg values");
        }

        // Row-major input and list notation give the same legs.
        const std::vector<double> row_data{0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 4.0, 0.0};
        const auto row_legs = copp::Path::from_polyline_legs(copp::MatrixView::row_major(row_data.data(), 2, 4));
        const auto listed_legs = copp::Path::from_polyline_legs({{0.0, 0.0}, {3.0, 0.0}, {3.0, 4.0}, {0.0, 0.0}});
        if (row_legs.size() != 3 || listed_legs.size() != 3 || !near(row_legs[1].s_range().second, 7.0) ||
            !near(listed_legs[2].s_range().second, 12.0))
        {
            return fail("unexpected polyline legs from other inputs");
        }

        // Repeated waypoints, a single waypoint, and values that are not finite.
        const double not_finite[] = {0.0, 0.0, 1.0, std::nan("")};
        if (copp::Path::from_polyline_legs({{0.0, 0.0}, {0.0, 0.0}}, copp::no_throw).has_value() ||
            copp::Path::from_polyline_legs({{0.0, 0.0}}, copp::no_throw).has_value() ||
            copp::Path::from_polyline_legs(copp::MatrixView::column_major(not_finite, 2, 2), copp::no_throw)
                .has_value())
        {
            return fail("invalid polyline accepted");
        }
    }

    return 0;
}
