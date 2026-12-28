// Tutorial example: construct a path from a batch second-order evaluator.
//
// Use this form when derivatives come from an external model, table, or custom
// code rather than from `Jet3` automatic differentiation. The callback receives
// all query samples in one batch and fills column-major output buffers.

#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <vector>

#include <copp/copp.hpp>

static int run()
{
    constexpr std::size_t dim = 2;

    // Step 1: Declare the path range and a callback that fills q, dq, and ddq.
    // Output matrix shape is `(dim x s.size())`.
    auto path = copp::Path::from_evaluator_2nd(
        dim,
        0.0,
        1.0,
        [](copp::Span<const double> s,
           copp::MatrixRef q,
           copp::MatrixRef dq,
           copp::MatrixRef ddq) {
            for (std::size_t j = 0; j < s.size(); ++j)
            {
                const double x = s[j];
                q(0, j) = x;
                dq(0, j) = 1.0;
                ddq(0, j) = 0.0;

                q(1, j) = std::sin(x);
                dq(1, j) = std::cos(x);
                ddq(1, j) = -std::sin(x);
            }
        });

    // Step 2: Evaluate all samples in a single callback.
    std::vector<double> samples{0.0, 0.5, 1.0};
    auto out = path.evaluate_up_to_2nd(samples);

    // Step 3: Read the sine dimension at the middle sample.
    std::cout << "dim = " << path.dim() << "\n";
    std::cout << "q(1, 1) = " << out.q(1, 1) << "\n";
    std::cout << "dq(1, 1) = " << out.dq.value()(1, 1) << "\n";
    std::cout << "ddq(1, 1) = " << out.ddq.value()(1, 1) << "\n";

    return 0;
}

int main()
{
    // Never let an exception escape main(): on Windows an uncaught C++ exception
    // terminates the process silently (exit code 0xC0000409) with no output.
    try
    {
        return run();
    }
    catch (const copp::Error &err)
    {
        std::cerr << "Error: " << err.what() << "\n";
        return 1;
    }
    catch (const std::exception &err)
    {
        std::cerr << "Error: " << err.what() << "\n";
        return 1;
    }
}
