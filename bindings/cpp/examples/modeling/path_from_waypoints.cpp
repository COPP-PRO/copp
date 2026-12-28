// Tutorial example: construct a C++ `copp::Path` from waypoint-list notation.
//
// Each inner initializer list represents one waypoint and becomes one
// column of the `(dim x n_points)` waypoint matrix.

#include <exception>
#include <iostream>
#include <vector>

#include <copp/copp.hpp>

static int run()
{
    // Step 1: Build a two-dimensional quintic spline over the default range
    // `[0, 1]`. The three columns are q(0), q(0.5), and q(1).
    auto path = copp::Path::from_waypoints_interpolating({
        {0.0, 0.0},
        {0.5, 0.25},
        {1.0, 1.0},
    });

    // Step 2: Evaluate the path at the waypoint stations. `out.q`, `out.dq`,
    // and `out.ddq` are column-major matrices with shape `(dim, samples.size())`.
    std::vector<double> s{0.0, 0.5, 1.0};
    auto out = path.evaluate_up_to_2nd(s);

    // Step 3: Read matrix entries by `(row, column)`: row is the joint/path
    // dimension, column is the query sample index.
    std::cout << "dim = " << path.dim() << "\n";
    std::cout << "q(0, 1) = " << out.q(0, 1) << "\n";
    std::cout << "dq(0, 1) = " << out.dq.value()(0, 1) << "\n";
    std::cout << "ddq(0, 1) = " << out.ddq.value()(0, 1) << "\n";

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
