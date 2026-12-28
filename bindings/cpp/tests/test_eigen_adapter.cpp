// Test purpose: verify the optional Eigen adapter compiles and exposes the
// intended zero-copy MatrixView/Span/Map helpers when COPP_CPP_WITH_EIGEN=ON.
// When the option is OFF, this file intentionally avoids including Eigen so
// default lightweight builds do not require the Eigen headers.

#include "copp/core.hpp"

#ifndef COPP_CPP_WITH_EIGEN
#define COPP_CPP_WITH_EIGEN 0
#endif

#if COPP_CPP_WITH_EIGEN
#include "copp/eigen.hpp"

#include <Eigen/Core>
#include <iostream>
#include <type_traits>

namespace
{
    template <typename T, typename = void>
    struct CanCallMatrixView : std::false_type
    {
    };

    template <typename T>
    struct CanCallMatrixView<
        T,
        std::void_t<decltype(copp::eigen::matrix_view(std::declval<T>()))>> : std::true_type
    {
    };

    static_assert(CanCallMatrixView<copp::eigen::ColMajorMatrix &>::value,
                  "lvalue ColMajorMatrix must be accepted");
    static_assert(CanCallMatrixView<const copp::eigen::ColMajorMatrix &>::value,
                  "const lvalue ColMajorMatrix must be accepted");
    static_assert(CanCallMatrixView<copp::eigen::RowMajorMatrix &>::value,
                  "lvalue RowMajorMatrix must be accepted");
    static_assert(!CanCallMatrixView<copp::eigen::ColMajorMatrix &&>::value,
                  "rvalue ColMajorMatrix temporary must be deleted");
    static_assert(!CanCallMatrixView<copp::eigen::RowMajorMatrix &&>::value,
                  "rvalue RowMajorMatrix temporary must be deleted");
    static_assert(!CanCallMatrixView<Eigen::Matrix<double, 2, 3> &&>::value,
                  "rvalue fixed-size Eigen::Matrix temporary must be deleted");

    template <typename T, typename = void>
    struct CanCallSpan : std::false_type
    {
    };

    template <typename T>
    struct CanCallSpan<
        T,
        std::void_t<decltype(copp::eigen::span(std::declval<T>()))>> : std::true_type
    {
    };

    static_assert(CanCallSpan<const copp::eigen::Vector &>::value,
                  "const lvalue Eigen::VectorXd must be accepted by span");
    static_assert(CanCallSpan<const Eigen::Vector3d &>::value,
                  "const lvalue Eigen::Vector3d must be accepted by span");
    static_assert(CanCallSpan<const Eigen::RowVectorXd &>::value,
                  "const lvalue Eigen::RowVectorXd must be accepted by span");
    static_assert(!CanCallSpan<copp::eigen::Vector &&>::value,
                  "rvalue Eigen vector must not bind to copp::eigen::span");
    static_assert(!CanCallSpan<Eigen::Vector3d &&>::value,
                  "rvalue fixed-size Eigen vector must not bind to copp::eigen::span");
    static_assert(!CanCallSpan<Eigen::RowVectorXd &&>::value,
                  "rvalue row Eigen vector must not bind to copp::eigen::span");
} // namespace
#endif

int main()
{
#if COPP_CPP_WITH_EIGEN
    copp::eigen::ColMajorMatrix waypoints(2, 3);
    waypoints(0, 0) = 0.0;
    waypoints(1, 0) = 0.0;
    waypoints(0, 1) = 0.5;
    waypoints(1, 1) = 0.25;
    waypoints(0, 2) = 1.0;
    waypoints(1, 2) = 1.0;

    const auto view = copp::eigen::matrix_view(waypoints);
    if (view.rows() != 2 || view.cols() != 3 || view.leading_dim() != 2)
    {
        std::cerr << "unexpected column-major Eigen MatrixView shape\n";
        return 1;
    }

    copp::eigen::RowMajorMatrix row_major(2, 2);
    row_major(0, 0) = 1.0;
    row_major(0, 1) = 2.0;
    row_major(1, 0) = 3.0;
    row_major(1, 1) = 4.0;
    const auto row_view = copp::eigen::matrix_view(row_major);
    if (row_view.layout() != copp::MatrixLayout::RowMajor || row_view.leading_dim() != 2)
    {
        std::cerr << "unexpected row-major Eigen MatrixView metadata\n";
        return 1;
    }

    // Verify fixed-size matrices, contiguous sub-blocks, and Eigen::Ref work on Eigen 3.4 & 5.x.
    Eigen::Matrix<double, 2, 3> fixed_col;
    fixed_col << 0.0, 0.5, 1.0, 0.0, 0.25, 1.0;
    const auto fixed_view = copp::eigen::matrix_view(fixed_col);
    if (fixed_view.layout() != copp::MatrixLayout::ColumnMajor ||
        fixed_view.rows() != 2 || fixed_view.cols() != 3 || fixed_view.leading_dim() != 2)
    {
        std::cerr << "unexpected fixed-size Eigen MatrixView metadata\n";
        return 1;
    }

    const auto block_view = copp::eigen::matrix_view(waypoints.leftCols(2));
    if (block_view.layout() != copp::MatrixLayout::ColumnMajor ||
        block_view.rows() != 2 || block_view.cols() != 2 || block_view.leading_dim() != 2)
    {
        std::cerr << "unexpected block Eigen MatrixView metadata\n";
        return 1;
    }

    Eigen::Ref<const copp::eigen::RowMajorMatrix> row_ref(row_major);
    const auto row_ref_view = copp::eigen::matrix_view(row_ref);
    if (row_ref_view.layout() != copp::MatrixLayout::RowMajor || row_ref_view.leading_dim() != 2)
    {
        std::cerr << "unexpected Eigen::Ref row-major MatrixView metadata\n";
        return 1;
    }

    copp::eigen::Vector s(3);
    s(0) = 0.0;
    s(1) = 0.5;
    s(2) = 1.0;
    const auto span = copp::eigen::span(s);
    if (span.size() != 3 || span[2] != 1.0)
    {
        std::cerr << "unexpected Eigen vector span\n";
        return 1;
    }

    Eigen::Vector3d fixed_vec(0.0, 0.25, 1.0);
    const auto fixed_span = copp::eigen::span(fixed_vec);
    Eigen::RowVectorXd row_vec(3);
    row_vec << 0.0, 0.5, 1.0;
    const auto row_span = copp::eigen::span(row_vec);
    const auto head_span = copp::eigen::span(s.head(2));
    const auto col_span = copp::eigen::span(waypoints.col(1));
    Eigen::Map<const copp::eigen::Vector> map_vec(s.data(), s.size());
    const auto map_span = copp::eigen::span(map_vec);
    Eigen::Ref<const copp::eigen::Vector> ref_vec(s);
    const auto ref_span = copp::eigen::span(ref_vec);
    if (fixed_span.size() != 3 || row_span.size() != 3 || head_span.size() != 2 ||
        col_span.size() != 2 || map_span.size() != 3 || ref_span.size() != 3)
    {
        std::cerr << "unexpected generalized Eigen vector span metadata\n";
        return 1;
    }

    copp::Matrix matrix(2, 2);
    matrix(0, 0) = 1.0;
    matrix(1, 0) = 2.0;
    matrix(0, 1) = 3.0;
    matrix(1, 1) = 4.0;
    auto mapped = copp::eigen::map(matrix);
    mapped(0, 1) = 5.0;
    if (matrix(0, 1) != 5.0)
    {
        std::cerr << "Eigen map did not write back to copp::Matrix\n";
        return 1;
    }

    const auto copied = copp::eigen::copy(matrix);
    if (copied.rows() != 2 || copied.cols() != 2 || copied(0, 1) != 5.0)
    {
        std::cerr << "unexpected Eigen copy\n";
        return 1;
    }
#endif

    return 0;
}
