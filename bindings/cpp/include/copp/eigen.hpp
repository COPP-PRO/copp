#pragma once

#ifndef COPP_CPP_WITH_EIGEN
#define COPP_CPP_WITH_EIGEN 1
#endif

#if !COPP_CPP_WITH_EIGEN
#error "copp/eigen.hpp requires COPP_CPP_WITH_EIGEN=1"
#endif

#include <Eigen/Core>

#include "copp/core.hpp"

namespace copp::eigen
{

    /// Dynamic column-major Eigen matrix type matching `copp::Matrix` storage.
    using ColMajorMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
    /// Dynamic row-major Eigen matrix accepted by input adapters.
    using RowMajorMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    /// Dynamic Eigen vector accepted by `Span` adapters.
    using Vector = Eigen::Matrix<double, Eigen::Dynamic, 1>;

    namespace detail
    {
        template <typename Derived>
        using EnableIfDirectDoubleMatrix = typename std::enable_if<
            std::is_same<typename Derived::Scalar, double>::value &&
            ((Eigen::internal::traits<Derived>::Flags & Eigen::DirectAccessBit) != 0)>::type;

        template <typename Derived>
        using EnableIfDirectDoubleVector = typename std::enable_if<
            std::is_same<typename Derived::Scalar, double>::value &&
            Derived::IsVectorAtCompileTime &&
            ((Eigen::internal::traits<Derived>::Flags & Eigen::DirectAccessBit) != 0)>::type;
    } // namespace detail

    /// Borrow a column-major or row-major Eigen matrix as a COPP matrix view.
    ///
    /// Dispatches on `Derived::IsRowMajor` so both Eigen 3.4 and Eigen 5.x
    /// resolve unambiguous zero-copy views for column-major and row-major
    /// matrices, maps, refs, and contiguous blocks.
    ///
    /// @param matrix Direct-access `double` Eigen matrix whose inner stride must be one.
    /// @return Non-owning `MatrixView`; the Eigen object must outlive the COPP call.
    /// @throws copp::Error when the view is not contiguous along the inner dimension.
    ///
    /// @code
    /// Eigen::MatrixXd waypoints(2, 3);
    /// waypoints << 0.0, 0.5, 1.0,
    ///              0.0, 0.25, 1.0;
    /// auto path = copp::Path::from_waypoints_interpolating(copp::eigen::matrix_view(waypoints));
    /// @endcode
    template <typename Derived, typename = detail::EnableIfDirectDoubleMatrix<Derived>>
    inline MatrixView matrix_view(const Eigen::MatrixBase<Derived> &matrix)
    {
        const Derived &derived = matrix.derived();
        if (derived.rows() < 0 || derived.cols() < 0 || derived.outerStride() < 0)
        {
            throw Error(Status::invalid_input, "Eigen matrix dimensions and stride must be non-negative");
        }
        if (derived.innerStride() != 1)
        {
            throw Error(Status::invalid_input, "Eigen MatrixView requires innerStride == 1");
        }
        const std::size_t rows = static_cast<std::size_t>(derived.rows());
        const std::size_t cols = static_cast<std::size_t>(derived.cols());
        const std::size_t outer_stride = static_cast<std::size_t>(derived.outerStride());
        (void)copp::detail::checked_matrix_elements(rows, cols);
        if constexpr (static_cast<bool>(Derived::IsRowMajor))
        {
            if (rows != 0 && cols != 0 && outer_stride < cols)
            {
                throw Error(Status::invalid_input, "Eigen row-major MatrixView requires outerStride >= cols");
            }
            return MatrixView(
                derived.data(),
                rows,
                cols,
                MatrixLayout::RowMajor,
                outer_stride);
        }
        else
        {
            if (rows != 0 && cols != 0 && outer_stride < rows)
            {
                throw Error(Status::invalid_input, "Eigen column-major MatrixView requires outerStride >= rows");
            }
            return MatrixView::strided_column_major(
                derived.data(),
                rows,
                cols,
                outer_stride);
        }
    }

    template <int Rows, int Cols, int Options, int MaxRows, int MaxCols>
    MatrixView matrix_view(Eigen::Matrix<double, Rows, Cols, Options, MaxRows, MaxCols> &&) = delete;

    /// Borrow a contiguous Eigen vector as `Span<const double>`.
    template <typename Derived, typename = detail::EnableIfDirectDoubleVector<Derived>>
    inline Span<const double> span(const Eigen::MatrixBase<Derived> &vector)
    {
        const Derived &derived = vector.derived();
        if (derived.size() < 0)
        {
            throw Error(Status::invalid_input, "Eigen vector size must be non-negative");
        }
        if (derived.innerStride() != 1)
        {
            throw Error(Status::invalid_input, "Eigen vector Span requires innerStride == 1");
        }
        return Span<const double>(derived.data(), static_cast<std::size_t>(derived.size()));
    }

    template <int Rows, int Cols, int Options, int MaxRows, int MaxCols>
    Span<const double> span(Eigen::Matrix<double, Rows, Cols, Options, MaxRows, MaxCols> &&) = delete;

    /// Map a mutable COPP matrix into Eigen without copying.
    ///
    /// The returned `Eigen::Map` borrows `matrix`; do not use it after the
    /// matrix is destroyed or reallocated.
    inline Eigen::Map<ColMajorMatrix> map(Matrix &matrix)
    {
        return Eigen::Map<ColMajorMatrix>(
            matrix.data(),
            static_cast<Eigen::Index>(matrix.rows()),
            static_cast<Eigen::Index>(matrix.cols()));
    }

    /// Map a const COPP matrix into Eigen without copying.
    inline Eigen::Map<const ColMajorMatrix> map(const Matrix &matrix)
    {
        return Eigen::Map<const ColMajorMatrix>(
            matrix.data(),
            static_cast<Eigen::Index>(matrix.rows()),
            static_cast<Eigen::Index>(matrix.cols()));
    }

    /// Copy a COPP matrix into an owning Eigen column-major matrix.
    inline ColMajorMatrix copy(const Matrix &matrix)
    {
        return map(matrix);
    }

} // namespace copp::eigen
