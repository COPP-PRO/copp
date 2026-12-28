//! NumPy array validation helpers shared by Python bindings.
//!
//! These functions keep wrapper-level errors consistent before data reaches the
//! Rust COPP core, reporting input-format issues as standard Python exceptions.

use nalgebra::DMatrix;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyComplex};

/// Fallibly copy a floating-point slice into an owned vector.
pub(crate) fn try_copy_slice_f64(values: &[f64]) -> PyResult<Vec<f64>> {
    let mut out = Vec::new();
    out.try_reserve_exact(values.len()).map_err(|_| {
        PyMemoryError::new_err(format!(
            "failed to allocate {} float64 elements",
            values.len()
        ))
    })?;
    out.extend_from_slice(values);
    Ok(out)
}

/// Fallibly transpose a row-major buffer into a column-major dense matrix.
pub(crate) fn try_row_major_to_dmatrix(
    rows: usize,
    cols: usize,
    data: &[f64],
) -> PyResult<DMatrix<f64>> {
    let Some(expected_len) = rows.checked_mul(cols) else {
        return Err(PyValueError::new_err(
            "matrix dimension multiplication overflow",
        ));
    };
    if data.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "expected {expected_len} matrix elements for shape ({rows}, {cols}); got {}",
            data.len()
        )));
    }
    let mut col_major = Vec::new();
    col_major.try_reserve_exact(expected_len).map_err(|_| {
        PyMemoryError::new_err(format!(
            "failed to allocate matrix buffer with shape ({rows}, {cols})"
        ))
    })?;
    col_major.resize(expected_len, 0.0);
    for r in 0..rows {
        let row_offset = r * cols;
        for c in 0..cols {
            col_major[c * rows + r] = data[row_offset + c];
        }
    }
    Ok(DMatrix::from_vec(rows, cols, col_major))
}

/// Convert any Python array-like object into a real NumPy array without casting away complex parts.
pub(crate) fn as_real_ndarray<'py>(
    name: &str,
    value: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let py = value.py();
    let numpy = py.import("numpy").map_err(|error| {
        PyValueError::new_err(format!(
            "`{name}` requires NumPy for ArrayLike conversion: {error}"
        ))
    })?;
    let array = numpy.getattr("asarray")?.call1((value,))?;
    let dtype_kind = array.getattr("dtype")?.getattr("kind")?.extract::<String>()?;
    let mut is_complex =
        dtype_kind == "c" || numpy.getattr("iscomplexobj")?.call1((&array,))?.is_truthy()?;
    if !is_complex && dtype_kind == "O" {
        let py_complex = py.get_type::<PyComplex>().into_any();
        let np_complex = numpy.getattr("complexfloating")?;
        let numbers = py.import("numbers")?;
        let complex_abc = numbers.getattr("Complex")?;
        let real_abc = numbers.getattr("Real")?;
        let flat = array.getattr("flat")?;
        for item in flat.try_iter()? {
            let elem = item?;
            let elem_is_complex = elem.is_instance(&py_complex)?
                || elem.is_instance(&np_complex)?
                || elem.is_instance(&complex_abc)?;
            if elem_is_complex && !elem.is_instance(&real_abc)? {
                is_complex = true;
                break;
            }
        }
    }
    if is_complex {
        return Err(PyValueError::new_err(format!(
            "`{name}` must contain real numbers, not complex values"
        )));
    }
    let ndim = array.getattr("ndim")?.extract::<usize>()?;
    Ok((array, ndim))
}

/// Require a C-contiguous, aligned `float64` NumPy array from a pre-validated real array.
pub(crate) fn require_contiguous_aligned_float64<'py>(
    name: &str,
    array: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = array.py();
    let numpy = py.import("numpy").map_err(|error| {
        PyValueError::new_err(format!(
            "`{name}` requires NumPy for ArrayLike conversion: {error}"
        ))
    })?;
    let dtype = numpy.getattr("float64")?;
    numpy.getattr("require")?.call1((array, dtype, ("C", "A")))
}

/// Convert a validated real NumPy array of dimension 1 into an owned `float64` vector.
pub(crate) fn ndarray_to_vec_f64(
    name: &str,
    array: &Bound<'_, PyAny>,
    ndim: usize,
) -> PyResult<Vec<f64>> {
    if ndim != 1 {
        let message = if ndim == 0 {
            format!("`{name}` must be a one-dimensional float64 array, not a 0-D scalar")
        } else {
            format!("`{name}` must be convertible to a one-dimensional float64 array")
        };
        return Err(PyValueError::new_err(message));
    }
    let array_obj = require_contiguous_aligned_float64(name, array)?;
    let typed = array_obj
        .extract::<PyReadonlyArray1<'_, f64>>()
        .map_err(|_| {
            PyValueError::new_err(format!(
                "`{name}` must be convertible to a one-dimensional float64 array"
            ))
        })?;
    let values = typed.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "`{name}` must be convertible to a contiguous one-dimensional float64 array"
        ))
    })?;
    try_copy_slice_f64(values)
}

/// Convert a validated real NumPy array of dimension 2 into `(rows, cols, data)`.
pub(crate) fn ndarray_to_vec2_f64(
    name: &str,
    array: &Bound<'_, PyAny>,
    ndim: usize,
) -> PyResult<(usize, usize, Vec<f64>)> {
    if ndim != 2 {
        return Err(PyValueError::new_err(format!(
            "`{name}` must be convertible to a two-dimensional float64 array"
        )));
    }
    let array_obj = require_contiguous_aligned_float64(name, array)?;
    let typed = array_obj
        .extract::<PyReadonlyArray2<'_, f64>>()
        .map_err(|_| {
            PyValueError::new_err(format!(
                "`{name}` must be convertible to a two-dimensional float64 array"
            ))
        })?;
    let data = typed.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "`{name}` must be convertible to a C-contiguous two-dimensional float64 array"
        ))
    })?;
    let view = typed.as_array();
    if !view.is_standard_layout() {
        return Err(PyValueError::new_err(format!(
            "`{name}` must be convertible to a C-contiguous two-dimensional float64 array"
        )));
    }
    let (rows, cols) = view.dim();
    Ok((rows, cols, try_copy_slice_f64(data)?))
}

/// Convert any Python array-like object into a contiguous one-dimensional `float64` vector.
pub(crate) fn array_like_to_vec_f64(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let (array, ndim) = as_real_ndarray(name, value)?;
    ndarray_to_vec_f64(name, &array, ndim)
}

/// Convert any Python array-like object into row-major two-dimensional data `(rows, cols, data)`.
pub(crate) fn array_like_to_vec2_f64(
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize, Vec<f64>)> {
    let (array, ndim) = as_real_ndarray(name, value)?;
    ndarray_to_vec2_f64(name, &array, ndim)
}
