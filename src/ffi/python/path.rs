//! Python object wrappers for path construction and path evaluation.
//!
//! The Rust path API uses [`DMatrix`] in `(dim, n_samples)` layout. This module
//! exposes a Python-friendly facade with explicit `MatrixLayout` conversion,
//! `SplineConfig` ownership, and `PathDerivatives` result objects.

#![allow(clippy::clone_on_copy)]

use crate::diag::PathError;
use crate::ffi::python::array::{
    array_like_to_vec_f64, array_like_to_vec2_f64, as_real_ndarray, ndarray_to_vec_f64,
    require_contiguous_aligned_float64, try_row_major_to_dmatrix,
};
use crate::ffi::python::error::to_py_err;
use crate::ffi::python::robot::{callback_scope, record_callback_failure};
use crate::path::{
    OutOfRangeMode as RustOutOfRangeMode, Parametrization as RustParametrization, Path as RustPath,
    PathEvaluator2nd, PathEvaluator3rd, SmoothingConfig as RustSmoothingConfig,
    SmoothingReport as RustSmoothingReport, SmoothingTolerance as RustSmoothingTolerance,
    SplineConfig as RustSplineConfig,
};
use nalgebra::DMatrix;
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::Borrowed;
use pyo3::exceptions::{
    PyAttributeError, PyBaseException, PyKeyboardInterrupt, PyMemoryError, PyRuntimeError,
    PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyFloat, PyTuple, PyTupleMethods};
use pyo3::{PyTraverseError, PyVisit};
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, Ordering},
};
use std::thread::ThreadId;

// The docstring of the Python module `copp_py.path`, which takes it from
// `_native._doc_path`.
/// Path construction and evaluation namespace.
#[pymodule(submodule, name = "_doc_path")]
mod path_doc {}

/// Register path-related classes on the native [`PyModule`].
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOutOfRangeMode>()?;
    m.add_class::<PyParametrization>()?;
    m.add_class::<PyMatrixLayout>()?;
    m.add_class::<PySplineConfig>()?;
    m.add_class::<PySmoothingConfig>()?;
    m.add_class::<PySmoothingReport>()?;
    m.add_class::<PyPathDerivatives>()?;
    m.add_class::<PyPath>()?;
    m.add_wrapped(pyo3::wrap_pymodule!(path_doc))?;
    Ok(())
}

/// Behavior when evaluating a path parameter outside ``[s_min, s_max]``.
#[pyclass(
    name = "OutOfRangeMode",
    module = "copp_py._native",
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PyOutOfRangeMode {
    /// Reject out-of-range path parameters with ``PathError``.
    Error,
    /// Clamp out-of-range path parameters into the configured path range.
    Clamp,
}

impl PyOutOfRangeMode {
    /// Return the Python-facing enum representation string.
    fn repr_name(self) -> &'static str {
        match self {
            Self::Error => "OutOfRangeMode.ERROR",
            Self::Clamp => "OutOfRangeMode.CLAMP",
        }
    }

    /// Convert the Python wrapper enum into the core enum.
    fn to_rust(self) -> RustOutOfRangeMode {
        match self {
            Self::Error => RustOutOfRangeMode::Error,
            Self::Clamp => RustOutOfRangeMode::Clamp,
        }
    }
}

/// Waypoint parameter assignment policy for spline construction.
#[pyclass(
    name = "Parametrization",
    module = "copp_py._native",
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PyParametrization {
    /// Uniformly distribute waypoints over the configured path range.
    Uniform,
}

impl PyParametrization {
    /// Return the Python-facing enum representation string.
    fn repr_name(self) -> &'static str {
        match self {
            Self::Uniform => "Parametrization.UNIFORM",
        }
    }

    /// Convert the Python wrapper enum into the core enum.
    fn to_rust(self) -> RustParametrization {
        match self {
            Self::Uniform => RustParametrization::Uniform,
        }
    }
}

/// Matrix layout contract used by Python path inputs and outputs.
#[pyclass(
    name = "MatrixLayout",
    module = "copp_py._native",
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PyMatrixLayout {
    /// Python-style layout: rows are samples/waypoints, columns are dimensions.
    SampleMajor,
    /// Dimension-major layout: rows are dimensions, columns are samples/waypoints.
    DimMajor,
}

/// Internal parser for `OutOfRangeMode | str | None` Python arguments.
#[derive(Clone, Copy)]
struct OutOfRangeArg(
    /// Parsed out-of-range mode used by [`pyo3`] method arguments.
    PyOutOfRangeMode,
);

impl FromPyObject<'_, '_> for OutOfRangeArg {
    /// [`PyErr`] returned when parsing fails.
    type Error = PyErr;

    /// Parse enum values, accepted strings, or `None` into an out-of-range mode.
    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        if obj.is_none() {
            return Ok(Self(PyOutOfRangeMode::Error));
        }

        if let Ok(mode) = obj.extract::<PyOutOfRangeMode>() {
            return Ok(Self(mode));
        }

        if let Ok(text) = obj.extract::<&str>() {
            return match normalize_token(text).as_str() {
                "error" => Ok(Self(PyOutOfRangeMode::Error)),
                "clamp" => Ok(Self(PyOutOfRangeMode::Clamp)),
                _ => Err(PyValueError::new_err(
                    "`out_of_range` must be OutOfRangeMode.ERROR, OutOfRangeMode.CLAMP, \"error\", or \"clamp\"",
                )),
            };
        }

        Err(PyValueError::new_err(
            "`out_of_range` must be an OutOfRangeMode value or a string",
        ))
    }
}

/// Internal parser for `Parametrization | str | None` Python arguments.
#[derive(Clone, Copy)]
struct ParametrizationArg(
    /// Parsed waypoint parametrization used by [`pyo3`] method arguments.
    PyParametrization,
);

impl FromPyObject<'_, '_> for ParametrizationArg {
    /// [`PyErr`] returned when parsing fails.
    type Error = PyErr;

    /// Parse enum values, accepted strings, or `None` into a parametrization.
    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        if obj.is_none() {
            return Ok(Self(PyParametrization::Uniform));
        }

        if let Ok(parametrization) = obj.extract::<PyParametrization>() {
            return Ok(Self(parametrization));
        }

        if let Ok(text) = obj.extract::<&str>() {
            return match normalize_token(text).as_str() {
                "uniform" => Ok(Self(PyParametrization::Uniform)),
                _ => Err(PyValueError::new_err(
                    "`parametrization` must be Parametrization.UNIFORM or \"uniform\"",
                )),
            };
        }

        Err(PyValueError::new_err(
            "`parametrization` must be a Parametrization value or a string",
        ))
    }
}

/// Internal parser for `MatrixLayout | str | None` Python arguments.
#[derive(Clone, Copy)]
pub(crate) struct MatrixLayoutArg(
    /// Parsed matrix layout used by [`pyo3`] method arguments.
    pub(crate) PyMatrixLayout,
);

impl FromPyObject<'_, '_> for MatrixLayoutArg {
    /// [`PyErr`] returned when parsing fails.
    type Error = PyErr;

    /// Parse enum values, accepted strings, or `None` into a matrix layout.
    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        if obj.is_none() {
            return Ok(Self(PyMatrixLayout::SampleMajor));
        }

        if let Ok(layout) = obj.extract::<PyMatrixLayout>() {
            return Ok(Self(layout));
        }

        if let Ok(text) = obj.extract::<&str>() {
            return match normalize_token(text).as_str() {
                "sample_major" | "samplemajor" => Ok(Self(PyMatrixLayout::SampleMajor)),
                "dim_major" | "dimmajor" => Ok(Self(PyMatrixLayout::DimMajor)),
                _ => Err(PyValueError::new_err(
                    "`layout` must be MatrixLayout.SAMPLE_MAJOR, MatrixLayout.DIM_MAJOR, \"sample_major\", or \"dim_major\"",
                )),
            };
        }

        Err(PyValueError::new_err(
            "`layout` must be a MatrixLayout value or a string",
        ))
    }
}

/// Waypoint spline configuration for ``Path.from_waypoints``.
///
/// The defaults build a quintic spline over ``s`` in ``[0, 1]`` with uniform
/// waypoint spacing, zero endpoint derivatives, and errors for queries
/// outside the range.
///
/// Parameters
/// ----------
/// order : int, default=5
///     Odd spline order, at least 3. Common values are 3, 5, and 7.
/// s_min : float, default=0.0
///     Lower endpoint of the path parameter range.
/// s_max : float, default=1.0
///     Upper endpoint of the path parameter range. Must be greater than
///     ``s_min`` when building a path.
/// out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
///     Behavior when evaluating outside ``[s_min, s_max]``. Strings
///     ``"error"`` and ``"clamp"`` are accepted for convenience.
/// parametrization : Parametrization | str, default=Parametrization.UNIFORM
///     Waypoint parameter assignment policy. Only uniform spacing is
///     currently supported.
/// start_state, end_state : ArrayLike | None
///     Optional boundary derivative matrices convertible to float64 with shape
///     ``(dim, (order - 1) // 2)``, scaled as described in
///     ``SplineConfig.start_state``. ``None`` means zero endpoint
///     derivatives.
///
/// Raises
/// ------
/// ValueError
///     If an option or the format of a boundary-state array is invalid.
///     Checks that need the waypoints run when the path is built.
#[pyclass(name = "SplineConfig", module = "copp_py._native")]
pub(crate) struct PySplineConfig {
    /// Odd spline order, at least 3 when passed to the Rust core.
    order: usize,
    /// Waypoint parameter assignment policy.
    parametrization: PyParametrization,
    /// Lower endpoint of the path parameter range.
    s_min: f64,
    /// Upper endpoint of the path parameter range.
    s_max: f64,
    /// Runtime behavior for path evaluation outside `[s_min, s_max]`.
    out_of_range: PyOutOfRangeMode,
    /// Optional endpoint derivative [`DMatrix`] at `s_min`, shape `(dim, m)`.
    start_state: Option<DMatrix<f64>>,
    /// Optional endpoint derivative [`DMatrix`] at `s_max`, shape `(dim, m)`.
    end_state: Option<DMatrix<f64>>,
}

#[pymethods]
impl PySplineConfig {
    /// Create the configuration from keyword arguments.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(
        signature = (*, order = 5, s_min = 0.0, s_max = 1.0, out_of_range = OutOfRangeArg(PyOutOfRangeMode::Error), parametrization = ParametrizationArg(PyParametrization::Uniform), start_state = None, end_state = None),
        text_signature = "(*, order=5, s_min=0.0, s_max=1.0, out_of_range='error', parametrization='uniform', start_state=None, end_state=None)"
    )]
    fn new<'py>(
        order: usize,
        s_min: f64,
        s_max: f64,
        out_of_range: OutOfRangeArg,
        parametrization: ParametrizationArg,
        start_state: Option<&Bound<'py, PyAny>>,
        end_state: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            order,
            parametrization: parametrization.0,
            s_min,
            s_max,
            out_of_range: out_of_range.0,
            start_state: optional_boundary_matrix("start_state", start_state)?,
            end_state: optional_boundary_matrix("end_state", end_state)?,
        })
    }

    /// Return the spline order stored in this Python config object.
    #[getter]
    fn order(&self) -> usize {
        self.order
    }

    /// Set the spline order without validating core-level spline constraints.
    ///
    /// Oddness and minimum order are validated when a ``Path`` is constructed,
    /// keeping setter behavior lightweight and Pythonic.
    #[setter]
    fn set_order(&mut self, order: usize) {
        self.order = order;
    }

    /// Return the lower endpoint of the path parameter range.
    #[getter]
    fn s_min(&self) -> f64 {
        self.s_min
    }

    /// Set the lower endpoint of the path parameter range.
    #[setter]
    fn set_s_min(&mut self, s_min: f64) {
        self.s_min = s_min;
    }

    /// Return the upper endpoint of the path parameter range.
    #[getter]
    fn s_max(&self) -> f64 {
        self.s_max
    }

    /// Set the upper endpoint of the path parameter range.
    #[setter]
    fn set_s_max(&mut self, s_max: f64) {
        self.s_max = s_max;
    }

    /// Return the out-of-range evaluation policy.
    #[getter]
    fn out_of_range(&self) -> PyOutOfRangeMode {
        self.out_of_range
    }

    /// Set the out-of-range evaluation policy from an enum value or string.
    #[setter]
    fn set_out_of_range(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.out_of_range = parse_out_of_range(value)?;
        Ok(())
    }

    /// Return the waypoint parametrization policy.
    #[getter]
    fn parametrization(&self) -> PyParametrization {
        self.parametrization
    }

    /// Set the waypoint parametrization policy from an enum value or string.
    #[setter]
    fn set_parametrization(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.parametrization = parse_parametrization(value)?;
        Ok(())
    }

    /// Return a copy of the start boundary derivative matrix, if present.
    ///
    /// The shape is ``(dim, (order - 1) // 2)``. Column ``r - 1`` stores the
    /// ``r``-th derivative with respect to ``s`` at ``s_min``, multiplied by
    /// ``h^r / r!``, where ``h = (s_max - s_min) / (n_points - 1)`` is the
    /// parameter step between adjacent waypoints. For ``order=5`` the columns
    /// are ``h * dq/ds`` and ``h^2 / 2 * d2q/ds2``.
    #[getter]
    fn start_state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        optional_boundary_matrix_to_pyarray2(py, self.start_state.as_ref())
    }

    /// Set or clear the start boundary derivative matrix.
    #[setter]
    fn set_start_state(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.start_state = parse_optional_boundary_value("start_state", value)?;
        Ok(())
    }

    /// Return a copy of the end boundary derivative matrix, if present.
    ///
    /// It holds the derivatives at ``s_max``, with the same shape and scaling
    /// as ``start_state``.
    #[getter]
    fn end_state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        optional_boundary_matrix_to_pyarray2(py, self.end_state.as_ref())
    }

    /// Set or clear the end boundary derivative matrix.
    #[setter]
    fn set_end_state(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.end_state = parse_optional_boundary_value("end_state", value)?;
        Ok(())
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "SplineConfig(order={}, s_min={}, s_max={}, out_of_range={}, parametrization={})",
            self.order,
            self.s_min,
            self.s_max,
            self.out_of_range.repr_name(),
            self.parametrization.repr_name()
        )
    }
}

impl PySplineConfig {
    /// Convert the owned Python configuration into the core spline config.
    fn to_rust(&self) -> RustSplineConfig {
        RustSplineConfig {
            order: self.order,
            parametrization: self.parametrization.to_rust(),
            s_min: self.s_min,
            s_max: self.s_max,
            out_of_range_mode: self.out_of_range.to_rust(),
            start_state: self.start_state.clone(),
            end_state: self.end_state.clone(),
        }
    }
}

/// Internal parser for `float | ArrayLike` smoothing tolerances.
struct SmoothingToleranceArg(
    /// Parsed uniform or per-axis tolerance.
    RustSmoothingTolerance,
);

impl FromPyObject<'_, '_> for SmoothingToleranceArg {
    /// [`PyErr`] returned when parsing fails.
    type Error = PyErr;

    /// Parse a scalar into a uniform tolerance or a vector into per-axis tolerances.
    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        parse_smoothing_tolerance(&obj).map(Self)
    }
}

/// Tolerance-bounded waypoint fitting configuration for ``Path.from_waypoints_fitting``.
///
/// This API is unstable: names, signatures, and configuration types may
/// change as more waypoint algorithms are added.
///
/// Parameters
/// ----------
/// tolerance : float | ArrayLike, default=0.001
///     Maximum absolute deviation of each selected axis from the
///     piecewise-linear reference polyline through the waypoints, in that
///     axis's input units. A scalar applies to every selected axis. A
///     one-dimensional array gives one finite, positive value per selected
///     axis and follows the order of ``axes`` (natural dimension order
///     when ``axes`` is ``None``).
/// axes : list[int] | None, default=None
///     Distinct 0-based path dimensions allowed to deviate from the
///     waypoints. ``None`` selects every dimension. The other dimensions
///     pass through every waypoint.
/// parameters : ArrayLike | None, default=None
///     Finite, strictly increasing path parameter for each waypoint. The
///     first and last values become the path range. ``None`` assigns
///     waypoints uniformly on ``[0, 1]``.
/// max_refinements : int, default=20
///     Maximum number of adaptive knot-refinement passes.
/// max_segments : int, default=20000
///     Maximum number of polynomial spans used by the selected axes.
/// out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
///     Behavior when evaluating outside the path range. Strings
///     ``"error"`` and ``"clamp"`` are accepted for convenience.
///
/// Raises
/// ------
/// ValueError
///     If an option or an array format is invalid. Checks such as positive
///     tolerances or distinct in-range axes run when the path is built and
///     raise ``PathError``.
#[pyclass(name = "SmoothingConfig", module = "copp_py._native")]
pub(crate) struct PySmoothingConfig {
    /// Absolute deviation limits for the selected axes.
    tolerance: RustSmoothingTolerance,
    /// Selected 0-based path dimensions, or `None` for every dimension.
    axes: Option<Vec<usize>>,
    /// Optional common path parameter assigned to each waypoint.
    parameters: Option<Vec<f64>>,
    /// Maximum number of adaptive knot-refinement passes.
    max_refinements: usize,
    /// Maximum number of polynomial spans used by the selected axes.
    max_segments: usize,
    /// Runtime behavior for path evaluation outside the parameter range.
    out_of_range: PyOutOfRangeMode,
}

#[pymethods]
impl PySmoothingConfig {
    /// Create the configuration from keyword arguments.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(
        signature = (*, tolerance = SmoothingToleranceArg(RustSmoothingTolerance::Uniform(0.001)), axes = None, parameters = None, max_refinements = 20, max_segments = 20000, out_of_range = OutOfRangeArg(PyOutOfRangeMode::Error)),
        text_signature = "(*, tolerance=0.001, axes=None, parameters=None, max_refinements=20, max_segments=20000, out_of_range='error')"
    )]
    fn new<'py>(
        tolerance: SmoothingToleranceArg,
        axes: Option<&Bound<'py, PyAny>>,
        parameters: Option<&Bound<'py, PyAny>>,
        max_refinements: usize,
        max_segments: usize,
        out_of_range: OutOfRangeArg,
    ) -> PyResult<Self> {
        Ok(Self {
            tolerance: tolerance.0,
            axes: optional_smoothing_axes(axes)?,
            parameters: optional_smoothing_parameters(parameters)?,
            max_refinements,
            max_segments,
            out_of_range: out_of_range.0,
        })
    }

    /// Return the tolerance as a float (uniform) or a per-axis array.
    #[getter]
    fn tolerance(&self, py: Python<'_>) -> Py<PyAny> {
        match &self.tolerance {
            RustSmoothingTolerance::Uniform(value) => PyFloat::new(py, *value).into_any().unbind(),
            RustSmoothingTolerance::PerAxis(values) => {
                PyArray1::from_slice(py, values).into_any().unbind()
            }
        }
    }

    /// Set the tolerance from a float or a one-dimensional array.
    #[setter]
    fn set_tolerance(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.tolerance = parse_smoothing_tolerance(value)?;
        Ok(())
    }

    /// Return the selected 0-based path dimensions, or ``None`` for all.
    #[getter]
    fn axes(&self) -> Option<Vec<usize>> {
        self.axes.clone()
    }

    /// Set or clear the selected path dimensions.
    #[setter]
    fn set_axes(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.axes = optional_smoothing_axes(Some(value))?;
        Ok(())
    }

    /// Return a copy of the waypoint parameters, if present.
    #[getter]
    fn parameters<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.parameters
            .as_deref()
            .map(|values| PyArray1::from_slice(py, values))
    }

    /// Set or clear the waypoint parameters.
    #[setter]
    fn set_parameters(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.parameters = optional_smoothing_parameters(Some(value))?;
        Ok(())
    }

    /// Return the maximum number of adaptive knot-refinement passes.
    #[getter]
    fn max_refinements(&self) -> usize {
        self.max_refinements
    }

    /// Set the maximum number of adaptive knot-refinement passes.
    #[setter]
    fn set_max_refinements(&mut self, value: usize) {
        self.max_refinements = value;
    }

    /// Return the maximum number of spans used by the selected axes.
    #[getter]
    fn max_segments(&self) -> usize {
        self.max_segments
    }

    /// Set the maximum number of spans used by the selected axes.
    #[setter]
    fn set_max_segments(&mut self, value: usize) {
        self.max_segments = value;
    }

    /// Return the out-of-range evaluation policy.
    #[getter]
    fn out_of_range(&self) -> PyOutOfRangeMode {
        self.out_of_range
    }

    /// Set the out-of-range evaluation policy from an enum value or string.
    #[setter]
    fn set_out_of_range(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.out_of_range = parse_out_of_range(value)?;
        Ok(())
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        let tolerance = match &self.tolerance {
            RustSmoothingTolerance::Uniform(value) => format!("{value}"),
            RustSmoothingTolerance::PerAxis(values) => format!("{values:?}"),
        };
        let axes = match &self.axes {
            Some(axes) => format!("{axes:?}"),
            None => "None".to_owned(),
        };
        let parameters = match &self.parameters {
            Some(parameters) => format!("<{} values>", parameters.len()),
            None => "None".to_owned(),
        };
        format!(
            "SmoothingConfig(tolerance={}, axes={}, parameters={}, max_refinements={}, max_segments={}, out_of_range={})",
            tolerance,
            axes,
            parameters,
            self.max_refinements,
            self.max_segments,
            self.out_of_range.repr_name()
        )
    }
}

impl PySmoothingConfig {
    /// Convert the owned Python configuration into the core smoothing config.
    fn to_rust(&self) -> RustSmoothingConfig {
        RustSmoothingConfig {
            tolerance: self.tolerance.clone(),
            axes: self.axes.clone(),
            parameters: self.parameters.clone(),
            max_refinements: self.max_refinements,
            max_segments: self.max_segments,
            out_of_range_mode: self.out_of_range.to_rust(),
        }
    }
}

/// Construction diagnostics of a tolerance-fitted waypoint path.
///
/// ``Path.smoothing_report`` returns it. ``axes``, ``segments``, and
/// ``interpolated_segments`` describe the final representation;
/// ``refinements``, ``fitting_rows``, and ``checked_intervals`` are
/// cumulative work counters. None of these values is an optimality or
/// run-time guarantee. This API is unstable.
#[pyclass(name = "SmoothingReport", module = "copp_py._native")]
pub(crate) struct PySmoothingReport {
    /// Rust core report copied from the fitted path.
    inner: RustSmoothingReport,
}

#[pymethods]
impl PySmoothingReport {
    /// Return the selected 0-based path dimensions in tolerance/report order.
    #[getter]
    fn axes(&self) -> Vec<usize> {
        self.inner.axes.clone()
    }

    /// Return the number of final polynomial spans shared by the selected axes.
    #[getter]
    fn segments(&self) -> usize {
        self.inner.segments
    }

    /// Return the number of spans in the separate unselected-axis interpolant.
    #[getter]
    fn interpolated_segments(&self) -> usize {
        self.inner.interpolated_segments
    }

    /// Return the number of completed local knot-refinement passes.
    #[getter]
    fn refinements(&self) -> usize {
        self.inner.refinements
    }

    /// Return the cumulative number of fitting rows assembled.
    #[getter]
    fn fitting_rows(&self) -> usize {
        self.inner.fitting_rows
    }

    /// Return the cumulative number of reference intervals visited by audits.
    #[getter]
    fn checked_intervals(&self) -> usize {
        self.inner.checked_intervals
    }

    /// Return the final whole-domain absolute-error bound per selected axis.
    ///
    /// Values are in input units and follow ``axes`` order. They are
    /// Bernstein-derived numerical bounds computed in ordinary floating-point
    /// arithmetic, not formal certificates or Cartesian errors.
    #[getter]
    fn max_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.max_errors)
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "SmoothingReport(axes={:?}, segments={}, interpolated_segments={}, refinements={}, max_errors={:?})",
            self.inner.axes,
            self.inner.segments,
            self.inner.interpolated_segments,
            self.inner.refinements,
            self.inner.max_errors
        )
    }
}

/// Batch path-evaluation result.
///
/// Fields that the evaluation method did not compute are ``None``. The array
/// shape follows the ``layout`` of the path:
///
/// - ``MatrixLayout.SAMPLE_MAJOR``: ``(n_samples, dim)``;
/// - ``MatrixLayout.DIM_MAJOR``: ``(dim, n_samples)``.
#[pyclass(name = "PathDerivatives", module = "copp_py._native")]
pub(crate) struct PyPathDerivatives {
    /// Position samples as a 2D NumPy ``float64`` array in the selected layout.
    #[pyo3(get)]
    q: Py<PyArray2<f64>>,
    /// First derivative samples, or ``None`` when not requested.
    #[pyo3(get)]
    dq: Option<Py<PyArray2<f64>>>,
    /// Second derivative samples, or ``None`` when not requested.
    #[pyo3(get)]
    ddq: Option<Py<PyArray2<f64>>>,
    /// Third derivative samples, or ``None`` when not requested.
    #[pyo3(get)]
    dddq: Option<Py<PyArray2<f64>>>,
}

#[pymethods]
impl PyPathDerivatives {
    /// Return a compact representation without printing array contents.
    fn __repr__(&self) -> &'static str {
        "PathDerivatives(q=<numpy.ndarray>, dq=..., ddq=..., dddq=...)"
    }
}

/// Geometric path supporting waypoint splines, tolerance-bounded fitting, and custom evaluators.
#[pyclass(name = "Path", module = "copp_py._native")]
pub(crate) struct PyPath {
    /// Core path object owning geometry state, shared with the path instances
    /// that track it.
    inner: Arc<RustPath>,
    /// Preferred Python matrix layout for inputs and derivative outputs.
    layout: PyMatrixLayout,
    /// Shared Python callback state for evaluator-backed paths.
    callback_state: Option<Arc<PyCallbackState>>,
}

#[pymethods]
impl PyPath {
    /// Build a waypoint spline path that interpolates every waypoint.
    ///
    /// The path passes exactly through every waypoint. Use
    /// ``Path.from_waypoints_fitting`` instead when waypoints only need to be
    /// followed within a tolerance. This constructor family is unstable:
    /// names, signatures, and configuration types may change as more waypoint
    /// algorithms are added.
    ///
    /// Parameters
    /// ----------
    /// waypoints : ArrayLike
    ///     Waypoint matrix convertible to float64. With the default
    ///     ``MatrixLayout.SAMPLE_MAJOR``, shape is ``(n_points, dim)`` and
    ///     each row is one waypoint. With ``MatrixLayout.DIM_MAJOR``, shape is
    ///     ``(dim, n_points)`` and each column is one waypoint. Consecutive
    ///     waypoints must differ.
    /// config : SplineConfig | None, default=None
    ///     Spline construction options. When omitted, keyword arguments build
    ///     an equivalent temporary ``SplineConfig``.
    /// order : int, default=5
    ///     Odd spline order used only when ``config`` is omitted.
    /// s_min, s_max : float, default=0.0, 1.0
    ///     Path-parameter range used only when ``config`` is omitted.
    /// out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
    ///     Out-of-range policy used only when ``config`` is omitted.
    /// parametrization : Parametrization | str, default=Parametrization.UNIFORM
    ///     Waypoint parameter assignment used only when ``config`` is omitted.
    /// start_state, end_state : ArrayLike | None
    ///     Boundary derivative matrices, scaled as described in
    ///     ``SplineConfig.start_state``. Used only when ``config`` is omitted.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout for both input waypoints and returned derivative
    ///     arrays. Strings ``"sample_major"`` and ``"dim_major"`` are
    ///     accepted for convenience.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The new path.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If array layout, dtype, wrapper-level options, or mixed
    ///     ``config``/keyword options are invalid.
    /// CoppError
    ///     If the COPP core rejects the path data or spline options.
    #[staticmethod]
    #[pyo3(
        signature = (waypoints, config = None, *, order = 5, s_min = 0.0, s_max = 1.0, out_of_range = OutOfRangeArg(PyOutOfRangeMode::Error), parametrization = ParametrizationArg(PyParametrization::Uniform), start_state = None, end_state = None, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(waypoints, config=None, *, order=5, s_min=0.0, s_max=1.0, out_of_range='error', parametrization='uniform', start_state=None, end_state=None, layout='sample_major')"
    )]
    #[allow(clippy::too_many_arguments)]
    fn from_waypoints_interpolating<'py>(
        py: Python<'py>,
        waypoints: &Bound<'py, PyAny>,
        config: Option<PyRef<'py, PySplineConfig>>,
        order: usize,
        s_min: f64,
        s_max: f64,
        out_of_range: OutOfRangeArg,
        parametrization: ParametrizationArg,
        start_state: Option<&Bound<'py, PyAny>>,
        end_state: Option<&Bound<'py, PyAny>>,
        layout: MatrixLayoutArg,
    ) -> PyResult<Self> {
        Self::from_waypoints(
            py,
            waypoints,
            config,
            order,
            s_min,
            s_max,
            out_of_range,
            parametrization,
            start_state,
            end_state,
            layout,
        )
    }

    /// Build a waypoint spline path.
    ///
    /// Equivalent alias for ``Path.from_waypoints_interpolating``: both names
    /// accept the same arguments and build the same interpolating path.
    ///
    /// Parameters
    /// ----------
    /// waypoints : ArrayLike
    ///     Waypoint matrix convertible to float64. With the default
    ///     ``MatrixLayout.SAMPLE_MAJOR``, shape is ``(n_points, dim)`` and
    ///     each row is one waypoint. With ``MatrixLayout.DIM_MAJOR``, shape is
    ///     ``(dim, n_points)`` and each column is one waypoint. Consecutive
    ///     waypoints must differ.
    /// config : SplineConfig | None, default=None
    ///     Spline construction options. When omitted, keyword arguments build
    ///     an equivalent temporary ``SplineConfig``.
    /// order : int, default=5
    ///     Odd spline order used only when ``config`` is omitted.
    /// s_min, s_max : float, default=0.0, 1.0
    ///     Path-parameter range used only when ``config`` is omitted.
    /// out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
    ///     Out-of-range policy used only when ``config`` is omitted.
    /// parametrization : Parametrization | str, default=Parametrization.UNIFORM
    ///     Waypoint parameter assignment used only when ``config`` is omitted.
    /// start_state, end_state : ArrayLike | None
    ///     Boundary derivative matrices, scaled as described in
    ///     ``SplineConfig.start_state``. Used only when ``config`` is omitted.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout for both input waypoints and returned derivative
    ///     arrays. Strings ``"sample_major"`` and ``"dim_major"`` are
    ///     accepted for convenience.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The new path.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If array layout, dtype, wrapper-level options, or mixed
    ///     ``config``/keyword options are invalid.
    /// CoppError
    ///     If the COPP core rejects the path data or spline options.
    #[staticmethod]
    #[pyo3(
        signature = (waypoints, config = None, *, order = 5, s_min = 0.0, s_max = 1.0, out_of_range = OutOfRangeArg(PyOutOfRangeMode::Error), parametrization = ParametrizationArg(PyParametrization::Uniform), start_state = None, end_state = None, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(waypoints, config=None, *, order=5, s_min=0.0, s_max=1.0, out_of_range='error', parametrization='uniform', start_state=None, end_state=None, layout='sample_major')"
    )]
    #[allow(clippy::too_many_arguments)]
    fn from_waypoints<'py>(
        py: Python<'py>,
        waypoints: &Bound<'py, PyAny>,
        config: Option<PyRef<'py, PySplineConfig>>,
        order: usize,
        s_min: f64,
        s_max: f64,
        out_of_range: OutOfRangeArg,
        parametrization: ParametrizationArg,
        start_state: Option<&Bound<'py, PyAny>>,
        end_state: Option<&Bound<'py, PyAny>>,
        layout: MatrixLayoutArg,
    ) -> PyResult<Self> {
        let layout = layout.0;
        let waypoints = waypoints_to_dmatrix("waypoints", waypoints, layout)?;
        let direct_config = PySplineConfig {
            order,
            parametrization: parametrization.0,
            s_min,
            s_max,
            out_of_range: out_of_range.0,
            start_state: optional_boundary_matrix("start_state", start_state)?,
            end_state: optional_boundary_matrix("end_state", end_state)?,
        };
        let config = match config {
            Some(config) => {
                ensure_default_direct_config(&direct_config)?;
                let rust_config = config.to_rust();
                drop(config);
                rust_config
            }
            None => direct_config.to_rust(),
        };
        let inner = py
            .detach(move || RustPath::from_waypoints_interpolating(&waypoints, config))
            .map_err(|error| to_py_err(error.into()))?;
        Ok(Self::wrap(inner, layout, None))
    }

    /// Build a tolerance-bounded fitted waypoint path.
    ///
    /// Unlike ``Path.from_waypoints_interpolating``, the path does not pass
    /// through the interior waypoints: each selected axis stays within its
    /// tolerance of the polyline through the waypoints, over the whole path
    /// and not only at the waypoints. The endpoints are kept, and the axes
    /// that are not selected pass through every waypoint. Construction
    /// diagnostics are available from ``Path.smoothing_report``.
    ///
    /// Parameters
    /// ----------
    /// waypoints : ArrayLike
    ///     Waypoint matrix convertible to float64. With the default
    ///     ``MatrixLayout.SAMPLE_MAJOR``, shape is ``(n_points, dim)`` and
    ///     each row is one waypoint. With ``MatrixLayout.DIM_MAJOR``, shape is
    ///     ``(dim, n_points)`` and each column is one waypoint. Consecutive
    ///     waypoints must differ.
    /// config : SmoothingConfig | None, default=None
    ///     Fitting options. When omitted, the keyword arguments below build
    ///     them. Pass either ``config`` or those keyword arguments, not both.
    /// tolerance : float | ArrayLike, default=0.001
    ///     Absolute per-axis tolerance, used only when ``config`` is omitted.
    /// axes : list[int] | None, default=None
    ///     Selected 0-based path dimensions, used only when ``config`` is
    ///     omitted.
    /// parameters : ArrayLike | None, default=None
    ///     Waypoint parameters, used only when ``config`` is omitted.
    /// max_refinements : int, default=20
    ///     Maximum number of adaptive knot-refinement passes, used only when
    ///     ``config`` is omitted.
    /// max_segments : int, default=20000
    ///     Maximum number of polynomial spans used by the selected axes, used
    ///     only when ``config`` is omitted.
    /// out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
    ///     Out-of-range policy, used only when ``config`` is omitted.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout for both the input waypoints and the returned
    ///     derivative arrays. Strings ``"sample_major"`` and ``"dim_major"``
    ///     are accepted for convenience.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The new path.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If array layout, dtype, or options are invalid, or if ``config`` is
    ///     passed together with a keyword argument other than its default.
    /// PathError
    ///     If path data cannot satisfy the requested options.
    ///
    /// Examples
    /// --------
    /// Fit dimensions 0 and 3 to different tolerances; the tolerances follow
    /// the order of ``axes``::
    ///
    ///     path = copp.Path.from_waypoints_fitting(
    ///         waypoints,
    ///         tolerance=[1e-3, 1e-2],
    ///         axes=[0, 3],
    ///     )
    ///     report = path.smoothing_report
    ///     assert (report.max_errors <= [1e-3, 1e-2]).all()
    #[staticmethod]
    #[pyo3(
        signature = (waypoints, config = None, *, tolerance = SmoothingToleranceArg(RustSmoothingTolerance::Uniform(0.001)), axes = None, parameters = None, max_refinements = 20, max_segments = 20000, out_of_range = OutOfRangeArg(PyOutOfRangeMode::Error), layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(waypoints, config=None, *, tolerance=0.001, axes=None, parameters=None, max_refinements=20, max_segments=20000, out_of_range='error', layout='sample_major')"
    )]
    #[allow(clippy::too_many_arguments)]
    fn from_waypoints_fitting<'py>(
        py: Python<'py>,
        waypoints: &Bound<'py, PyAny>,
        config: Option<PyRef<'py, PySmoothingConfig>>,
        tolerance: SmoothingToleranceArg,
        axes: Option<&Bound<'py, PyAny>>,
        parameters: Option<&Bound<'py, PyAny>>,
        max_refinements: usize,
        max_segments: usize,
        out_of_range: OutOfRangeArg,
        layout: MatrixLayoutArg,
    ) -> PyResult<Self> {
        let layout = layout.0;
        let waypoints = waypoints_to_dmatrix("waypoints", waypoints, layout)?;
        let direct_config = PySmoothingConfig {
            tolerance: tolerance.0,
            axes: optional_smoothing_axes(axes)?,
            parameters: optional_smoothing_parameters(parameters)?,
            max_refinements,
            max_segments,
            out_of_range: out_of_range.0,
        };
        let config = match config {
            Some(config) => {
                ensure_default_direct_smoothing_config(&direct_config)?;
                let rust_config = config.to_rust();
                drop(config);
                rust_config
            }
            None => direct_config.to_rust(),
        };
        let inner = py
            .detach(move || RustPath::from_waypoints_fitting(&waypoints, config))
            .map_err(|error| to_py_err(error.into()))?;
        Ok(Self::wrap(inner, layout, None))
    }

    /// Build an exact straight-line path between two points.
    ///
    /// On ``[s_min, s_max]`` the position goes linearly from ``start`` to
    /// ``end``: the first derivative is the constant
    /// ``(end - start) / (s_max - s_min)``, and the second and third
    /// derivatives are zero. Use it, or ``Path.from_polyline_legs``, for the
    /// legs of a polyline when the motion stops at every corner. Each leg is
    /// then planned as its own path, and corners and reversals stay exact.
    ///
    /// Parameters
    /// ----------
    /// start, end : ArrayLike
    ///     The two end points, each with ``dim`` finite values. They must
    ///     differ.
    /// s_min, s_max : float, default=0.0, 1.0
    ///     Path-parameter range, with ``s_min < s_max``.
    /// out_of_range : OutOfRangeMode | str, default=OutOfRangeMode.ERROR
    ///     Policy for parameters outside ``[s_min, s_max]``.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout of the derivative arrays that the path returns.
    ///     Strings ``"sample_major"`` and ``"dim_major"`` are accepted for
    ///     convenience.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The straight-line path, with third derivatives.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``start`` or ``end`` does not convert to a one-dimensional
    ///     float64 array, or an option is invalid.
    /// PathError
    ///     If ``start`` is empty, the two points differ in length or are
    ///     equal, a value is not finite, or the range is invalid.
    #[staticmethod]
    #[pyo3(
        signature = (start, end, *, s_min = 0.0, s_max = 1.0, out_of_range = OutOfRangeArg(PyOutOfRangeMode::Error), layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(start, end, *, s_min=0.0, s_max=1.0, out_of_range='error', layout='sample_major')"
    )]
    fn from_line_segment(
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        s_min: f64,
        s_max: f64,
        out_of_range: OutOfRangeArg,
        layout: MatrixLayoutArg,
    ) -> PyResult<Self> {
        let start = array_like_to_vec_f64("start", start)?;
        let end = array_like_to_vec_f64("end", end)?;
        let inner =
            RustPath::from_line_segment(&start, &end, s_min, s_max, out_of_range.0.to_rust())
                .map_err(|error| to_py_err(error.into()))?;
        Ok(Self::wrap(inner, layout.0, None))
    }

    /// Split a polyline into exact straight-line paths, one per leg.
    ///
    /// Each pair of consecutive waypoints ``(p_k, p_{k+1})`` becomes one
    /// ``Path`` on the arc-length interval ``[s_k, s_{k+1}]``, with
    /// ``s_0 = 0`` and ``s_{k+1} = s_k + ||p_{k+1} - p_k||``. On every leg the
    /// first derivative has unit norm, and the second and third derivatives
    /// are zero. Plan each leg as its own path, from rest to rest: corners
    /// and reversals of the polyline then stay exact.
    ///
    /// Parameters
    /// ----------
    /// waypoints : ArrayLike
    ///     Waypoint matrix convertible to float64. With the default
    ///     ``MatrixLayout.SAMPLE_MAJOR``, shape is ``(n_points, dim)`` and
    ///     each row is one waypoint. With ``MatrixLayout.DIM_MAJOR``, shape is
    ///     ``(dim, n_points)`` and each column is one waypoint.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout for both input waypoints and the derivative arrays
    ///     that the paths return. Strings ``"sample_major"`` and
    ///     ``"dim_major"`` are accepted for convenience.
    ///
    /// Returns
    /// -------
    /// list[Path]
    ///     One path per leg, in the order of the waypoints:
    ///     ``n_points - 1`` paths.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``waypoints`` is not a two-dimensional float64 array, a value
    ///     is not finite, or ``layout`` is invalid.
    /// PathError
    ///     If the matrix has no coordinates or fewer than two waypoints, or
    ///     two consecutive waypoints are equal.
    #[staticmethod]
    #[pyo3(
        signature = (waypoints, *, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(waypoints, *, layout='sample_major')"
    )]
    fn from_polyline_legs(
        waypoints: &Bound<'_, PyAny>,
        layout: MatrixLayoutArg,
    ) -> PyResult<Vec<Self>> {
        let layout = layout.0;
        let waypoints = waypoints_to_dmatrix("waypoints", waypoints, layout)?;
        let legs = RustPath::from_polyline_legs(&waypoints)
            .map_err(|error| to_py_err(error.into()))?;
        Ok(legs
            .into_iter()
            .map(|inner| Self::wrap(inner, layout, None))
            .collect())
    }


    /// Build a path from a Python evaluator object with derivatives up to second order.
    ///
    /// The evaluator receives ``s`` as a one-dimensional contiguous float64
    /// array. Its return values may be any ArrayLike convertible to
    /// two-dimensional float64 arrays, with the shape that ``layout`` gives:
    ///
    /// - ``MatrixLayout.SAMPLE_MAJOR``: ``(n_samples, dim)``;
    /// - ``MatrixLayout.DIM_MAJOR``: ``(dim, n_samples)``.
    ///
    /// Parameters
    /// ----------
    /// evaluator : object
    ///     Python object implementing the evaluator protocol. It must provide
    ///     ``dim`` as an integer attribute or zero-argument method, and
    ///     ``evaluate_up_to_2nd(s) -> (q, dq, ddq)``. ``evaluate_q(s) -> q``
    ///     is optional and is used when available.
    /// s_min, s_max : float
    ///     Valid path-parameter range. Queries outside it raise an error.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout expected from callback return arrays and used for
    ///     returned derivative arrays.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The new path.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the evaluator protocol or callback return arrays are invalid.
    /// CoppError
    ///     If the COPP core rejects the path range or the evaluator dimension.
    /// Exception
    ///     Any exception raised by the Python evaluator callback is propagated
    ///     unchanged.
    #[staticmethod]
    #[pyo3(
        signature = (evaluator, s_min, s_max, *, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(evaluator, s_min, s_max, *, layout='sample_major')"
    )]
    fn from_evaluator_2nd(
        py: Python<'_>,
        evaluator: Py<PyAny>,
        s_min: f64,
        s_max: f64,
        layout: MatrixLayoutArg,
    ) -> PyResult<Self> {
        let (dim, has_evaluate_q) = {
            let evaluator_bound = evaluator.bind(py);
            let dim = evaluator_dim(evaluator_bound)?;
            ensure_evaluator_method(evaluator_bound, "evaluate_up_to_2nd", "from_evaluator_2nd")?;
            (
                dim,
                has_callable_evaluator_method(evaluator_bound, "evaluate_q")?,
            )
        };
        let state = Arc::new(PyCallbackState::new(
            evaluator,
            dim,
            layout.0,
            has_evaluate_q,
            true,
        ));
        let inner = RustPath::from_evaluator_2nd(
            PyCallbackPathEvaluator2nd {
                state: Arc::clone(&state),
            },
            s_min,
            s_max,
        )
        .map_err(|error| to_py_err(error.into()))?;

        Ok(Self::wrap(inner, layout.0, Some(state)))
    }

    /// Build a path from a Python evaluator object with derivatives up to third order.
    ///
    /// Parameters
    /// ----------
    /// evaluator : object
    ///     Python object implementing the evaluator protocol. It must provide
    ///     ``dim`` as an integer attribute or zero-argument method, and
    ///     ``evaluate_up_to_3rd(s) -> (q, dq, ddq, dddq)``. ``evaluate_q`` and
    ///     ``evaluate_up_to_2nd`` are optional. If ``evaluate_up_to_2nd`` is
    ///     omitted, second-order evaluation calls ``evaluate_up_to_3rd`` and
    ///     discards ``dddq``; this is supported for convenience but not
    ///     recommended for performance-sensitive code. The arrays follow the
    ///     rules of ``Path.from_evaluator_2nd``.
    /// s_min, s_max : float
    ///     Valid path-parameter range. Queries outside it raise an error.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout expected from callback return arrays and used for
    ///     returned derivative arrays.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The new path.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the evaluator protocol or callback return arrays are invalid.
    /// CoppError
    ///     If the COPP core rejects the path range or evaluator dimension.
    /// Exception
    ///     Any exception raised by the Python evaluator callback is propagated
    ///     unchanged.
    #[staticmethod]
    #[pyo3(
        signature = (evaluator, s_min, s_max, *, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(evaluator, s_min, s_max, *, layout='sample_major')"
    )]
    fn from_evaluator_3rd(
        py: Python<'_>,
        evaluator: Py<PyAny>,
        s_min: f64,
        s_max: f64,
        layout: MatrixLayoutArg,
    ) -> PyResult<Self> {
        let (dim, has_evaluate_q, has_evaluate_up_to_2nd) = {
            let evaluator_bound = evaluator.bind(py);
            let dim = evaluator_dim(evaluator_bound)?;
            ensure_evaluator_method(evaluator_bound, "evaluate_up_to_3rd", "from_evaluator_3rd")?;
            (
                dim,
                has_callable_evaluator_method(evaluator_bound, "evaluate_q")?,
                has_callable_evaluator_method(evaluator_bound, "evaluate_up_to_2nd")?,
            )
        };
        let state = Arc::new(PyCallbackState::new(
            evaluator,
            dim,
            layout.0,
            has_evaluate_q,
            has_evaluate_up_to_2nd,
        ));
        let inner = RustPath::from_evaluator_3rd(
            PyCallbackPathEvaluator3rd {
                state: Arc::clone(&state),
            },
            s_min,
            s_max,
        )
        .map_err(|error| to_py_err(error.into()))?;

        Ok(Self::wrap(inner, layout.0, Some(state)))
    }

    /// Compatibility alias for ``Path.from_evaluator_3rd``.
    ///
    /// New Python code should prefer ``from_evaluator_2nd`` or
    /// ``from_evaluator_3rd`` so the supported derivative order is explicit.
    #[staticmethod]
    #[pyo3(
        signature = (evaluator, s_min, s_max, *, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(evaluator, s_min, s_max, *, layout='sample_major')"
    )]
    fn from_evaluator(
        py: Python<'_>,
        evaluator: Py<PyAny>,
        s_min: f64,
        s_max: f64,
        layout: MatrixLayoutArg,
    ) -> PyResult<Self> {
        Self::from_evaluator_3rd(py, evaluator, s_min, s_max, layout)
    }

    /// Build a path from a scalar-parametric Python callable using JAX.
    ///
    /// JAX differentiates ``q_fn(s)`` up to the third order. The derivatives are
    /// wrapped as a Python evaluator and passed to ``Path.from_evaluator_3rd``.
    ///
    /// Parameters
    /// ----------
    /// q_fn : callable
    ///     Scalar-parametric function ``q_fn(s)`` returning one path vector.
    ///     The function should use ``jax.numpy`` operations so JAX can trace it.
    /// s_min, s_max : float
    ///     Valid path-parameter range. Queries outside it raise an error.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout used for returned derivative arrays.
    /// jit : bool, default=True
    ///     JIT-compile the JAX batched evaluator.
    /// require_x64 : bool, default=True
    ///     Require JAX 64-bit mode before constructing the path.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The new path.
    ///
    /// Raises
    /// ------
    /// ImportError
    ///     If JAX is not installed. Install it with
    ///     ``pip install "copp-py[jax]"``.
    /// ValueError
    ///     If the callback output or the JAX configuration is invalid.
    /// CoppError
    ///     If the COPP core rejects the path range or the dimension.
    ///
    /// Examples
    /// --------
    /// Enable 64-bit mode before constructing the path when using the default
    /// ``require_x64=True``::
    ///
    ///     import numpy as np
    ///     import jax
    ///     import jax.numpy as jnp
    ///     import copp_py as copp
    ///
    ///     jax.config.update("jax_enable_x64", True)
    ///
    ///     def q_fn(s):
    ///         return jnp.array([jnp.sin(s), jnp.cos(s), s + 0.1 * s**2])
    ///
    ///     path = copp.Path.from_jax(q_fn, 0.0, 1.0)
    ///     out = path.evaluate_up_to_3rd(np.array([0.0, 0.5, 1.0]))
    #[staticmethod]
    #[pyo3(
        signature = (q_fn, s_min, s_max, *, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor), jit = true, require_x64 = true),
        text_signature = "(q_fn, s_min, s_max, *, layout='sample_major', jit=True, require_x64=True)"
    )]
    fn from_jax(
        py: Python<'_>,
        q_fn: Py<PyAny>,
        s_min: f64,
        s_max: f64,
        layout: MatrixLayoutArg,
        jit: bool,
        require_x64: bool,
    ) -> PyResult<Py<PyAny>> {
        let helper = py.import("copp_py._parametric")?.getattr("_from_jax")?;
        Ok(helper
            .call1((q_fn, s_min, s_max, layout_token(layout.0), jit, require_x64))?
            .unbind())
    }

    /// Build a path from a scalar-parametric Python callable using Autograd.
    ///
    /// This is the lightweight alternative to ``Path.from_jax``: Autograd
    /// differentiates ``q_fn(s)`` up to the third order, and the derivatives are
    /// passed to ``Path.from_evaluator_3rd``.
    ///
    /// Parameters
    /// ----------
    /// q_fn : callable
    ///     Scalar-parametric function ``q_fn(s)`` returning one path vector.
    ///     The function should use ``autograd.numpy`` operations so Autograd can
    ///     trace it.
    /// s_min, s_max : float
    ///     Valid path-parameter range. Queries outside it raise an error.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout used for returned derivative arrays.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The new path.
    ///
    /// Raises
    /// ------
    /// ImportError
    ///     If Autograd is not installed. Install it with
    ///     ``pip install "copp-py[autograd]"``.
    /// ValueError
    ///     If the callback output is invalid.
    /// CoppError
    ///     If the COPP core rejects the path range or the dimension.
    ///
    /// Examples
    /// --------
    /// Use ``autograd.numpy`` rather than ordinary ``numpy`` so Autograd can
    /// trace the function::
    ///
    ///     import numpy as np
    ///     import autograd.numpy as anp
    ///     import copp_py as copp
    ///
    ///     def q_fn(s):
    ///         return anp.array([anp.sin(s), anp.cos(s), s + 0.1 * s**2])
    ///
    ///     path = copp.Path.from_autograd(q_fn, 0.0, 1.0)
    ///     out = path.evaluate_up_to_3rd(np.array([0.0, 0.5, 1.0]))
    #[staticmethod]
    #[pyo3(
        signature = (q_fn, s_min, s_max, *, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(q_fn, s_min, s_max, *, layout='sample_major')"
    )]
    fn from_autograd(
        py: Python<'_>,
        q_fn: Py<PyAny>,
        s_min: f64,
        s_max: f64,
        layout: MatrixLayoutArg,
    ) -> PyResult<Py<PyAny>> {
        let helper = py
            .import("copp_py._parametric")?
            .getattr("_from_autograd")?;
        Ok(helper
            .call1((q_fn, s_min, s_max, layout_token(layout.0)))?
            .unbind())
    }

    /// Build a path from a scalar-parameter CasADi expression.
    ///
    /// CasADi differentiates the expression up to the third order, and the
    /// derivatives are passed to ``Path.from_evaluator_3rd``.
    ///
    /// Parameters
    /// ----------
    /// q_expr : casadi.SX | casadi.MX | sequence
    ///     Vector expression, or sequence of expressions, for ``q(s)``.
    /// symbol : casadi.SX | casadi.MX
    ///     Scalar path parameter used to differentiate ``q_expr``.
    /// s_min, s_max : float, default=0.0, 1.0
    ///     Valid path-parameter range.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout used for returned derivative arrays.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The new path.
    ///
    /// Raises
    /// ------
    /// ImportError
    ///     If CasADi is not installed. Install it with
    ///     ``pip install "copp-py[casadi]"``.
    /// ValueError
    ///     If ``symbol`` is not scalar or ``q_expr`` is empty.
    /// CoppError
    ///     If the COPP core rejects the path range or the dimension.
    ///
    /// Examples
    /// --------
    /// Use a scalar ``SX`` or ``MX`` symbol as the path parameter::
    ///
    ///     import numpy as np
    ///     import casadi as ca
    ///     import copp_py as copp
    ///
    ///     s = ca.SX.sym("s")
    ///     q_expr = ca.vertcat(ca.sin(s), ca.cos(s), s + 0.1 * s**2)
    ///     path = copp.Path.from_casadi(q_expr, symbol=s, s_min=0.0, s_max=1.0)
    ///     out = path.evaluate_up_to_3rd(np.array([0.0, 0.5, 1.0]))
    #[staticmethod]
    #[pyo3(
        signature = (q_expr, *, symbol, s_min = 0.0, s_max = 1.0, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(q_expr, *, symbol, s_min=0.0, s_max=1.0, layout='sample_major')"
    )]
    fn from_casadi(
        py: Python<'_>,
        q_expr: Py<PyAny>,
        symbol: Py<PyAny>,
        s_min: f64,
        s_max: f64,
        layout: MatrixLayoutArg,
    ) -> PyResult<Py<PyAny>> {
        let helper = py.import("copp_py._parametric")?.getattr("_from_casadi")?;
        Ok(helper
            .call1((q_expr, symbol, s_min, s_max, layout_token(layout.0)))?
            .unbind())
    }

    /// Build a path from scalar-parameter SymPy expressions.
    ///
    /// SymPy differentiates the expressions symbolically, NumPy evaluates them,
    /// and the derivatives are passed to ``Path.from_evaluator_3rd``.
    ///
    /// Parameters
    /// ----------
    /// q_exprs : sympy.Expr | sequence | sympy.Matrix
    ///     Position expression or vector of position expressions for ``q(s)``.
    /// symbol : sympy.Symbol
    ///     Scalar path parameter used to differentiate ``q_exprs``.
    /// s_min, s_max : float, default=0.0, 1.0
    ///     Valid path-parameter range.
    /// layout : MatrixLayout | str, default=MatrixLayout.SAMPLE_MAJOR
    ///     Matrix layout used for returned derivative arrays.
    ///
    /// Returns
    /// -------
    /// Path
    ///     The new path.
    ///
    /// Raises
    /// ------
    /// ImportError
    ///     If SymPy is not installed. Install it with
    ///     ``pip install "copp-py[sympy]"``.
    /// ValueError
    ///     If ``q_exprs`` is empty or evaluates to an unexpected shape.
    /// CoppError
    ///     If the COPP core rejects the path range or the dimension.
    ///
    /// Examples
    /// --------
    /// Pass a SymPy symbol and one expression per path dimension::
    ///
    ///     import numpy as np
    ///     import sympy as sp
    ///     import copp_py as copp
    ///
    ///     s = sp.symbols("s")
    ///     q_exprs = [sp.sin(s), sp.cos(s), s + sp.Rational(1, 10) * s**2]
    ///     path = copp.Path.from_sympy(q_exprs, symbol=s, s_min=0.0, s_max=1.0)
    ///     out = path.evaluate_up_to_3rd(np.array([0.0, 0.5, 1.0]))
    #[staticmethod]
    #[pyo3(
        signature = (q_exprs, *, symbol, s_min = 0.0, s_max = 1.0, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "(q_exprs, *, symbol, s_min=0.0, s_max=1.0, layout='sample_major')"
    )]
    fn from_sympy(
        py: Python<'_>,
        q_exprs: Py<PyAny>,
        symbol: Py<PyAny>,
        s_min: f64,
        s_max: f64,
        layout: MatrixLayoutArg,
    ) -> PyResult<Py<PyAny>> {
        let helper = py.import("copp_py._parametric")?.getattr("_from_sympy")?;
        Ok(helper
            .call1((q_exprs, symbol, s_min, s_max, layout_token(layout.0)))?
            .unbind())
    }

    /// Return the number of path dimensions.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// Return the inclusive valid path parameter range.
    #[getter]
    fn s_range(&self) -> (f64, f64) {
        self.inner.s_range()
    }

    /// Return construction diagnostics of a tolerance-fitted waypoint path.
    ///
    /// ``None`` for paths not built by ``Path.from_waypoints_fitting``, such
    /// as interpolated, evaluator-backed, and parametric paths.
    #[getter]
    fn smoothing_report(&self) -> Option<PySmoothingReport> {
        self.inner
            .smoothing_report()
            .map(|report| PySmoothingReport {
                inner: report.clone(),
            })
    }

    /// Evaluate position ``q`` only at the query path parameters.
    ///
    /// Returns a ``PathDerivatives`` object whose ``q`` field is populated and
    /// whose derivative fields are ``None``.
    fn evaluate_q<'py>(
        &self,
        py: Python<'py>,
        s: &Bound<'py, PyAny>,
    ) -> PyResult<PyPathDerivatives> {
        let s = array_like_to_vec_f64("s", s)?;
        let (result, failure) = py.detach(|| callback_scope(|| self.inner.evaluate_q(&s)));
        let out = self.map_path_error(py, result, failure)?;
        path_derivatives_to_python(py, out, self.layout)
    }

    /// Evaluate position, first derivative, and second derivative.
    ///
    /// Returns a ``PathDerivatives`` object with ``q``, ``dq``, and ``ddq``
    /// populated. ``dddq`` is ``None``.
    fn evaluate_up_to_2nd<'py>(
        &self,
        py: Python<'py>,
        s: &Bound<'py, PyAny>,
    ) -> PyResult<PyPathDerivatives> {
        let s = array_like_to_vec_f64("s", s)?;
        let (result, failure) = py.detach(|| callback_scope(|| self.inner.evaluate_up_to_2nd(&s)));
        let out = self.map_path_error(py, result, failure)?;
        path_derivatives_to_python(py, out, self.layout)
    }

    /// Evaluate position and derivatives up to third order.
    ///
    /// Returns a ``PathDerivatives`` object with ``q``, ``dq``, ``ddq``, and
    /// ``dddq`` populated.
    fn evaluate_up_to_3rd<'py>(
        &self,
        py: Python<'py>,
        s: &Bound<'py, PyAny>,
    ) -> PyResult<PyPathDerivatives> {
        let s = array_like_to_vec_f64("s", s)?;
        let (result, failure) = py.detach(|| callback_scope(|| self.inner.evaluate_up_to_3rd(&s)));
        let out = self.map_path_error(py, result, failure)?;
        path_derivatives_to_python(py, out, self.layout)
    }

    /// Expose stored evaluator callbacks and pending exceptions to Python GC.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(state) = &self.callback_state {
            state.try_visit(&visit)?;
        }
        Ok(())
    }

    /// Clear stored evaluator callbacks and pending exceptions during GC teardown.
    fn __clear__(&mut self) {
        if let Some(state) = &self.callback_state {
            state.try_clear();
        }
    }
}

impl PyPath {
    /// Wrap a core path built by one of the constructors.
    fn wrap(
        inner: RustPath,
        layout: PyMatrixLayout,
        callback_state: Option<Arc<PyCallbackState>>,
    ) -> Self {
        Self {
            inner: Arc::new(inner),
            layout,
            callback_state,
        }
    }

    /// Share the core path with a path instance that tracks it.
    pub(crate) fn shared_path(&self) -> Arc<RustPath> {
        Arc::clone(&self.inner)
    }

    /// Prefer the exception of a failed Python callback over the sentinel error.
    fn map_path_error<T>(
        &self,
        py: Python<'_>,
        result: Result<T, PathError>,
        failure: Option<PyErr>,
    ) -> PyResult<T> {
        result.map_err(|error| {
            if let Some(failure) = failure {
                return failure;
            }
            if let Some(state) = &self.callback_state
                && let Some(exc) = state.take_pending_error()
            {
                return PyErr::from_value(exc.into_bound(py).into_any());
            }

            to_py_err(error.into())
        })
    }
}

/// Shared state for Python object evaluators stored inside a path wrapper.
struct PyCallbackState {
    /// Python evaluator object implementing the path callback protocol.
    evaluator: RwLock<Option<Py<PyAny>>>,
    /// Stable evaluator dimension captured at construction time.
    dim: usize,
    /// Matrix layout expected from Python callback return arrays.
    layout: PyMatrixLayout,
    /// Whether the object provides an optimized `evaluate_q` method.
    has_evaluate_q: bool,
    /// Whether the object provides a second-order callback.
    has_evaluate_up_to_2nd: bool,
    /// Pending normalized Python exceptions indexed by the id of the calling
    /// thread.
    pending_error: Mutex<Vec<(ThreadId, Py<PyBaseException>)>>,
    /// Guard preventing reentrant or concurrent invocations on this evaluator.
    active: AtomicBool,
}

struct PyCallbackActiveGuard<'a>(&'a AtomicBool);

impl Drop for PyCallbackActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl PyCallbackState {
    /// Construct callback state after the Python protocol has been validated.
    fn new(
        evaluator: Py<PyAny>,
        dim: usize,
        layout: PyMatrixLayout,
        has_evaluate_q: bool,
        has_evaluate_up_to_2nd: bool,
    ) -> Self {
        Self {
            evaluator: RwLock::new(Some(evaluator)),
            dim,
            layout,
            has_evaluate_q,
            has_evaluate_up_to_2nd,
            pending_error: Mutex::new(Vec::new()),
            active: AtomicBool::new(false),
        }
    }

    /// Clone the Python evaluator handle under a short read lock while holding the GIL.
    fn clone_evaluator(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let guard = self
            .evaluator
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .as_ref()
            .map(|evaluator| evaluator.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("path evaluator was cleared"))
    }

    /// Acquire non-blocking reentrancy guard for a Python evaluator call.
    fn try_enter(&self) -> Result<PyCallbackActiveGuard<'_>, PathError> {
        if self
            .active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(PathError::EvaluatorError {
                message: "reentrant or concurrent path callback invocation".to_string(),
            });
        }
        let guard = PyCallbackActiveGuard(&self.active);
        let tid = std::thread::current().id();
        let stale = {
            let mut errs = self
                .pending_error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            errs.iter()
                .position(|(id, _)| *id == tid)
                .map(|pos| errs.swap_remove(pos).1)
        };
        if let Some(exc) = stale {
            Python::attach(|_| drop(exc));
        }
        Ok(guard)
    }

    /// Store a normalized Python exception and return the sentinel error for the trait.
    ///
    /// A call that runs the evaluator in a callback scope, such as tracking the
    /// path, raises the exception itself; otherwise it waits here for
    /// `map_path_error`.
    fn store_error(&self, py: Python<'_>, error: PyErr) -> PathError {
        let message = error.to_string();
        let Err(error) = record_callback_failure(error) else {
            return PathError::EvaluatorError { message };
        };
        let exc = error.into_value(py);
        let tid = std::thread::current().id();
        let prev = {
            let mut guard = self
                .pending_error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(entry) = guard.iter_mut().find(|(id, _)| *id == tid) {
                Some(std::mem::replace(&mut entry.1, exc))
            } else {
                guard.push((tid, exc));
                None
            }
        };
        drop(prev);
        PathError::EvaluatorError { message }
    }

    /// Take the normalized Python exception raised on the calling thread, if any.
    fn take_pending_error(&self) -> Option<Py<PyBaseException>> {
        let tid = std::thread::current().id();
        let mut guard = self
            .pending_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .iter()
            .position(|(id, _)| *id == tid)
            .map(|pos| guard.swap_remove(pos).1)
    }

    /// Non-blockingly visit stored Python references during GC traversal.
    fn try_visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Ok(guard) = self.evaluator.try_read() {
            visit.call(guard.as_ref())?;
        }
        if let Ok(guard) = self.pending_error.try_lock() {
            for (_, exc) in guard.iter() {
                visit.call(exc)?;
            }
        }
        Ok(())
    }

    /// Non-blockingly clear stored Python references during GC teardown.
    fn try_clear(&self) {
        let cleared_eval = if let Ok(mut guard) = self.evaluator.try_write() {
            guard.take()
        } else {
            None
        };
        let cleared_errs = if let Ok(mut guard) = self.pending_error.try_lock() {
            std::mem::take(&mut *guard)
        } else {
            Vec::new()
        };
        drop(cleared_eval);
        drop(cleared_errs);
    }

    /// Call a Python method returning only `q` and copy it into the Rust buffer.
    fn call_evaluate_q(
        &self,
        method_name: &str,
        s: &[f64],
        q: &mut [f64],
    ) -> Result<(), PathError> {
        let _active_guard = self.try_enter()?;
        Python::attach(|py| -> Result<(), PathError> {
            let result = (|| -> PyResult<()> {
                let evaluator = self.clone_evaluator(py)?;
                let s_array = PyArray1::from_slice(py, s);
                let result = evaluator.bind(py).call_method1(method_name, (&s_array,))?;
                let q_array = callback_array(method_name, "q", &result)?;
                copy_callback_matrix_to_buffer(method_name, "q", q_array, self, s.len(), q)
            })();
            result.map_err(|error| self.store_error(py, error))
        })
    }

    /// Call a Python method returning `q`, `dq`, and `ddq`.
    fn call_evaluate_up_to_2nd(
        &self,
        method_name: &str,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
    ) -> Result<(), PathError> {
        let _active_guard = self.try_enter()?;
        Python::attach(|py| -> Result<(), PathError> {
            let result = (|| -> PyResult<()> {
                let evaluator = self.clone_evaluator(py)?;
                let s_array = PyArray1::from_slice(py, s);
                let result = evaluator.bind(py).call_method1(method_name, (&s_array,))?;
                let tuple = callback_tuple(method_name, &result, 3)?;

                let q_item = tuple.get_item(0)?;
                let q_array = callback_array(method_name, "q", &q_item)?;
                copy_callback_matrix_to_buffer(method_name, "q", q_array, self, s.len(), q)?;

                let dq_item = tuple.get_item(1)?;
                let dq_array = callback_array(method_name, "dq", &dq_item)?;
                copy_callback_matrix_to_buffer(method_name, "dq", dq_array, self, s.len(), dq)?;

                let ddq_item = tuple.get_item(2)?;
                let ddq_array = callback_array(method_name, "ddq", &ddq_item)?;
                copy_callback_matrix_to_buffer(method_name, "ddq", ddq_array, self, s.len(), ddq)
            })();
            result.map_err(|error| self.store_error(py, error))
        })
    }

    /// Call a Python method returning `q`, `dq`, `ddq`, and `dddq`.
    fn call_evaluate_up_to_3rd(
        &self,
        method_name: &str,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
        dddq: &mut [f64],
    ) -> Result<(), PathError> {
        let _active_guard = self.try_enter()?;
        Python::attach(|py| -> Result<(), PathError> {
            let result = (|| -> PyResult<()> {
                let evaluator = self.clone_evaluator(py)?;
                let s_array = PyArray1::from_slice(py, s);
                let result = evaluator.bind(py).call_method1(method_name, (&s_array,))?;
                let tuple = callback_tuple(method_name, &result, 4)?;

                let q_item = tuple.get_item(0)?;
                let q_array = callback_array(method_name, "q", &q_item)?;
                copy_callback_matrix_to_buffer(method_name, "q", q_array, self, s.len(), q)?;

                let dq_item = tuple.get_item(1)?;
                let dq_array = callback_array(method_name, "dq", &dq_item)?;
                copy_callback_matrix_to_buffer(method_name, "dq", dq_array, self, s.len(), dq)?;

                let ddq_item = tuple.get_item(2)?;
                let ddq_array = callback_array(method_name, "ddq", &ddq_item)?;
                copy_callback_matrix_to_buffer(method_name, "ddq", ddq_array, self, s.len(), ddq)?;

                let dddq_item = tuple.get_item(3)?;
                let dddq_array = callback_array(method_name, "dddq", &dddq_item)?;
                copy_callback_matrix_to_buffer(
                    method_name,
                    "dddq",
                    dddq_array,
                    self,
                    s.len(),
                    dddq,
                )
            })();
            result.map_err(|error| self.store_error(py, error))
        })
    }
}

/// Python evaluator that supports explicit derivatives up to second order.
struct PyCallbackPathEvaluator2nd {
    /// Shared callback state and pending-error slot.
    state: Arc<PyCallbackState>,
}

impl PyCallbackPathEvaluator2nd {
    /// Check that Rust core output buffers match the stored evaluator dimension.
    fn check_output_len(&self, s: &[f64], buffers: &[&[f64]]) -> Result<(), PathError> {
        let Some(expected) = self.state.dim.checked_mul(s.len()) else {
            return Err(PathError::DimensionMismatch);
        };
        if buffers.iter().any(|buffer| buffer.len() != expected) {
            return Err(PathError::DimensionMismatch);
        }
        Ok(())
    }
}

impl PathEvaluator2nd for PyCallbackPathEvaluator2nd {
    /// Return the evaluator dimension captured during Python construction.
    fn dim(&self) -> usize {
        self.state.dim
    }

    /// Evaluate `q`, using the optional Python shortcut when present.
    fn evaluate_q(&self, s: &[f64], q: &mut [f64]) -> Result<(), PathError> {
        self.check_output_len(s, &[q])?;
        if self.state.has_evaluate_q {
            self.state.call_evaluate_q("evaluate_q", s, q)
        } else {
            let mut dq = try_alloc_zeroed_vec(q.len())?;
            let mut ddq = try_alloc_zeroed_vec(q.len())?;
            self.evaluate_up_to_2nd(s, q, &mut dq, &mut ddq)
        }
    }

    /// Evaluate `q`, `dq`, and `ddq` through the required Python callback.
    fn evaluate_up_to_2nd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
    ) -> Result<(), PathError> {
        self.check_output_len(s, &[q, dq, ddq])?;
        self.state
            .call_evaluate_up_to_2nd("evaluate_up_to_2nd", s, q, dq, ddq)
    }
}

/// Python evaluator that supports explicit derivatives up to third order.
struct PyCallbackPathEvaluator3rd {
    /// Shared callback state and pending-error slot.
    state: Arc<PyCallbackState>,
}

impl PyCallbackPathEvaluator3rd {
    /// Check that Rust core output buffers match the stored evaluator dimension.
    fn check_output_len(&self, s: &[f64], buffers: &[&[f64]]) -> Result<(), PathError> {
        let Some(expected) = self.state.dim.checked_mul(s.len()) else {
            return Err(PathError::DimensionMismatch);
        };
        if buffers.iter().any(|buffer| buffer.len() != expected) {
            return Err(PathError::DimensionMismatch);
        }
        Ok(())
    }
}

impl PathEvaluator2nd for PyCallbackPathEvaluator3rd {
    /// Return the evaluator dimension captured during Python construction.
    fn dim(&self) -> usize {
        self.state.dim
    }

    /// Evaluate `q`, falling back from `evaluate_q` to higher-order callbacks.
    fn evaluate_q(&self, s: &[f64], q: &mut [f64]) -> Result<(), PathError> {
        self.check_output_len(s, &[q])?;
        if self.state.has_evaluate_q {
            self.state.call_evaluate_q("evaluate_q", s, q)
        } else if self.state.has_evaluate_up_to_2nd {
            let mut dq = try_alloc_zeroed_vec(q.len())?;
            let mut ddq = try_alloc_zeroed_vec(q.len())?;
            self.evaluate_up_to_2nd(s, q, &mut dq, &mut ddq)
        } else {
            let mut dq = try_alloc_zeroed_vec(q.len())?;
            let mut ddq = try_alloc_zeroed_vec(q.len())?;
            let mut dddq = try_alloc_zeroed_vec(q.len())?;
            self.evaluate_up_to_3rd(s, q, &mut dq, &mut ddq, &mut dddq)
        }
    }

    /// Evaluate up to second order, optionally falling back to the third-order callback.
    fn evaluate_up_to_2nd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
    ) -> Result<(), PathError> {
        self.check_output_len(s, &[q, dq, ddq])?;
        if self.state.has_evaluate_up_to_2nd {
            self.state
                .call_evaluate_up_to_2nd("evaluate_up_to_2nd", s, q, dq, ddq)
        } else {
            let mut dddq = try_alloc_zeroed_vec(q.len())?;
            self.evaluate_up_to_3rd(s, q, dq, ddq, &mut dddq)
        }
    }
}

/// Fallibly allocate a zero-filled scratch buffer for higher-order fallback evaluation.
fn try_alloc_zeroed_vec(len: usize) -> Result<Vec<f64>, PathError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| PathError::EvaluatorError {
            message: format!("failed to allocate evaluation buffer of {len} elements"),
        })?;
    out.resize(len, 0.0);
    Ok(out)
}

impl PathEvaluator3rd for PyCallbackPathEvaluator3rd {
    /// Evaluate all derivative orders through the required Python callback.
    fn evaluate_up_to_3rd(
        &self,
        s: &[f64],
        q: &mut [f64],
        dq: &mut [f64],
        ddq: &mut [f64],
        dddq: &mut [f64],
    ) -> Result<(), PathError> {
        self.check_output_len(s, &[q, dq, ddq, dddq])?;
        self.state
            .call_evaluate_up_to_3rd("evaluate_up_to_3rd", s, q, dq, ddq, dddq)
    }
}

/// Extract an evaluator dimension from a `dim` attribute or zero-argument method.
fn evaluator_dim(evaluator: &Bound<'_, PyAny>) -> PyResult<usize> {
    let dim_obj = evaluator.getattr("dim").map_err(|error| {
        if error.is_instance_of::<PyAttributeError>(evaluator.py()) {
            PyValueError::new_err(
                "path evaluator must define `dim` as a positive integer attribute or method",
            )
        } else {
            error
        }
    })?;
    let dim = if dim_obj.is_callable() {
        dim_obj.call0()?.extract::<usize>()?
    } else {
        dim_obj.extract::<usize>()?
    };

    if dim == 0 {
        return Err(PyValueError::new_err(
            "path evaluator `dim` must be a positive integer",
        ));
    }

    Ok(dim)
}

/// Ensure that a Python evaluator provides a required method.
fn ensure_evaluator_method(
    evaluator: &Bound<'_, PyAny>,
    method_name: &str,
    constructor_name: &str,
) -> PyResult<()> {
    if has_callable_evaluator_method(evaluator, method_name)? {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "`Path.{constructor_name}` evaluator must define `{method_name}(s)`"
        )))
    }
}

/// Check whether an evaluator attribute exists and is callable.
fn has_callable_evaluator_method(
    evaluator: &Bound<'_, PyAny>,
    method_name: &str,
) -> PyResult<bool> {
    if !evaluator.hasattr(method_name)? {
        return Ok(false);
    }

    Ok(evaluator.getattr(method_name)?.is_callable())
}

/// Cast a callback return object to a fixed-length [`PyTuple`].
fn callback_tuple<'py>(
    method_name: &str,
    result: &'py Bound<'py, PyAny>,
    expected_len: usize,
) -> PyResult<&'py Bound<'py, PyTuple>> {
    let tuple = result.cast::<PyTuple>().map_err(|_| {
        PyValueError::new_err(format!(
            "`{method_name}` must return a tuple of {expected_len} array-like values"
        ))
    })?;

    if tuple.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "`{method_name}` must return a tuple of {expected_len} array-like values; got {}",
            tuple.len()
        )));
    }

    Ok(tuple)
}

/// Extract one callback output field as a copied two-dimensional `float64` array.
fn callback_array(
    method_name: &str,
    field_name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize, Vec<f64>)> {
    array_like_to_vec2_f64(
        &format!("`{method_name}` return field `{field_name}`"),
        value,
    )
}

/// Copy one Python callback matrix into a Rust column-major evaluator buffer.
fn copy_callback_matrix_to_buffer(
    method_name: &str,
    field_name: &str,
    array: (usize, usize, Vec<f64>),
    state: &PyCallbackState,
    n_samples: usize,
    output: &mut [f64],
) -> PyResult<()> {
    let (expected_rows, expected_cols) =
        callback_expected_shape(state.layout, state.dim, n_samples);
    let (rows, cols, data) = array;
    if (rows, cols) != (expected_rows, expected_cols) {
        return Err(PyValueError::new_err(format!(
            "`{method_name}` returned `{field_name}` with shape ({rows}, {cols}); expected shape ({expected_rows}, {expected_cols})"
        )));
    }
    if output.len() != data.len() {
        return Err(PyValueError::new_err(format!(
            "`{method_name}` output buffer length mismatch for `{field_name}`"
        )));
    }
    if !data.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "`{method_name}` returned non-finite values in `{field_name}`"
        )));
    }

    match state.layout {
        PyMatrixLayout::SampleMajor => {
            output.copy_from_slice(&data);
        }
        PyMatrixLayout::DimMajor => {
            for dim in 0..state.dim {
                for sample in 0..n_samples {
                    output[dim + sample * state.dim] = data[dim * n_samples + sample];
                }
            }
        }
    }

    Ok(())
}

/// Return the Python callback matrix shape for a given layout.
fn callback_expected_shape(layout: PyMatrixLayout, dim: usize, n_samples: usize) -> (usize, usize) {
    match layout {
        PyMatrixLayout::SampleMajor => (n_samples, dim),
        PyMatrixLayout::DimMajor => (dim, n_samples),
    }
}

/// Return the canonical Python token for a `MatrixLayout` value.
fn layout_token(layout: PyMatrixLayout) -> &'static str {
    match layout {
        PyMatrixLayout::SampleMajor => "sample_major",
        PyMatrixLayout::DimMajor => "dim_major",
    }
}

/// Parse a Python value accepted by the `out_of_range` property setter.
fn parse_out_of_range(value: &Bound<'_, PyAny>) -> PyResult<PyOutOfRangeMode> {
    if value.is_none() {
        return Ok(PyOutOfRangeMode::Error);
    }

    if let Ok(mode) = value.extract::<PyOutOfRangeMode>() {
        return Ok(mode);
    }

    if let Ok(text) = value.extract::<&str>() {
        return match normalize_token(text).as_str() {
            "error" => Ok(PyOutOfRangeMode::Error),
            "clamp" => Ok(PyOutOfRangeMode::Clamp),
            _ => Err(PyValueError::new_err(
                "`out_of_range` must be OutOfRangeMode.ERROR, OutOfRangeMode.CLAMP, \"error\", or \"clamp\"",
            )),
        };
    }

    Err(PyValueError::new_err(
        "`out_of_range` must be an OutOfRangeMode value or a string",
    ))
}

/// Parse a Python value accepted by the `parametrization` property setter.
fn parse_parametrization(value: &Bound<'_, PyAny>) -> PyResult<PyParametrization> {
    if value.is_none() {
        return Ok(PyParametrization::Uniform);
    }

    if let Ok(parametrization) = value.extract::<PyParametrization>() {
        return Ok(parametrization);
    }

    if let Ok(text) = value.extract::<&str>() {
        return match normalize_token(text).as_str() {
            "uniform" => Ok(PyParametrization::Uniform),
            _ => Err(PyValueError::new_err(
                "`parametrization` must be Parametrization.UNIFORM or \"uniform\"",
            )),
        };
    }

    Err(PyValueError::new_err(
        "`parametrization` must be a Parametrization value or a string",
    ))
}

/// Normalize user-facing option strings for lenient matching.
///
/// The parser accepts case differences and hyphen/underscore spelling
/// differences while still keeping the documented spelling canonical.
fn normalize_token(text: &str) -> String {
    text.trim().to_ascii_lowercase().replace('-', "_")
}

/// Reject ambiguous calls that pass both `config` and direct spline keywords.
fn ensure_default_direct_config(config: &PySplineConfig) -> PyResult<()> {
    let has_non_default = config.order != 5
        || config.s_min != 0.0
        || config.s_max != 1.0
        || config.out_of_range != PyOutOfRangeMode::Error
        || config.parametrization != PyParametrization::Uniform
        || config.start_state.is_some()
        || config.end_state.is_some();

    if has_non_default {
        return Err(PyValueError::new_err(
            "pass either a `SplineConfig` object or direct spline keyword options, not both",
        ));
    }

    Ok(())
}

/// Reject ambiguous calls that pass both `config` and direct smoothing keywords.
fn ensure_default_direct_smoothing_config(config: &PySmoothingConfig) -> PyResult<()> {
    let default_tolerance =
        matches!(config.tolerance, RustSmoothingTolerance::Uniform(value) if value == 0.001);
    let has_non_default = !default_tolerance
        || config.axes.is_some()
        || config.parameters.is_some()
        || config.max_refinements != 20
        || config.max_segments != 20_000
        || config.out_of_range != PyOutOfRangeMode::Error;

    if has_non_default {
        return Err(PyValueError::new_err(
            "pass either a `SmoothingConfig` object or direct smoothing keyword options, not both",
        ));
    }

    Ok(())
}

/// Parse a smoothing tolerance from a scalar or a one-dimensional array.
///
/// A zero-dimensional value becomes a uniform tolerance and a one-dimensional
/// value becomes per-axis tolerances. `None` selects the default `0.001`.
fn parse_smoothing_tolerance(value: &Bound<'_, PyAny>) -> PyResult<RustSmoothingTolerance> {
    if value.is_none() {
        return Ok(RustSmoothingTolerance::Uniform(0.001));
    }

    let message = "`tolerance` must be a float or a one-dimensional float64 array";
    let (raw, ndim) = as_real_ndarray("tolerance", value)?;
    match ndim {
        0 => {
            let scalar_obj = require_contiguous_aligned_float64("tolerance", &raw)
                .map_err(|error| map_nonfatal_array_err(value.py(), error, message))?;
            let val = scalar_obj
                .call_method0("item")?
                .extract::<f64>()
                .map_err(|error| map_nonfatal_array_err(value.py(), error, message))?;
            Ok(RustSmoothingTolerance::Uniform(val))
        }
        1 => Ok(RustSmoothingTolerance::PerAxis(ndarray_to_vec_f64(
            "tolerance",
            &raw,
            ndim,
        )?)),
        _ => Err(PyValueError::new_err(message)),
    }
}

/// Convert ordinary Python conversion errors while preserving interrupts and allocation failures.
fn map_nonfatal_array_err(py: Python<'_>, error: PyErr, message: &str) -> PyErr {
    if error.is_instance_of::<PyKeyboardInterrupt>(py) || error.is_instance_of::<PyMemoryError>(py)
    {
        error
    } else {
        PyValueError::new_err(message.to_owned())
    }
}

/// Convert an optional Python axis sequence into 0-based axis indices.
fn optional_smoothing_axes(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<usize>>> {
    match value {
        Some(value) if !value.is_none() => value
            .extract::<Vec<usize>>()
            .map(Some)
            .map_err(|error| {
                map_nonfatal_array_err(
                    value.py(),
                    error,
                    "`axes` must be None or a sequence of nonnegative integers",
                )
            }),
        _ => Ok(None),
    }
}

/// Convert optional Python waypoint parameters into an owned vector.
fn optional_smoothing_parameters(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    match value {
        Some(value) if !value.is_none() => array_like_to_vec_f64("parameters", value).map(Some),
        _ => Ok(None),
    }
}

/// Convert an optional Python boundary-state array into an optional [`DMatrix`].
fn optional_boundary_matrix(
    name: &str,
    array: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<DMatrix<f64>>> {
    array
        .map(|array| c_contiguous_matrix_to_dmatrix(name, array))
        .transpose()
}

/// Parse a boundary-state property assignment from Python.
///
/// `None` clears the stored matrix; otherwise the value must be convertible to
/// a two-dimensional `float64` array.
fn parse_optional_boundary_value(
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<DMatrix<f64>>> {
    if value.is_none() {
        return Ok(None);
    }

    optional_boundary_matrix(name, Some(value))
}

/// Convert an ArrayLike two-dimensional value into [`DMatrix`].
///
/// The shape is preserved exactly. This is appropriate for boundary derivative
/// matrices, whose Python and Rust layouts are both documented as `(dim, m)`.
fn c_contiguous_matrix_to_dmatrix(name: &str, value: &Bound<'_, PyAny>) -> PyResult<DMatrix<f64>> {
    let (rows, cols, data) = array_like_to_vec2_f64(name, value)?;
    if !data.iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "`{name}` entries must be finite"
        )));
    }
    try_row_major_to_dmatrix(rows, cols, &data)
}

/// Convert Python waypoint arrays into the Rust core `(dim, n_points)` layout.
///
/// With `SampleMajor`, the input is interpreted as `(n_points, dim)` and
/// transposed into a [`DMatrix`]. With `DimMajor`, the input shape is already the
/// Rust-facing `(dim, n_points)` contract.
fn waypoints_to_dmatrix(
    name: &str,
    value: &Bound<'_, PyAny>,
    layout: PyMatrixLayout,
) -> PyResult<DMatrix<f64>> {
    let (rows, cols, data) = array_like_to_vec2_f64(name, value)?;
    if !data.iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "`{name}` entries must be finite"
        )));
    }

    match layout {
        PyMatrixLayout::SampleMajor => Ok(DMatrix::from_vec(cols, rows, data)),
        PyMatrixLayout::DimMajor => try_row_major_to_dmatrix(rows, cols, &data),
    }
}

/// Convert Rust [`crate::path::PathDerivatives`] into Python `PathDerivatives`.
fn path_derivatives_to_python(
    py: Python<'_>,
    out: crate::path::PathDerivatives,
    layout: PyMatrixLayout,
) -> PyResult<PyPathDerivatives> {
    let q = matrix_to_pyarray2(py, &out.q, layout)?.unbind();
    let dq = optional_matrix_to_pyarray2(py, out.dq.as_ref(), layout)?.map(Bound::unbind);
    let ddq = optional_matrix_to_pyarray2(py, out.ddq.as_ref(), layout)?.map(Bound::unbind);
    let dddq = optional_matrix_to_pyarray2(py, out.dddq.as_ref(), layout)?.map(Bound::unbind);

    Ok(PyPathDerivatives { q, dq, ddq, dddq })
}

/// Convert an optional boundary [`DMatrix`] to a Python [`PyArray2`].
///
/// Boundary matrices are always exposed in `(dim, m)` layout
/// because they are configuration data rather than sampled trajectory output.
fn optional_boundary_matrix_to_pyarray2<'py>(
    py: Python<'py>,
    matrix: Option<&DMatrix<f64>>,
) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
    matrix
        .map(|matrix| matrix_to_pyarray2(py, matrix, PyMatrixLayout::DimMajor))
        .transpose()
}

/// Convert an optional derivative [`DMatrix`] to a Python [`PyArray2`].
fn optional_matrix_to_pyarray2<'py>(
    py: Python<'py>,
    matrix: Option<&DMatrix<f64>>,
    layout: PyMatrixLayout,
) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
    matrix
        .map(|matrix| matrix_to_pyarray2(py, matrix, layout))
        .transpose()
}

/// Convert a Rust [`DMatrix`] into a C-contiguous [`PyArray2`].
///
/// Rust matrices arrive as `(dim, n_samples)`. `SampleMajor` produces
/// `(n_samples, dim)` for Python users; `DimMajor` preserves `(dim, n_samples)`.
pub(crate) fn matrix_to_pyarray2<'py>(
    py: Python<'py>,
    matrix: &DMatrix<f64>,
    layout: PyMatrixLayout,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = matrix.nrows();
    let cols = matrix.ncols();
    let (out_rows, out_cols) = match layout {
        PyMatrixLayout::SampleMajor => (cols, rows),
        PyMatrixLayout::DimMajor => (rows, cols),
    };
    let array = PyArray2::<f64>::zeros(py, [out_rows, out_cols], false);

    {
        let mut writable = array.readwrite();
        let data = writable.as_slice_mut().map_err(|_| {
            PyValueError::new_err("failed to create a contiguous NumPy output array")
        })?;

        match layout {
            PyMatrixLayout::SampleMajor => {
                for sample in 0..cols {
                    for dim in 0..rows {
                        data[sample * out_cols + dim] = matrix[(dim, sample)];
                    }
                }
            }
            PyMatrixLayout::DimMajor => {
                for dim in 0..rows {
                    for sample in 0..cols {
                        data[dim * out_cols + sample] = matrix[(dim, sample)];
                    }
                }
            }
        }
    }

    Ok(array)
}
