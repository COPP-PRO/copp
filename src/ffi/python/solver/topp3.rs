//! Python wrappers for TOPP3 problem descriptors and solvers.

use super::clarabel::{PyClarabelOptions, PyCopp3ClarabelResult, clarabel_options_or_default};
use crate::diag::CoppError;
use crate::ffi::python::array::array_like_to_vec_f64;
use crate::ffi::python::interpolation::PyProfile3rd;
use crate::ffi::python::robot::{ProblemInputArg, SharedInput, detach_with_callbacks};
use crate::solver::copp2_socp::ClarabelOptions as RustClarabelOptions;
use crate::solver::topp3_lp::{
    LinearizationModeTopp3, Topp3Problem, Topp3ProblemBuilder as Topp3ProblemBuilder3,
    topp3_lp as rust_topp3_lp, topp3_lp_expert_with_info as rust_topp3_lp_expert,
};
use crate::solver::topp3_socp::{
    topp3_socp as rust_topp3_socp, topp3_socp_expert_with_info as rust_topp3_socp_expert,
};
use numpy::PyArray1;
use pyo3::Borrowed;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::{PyTraverseError, PyVisit};
use std::sync::Arc;

// The docstring of the Python module `copp_py.solver.topp3_lp`, which takes it
// from `_native._doc_solver_topp3_lp`.
/// TOPP3 linear-objective approximation backed by Clarabel.
#[pymodule(submodule, name = "_doc_solver_topp3_lp")]
mod solver_topp3_lp_doc {}


// The docstring of the Python module `copp_py.solver.topp3_socp`, which takes
// it from `_native._doc_solver_topp3_socp`.
/// TOPP3 SOCP solver backed by Clarabel.
#[pymodule(submodule, name = "_doc_solver_topp3_socp")]
mod solver_topp3_socp_doc {}

/// Register TOPP3 problem and solver APIs.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTopp3Problem>()?;
    m.add_function(wrap_pyfunction!(topp3_lp, m)?)?;
    m.add_function(wrap_pyfunction!(topp3_lp_expert, m)?)?;
    m.add_function(wrap_pyfunction!(topp3_socp, m)?)?;
    m.add_function(wrap_pyfunction!(topp3_socp_expert, m)?)?;
    m.add_wrapped(pyo3::wrap_pymodule!(solver_topp3_lp_doc))?;
    m.add_wrapped(pyo3::wrap_pymodule!(solver_topp3_socp_doc))?;
    Ok(())
}

/// Internal parser for `usize | tuple[usize, usize]` stationary-bound settings.
#[derive(Clone, Copy)]
pub(super) struct NumStationaryMaxArg(
    /// Parsed `(start, end)` stationary upper bounds.
    pub(super) (usize, usize),
);

impl FromPyObject<'_, '_> for NumStationaryMaxArg {
    /// [`PyErr`] returned when parsing fails.
    type Error = PyErr;

    /// Parse a symmetric integer shorthand or an explicit pair.
    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        if let Ok(value) = obj.extract::<usize>() {
            return Ok(Self((value, value)));
        }

        if let Ok(pair) = obj.extract::<(usize, usize)>() {
            return Ok(Self(pair));
        }

        Err(PyValueError::new_err(
            "`num_stationary_max` must be an integer or a pair of integers",
        ))
    }
}

/// Copy an optional `b_linearization` profile.
///
/// `None` and an empty profile both select direct linearization. The length
/// match against `a_linearization` is checked by the Rust problem builder.
pub(super) fn b_linearization_to_vec(
    b_linearization: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<f64>>> {
    let Some(b_linearization) = b_linearization else {
        return Ok(None);
    };
    let b_linearization = array_like_to_vec_f64("b_linearization", b_linearization)?;
    if b_linearization.is_empty() {
        return Ok(None);
    }
    Ok(Some(b_linearization))
}

/// Select the third-order linearization mode implied by `b_linearization`.
pub(super) fn linearization_mode(b_linearization: Option<&[f64]>) -> LinearizationModeTopp3<'_> {
    b_linearization.map_or(
        LinearizationModeTopp3::Direct,
        LinearizationModeTopp3::GivenFeasibleAdaptive,
    )
}

/// Copy an optional `amax_substitute` profile.
///
/// The problem builder checks that it has one value per station of the
/// problem and no `NaN` or negative value.
pub(super) fn amax_substitute_to_vec(
    amax_substitute: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Arc<[f64]>>> {
    amax_substitute
        .map(|values| array_like_to_vec_f64("amax_substitute", values).map(Arc::from))
        .transpose()
}

/// Python descriptor for a TOPP3 problem.
///
/// The descriptor keeps a reference to ``input`` and owned copies of the
/// profiles. Construction builds and linearizes the problem once to check it.
/// The rows are only read, and each solver call linearizes again.
///
/// Parameters
/// ----------
/// input : Constraints | tuple[PathInstance, Constraints]
///     The constraint rows, alone or as the pair ``(instance, constraints)``
///     with the path instance whose stations they describe. With the pair,
///     the problem also checks that the path is regular enough to be
///     time-parameterized. The instance must cover the stations of the
///     problem, with equal station ids at equal path parameters.
/// a_linearization : ArrayLike
///     Reference profile of ``a = (ds/dt)^2``, one value per station, around
///     which the third-order constraints are linearized, such as a TOPP2
///     profile. Its length sets the last station of the problem,
///     ``idx_s_start + len(a_linearization) - 1``.
/// idx_s_start : int, default=0
///     Station id of the first station of the problem.
/// a_boundary : tuple[float, float], default=(0.0, 0.0)
///     Values of ``a`` at the first and the last station.
/// b_boundary : tuple[float, float], default=(0.0, 0.0)
///     Values of ``b = d2s/dt2`` at the first and the last station.
/// num_stationary_max : int | tuple[int, int], default=1
///     Number of station intervals next to an end at rest, ``a = b = 0``,
///     that are modeled with constant ``d3s/dt3``; an end in motion has none.
///     One integer applies to both ends, a pair is ``(start, final)``. The
///     default is recommended.
/// a_linearization_floor : float, default=1e-10
///     Positive lower limit of the denominators when linearizing near
///     ``a = 0``.
/// b_linearization : ArrayLike | None, default=None
///     The ``b`` of the solved third-order profile whose ``a`` is
///     ``a_linearization``, with the same length. Each third-order row is
///     then anchored adaptively at ``(a_linearization, b_linearization)``.
///     This is recommended when ``a`` spans a wide range, and above all when
///     it comes close to zero; on profiles well away from zero, direct
///     linearization is cheaper and gives nearly the same result. The ``b``
///     of a TOPP2 profile is discretized differently and must not be used.
///     ``None`` or an empty array keeps direct linearization.
/// amax_substitute : ArrayLike | None, default=None
///     First-order upper bounds that replace those of the rows, one value per
///     station: ``a[k] <= amax_substitute[k]`` at station ``idx_s_start + k``.
///     A common choice is a TOPP2-RA profile, which tightens the linearized
///     third-order rows. The rows do not change, and
///     ``Constraints.exceed_topp3`` keeps checking their own bounds. A value
///     must not be ``NaN`` or negative.
/// path_regularity_tol : float | None, default=None
///     Tolerance of the path regularity check: finite and non-negative, or
///     ``inf`` to skip the check. ``None`` uses the tolerance of the path
///     instance. Without a path instance there is no check.
///
/// Raises
/// ------
/// TypeError
///     If ``input`` is neither a ``Constraints`` object nor a
///     ``(PathInstance, Constraints)`` tuple.
/// ValueError
///     If a profile does not convert to a one-dimensional float64 array, or
///     ``num_stationary_max`` is neither an integer nor a pair.
/// CoppError
///     If the problem is invalid for the current rows or cannot be
///     linearized, the path instance does not match the constraints, or the
///     path is not regular.
///
/// Examples
/// --------
/// Linearize around a TOPP2 profile ``a_seed``, which also tightens the
/// first-order bounds::
///
///     problem = copp.solver.topp3_lp.Problem(
///         (instance, constraints),
///         a_seed,
///         a_boundary=(0.0, 0.0),
///         b_boundary=(0.0, 0.0),
///         amax_substitute=a_seed,
///     )
#[pyclass(name = "Topp3Problem", module = "copp_py._native")]
pub(crate) struct PyTopp3Problem {
    /// The input the problem reads: constraint rows, alone or with their path
    /// instance.
    input: ProblemInputArg,
    /// Tolerance of the path regularity check, if it replaces the one of the
    /// path instance.
    path_regularity_tol: Option<f64>,
    /// Shared reference profile used to linearize third-order constraints.
    a_linearization: Arc<[f64]>,
    /// Start station index of the optimization interval.
    idx_s_start: usize,
    /// Boundary values `(a_start, a_final)`.
    a_boundary: (f64, f64),
    /// Boundary values `(b_start, b_final)`.
    b_boundary: (f64, f64),
    /// User-input upper bound of stationary intervals at `(start, end)`.
    num_stationary_max: (usize, usize),
    /// Denominator floor for stable third-order linearization.
    a_linearization_floor: f64,
    /// Optional shared feasible `b` profile selecting adaptive linearization.
    b_linearization: Option<Arc<[f64]>>,
    /// Optional first-order upper bounds replacing those of the rows.
    amax_substitute: Option<Arc<[f64]>>,
}

#[pymethods]
impl PyTopp3Problem {
    /// Create the descriptor and check it on the current rows.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(
        signature = (input, a_linearization, *, idx_s_start = 0, a_boundary = (0.0, 0.0), b_boundary = (0.0, 0.0), num_stationary_max = NumStationaryMaxArg((1, 1)), a_linearization_floor = 1.0e-10, b_linearization = None, amax_substitute = None, path_regularity_tol = None),
        text_signature = "(input, a_linearization, *, idx_s_start=0, a_boundary=(0.0, 0.0), b_boundary=(0.0, 0.0), num_stationary_max=1, a_linearization_floor=1e-10, b_linearization=None, amax_substitute=None, path_regularity_tol=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        a_linearization: &Bound<'_, PyAny>,
        idx_s_start: usize,
        a_boundary: (f64, f64),
        b_boundary: (f64, f64),
        num_stationary_max: NumStationaryMaxArg,
        a_linearization_floor: f64,
        b_linearization: Option<&Bound<'_, PyAny>>,
        amax_substitute: Option<&Bound<'_, PyAny>>,
        path_regularity_tol: Option<f64>,
    ) -> PyResult<Self> {
        let input = ProblemInputArg::new(input)?;
        let a_linearization = Arc::from(array_like_to_vec_f64("a_linearization", a_linearization)?);
        let b_linearization = b_linearization_to_vec(b_linearization)?.map(Arc::from);
        let amax_substitute = amax_substitute_to_vec(amax_substitute)?;
        let problem = Self {
            input,
            path_regularity_tol,
            a_linearization,
            idx_s_start,
            a_boundary,
            b_boundary,
            num_stationary_max: num_stationary_max.0,
            a_linearization_floor,
            b_linearization,
            amax_substitute,
        };
        problem.validate(py)?;
        Ok(problem)
    }

    /// The ``Constraints`` object or the ``(PathInstance, Constraints)`` tuple
    /// that this problem reads, as given at construction.
    #[getter]
    fn input(&self, py: Python<'_>) -> Py<PyAny> {
        self.input.object(py)
    }

    /// Tolerance of the path regularity check given at construction, or
    /// ``None`` when the problem uses the tolerance of the path instance.
    #[getter]
    fn path_regularity_tol(&self) -> Option<f64> {
        self.path_regularity_tol
    }

    /// Expose the referenced input to Python's cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.visit(&visit)
    }

    /// Copy of the reference profile used to linearize the third-order
    /// constraints.
    #[getter]
    fn a_linearization<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.a_linearization)
    }

    /// Station id of the first station of the problem.
    #[getter]
    fn idx_s_start(&self) -> usize {
        self.idx_s_start
    }

    /// Station id of the last station,
    /// ``idx_s_start + len(a_linearization) - 1``.
    #[getter]
    fn idx_s_final(&self) -> usize {
        self.idx_s_start
            .saturating_add(self.a_linearization.len().saturating_sub(1))
    }

    /// Boundary values ``(a_start, a_final)``.
    #[getter]
    fn a_boundary(&self) -> (f64, f64) {
        self.a_boundary
    }

    /// Boundary values ``(b_start, b_final)``.
    #[getter]
    fn b_boundary(&self) -> (f64, f64) {
        self.b_boundary
    }

    /// Upper bounds on the stationary intervals as ``(start, final)``.
    #[getter]
    fn num_stationary_max(&self) -> (usize, usize) {
        self.num_stationary_max
    }

    /// Lower limit of the denominators of the third-order linearization.
    #[getter]
    fn a_linearization_floor(&self) -> f64 {
        self.a_linearization_floor
    }

    /// Copy of the ``b`` profile of the adaptive linearization, or ``None``.
    #[getter]
    fn b_linearization<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.b_linearization
            .as_deref()
            .map(|values| PyArray1::from_slice(py, values))
    }

    /// Copy of the substitute first-order upper bounds, or ``None``.
    #[getter]
    fn amax_substitute<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.amax_substitute
            .as_deref()
            .map(|values| PyArray1::from_slice(py, values))
    }

    /// Number of stations of the problem.
    #[getter]
    fn s_len(&self) -> usize {
        self.a_linearization.len()
    }

    /// Rebuild and linearize this TOPP3 problem to check it; nothing is stored.
    fn validate(&self, py: Python<'_>) -> PyResult<()> {
        self.solve_with(py, |_| Ok(()))
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "Topp3Problem(idx_s_start={}, s_len={}, a_boundary=({}, {}), b_boundary=({}, {}), num_stationary_max=({}, {}), a_linearization_floor={})",
            self.idx_s_start,
            self.a_linearization.len(),
            self.a_boundary.0,
            self.a_boundary.1,
            self.b_boundary.0,
            self.b_boundary.1,
            self.num_stationary_max.0,
            self.num_stationary_max.1,
            self.a_linearization_floor
        )
    }
}

impl PyTopp3Problem {
    /// Build and linearize the TOPP3 problem on the current rows and pass it
    /// to `f`, with the GIL released.
    fn solve_with<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&Topp3Problem<'_>) -> Result<R, CoppError> + Send,
    ) -> PyResult<R> {
        let input: SharedInput = self.input.share()?;
        let path_regularity_tol = self.path_regularity_tol;
        let a_linearization = Arc::clone(&self.a_linearization);
        let idx_s_start = self.idx_s_start;
        let a_boundary = self.a_boundary;
        let b_boundary = self.b_boundary;
        let num_stationary_max = self.num_stationary_max;
        let a_linearization_floor = self.a_linearization_floor;
        let b_linearization = self.b_linearization.clone();
        let amax_substitute = self.amax_substitute.clone();
        detach_with_callbacks(py, move || {
            let mut builder = Topp3ProblemBuilder3::new(
                input.input(),
                idx_s_start,
                &a_linearization,
                a_boundary,
                b_boundary,
            )
            .with_num_stationary_max_pair(num_stationary_max)
            .with_a_linearization_floor(a_linearization_floor)
            .with_linearization_mode(linearization_mode(b_linearization.as_deref()));
            if let Some(values) = amax_substitute.as_deref() {
                builder = builder.with_amax_substitute(values);
            }
            if let Some(tol) = path_regularity_tol {
                builder = builder.with_path_regularity_tol(tol);
            }
            let problem = builder.build_with_linearization()?;
            f(&problem)
        })
    }

    /// Solve this TOPP3 problem with the LP Clarabel backend.
    fn solve_topp3_lp(
        &self,
        py: Python<'_>,
        options: &RustClarabelOptions,
    ) -> PyResult<PyProfile3rd> {
        self.solve_with(py, |problem| rust_topp3_lp(problem, options))
            .map(PyProfile3rd::from_rust)
    }

    /// Solve this TOPP3 problem with expert LP Clarabel diagnostics.
    fn solve_topp3_lp_expert(
        &self,
        py: Python<'_>,
        options: &RustClarabelOptions,
    ) -> PyResult<PyCopp3ClarabelResult> {
        self.solve_with(py, |problem| {
            let expert = rust_topp3_lp_expert(problem, options)?;
            Ok(PyCopp3ClarabelResult::from_solution(
                expert.result,
                expert.solution,
                expert.linsolver,
                None,
            ))
        })
    }

    /// Solve this TOPP3 problem with the SOCP Clarabel backend.
    fn solve_topp3_socp(
        &self,
        py: Python<'_>,
        options: &RustClarabelOptions,
    ) -> PyResult<PyProfile3rd> {
        self.solve_with(py, |problem| rust_topp3_socp(problem, options))
            .map(PyProfile3rd::from_rust)
    }

    /// Solve this TOPP3 problem with expert SOCP Clarabel diagnostics.
    fn solve_topp3_socp_expert(
        &self,
        py: Python<'_>,
        options: &RustClarabelOptions,
    ) -> PyResult<PyCopp3ClarabelResult> {
        self.solve_with(py, |problem| {
            let expert = rust_topp3_socp_expert(problem, options)?;
            Ok(PyCopp3ClarabelResult::from_solution(
                expert.result,
                expert.solution,
                expert.linsolver,
                None,
            ))
        })
    }
}

/// Solve a TOPP3 problem with the Clarabel LP backend.
///
/// The result is the accepted profile. To inspect the raw Clarabel result,
/// use ``solve_expert``.
///
/// Parameters
/// ----------
/// problem : Topp3Problem
///     The problem, usually built on a path instance with a reference profile
///     ``a_linearization``.
/// options : ClarabelOptions | None, default=None
///     Clarabel options; ``None`` uses the defaults.
///
/// Returns
/// -------
/// Profile3rd
///     The third-order profile ``(a, b)``.
///
/// Raises
/// ------
/// CoppError
///     If the problem or the options are invalid for the current rows, the
///     solver setup fails, or the solver ends with a status that ``options``
///     does not accept.
#[pyfunction]
#[pyo3(signature = (problem, options = None), text_signature = "(problem, options=None)")]
fn topp3_lp<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyTopp3Problem>,
    options: Option<PyRef<'py, PyClarabelOptions>>,
) -> PyResult<PyProfile3rd> {
    let options = clarabel_options_or_default(options)?;
    problem.solve_topp3_lp(py, &options)
}

/// Solve a TOPP3 problem with the Clarabel LP backend and return its diagnostics.
///
/// Unlike ``solve``, ``solve_expert`` does not raise when the solver ends
/// with a status that ``options`` does not accept: inspect
/// ``result.solver_status``, and the profile is ``None``. Errors such as an
/// invalid problem or a failed solver setup still raise ``CoppError``.
///
/// Parameters
/// ----------
/// problem : Topp3Problem
///     The problem.
/// options : ClarabelOptions | None, default=None
///     Clarabel options; ``None`` uses the defaults.
///
/// Returns
/// -------
/// Copp3ClarabelResult
///     The accepted profile or ``None``, and the raw Clarabel status, vectors,
///     and residuals.
#[pyfunction]
#[pyo3(signature = (problem, options = None), text_signature = "(problem, options=None)")]
fn topp3_lp_expert<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyTopp3Problem>,
    options: Option<PyRef<'py, PyClarabelOptions>>,
) -> PyResult<PyCopp3ClarabelResult> {
    let options = clarabel_options_or_default(options)?;
    problem.solve_topp3_lp_expert(py, &options)
}

/// Solve a TOPP3 problem with the Clarabel SOCP backend.
///
/// The result is the accepted profile. To inspect the raw Clarabel result,
/// use ``solve_expert``.
///
/// Parameters
/// ----------
/// problem : Topp3Problem
///     The problem, usually built on a path instance with a reference profile
///     ``a_linearization``.
/// options : ClarabelOptions | None, default=None
///     Clarabel options; ``None`` uses the defaults.
///
/// Returns
/// -------
/// Profile3rd
///     The third-order profile ``(a, b)``.
///
/// Raises
/// ------
/// CoppError
///     If the problem or the options are invalid for the current rows, the
///     solver setup fails, or the solver ends with a status that ``options``
///     does not accept.
#[pyfunction]
#[pyo3(signature = (problem, options = None), text_signature = "(problem, options=None)")]
fn topp3_socp<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyTopp3Problem>,
    options: Option<PyRef<'py, PyClarabelOptions>>,
) -> PyResult<PyProfile3rd> {
    let options = clarabel_options_or_default(options)?;
    problem.solve_topp3_socp(py, &options)
}

/// Solve a TOPP3 problem with the Clarabel SOCP backend and return its diagnostics.
///
/// Unlike ``solve``, ``solve_expert`` does not raise when the solver ends
/// with a status that ``options`` does not accept: inspect
/// ``result.solver_status``, and the profile is ``None``. Errors such as an
/// invalid problem or a failed solver setup still raise ``CoppError``.
///
/// Parameters
/// ----------
/// problem : Topp3Problem
///     The problem.
/// options : ClarabelOptions | None, default=None
///     Clarabel options; ``None`` uses the defaults.
///
/// Returns
/// -------
/// Copp3ClarabelResult
///     The accepted profile or ``None``, and the raw Clarabel status, vectors,
///     and residuals.
#[pyfunction]
#[pyo3(signature = (problem, options = None), text_signature = "(problem, options=None)")]
fn topp3_socp_expert<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyTopp3Problem>,
    options: Option<PyRef<'py, PyClarabelOptions>>,
) -> PyResult<PyCopp3ClarabelResult> {
    let options = clarabel_options_or_default(options)?;
    problem.solve_topp3_socp_expert(py, &options)
}
