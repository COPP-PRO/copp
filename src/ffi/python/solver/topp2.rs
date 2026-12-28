//! Python wrappers for TOPP2 problem descriptors and reachability solvers.

use super::common::{PyVerbosity, VerbosityArg, parse_verbosity};
use crate::diag::CoppError;
use crate::ffi::python::error::to_py_err;
use crate::ffi::python::robot::{ProblemInputArg, SharedInput, detach_with_callbacks};
use crate::solver::reach_set2::{
    ReachSet2 as RustReachSet2, ReachSet2Options as RustReachSet2Options, ReachSet2OptionsBuilder,
    reach_set2_backward as rust_reach_set2_backward,
    reach_set2_bidirectional as rust_reach_set2_bidirectional,
};
use crate::solver::topp2_ra::{Topp2Problem, Topp2ProblemBuilder, topp2_ra as rust_topp2_ra};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::{PyTraverseError, PyVisit};

// The docstring of the Python module `copp_py.solver.reach_set2`, which takes
// it from `_native._doc_solver_reach_set2`.
/// TOPP2 reachable-set construction.
#[pymodule(submodule, name = "_doc_solver_reach_set2")]
mod solver_reach_set2_doc {}

// The docstring of the Python module `copp_py.solver.topp2_ra`, which takes it
// from `_native._doc_solver_topp2_ra`.
/// TOPP2 reachability-analysis solver.
#[pymodule(submodule, name = "_doc_solver_topp2_ra")]
mod solver_topp2_ra_doc {}

/// Register TOPP2 problem, option, result, and solver APIs.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyReachSet2Options>()?;
    m.add_class::<PyReachSet2>()?;
    m.add_class::<PyTopp2Problem>()?;
    m.add_function(wrap_pyfunction!(reach_set2_backward, m)?)?;
    m.add_function(wrap_pyfunction!(reach_set2_bidirectional, m)?)?;
    m.add_function(wrap_pyfunction!(topp2_ra, m)?)?;
    m.add_wrapped(pyo3::wrap_pymodule!(solver_reach_set2_doc))?;
    m.add_wrapped(pyo3::wrap_pymodule!(solver_topp2_ra_doc))?;
    Ok(())
}

/// Options for TOPP2 reachable-set based solvers.
///
/// Defaults:
/// ``lp_feas_tol=1e-8``, ``a_cmp_abs_tol=1e-8``, ``a_cmp_rel_tol=1e-8``, and
/// ``verbosity=Verbosity.SILENT``. One options object can serve TOPP2-RA and
/// the reachable-set functions of ``copp_py.solver.reach_set2``.
#[pyclass(
    name = "ReachSet2Options",
    module = "copp_py._native",
    skip_from_py_object
)]
pub(crate) struct PyReachSet2Options {
    /// Feasibility tolerance used by LP subproblems.
    lp_feas_tol: f64,
    /// Absolute tolerance for comparing interval bounds.
    a_cmp_abs_tol: f64,
    /// Relative tolerance for comparing interval bounds.
    a_cmp_rel_tol: f64,
    /// Solver diagnostic verbosity.
    verbosity: PyVerbosity,
}

#[pymethods]
impl PyReachSet2Options {
    /// Construct TOPP2 reachable-set solver options.
    ///
    /// Defaults: ``lp_feas_tol=1e-8``, ``a_cmp_abs_tol=1e-8``,
    /// ``a_cmp_rel_tol=1e-8``, and ``verbosity='silent'``.
    #[new]
    #[pyo3(
        signature = (*, lp_feas_tol = 1.0e-8, a_cmp_abs_tol = 1.0e-8, a_cmp_rel_tol = 1.0e-8, verbosity = VerbosityArg(PyVerbosity::Silent)),
        text_signature = "(*, lp_feas_tol=1e-08, a_cmp_abs_tol=1e-08, a_cmp_rel_tol=1e-08, verbosity='silent')"
    )]
    fn new(
        lp_feas_tol: f64,
        a_cmp_abs_tol: f64,
        a_cmp_rel_tol: f64,
        verbosity: VerbosityArg,
    ) -> PyResult<Self> {
        let options = Self {
            lp_feas_tol,
            a_cmp_abs_tol,
            a_cmp_rel_tol,
            verbosity: verbosity.0,
        };
        options.to_rust()?;
        Ok(options)
    }

    /// Return the LP feasibility tolerance.
    #[getter]
    fn lp_feas_tol(&self) -> f64 {
        self.lp_feas_tol
    }

    /// Set the LP feasibility tolerance.
    #[setter]
    fn set_lp_feas_tol(&mut self, value: f64) -> PyResult<()> {
        let mut candidate = self.clone();
        candidate.lp_feas_tol = value;
        candidate.to_rust()?;
        self.lp_feas_tol = value;
        Ok(())
    }

    /// Return the absolute comparison tolerance for ``a`` bounds.
    #[getter]
    fn a_cmp_abs_tol(&self) -> f64 {
        self.a_cmp_abs_tol
    }

    /// Set the absolute comparison tolerance for ``a`` bounds.
    #[setter]
    fn set_a_cmp_abs_tol(&mut self, value: f64) -> PyResult<()> {
        let mut candidate = self.clone();
        candidate.a_cmp_abs_tol = value;
        candidate.to_rust()?;
        self.a_cmp_abs_tol = value;
        Ok(())
    }

    /// Return the relative comparison tolerance for ``a`` bounds.
    #[getter]
    fn a_cmp_rel_tol(&self) -> f64 {
        self.a_cmp_rel_tol
    }

    /// Set the relative comparison tolerance for ``a`` bounds.
    #[setter]
    fn set_a_cmp_rel_tol(&mut self, value: f64) -> PyResult<()> {
        let mut candidate = self.clone();
        candidate.a_cmp_rel_tol = value;
        candidate.to_rust()?;
        self.a_cmp_rel_tol = value;
        Ok(())
    }

    /// Return the diagnostic verbosity level.
    #[getter]
    fn verbosity(&self) -> PyVerbosity {
        self.verbosity
    }

    /// Set diagnostic verbosity from an enum value or string.
    #[setter]
    fn set_verbosity(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.verbosity = parse_verbosity(value)?;
        Ok(())
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "ReachSet2Options(lp_feas_tol={}, a_cmp_abs_tol={}, a_cmp_rel_tol={}, verbosity={})",
            self.lp_feas_tol,
            self.a_cmp_abs_tol,
            self.a_cmp_rel_tol,
            self.verbosity.repr_name()
        )
    }
}

impl Clone for PyReachSet2Options {
    /// Clone the plain option values.
    fn clone(&self) -> Self {
        Self {
            lp_feas_tol: self.lp_feas_tol,
            a_cmp_abs_tol: self.a_cmp_abs_tol,
            a_cmp_rel_tol: self.a_cmp_rel_tol,
            verbosity: self.verbosity,
        }
    }
}

impl PyReachSet2Options {
    /// Convert Python options into validated Rust options.
    fn to_rust(&self) -> PyResult<RustReachSet2Options> {
        ReachSet2OptionsBuilder::new()
            .lp_feas_tol(self.lp_feas_tol)
            .a_cmp_abs_tol(self.a_cmp_abs_tol)
            .a_cmp_rel_tol(self.a_cmp_rel_tol)
            .verbosity(self.verbosity.to_rust())
            .build()
            .map_err(to_py_err)
    }
}

/// Reachable intervals of the stations of a TOPP2/COPP2 problem.
///
/// For each station ``k`` of the problem interval, the reachable states are
/// ``a_min[k] <= a[k] <= a_max[k]`` with ``a = (ds/dt)^2``. The result owns
/// its data: ``a_min`` and ``a_max`` return copies, so changing them does
/// not change the result.
#[pyclass(name = "ReachSet2", module = "copp_py._native")]
pub(crate) struct PyReachSet2 {
    /// Upper reachable bound `a_max[k]` at each station.
    a_max: Vec<f64>,
    /// Lower reachable bound `a_min[k]` at each station.
    a_min: Vec<f64>,
}

#[pymethods]
impl PyReachSet2 {
    /// Return the upper reachable bound for each station.
    ///
    /// A fresh NumPy array is returned on each access. Mutating it does not
    /// modify this result object or any Rust-side solver state.
    #[getter]
    fn a_max<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.a_max.clone())
    }

    /// Return the lower reachable bound for each station.
    ///
    /// A fresh NumPy array is returned on each access. Mutating it does not
    /// modify this result object or any Rust-side solver state.
    #[getter]
    fn a_min<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.a_min.clone())
    }

    /// Return the number of stations covered by this reachable set.
    #[getter]
    fn len(&self) -> usize {
        self.a_max.len()
    }

    /// Return whether this reachable set contains at least one station.
    fn __bool__(&self) -> bool {
        !self.a_max.is_empty()
    }

    /// Return `len(self)`.
    fn __len__(&self) -> usize {
        self.a_max.len()
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!("ReachSet2(len={})", self.a_max.len())
    }
}

impl From<RustReachSet2> for PyReachSet2 {
    /// Convert a Rust reachable set into a Python-owned result object.
    fn from(value: RustReachSet2) -> Self {
        Self {
            a_max: value.a_max,
            a_min: value.a_min,
        }
    }
}

/// Python descriptor for a TOPP2 problem.
///
/// The descriptor keeps a reference to ``input`` and builds a validated
/// problem on its current rows for each solver call, without copying them.
///
/// Parameters
/// ----------
/// input : Constraints | tuple[PathInstance, Constraints]
///     The constraint rows, alone or as the pair ``(instance, constraints)``
///     with the path instance whose stations they describe. With the pair,
///     the problem also checks that the path is regular enough to be
///     time-parameterized. The instance must cover the stations of the
///     problem, with equal station ids at equal path parameters.
/// idx_s_interval : tuple[int, int]
///     Station ids ``(idx_s_start, idx_s_final)`` of the first and the last
///     station of the problem, both included.
/// a_boundary : tuple[float, float], default=(0.0, 0.0)
///     Values of ``a = (ds/dt)^2`` at the first and the last station.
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
/// CoppError
///     If the interval or the boundary values are invalid for the current
///     rows, the path instance does not match the constraints, or the path
///     is not regular.
///
/// Examples
/// --------
/// Plan a path from rest to rest::
///
///     instance = robot.track(robot.config(), path, s)
///     constraints = instance.generate_constraints(limits)
///     problem = copp.solver.topp2_ra.Problem(
///         (instance, constraints),
///         idx_s_interval=(0, len(instance) - 1),
///         a_boundary=(0.0, 0.0),
///     )
///     a = copp.solver.topp2_ra.solve(problem)
#[pyclass(name = "Topp2Problem", module = "copp_py._native")]
pub(crate) struct PyTopp2Problem {
    /// The input the problem reads: constraint rows, alone or with their path
    /// instance.
    input: ProblemInputArg,
    /// Closed station-index interval `(idx_s_start, idx_s_final)`.
    idx_s_interval: (usize, usize),
    /// Endpoint state tuple `(a_start, a_final)`.
    a_boundary: (f64, f64),
    /// Tolerance of the path regularity check, if it replaces the one of the
    /// path instance.
    path_regularity_tol: Option<f64>,
}

#[pymethods]
impl PyTopp2Problem {
    /// Create the descriptor and check it on the current rows.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(
        signature = (input, idx_s_interval, a_boundary = (0.0, 0.0), *, path_regularity_tol = None),
        text_signature = "(input, idx_s_interval, a_boundary=(0.0, 0.0), *, path_regularity_tol=None)"
    )]
    fn new(
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        idx_s_interval: (usize, usize),
        a_boundary: (f64, f64),
        path_regularity_tol: Option<f64>,
    ) -> PyResult<Self> {
        let problem = Self {
            input: ProblemInputArg::new(input)?,
            idx_s_interval,
            a_boundary,
            path_regularity_tol,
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

    /// Closed station-id interval ``(idx_s_start, idx_s_final)``.
    #[getter]
    fn idx_s_interval(&self) -> (usize, usize) {
        self.idx_s_interval
    }

    /// Boundary values ``(a_start, a_final)``.
    #[getter]
    fn a_boundary(&self) -> (f64, f64) {
        self.a_boundary
    }

    /// Number of stations in the closed interval.
    #[getter]
    fn s_len(&self) -> usize {
        self.idx_s_interval.1.saturating_sub(self.idx_s_interval.0) + 1
    }

    /// Validate the descriptor against the current rows.
    fn validate(&self, py: Python<'_>) -> PyResult<()> {
        self.solve_with(py, |_| Ok(()))
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "Topp2Problem(idx_s_interval=({}, {}), a_boundary=({}, {}))",
            self.idx_s_interval.0, self.idx_s_interval.1, self.a_boundary.0, self.a_boundary.1
        )
    }

    /// Expose the referenced input to Python's cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.visit(&visit)
    }
}

impl PyTopp2Problem {
    /// Build the TOPP2 problem on the current rows and pass it to `f`, with
    /// the GIL released.
    fn solve_with<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&Topp2Problem<'_>) -> Result<R, CoppError> + Send,
    ) -> PyResult<R> {
        let input: SharedInput = self.input.share()?;
        let idx_s_interval = self.idx_s_interval;
        let a_boundary = self.a_boundary;
        let path_regularity_tol = self.path_regularity_tol;
        detach_with_callbacks(py, move || {
            let mut builder = Topp2ProblemBuilder::new(input.input(), idx_s_interval, a_boundary);
            if let Some(tol) = path_regularity_tol {
                builder = builder.with_path_regularity_tol(tol);
            }
            let problem = builder.build()?;
            f(&problem)
        })
    }

    /// Compute a backward-only reachable set with validated options.
    fn compute_reach_set2_backward(
        &self,
        py: Python<'_>,
        options: &RustReachSet2Options,
    ) -> PyResult<PyReachSet2> {
        self.solve_with(py, |problem| rust_reach_set2_backward(problem, options))
            .map(PyReachSet2::from)
    }

    /// Compute a bidirectional reachable set with validated options.
    fn compute_reach_set2_bidirectional(
        &self,
        py: Python<'_>,
        options: &RustReachSet2Options,
    ) -> PyResult<PyReachSet2> {
        self.solve_with(py, |problem| {
            rust_reach_set2_bidirectional(problem, options)
        })
        .map(PyReachSet2::from)
    }

    /// Solve this TOPP2 problem with validated options.
    fn solve_topp2_ra(&self, py: Python<'_>, options: &RustReachSet2Options) -> PyResult<Vec<f64>> {
        self.solve_with(py, |problem| rust_topp2_ra(problem, options))
    }
}

/// Compute backward-only TOPP2 reachable intervals.
///
/// The backward pass enforces the end value in ``problem.a_boundary`` and
/// checks the start value for basic feasibility, but it does not clip the
/// intervals with a forward pass.
///
/// Parameters
/// ----------
/// problem : Topp2Problem
///     The problem, usually built on a path instance.
/// options : ReachSet2Options | None, default=None
///     Reachable-set options; ``None`` uses the defaults.
///
/// Returns
/// -------
/// ReachSet2
///     The reachable intervals ``a_min`` and ``a_max``.
///
/// Raises
/// ------
/// CoppError
///     If the problem or the options are invalid for the current rows, or the
///     reachable set cannot be built.
#[pyfunction]
#[pyo3(signature = (problem, options = None), text_signature = "(problem, options=None)")]
fn reach_set2_backward<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyTopp2Problem>,
    options: Option<PyRef<'py, PyReachSet2Options>>,
) -> PyResult<PyReachSet2> {
    let options = reach_set2_options_or_default(options)?;
    problem.compute_reach_set2_backward(py, &options)
}

/// Compute bidirectional TOPP2 reachable intervals.
///
/// The backward pass is followed by a forward pass that clips its intervals,
/// so both boundary values in ``problem.a_boundary`` hold.
///
/// Parameters
/// ----------
/// problem : Topp2Problem
///     The problem, usually built on a path instance.
/// options : ReachSet2Options | None, default=None
///     Reachable-set options; ``None`` uses the defaults.
///
/// Returns
/// -------
/// ReachSet2
///     The reachable intervals ``a_min`` and ``a_max``.
///
/// Raises
/// ------
/// CoppError
///     If the problem or the options are invalid for the current rows, or the
///     reachable set cannot be built.
#[pyfunction]
#[pyo3(signature = (problem, options = None), text_signature = "(problem, options=None)")]
fn reach_set2_bidirectional<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyTopp2Problem>,
    options: Option<PyRef<'py, PyReachSet2Options>>,
) -> PyResult<PyReachSet2> {
    let options = reach_set2_options_or_default(options)?;
    problem.compute_reach_set2_bidirectional(py, &options)
}

/// Solve a TOPP2 problem with reachability analysis.
///
/// Parameters
/// ----------
/// problem : Topp2Problem
///     The problem, usually built on a path instance.
/// options : ReachSet2Options | None, default=None
///     Reachable-set options; ``None`` uses the defaults.
///
/// Returns
/// -------
/// numpy.ndarray[numpy.float64]
///     Node profile ``a = (ds/dt)^2`` with one value per station of the
///     problem.
///
/// Raises
/// ------
/// CoppError
///     If the problem or the options are invalid for the current rows, or no
///     profile reaches the end of the problem.
#[pyfunction]
#[pyo3(signature = (problem, options = None), text_signature = "(problem, options=None)")]
fn topp2_ra<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyTopp2Problem>,
    options: Option<PyRef<'py, PyReachSet2Options>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let options = reach_set2_options_or_default(options)?;
    let a = problem.solve_topp2_ra(py, &options)?;
    Ok(PyArray1::from_vec(py, a))
}

/// Convert an optional Python options object into validated Rust options.
pub(super) fn reach_set2_options_or_default(
    options: Option<PyRef<'_, PyReachSet2Options>>,
) -> PyResult<RustReachSet2Options> {
    match options {
        Some(options) => options.to_rust(),
        None => ReachSet2OptionsBuilder::new().build().map_err(to_py_err),
    }
}
