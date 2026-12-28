//! Python wrappers for COPP2 problem descriptors and solvers.

use super::clarabel::{
    PyClarabelLinearSolverInfo, PyClarabelOptions, PyClarabelSolverStatus,
    clarabel_options_or_default,
};
use super::common::{py_bool, py_opt_f64};
use crate::copp::TorqueCoefficients;
use crate::copp::copp2::opt2::copp2_socp::objective_value_copp2_opt;
use crate::diag::CoppError;
use crate::ffi::python::objective::{OwnedObjective, objectives_to_tuple, parse_objectives};
use crate::ffi::python::robot::{
    ProblemInputArg, PyTorqueCoefficients, SharedInput, detach_with_callbacks,
};
use crate::solver::copp2_socp::{
    ClarabelOptions as RustClarabelOptions, Copp2Problem as RustCopp2Problem, Copp2ProblemBuilder,
    copp2_socp as rust_copp2_socp, copp2_socp_expert_with_info as rust_copp2_socp_expert,
};
use clarabel::solver::{DefaultSolution, LinearSolverInfo};
use numpy::PyArray1;
use pyo3::types::PyTuple;
use pyo3::{PyTraverseError, PyVisit, prelude::*};
use std::sync::Arc;


// The docstring of the Python module `copp_py.solver.copp2_socp`, which takes
// it from `_native._doc_solver_copp2_socp`.
/// COPP2 SOCP solver backed by Clarabel.
#[pymodule(submodule, name = "_doc_solver_copp2_socp")]
mod solver_copp2_socp_doc {}

/// Register COPP2 problem, option, result, and solver APIs.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCopp2Problem>()?;
    m.add_class::<PyCopp2SocpResult>()?;
    m.add_function(wrap_pyfunction!(copp2_socp, m)?)?;
    m.add_function(wrap_pyfunction!(copp2_socp_expert, m)?)?;
    m.add_wrapped(pyo3::wrap_pymodule!(solver_copp2_socp_doc))?;
    Ok(())
}

/// Expert result of COPP2-SOCP with raw Clarabel diagnostics.
///
/// ``copp_py.solver.copp2_socp.solve_expert`` returns it. ``a``,
/// ``objective_value``, and ``objective_terms`` are ``None`` when the
/// solver status is not accepted by the given ``ClarabelOptions``; the raw
/// Clarabel vectors are available either way.
#[pyclass(name = "Copp2SocpResult", module = "copp_py._native")]
pub(crate) struct PyCopp2SocpResult {
    /// Accepted `a = (ds/dt)^2` profile, when available.
    a: Option<Vec<f64>>,
    /// Raw Clarabel primal solution vector.
    x: Vec<f64>,
    /// Raw Clarabel dual solution vector.
    z: Vec<f64>,
    /// Raw Clarabel primal-cone slack vector.
    s: Vec<f64>,
    /// Final Clarabel solver status.
    solver_status: PyClarabelSolverStatus,
    /// Primal objective value reported by Clarabel.
    obj_val: f64,
    /// Dual objective value reported by Clarabel.
    obj_val_dual: f64,
    /// Clarabel solve time in seconds.
    solve_time: f64,
    /// Number of interior-point iterations.
    iterations: u32,
    /// Primal residual reported by Clarabel.
    r_prim: f64,
    /// Dual residual reported by Clarabel.
    r_dual: f64,
    /// Linear-solver metadata reported by Clarabel.
    linsolver: PyClarabelLinearSolverInfo,
    /// Weighted COPP objective value computed from accepted `a`, when available.
    objective_value: Option<f64>,
    /// Per-objective unweighted values computed from accepted `a`, when available.
    objective_terms: Option<Vec<f64>>,
}

#[pymethods]
impl PyCopp2SocpResult {
    /// Return the accepted ``a`` profile, or ``None`` when unavailable.
    #[getter]
    fn a<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.a.as_ref().map(|a| PyArray1::from_vec(py, a.clone()))
    }

    /// Return the raw Clarabel primal solution vector.
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.x.clone())
    }

    /// Return the raw Clarabel dual solution vector.
    #[getter]
    fn z<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.z.clone())
    }

    /// Return the raw Clarabel primal-cone slack vector.
    #[getter]
    fn s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.s.clone())
    }

    /// Return the final Clarabel solver status.
    #[getter]
    fn solver_status(&self) -> PyClarabelSolverStatus {
        self.solver_status
    }

    /// Return the primal objective value reported by Clarabel.
    #[getter]
    fn obj_val(&self) -> f64 {
        self.obj_val
    }

    /// Return the dual objective value reported by Clarabel.
    #[getter]
    fn obj_val_dual(&self) -> f64 {
        self.obj_val_dual
    }

    /// Return Clarabel solve time in seconds.
    #[getter]
    fn solve_time(&self) -> f64 {
        self.solve_time
    }

    /// Return the number of interior-point iterations.
    #[getter]
    fn iterations(&self) -> u32 {
        self.iterations
    }

    /// Return the primal residual reported by Clarabel.
    #[getter]
    fn r_prim(&self) -> f64 {
        self.r_prim
    }

    /// Return the dual residual reported by Clarabel.
    #[getter]
    fn r_dual(&self) -> f64 {
        self.r_dual
    }

    /// Return linear-solver metadata reported by Clarabel.
    #[getter]
    fn linsolver(&self) -> PyClarabelLinearSolverInfo {
        self.linsolver.clone()
    }

    /// Return the weighted objective value computed from the accepted ``a``, or ``None``.
    #[getter]
    fn objective_value(&self) -> Option<f64> {
        self.objective_value
    }

    /// Return the unweighted value of each objective, computed from the accepted ``a``, or ``None``.
    #[getter]
    fn objective_terms<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.objective_terms
            .as_ref()
            .map(|terms| PyArray1::from_vec(py, terms.clone()))
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "Copp2SocpResult(a_available={}, solver_status={}, iterations={}, objective_value={})",
            py_bool(self.a.is_some()),
            self.solver_status.repr_name(),
            self.iterations,
            py_opt_f64(self.objective_value)
        )
    }
}

impl PyCopp2SocpResult {
    /// Convert Rust expert outputs into a Python-owned result object.
    fn from_solution(
        a_profile: Option<Vec<f64>>,
        solution: DefaultSolution<f64>,
        linsolver: LinearSolverInfo,
        objective_breakdown: Option<(f64, Vec<f64>)>,
    ) -> Self {
        let DefaultSolution {
            x,
            z,
            s,
            status,
            obj_val,
            obj_val_dual,
            solve_time,
            iterations,
            r_prim,
            r_dual,
        } = solution;
        let (objective_value, objective_terms) = match objective_breakdown {
            Some((value, terms)) => (Some(value), Some(terms)),
            None => (None, None),
        };

        Self {
            a: a_profile,
            x,
            z,
            s,
            solver_status: PyClarabelSolverStatus::from_rust(status),
            obj_val,
            obj_val_dual,
            solve_time,
            iterations,
            r_prim,
            r_dual,
            linsolver: linsolver.into(),
            objective_value,
            objective_terms,
        }
    }
}

/// Python descriptor for a COPP2 problem.
///
/// The descriptor keeps a reference to ``input`` and owned objective data,
/// then rebuilds a validated problem on the current rows for each solver call.
/// Torque objectives (``ThermalEnergy``, ``TotalVariationTorque``) need torque
/// coefficients: those of a path instance, whose robot provides the inverse
/// dynamics, or the ones given as ``torque_coefficients``.
///
/// Parameters
/// ----------
/// input : Constraints | tuple[PathInstance, Constraints]
///     The constraint rows, alone or as the pair ``(instance, constraints)``
///     with the path instance whose stations they describe. With the pair,
///     the problem also checks that the path is regular enough to be
///     time-parameterized, and torque objectives take the torque
///     coefficients from the instance. The instance must cover the stations
///     of the problem, with equal station ids at equal path parameters.
/// objectives : object | dict | Iterable
///     One objective or an iterable of objectives; the problem minimizes
///     their weighted sum. Each is a ``Time``, ``Linear``,
///     ``ThermalEnergy``, or ``TotalVariationTorque`` from
///     ``copp.objective``, or a dict such as
///     ``{"kind": "time", "weight": 1.0}``. In a dict, ``kind`` is
///     ``"time"``, ``"linear"``, ``"thermal_energy"``, or
///     ``"total_variation_torque"``, and the other keys are the arguments of
///     the class.
/// idx_s_interval : tuple[int, int]
///     Station ids ``(idx_s_start, idx_s_final)`` of the first and the last
///     station of the problem, both included. The problem needs at least
///     three stations.
/// a_boundary : tuple[float, float], default=(0.0, 0.0)
///     Values of ``a = (ds/dt)^2`` at the first and the last station.
/// path_regularity_tol : float | None, default=None
///     Tolerance of the path regularity check: finite and non-negative, or
///     ``inf`` to skip the check. ``None`` uses the tolerance of the path
///     instance. Without a path instance there is no check.
/// torque_coefficients : TorqueCoefficients | None, default=None
///     Torque coefficients that torque objectives use instead of the ones
///     computed from the robot dynamics. They must cover the stations of the
///     problem. Give them when ``input`` is a ``Constraints`` object alone
///     and an objective uses torque; ``PathInstance.torque_coefficients``
///     returns them for one path instance.
///
/// Raises
/// ------
/// TypeError
///     If ``input`` is neither a ``Constraints`` object nor a
///     ``(PathInstance, Constraints)`` tuple.
/// ValueError
///     If ``objectives`` holds anything that is not an objective.
/// CoppError
///     If the interval, boundary values, or objectives are invalid for the
///     current rows, including a torque objective with neither torque
///     coefficients nor a path instance whose robot has inverse dynamics,
///     the torque coefficients do not
///     cover the stations of the problem, the path instance does not match
///     the constraints, or the path is not regular.
///
/// Examples
/// --------
/// Minimize the time together with a small share of thermal energy::
///
///     objectives = [
///         copp.objective.Time(1.0),
///         copp.objective.ThermalEnergy(0.1, normalize),
///     ]
///     problem = copp.solver.copp2_socp.Problem(
///         (instance, constraints),
///         objectives,
///         idx_s_interval=(0, len(instance) - 1),
///     )
///
/// Objective dicts use these formats::
///
///     {"kind": "time", "weight": 1.0}
///     {"kind": "thermal_energy", "weight": 0.1, "normalize": normalize}
///     {"kind": "linear", "weight": 1.0, "alpha": alpha, "beta": beta}
///     {"kind": "total_variation_torque", "weight": 1.0, "normalize": normalize}
#[pyclass(name = "Copp2Problem", module = "copp_py._native")]
pub(crate) struct PyCopp2Problem {
    /// The input the problem reads: constraint rows, alone or with their path
    /// instance.
    input: ProblemInputArg,
    /// Tolerance of the path regularity check, if it replaces the one of the
    /// path instance.
    path_regularity_tol: Option<f64>,
    /// Shared immutable objective descriptors.
    objectives: Arc<[OwnedObjective]>,
    /// Closed station-index interval `(idx_s_start, idx_s_final)`.
    idx_s_interval: (usize, usize),
    /// Endpoint state tuple `(a_start, a_final)`.
    a_boundary: (f64, f64),
    /// Torque coefficients given for the torque objectives, if any.
    torque: Option<Arc<TorqueCoefficients>>,
}

#[pymethods]
impl PyCopp2Problem {
    /// Create the descriptor and check it on the current rows.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(
        signature = (input, objectives, idx_s_interval, a_boundary = (0.0, 0.0), *, path_regularity_tol = None, torque_coefficients = None),
        text_signature = "(input, objectives, idx_s_interval, a_boundary=(0.0, 0.0), *, path_regularity_tol=None, torque_coefficients=None)"
    )]
    fn new(
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        objectives: &Bound<'_, PyAny>,
        idx_s_interval: (usize, usize),
        a_boundary: (f64, f64),
        path_regularity_tol: Option<f64>,
        torque_coefficients: Option<&Bound<'_, PyTorqueCoefficients>>,
    ) -> PyResult<Self> {
        let problem = Self {
            input: ProblemInputArg::new(input)?,
            path_regularity_tol,
            objectives: Arc::from(parse_objectives(objectives)?),
            idx_s_interval,
            a_boundary,
            torque: torque_coefficients.map(|coefficients| coefficients.get().share()),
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

    /// Torque coefficients given at construction for the torque objectives,
    /// or ``None``.
    #[getter]
    fn torque_coefficients(&self) -> Option<PyTorqueCoefficients> {
        self.torque
            .as_ref()
            .map(|torque| PyTorqueCoefficients::from_shared(Arc::clone(torque)))
    }

    /// The objectives as a tuple of new objects from ``copp.objective``, in
    /// the order given at construction.
    #[getter]
    fn objectives<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        objectives_to_tuple(py, &self.objectives)
    }

    /// Number of objectives.
    #[getter]
    fn objective_count(&self) -> usize {
        self.objectives.len()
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

    /// Validate the descriptor against the current rows and objectives.
    fn validate(&self, py: Python<'_>) -> PyResult<()> {
        self.solve_with(py, |_| Ok(()))
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "Copp2Problem(idx_s_interval=({}, {}), a_boundary=({}, {}), objective_count={})",
            self.idx_s_interval.0,
            self.idx_s_interval.1,
            self.a_boundary.0,
            self.a_boundary.1,
            self.objectives.len()
        )
    }
}

impl PyCopp2Problem {
    /// Build the COPP2 problem on the current rows and pass it to `f`, with
    /// the GIL released.
    fn solve_with<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&RustCopp2Problem<'_>) -> Result<R, CoppError> + Send,
    ) -> PyResult<R> {
        let input: SharedInput = self.input.share()?;
        let objectives = Arc::clone(&self.objectives);
        let idx_s_interval = self.idx_s_interval;
        let a_boundary = self.a_boundary;
        let path_regularity_tol = self.path_regularity_tol;
        let torque = self.torque.clone();
        detach_with_callbacks(py, move || {
            let objectives = objectives
                .iter()
                .map(OwnedObjective::as_rust)
                .collect::<Vec<_>>();
            let mut builder = Copp2ProblemBuilder::new(
                input.input(),
                idx_s_interval,
                a_boundary,
                objectives.as_slice(),
            );
            if let Some(tol) = path_regularity_tol {
                builder = builder.with_path_regularity_tol(tol);
            }
            if let Some(torque) = torque.as_deref() {
                builder = builder.with_torque_coefficients(torque);
            }
            let problem = builder.build()?;
            f(&problem)
        })
    }

    /// Solve this COPP2 problem with validated Rust Clarabel SOCP options.
    fn solve_copp2_socp(
        &self,
        py: Python<'_>,
        options: &RustClarabelOptions,
    ) -> PyResult<Vec<f64>> {
        self.solve_with(py, |problem| rust_copp2_socp(problem, options))
    }

    /// Solve this COPP2 problem with expert Clarabel SOCP diagnostics.
    fn solve_copp2_socp_expert(
        &self,
        py: Python<'_>,
        options: &RustClarabelOptions,
    ) -> PyResult<PyCopp2SocpResult> {
        self.solve_with(py, |problem| {
            let expert = rust_copp2_socp_expert(problem, options)?;
            let objective_breakdown = expert
                .result
                .as_ref()
                .map(|a| {
                    objective_value_copp2_opt(
                        problem,
                        problem.idx_s_interval.0,
                        problem.objectives,
                        a,
                    )
                })
                .transpose()?;
            Ok(PyCopp2SocpResult::from_solution(
                expert.result,
                expert.solution,
                expert.linsolver,
                objective_breakdown,
            ))
        })
    }
}

/// Solve a COPP2 problem with the Clarabel SOCP backend.
///
/// This solver supports ``TotalVariationTorque`` objectives. To inspect the
/// raw Clarabel result, use ``solve_expert``.
///
/// Parameters
/// ----------
/// problem : Copp2Problem
///     The problem, usually built on a path instance with a list of
///     objectives.
/// options : ClarabelOptions | None, default=None
///     Clarabel options; ``None`` uses the defaults.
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
///     If the problem or the options are invalid for the current rows, the
///     solver setup fails, or the solver ends with a status that ``options``
///     does not accept.
#[pyfunction]
#[pyo3(signature = (problem, options = None), text_signature = "(problem, options=None)")]
fn copp2_socp<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyCopp2Problem>,
    options: Option<PyRef<'py, PyClarabelOptions>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let options = clarabel_options_or_default(options)?;
    let a = problem.solve_copp2_socp(py, &options)?;
    Ok(PyArray1::from_vec(py, a))
}

/// Solve a COPP2 problem with Clarabel and return its diagnostics.
///
/// Unlike ``solve``, ``solve_expert`` does not raise when the solver ends
/// with a status that ``options`` does not accept: inspect
/// ``result.solver_status``, and the profile is ``None``. Errors such as an
/// invalid problem or a failed solver setup still raise ``CoppError``.
///
/// Parameters
/// ----------
/// problem : Copp2Problem
///     The problem, usually built on a path instance with a list of
///     objectives.
/// options : ClarabelOptions | None, default=None
///     Clarabel options; ``None`` uses the defaults.
///
/// Returns
/// -------
/// Copp2SocpResult
///     The accepted profile ``a`` or ``None``, the objective values, and the
///     raw Clarabel status, vectors, and residuals.
#[pyfunction]
#[pyo3(signature = (problem, options = None), text_signature = "(problem, options=None)")]
fn copp2_socp_expert<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyCopp2Problem>,
    options: Option<PyRef<'py, PyClarabelOptions>>,
) -> PyResult<PyCopp2SocpResult> {
    let options = clarabel_options_or_default(options)?;
    problem.solve_copp2_socp_expert(py, &options)
}
