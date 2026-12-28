//! The third-order solver for a whole station interval that keeps its
//! reference profile and its last result between solves.

use super::clarabel::{PyClarabelOptions, clarabel_options_or_default};
use super::scp::{PyScpOptions, PyScpResult, a_ref_to_vec, scp_options_or_default, station_range};
use super::topp3::NumStationaryMaxArg;
use crate::diag::CoppError;
use crate::ffi::python::error::to_py_err;
use crate::ffi::python::interpolation::PyProfile3rd;
use crate::ffi::python::objective::{OwnedObjective, objectives_to_tuple, parse_objectives};
use crate::ffi::python::robot::{ProblemInputArg, callback_scope};
use crate::solver::scp::{Copp3Boundary, ScpResult as RustScpResult, ScpSolver, ScpSolverBuilder};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::{PyTraverseError, PyVisit};
use std::sync::{Arc, Mutex, PoisonError};

// The docstring of the Python module `copp_py.solver.scp`, which takes it from
// `_native._doc_solver_scp`.
/// A third-order solver for a whole station interval that keeps its reference
/// profile and its last result between solves.
///
/// ``ScpSolver`` is the recommended way to solve a third-order problem. It runs
/// sequential convex programming (SCP) on the same rows with the solver that
/// each method names, so that one solve can continue from another. The module
/// also exports the settings ``ScpOptions`` and the result ``ScpResult`` of
/// these runs, with its ``ScpStopReason``.
#[pymodule(submodule, name = "_doc_solver_scp")]
mod solver_scp_doc {}

/// Register the solver class.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScpSolver>()?;
    m.add_wrapped(pyo3::wrap_pymodule!(solver_scp_doc))?;
    Ok(())
}


/// What an `ScpSolver` keeps between solves.
#[derive(Default)]
struct ScpState {
    /// The reference the next solve linearizes around; `None` until the
    /// first solve creates it when none was given.
    a_ref: Option<Arc<[f64]>>,
    /// The result of the last successful solve.
    result: Option<RustScpResult>,
}

/// A third-order solver for a whole station interval that keeps its
/// reference profile and its last result between solves.
///
/// This is the recommended way to solve a third-order problem. Each method
/// runs sequential convex programming (SCP) with the solver that it names:
/// it linearizes the third-order constraints around the reference and solves
/// the resulting problem. Each call performs one third-order solve by default
/// (``max_iterations=1``). Pass ``options_scp=ScpOptions(max_iterations=5)``
/// to allow up to five solves, each around the latest profile.
///
/// Without ``a_ref``, the first solve creates the reference with TOPP2-RA and
/// keeps it. A solve with ``update_reference=True`` replaces the reference by
/// the ``a`` of its profile, so that the next solve starts from it; otherwise
/// the reference stays. Use it to solve the same rows several times, for
/// example with different solvers or objectives, or to continue a run.
///
/// Each solve returns its ``ScpResult``: the profile of its last third-order
/// solve, the number of third-order solves, and the rule that stopped the
/// run; ``result`` returns it again later. To linearize around a reference of
/// your own and solve a single step, pass it as ``a_linearization`` to the
/// ``Problem`` of a third-order solver module instead.
///
/// **Torque objectives need a path instance whose robot has inverse
/// dynamics.** ``ThermalEnergy`` and ``TotalVariationTorque`` read the joint
/// torques, so give ``input`` as the pair ``(instance, constraints)``, and
/// construct the robot with ``inverse_dynamics``: ``PointMass`` for
/// ``tau = ddq``. Each COPP3 solve computes the torque coefficients once from
/// these dynamics. Otherwise ``CoppError`` is raised: by the constructor for
/// such an objective in ``objectives``, or by a solve that names one. Time and
/// linear objectives need no robot.
///
/// The solver keeps a reference to ``input`` and reads its rows at every
/// solve: rows changed between solves are used by the next one. One solve
/// runs at a time.
///
/// Parameters
/// ----------
/// input : Constraints | tuple[PathInstance, Constraints]
///     The constraint rows, alone or as the pair ``(instance, constraints)``
///     with the path instance whose stations they describe. Torque
///     objectives need the pair, and inverse dynamics on its robot.
/// idx_s_interval : tuple[int, int]
///     Station ids ``(idx_s_start, idx_s_final)`` of the first and the last
///     station, both included.
/// objectives : object | dict | Iterable | None, default=None
///     One objective or an iterable of objectives for the COPP3 solves; each
///     solve minimizes their weighted sum. Each is a ``Time``, ``Linear``,
///     ``ThermalEnergy``, or ``TotalVariationTorque`` from ``copp.objective``,
///     or a dict such as ``{"kind": "time", "weight": 1.0}``. ``None`` means
///     ``Time(1.0)``. Station-indexed values are local to the interval.
/// a_ref : ArrayLike | None, default=None
///     Initial reference profile of ``a = (ds/dt)^2``: one finite
///     non-negative value per station; zeros are allowed. ``None`` lets the
///     first solve create it with TOPP2-RA.
/// a_boundary : tuple[float, float], default=(0.0, 0.0)
///     Values of ``a`` at the first and the last station.
/// b_boundary : tuple[float, float], default=(0.0, 0.0)
///     Values of ``b = d2s/dt2`` at the first and the last station.
/// num_stationary_max : int | tuple[int, int], default=1
///     Number of station intervals next to an end at rest, ``a = b = 0``,
///     that are modeled with constant ``d3s/dt3``; an end in motion has none.
///     One integer applies to both ends, a pair is ``(start, final)``.
/// a_linearization_floor : float, default=1e-10
///     Positive lower limit of the denominators when linearizing near
///     ``a = 0``.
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
///     If ``idx_s_interval`` ends before it starts, an objective or
///     ``a_ref`` cannot be read, or ``num_stationary_max`` is neither an
///     integer nor a pair.
/// CoppError
///     If the stations are not in the rows, a boundary value or ``a_ref`` is
///     invalid, ``a_linearization_floor`` is not positive and finite, an
///     objective does not fit the interval, a torque objective meets
///     constraints alone or a robot without inverse dynamics, the path
///     instance does not match the constraints, or the path is not regular.
///
/// Examples
/// --------
/// Solve with TOPP3-SOCP, then continue from its profile with COPP3-SOCP::
///
///     solver = copp.solver.scp.ScpSolver(
///         (instance, constraints),
///         (0, len(instance) - 1),
///         objectives=[copp.objective.Time(1.0)],
///     )
///     fast = solver.topp3_socp(update_reference=True)
///     smooth = solver.copp3_socp(
///         options_scp=copp.solver.scp.ScpOptions(max_iterations=5)
///     )
///     profile = smooth.profile
#[pyclass(name = "ScpSolver", module = "copp_py._native")]
pub(crate) struct PyScpSolver {
    /// The input the solver reads: constraint rows, alone or with their path
    /// instance.
    input: ProblemInputArg,
    /// Default objectives of the COPP3 solves.
    objectives: Arc<[OwnedObjective]>,
    /// Closed station-index interval `(idx_s_start, idx_s_final)`.
    idx_s_interval: (usize, usize),
    /// Boundary values and stationary intervals at both ends.
    boundary: Copp3Boundary,
    /// Denominator floor for stable third-order linearization.
    a_linearization_floor: f64,
    /// Tolerance of the path regularity check, if it replaces the one of the
    /// path instance.
    path_regularity_tol: Option<f64>,
    /// What the solver keeps between solves; `None` while a solve runs.
    state: Mutex<Option<ScpState>>,
}

/// The objectives of one COPP3 solve.
enum Objectives {
    /// The objectives given at construction.
    Default,
    /// Objectives that replace them for one solve.
    Given(Vec<OwnedObjective>),
}

impl Objectives {
    /// Read the `objectives` argument of one solve.
    fn read(objectives: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        objectives.map_or(Ok(Self::Default), |objectives| {
            parse_objectives(objectives).map(Self::Given)
        })
    }
}

/// The state of a solver, taken out for one solve and put back when the
/// solve ends, also when it fails or panics.
struct StateGuard<'a> {
    /// Where the state lives between solves.
    slot: &'a Mutex<Option<ScpState>>,
    /// The state during the solve.
    state: ScpState,
}

impl Drop for StateGuard<'_> {
    fn drop(&mut self) {
        let state = std::mem::take(&mut self.state);
        *self.slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(state);
    }
}

impl PyScpSolver {
    /// Build the core solver on the current rows, call `solve` with the GIL
    /// released, and keep the reference and the result it leaves.
    ///
    /// The reference the core solver created is kept, and with
    /// `update_reference` the reference after a successful solve. The result
    /// is kept after a successful solve.
    fn run<R: Send>(
        &self,
        py: Python<'_>,
        objectives: Objectives,
        update_reference: bool,
        solve: impl FnOnce(&mut ScpSolver<'_>) -> Result<R, CoppError> + Send,
    ) -> PyResult<R> {
        let taken = self
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or_else(|| {
                PyRuntimeError::new_err("the solver is already solving in another call")
            })?;
        let mut guard = StateGuard {
            slot: &self.state,
            state: taken,
        };
        let input = self.input.share()?;
        let defaults = Arc::clone(&self.objectives);
        let range = station_range(self.idx_s_interval)?;
        let interval = (range.start, range.end - 1);
        let boundary = self.boundary;
        let floor = self.a_linearization_floor;
        let tol = self.path_regularity_tol;
        let state = &mut guard.state;
        let (result, failure) = py.detach(move || {
            callback_scope(move || {
                let given = match &objectives {
                    Objectives::Default => &defaults[..],
                    Objectives::Given(objectives) => &objectives[..],
                };
                let objectives = given
                    .iter()
                    .map(OwnedObjective::as_rust)
                    .collect::<Vec<_>>();
                let mut builder = ScpSolverBuilder::new(input.input(), interval, boundary)
                    .with_objectives(&objectives)
                    .with_a_linearization_floor(floor);
                if let Some(a_ref) = state.a_ref.as_deref() {
                    builder = builder.with_a_ref(a_ref);
                }
                if let Some(tol) = tol {
                    builder = builder.with_path_regularity_tol(tol);
                }
                let mut solver = builder.build()?;
                let outcome = solve(&mut solver);
                let keep_reference = state.a_ref.is_none() || (update_reference && outcome.is_ok());
                let reference = solver.a_ref();
                let reference = (keep_reference && !reference.is_empty())
                    .then(|| Arc::<[f64]>::from(reference));
                let kept = if outcome.is_ok() {
                    solver.result().cloned()
                } else {
                    None
                };
                drop(solver);
                if reference.is_some() {
                    state.a_ref = reference;
                }
                if kept.is_some() {
                    state.result = kept;
                }
                outcome
            })
        });
        drop(guard);
        result.map_err(|error| failure.unwrap_or_else(|| to_py_err(error)))
    }
}

#[pymethods]
impl PyScpSolver {
    /// Create the solver and check it on the current rows.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(
        signature = (input, idx_s_interval, *, objectives = None, a_ref = None, a_boundary = (0.0, 0.0), b_boundary = (0.0, 0.0), num_stationary_max = NumStationaryMaxArg((1, 1)), a_linearization_floor = 1.0e-10, path_regularity_tol = None),
        text_signature = "(input, idx_s_interval, *, objectives=None, a_ref=None, a_boundary=(0.0, 0.0), b_boundary=(0.0, 0.0), num_stationary_max=1, a_linearization_floor=1e-10, path_regularity_tol=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        idx_s_interval: (usize, usize),
        objectives: Option<&Bound<'_, PyAny>>,
        a_ref: Option<&Bound<'_, PyAny>>,
        a_boundary: (f64, f64),
        b_boundary: (f64, f64),
        num_stationary_max: NumStationaryMaxArg,
        a_linearization_floor: f64,
        path_regularity_tol: Option<f64>,
    ) -> PyResult<Self> {
        station_range(idx_s_interval)?;
        let objectives = match objectives {
            Some(objectives) => parse_objectives(objectives)?,
            None => vec![OwnedObjective::Time { weight: 1.0 }],
        };
        let solver = Self {
            input: ProblemInputArg::new(input)?,
            objectives: Arc::from(objectives),
            idx_s_interval,
            boundary: Copp3Boundary {
                a_boundary,
                b_boundary,
                num_stationary_max: num_stationary_max.0,
            },
            a_linearization_floor,
            path_regularity_tol,
            state: Mutex::new(Some(ScpState {
                a_ref: a_ref_to_vec(a_ref)?,
                result: None,
            })),
        };
        // Building the core solver checks the rows, the boundaries, the
        // reference, and the objectives; it does not solve.
        solver.run(py, Objectives::Default, false, |_| Ok(()))?;
        Ok(solver)
    }

    /// Solve with TOPP3-LP and keep the result.
    ///
    /// To decide when to stop, the run compares the LP objective
    /// ``-sum_k w_k * a_k`` of consecutive solves, not the traversal time; the
    /// weights ``w_k`` depend only on the stations and on the stationary
    /// intervals.
    ///
    /// Parameters
    /// ----------
    /// options : ClarabelOptions | None, default=None
    ///     Options of every third-order solve; ``None`` uses the defaults.
    /// options_scp : ScpOptions | None, default=None
    ///     Settings of the outer iteration; ``None`` uses the defaults, a
    ///     single third-order solve.
    /// update_reference : bool, default=False
    ///     Whether the ``a`` of the profile becomes the reference of the next
    ///     solve.
    ///
    /// Returns
    /// -------
    /// ScpResult
    ///     The profile of the last third-order solve of the run, the number of
    ///     third-order solves, and the rule that stopped the run.
    ///
    /// Raises
    /// ------
    /// CoppError
    ///     If the rows no longer fit the solver, TOPP2-RA or a third-order
    ///     solve fails, or the solver ends with a status that ``options`` does
    ///     not accept. The solver then keeps its last result, and a reference
    ///     that TOPP2-RA created.
    /// RuntimeError
    ///     If another call is solving with this solver.
    #[pyo3(
        signature = (options = None, *, options_scp = None, update_reference = false),
        text_signature = "($self, options=None, *, options_scp=None, update_reference=False)"
    )]
    fn topp3_lp(
        &self,
        py: Python<'_>,
        options: Option<PyRef<'_, PyClarabelOptions>>,
        options_scp: Option<PyRef<'_, PyScpOptions>>,
        update_reference: bool,
    ) -> PyResult<PyScpResult> {
        let options = clarabel_options_or_default(options)?;
        let options_scp = scp_options_or_default(options_scp)?;
        self.run(py, Objectives::Default, update_reference, |solver| {
            solver
                .topp3_lp(&options, &options_scp, update_reference)
                .cloned()
        })
        .map(PyScpResult::from_rust)
    }

    /// Minimize time with TOPP3-SOCP and keep the result.
    ///
    /// To decide when to stop, the run compares the discrete time objective
    /// ``sum_k w_k / sqrt(a_k)`` of consecutive solves, over the stations
    /// outside the stationary intervals; the weights ``w_k`` depend only on the
    /// stations.
    ///
    /// Parameters
    /// ----------
    /// options : ClarabelOptions | None, default=None
    ///     Options of every third-order solve; ``None`` uses the defaults.
    /// options_scp : ScpOptions | None, default=None
    ///     Settings of the outer iteration; ``None`` uses the defaults, a
    ///     single third-order solve.
    /// update_reference : bool, default=False
    ///     Whether the ``a`` of the profile becomes the reference of the next
    ///     solve.
    ///
    /// Returns
    /// -------
    /// ScpResult
    ///     The profile of the last third-order solve of the run, the number of
    ///     third-order solves, and the rule that stopped the run.
    ///
    /// Raises
    /// ------
    /// CoppError
    ///     If the rows no longer fit the solver, TOPP2-RA or a third-order
    ///     solve fails, or the solver ends with a status that ``options`` does
    ///     not accept. The solver then keeps its last result, and a reference
    ///     that TOPP2-RA created.
    /// RuntimeError
    ///     If another call is solving with this solver.
    #[pyo3(
        signature = (options = None, *, options_scp = None, update_reference = false),
        text_signature = "($self, options=None, *, options_scp=None, update_reference=False)"
    )]
    fn topp3_socp(
        &self,
        py: Python<'_>,
        options: Option<PyRef<'_, PyClarabelOptions>>,
        options_scp: Option<PyRef<'_, PyScpOptions>>,
        update_reference: bool,
    ) -> PyResult<PyScpResult> {
        let options = clarabel_options_or_default(options)?;
        let options_scp = scp_options_or_default(options_scp)?;
        self.run(py, Objectives::Default, update_reference, |solver| {
            solver
                .topp3_socp(&options, &options_scp, update_reference)
                .cloned()
        })
        .map(PyScpResult::from_rust)
    }

    /// Solve with COPP3-SOCP and keep the result.
    ///
    /// To decide when to stop, the run evaluates the weighted sum of the
    /// objectives on the profile of each solve, and compares consecutive
    /// values.
    ///
    /// Parameters
    /// ----------
    /// options : ClarabelOptions | None, default=None
    ///     Options of every third-order solve; ``None`` uses the defaults.
    /// options_scp : ScpOptions | None, default=None
    ///     Settings of the outer iteration; ``None`` uses the defaults, a
    ///     single third-order solve.
    /// update_reference : bool, default=False
    ///     Whether the ``a`` of the profile becomes the reference of the next
    ///     solve.
    /// objectives : object | dict | Iterable | None, default=None
    ///     Objectives of this solve, in the same forms as at construction;
    ///     ``None`` uses the objectives given at construction.
    ///
    /// Returns
    /// -------
    /// ScpResult
    ///     The profile of the last third-order solve of the run, the number of
    ///     third-order solves, and the rule that stopped the run.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If an objective cannot be read.
    /// CoppError
    ///     If the rows no longer fit the solver, an objective is invalid, a
    ///     torque objective meets constraints alone or a robot without inverse
    ///     dynamics, TOPP2-RA or a third-order solve fails, or the solver ends
    ///     with a status that ``options`` does not accept. The solver then keeps its
    ///     last result, and a reference that TOPP2-RA created. An exception
    ///     raised by the inverse dynamics is raised unchanged.
    /// RuntimeError
    ///     If another call is solving with this solver.
    #[pyo3(
        signature = (options = None, *, options_scp = None, update_reference = false, objectives = None),
        text_signature = "($self, options=None, *, options_scp=None, update_reference=False, objectives=None)"
    )]
    fn copp3_socp(
        &self,
        py: Python<'_>,
        options: Option<PyRef<'_, PyClarabelOptions>>,
        options_scp: Option<PyRef<'_, PyScpOptions>>,
        update_reference: bool,
        objectives: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyScpResult> {
        let options = clarabel_options_or_default(options)?;
        let options_scp = scp_options_or_default(options_scp)?;
        let objectives = Objectives::read(objectives)?;
        self.run(py, objectives, update_reference, |solver| {
            solver
                .copp3_socp(&options, &options_scp, update_reference, None)
                .cloned()
        })
        .map(PyScpResult::from_rust)
    }


    /// The result of the last successful solve, or ``None`` before one.
    #[getter]
    fn result(&self) -> PyResult<Option<PyScpResult>> {
        let slot = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let state = slot
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("the solver is solving in another call"))?;
        Ok(state.result.clone().map(PyScpResult::from_rust))
    }

    /// The profile of the last successful solve, or ``None`` before one; the
    /// ``profile`` of ``result``.
    #[getter]
    fn profile(&self) -> PyResult<Option<PyProfile3rd>> {
        let slot = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let state = slot
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("the solver is solving in another call"))?;
        Ok(state
            .result
            .as_ref()
            .map(|result| PyProfile3rd::from_rust(result.profile.clone())))
    }

    /// The ``Constraints`` object or the ``(PathInstance, Constraints)`` tuple
    /// that the solver reads, as given at construction.
    #[getter]
    fn input(&self, py: Python<'_>) -> Py<PyAny> {
        self.input.object(py)
    }

    /// Closed station-id interval ``(idx_s_start, idx_s_final)``.
    #[getter]
    fn idx_s_interval(&self) -> (usize, usize) {
        self.idx_s_interval
    }

    /// The objectives of the COPP3 solves as a tuple of new objects from
    /// ``copp.objective``, in the order given at construction.
    #[getter]
    fn objectives<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        objectives_to_tuple(py, &self.objectives)
    }

    /// Boundary values ``(a_start, a_final)``.
    #[getter]
    fn a_boundary(&self) -> (f64, f64) {
        self.boundary.a_boundary
    }

    /// Boundary values ``(b_start, b_final)``.
    #[getter]
    fn b_boundary(&self) -> (f64, f64) {
        self.boundary.b_boundary
    }

    /// Upper bounds on the stationary intervals as ``(start, final)``.
    #[getter]
    fn num_stationary_max(&self) -> (usize, usize) {
        self.boundary.num_stationary_max
    }

    /// Lower limit of the denominators of the third-order linearization.
    #[getter]
    fn a_linearization_floor(&self) -> f64 {
        self.a_linearization_floor
    }

    /// Tolerance of the path regularity check given at construction, or
    /// ``None`` when the solver uses the tolerance of the path instance.
    #[getter]
    fn path_regularity_tol(&self) -> Option<f64> {
        self.path_regularity_tol
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        let solved = self
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .is_some_and(|state| state.result.is_some());
        format!(
            "ScpSolver(idx_s_interval={:?}, objectives={}, solved={})",
            self.idx_s_interval,
            self.objectives.len(),
            if solved { "True" } else { "False" }
        )
    }

    /// Report the Python input to the cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.visit(&visit)
    }
}
