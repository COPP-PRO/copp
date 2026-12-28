//! Python wrappers for the settings and the result of sequential convex
//! programming (SCP), the outer iteration that `ScpSolver` runs.

use super::common::{py_bool, py_opt_f64};
use crate::ffi::python::array::array_like_to_vec_f64;
use crate::ffi::python::error::to_py_err;
use crate::ffi::python::interpolation::PyProfile3rd;
use crate::solver::topp3_lp::{
    ScpOptions as RustScpOptions, ScpOptionsBuilder, ScpResult as RustScpResult, ScpStopReason,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::ops::Range;
use std::sync::Arc;

/// Register the SCP option and result classes.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScpOptions>()?;
    m.add_class::<PyScpStopReason>()?;
    m.add_class::<PyScpResult>()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Options and result of the outer iteration
// ---------------------------------------------------------------------------

/// Settings of sequential convex programming (SCP), the outer iteration that
/// the methods of ``ScpSolver`` run.
///
/// A run solves the third-order problem up to ``max_iterations`` times. The
/// first solve linearizes the third-order constraints around the initial
/// reference profile; every later solve linearizes around the profile of the
/// solve before it. The count includes the first solve and leaves out the
/// TOPP2-RA solve that creates a missing reference. It does not depend on the
/// iteration settings of the third-order solver.
///
/// The run compares the objective values ``old`` and ``new`` of two
/// consecutive solves. They are a hit when
/// ``abs(new - old) <= objective_rel_tol * max(abs(old), abs(new))``; a miss
/// sets the number of hits back to zero. The run stops after
/// ``max_iterations`` solves or after ``consecutive_hits`` hits in a row.
/// Neither proves that the profile is optimal. Each method of ``ScpSolver``
/// says which objective it compares.
///
/// Parameters
/// ----------
/// max_iterations : int, default=1
///     Largest number of third-order solves, at least one. The default does a
///     single solve.
/// objective_rel_tol : float | None, default=1e-4
///     Relative tolerance of the objective change, finite and non-negative.
///     ``0.0`` asks for equal objective values. ``None`` turns this stopping
///     rule off, and the run does ``max_iterations`` solves.
/// consecutive_hits : int, default=1
///     Number of hits in a row that stops the run, at least one. It has no
///     effect when ``objective_rel_tol`` is ``None``.
/// amax_substitute : bool, default=False
///     If ``True``, every third-order solve of the run reads the initial
///     reference as the first-order upper bounds on the stations of the
///     solver, in place of the bounds of the constraint rows. The initial
///     reference is the reference of the solver when the run starts: the
///     given ``a_ref``, the TOPP2-RA profile when none was given, or the
///     profile of an earlier solve with ``update_reference=True``. It
///     replaces the bounds and is not combined with them, so a given
///     ``a_ref`` must be suitable as an upper bound: otherwise it may loosen
///     speed limits or exclude wanted states. Later solves change only the
///     linearization. The constraint rows do not change, so other solves on
///     them still see their original bounds.
///
/// Raises
/// ------
/// CoppError
///     If ``max_iterations`` or ``consecutive_hits`` is zero, or
///     ``objective_rel_tol`` is negative or not finite.
#[pyclass(name = "ScpOptions", module = "copp_py._native", skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PyScpOptions {
    /// Largest number of third-order solves.
    max_iterations: usize,
    /// Relative tolerance of the objective change, if the rule is on.
    objective_rel_tol: Option<f64>,
    /// Number of hits in a row that stops the run.
    consecutive_hits: usize,
    /// Whether the initial reference replaces the first-order upper bounds.
    amax_substitute: bool,
}

#[pymethods]
impl PyScpOptions {
    /// Create the settings; the defaults do a single third-order solve.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(
        signature = (*, max_iterations = 1, objective_rel_tol = Some(1.0e-4), consecutive_hits = 1, amax_substitute = false),
        text_signature = "(*, max_iterations=1, objective_rel_tol=0.0001, consecutive_hits=1, amax_substitute=False)"
    )]
    fn new(
        max_iterations: usize,
        objective_rel_tol: Option<f64>,
        consecutive_hits: usize,
        amax_substitute: bool,
    ) -> PyResult<Self> {
        let options = Self {
            max_iterations,
            objective_rel_tol,
            consecutive_hits,
            amax_substitute,
        };
        options.to_rust()?;
        Ok(options)
    }

    /// Largest number of third-order solves, including the first one.
    #[getter]
    fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Set the largest number of third-order solves, at least one.
    #[setter]
    fn set_max_iterations(&mut self, value: usize) -> PyResult<()> {
        let mut candidate = self.clone();
        candidate.max_iterations = value;
        candidate.to_rust()?;
        self.max_iterations = value;
        Ok(())
    }

    /// Relative tolerance of the objective change, or ``None`` when this
    /// stopping rule is off.
    #[getter]
    fn objective_rel_tol(&self) -> Option<f64> {
        self.objective_rel_tol
    }

    /// Set the relative tolerance of the objective change; ``None`` turns the
    /// stopping rule off.
    #[setter]
    fn set_objective_rel_tol(&mut self, value: Option<f64>) -> PyResult<()> {
        let mut candidate = self.clone();
        candidate.objective_rel_tol = value;
        candidate.to_rust()?;
        self.objective_rel_tol = value;
        Ok(())
    }

    /// Number of hits in a row that stops the run.
    #[getter]
    fn consecutive_hits(&self) -> usize {
        self.consecutive_hits
    }

    /// Set the number of hits in a row that stops the run, at least one.
    #[setter]
    fn set_consecutive_hits(&mut self, value: usize) -> PyResult<()> {
        let mut candidate = self.clone();
        candidate.consecutive_hits = value;
        candidate.to_rust()?;
        self.consecutive_hits = value;
        Ok(())
    }

    /// Whether the initial reference replaces the first-order upper bounds
    /// during the run.
    #[getter]
    fn amax_substitute(&self) -> bool {
        self.amax_substitute
    }

    /// Set whether the initial reference replaces the first-order upper
    /// bounds during the run.
    #[setter]
    fn set_amax_substitute(&mut self, value: bool) {
        self.amax_substitute = value;
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "ScpOptions(max_iterations={}, objective_rel_tol={}, consecutive_hits={}, amax_substitute={})",
            self.max_iterations,
            py_opt_f64(self.objective_rel_tol),
            self.consecutive_hits,
            py_bool(self.amax_substitute)
        )
    }
}

impl PyScpOptions {
    /// The checked settings of the core.
    fn to_rust(&self) -> PyResult<RustScpOptions> {
        ScpOptionsBuilder::new()
            .max_iterations(self.max_iterations)
            .objective_rel_tol(self.objective_rel_tol)
            .consecutive_hits(self.consecutive_hits)
            .amax_substitute(self.amax_substitute)
            .build()
            .map_err(to_py_err)
    }
}

/// The settings given to a solve, or the defaults.
pub(super) fn scp_options_or_default(
    options: Option<PyRef<'_, PyScpOptions>>,
) -> PyResult<RustScpOptions> {
    match options {
        Some(options) => options.to_rust(),
        None => ScpOptionsBuilder::new().build().map_err(to_py_err),
    }
}

/// Why a successful solve of ``ScpSolver`` stopped. Neither reason proves
/// that the profile is optimal.
#[pyclass(
    name = "ScpStopReason",
    module = "copp_py._native",
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    skip_from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PyScpStopReason {
    /// The run did ``max_iterations`` third-order solves.
    IterationLimit,
    /// The objective change stayed within ``objective_rel_tol`` in
    /// ``consecutive_hits`` comparisons in a row.
    ObjectiveTolerance,
}

impl PyScpStopReason {
    /// The name of the value as Python prints it.
    fn repr_name(self) -> &'static str {
        match self {
            Self::IterationLimit => "ScpStopReason.ITERATION_LIMIT",
            Self::ObjectiveTolerance => "ScpStopReason.OBJECTIVE_TOLERANCE",
        }
    }

    /// The Python value of a stop reason of the core.
    fn from_rust(reason: ScpStopReason) -> Self {
        match reason {
            ScpStopReason::IterationLimit => Self::IterationLimit,
            ScpStopReason::ObjectiveTolerance => Self::ObjectiveTolerance,
        }
    }
}

/// Result of a solve of ``ScpSolver``: the profile of the last third-order
/// solve, and how the run ended.
///
/// A solve that fails raises its exception, and no earlier profile is
/// returned.
#[pyclass(name = "ScpResult", module = "copp_py._native", frozen)]
pub(crate) struct PyScpResult {
    /// The profile of the last third-order solve.
    profile: PyProfile3rd,
    /// Number of third-order solves of the run.
    iterations: usize,
    /// The rule that stopped the run.
    stop_reason: PyScpStopReason,
}

impl PyScpResult {
    /// The Python object of a result of the core.
    pub(super) fn from_rust(result: RustScpResult) -> Self {
        Self {
            profile: PyProfile3rd::from_rust(result.profile),
            iterations: result.iterations,
            stop_reason: PyScpStopReason::from_rust(result.stop_reason),
        }
    }
}

#[pymethods]
impl PyScpResult {
    /// The profile of the last third-order solve, as a ``Profile3rd``.
    #[getter]
    fn profile(&self) -> PyProfile3rd {
        self.profile.clone()
    }

    /// Number of third-order solves of the run, without the TOPP2-RA solve
    /// that creates a missing reference.
    #[getter]
    fn iterations(&self) -> usize {
        self.iterations
    }

    /// The rule that stopped the run, a ``ScpStopReason``.
    #[getter]
    fn stop_reason(&self) -> PyScpStopReason {
        self.stop_reason
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "ScpResult(profile_len={}, iterations={}, stop_reason={})",
            self.profile.as_parts().0.len(),
            self.iterations,
            self.stop_reason.repr_name()
        )
    }
}

// ---------------------------------------------------------------------------
// Arguments of the solver
// ---------------------------------------------------------------------------

/// The stations `[idx_s_start, idx_s_final]` as a half-open range.
pub(super) fn station_range(idx_s_interval: (usize, usize)) -> PyResult<Range<usize>> {
    let (idx_s_start, idx_s_final) = idx_s_interval;
    match idx_s_final.checked_add(1) {
        Some(end) if idx_s_final >= idx_s_start => Ok(idx_s_start..end),
        _ => Err(PyValueError::new_err(format!(
            "`idx_s_interval` = ({idx_s_start}, {idx_s_final}) must hold (idx_s_start, idx_s_final) \
             with idx_s_start <= idx_s_final"
        ))),
    }
}

/// Copy an optional reference profile.
pub(super) fn a_ref_to_vec(a_ref: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Arc<[f64]>>> {
    a_ref
        .map(|values| array_like_to_vec_f64("a_ref", values).map(Arc::from))
        .transpose()
}
