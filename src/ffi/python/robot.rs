//! Python wrappers for the robot model, limit sets, path instances, and
//! constraint rows.
//!
//! `Robot` holds the model: the number of joints and the optional inverse
//! dynamics fixed at construction. `Robot.track` puts a path on stations and
//! returns a `PathInstance`, which never changes. `LimitSet` holds limits in
//! physical terms and knows no path. `PathInstance.generate_constraints` and
//! `Constraints.add_limits` turn a limit set into constraint rows on the
//! stations of a path instance. Solver problems read the rows, alone or
//! together with the path instance.
//!
//! A path instance is shared as it is. A limit set is replaced by a changed
//! copy while a reader still holds the old one. The model and a constraint
//! buffer each sit in a slot that lends `Arc` clones, the model to its path
//! instances and the buffer to readers and solvers, and hands the value out
//! for the duration of a change, which requires that nobody else shares the
//! value; a call that reaches a value in the middle of a change raises
//! `RuntimeError`.
//! No lock is held while Python code runs.
//! Python callbacks re-acquire the GIL themselves. The first exception a
//! callback raises is kept in a thread-local scope, and the call that ran the
//! callback raises that exception unchanged.

use crate::copp::constraints::{Constraints as CoreConstraints, ModePopConstraints};
use crate::copp::{ProblemInput, TorqueCoefficients as CoreTorqueCoefficients};
use crate::diag::{CoppError, RobotDynamicsError};
use crate::ffi::python::array::{
    array_like_to_vec_f64, array_like_to_vec2_f64, as_real_ndarray,
    require_contiguous_aligned_float64, try_row_major_to_dmatrix,
};
use crate::ffi::python::error::to_py_err;
use crate::ffi::python::interpolation::PyProfile3rd;
use crate::ffi::python::path::{PyMatrixLayout, PyPath, matrix_to_pyarray2};
use crate::path::PathDerivatives;
use crate::robot::{
    Bound as CoreBound, Dynamics, KinematicLimits as CoreKinematicLimits, LimitSet as CoreLimitSet,
    PathInstance as CoreInstance, PathSource, Piecewise, PointMass as CorePointMass,
    Robot as CoreRobot,
    SignedBound as CoreSignedBound, Space as CoreSpace, TorqueLimits as CoreTorqueLimits,
};
use nalgebra::DMatrix;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::Borrowed;
use pyo3::exceptions::{
    PyKeyboardInterrupt, PyMemoryError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyTuple};
use pyo3::{PyTraverseError, PyVisit};
use std::cell::RefCell;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Largest robot dimension accepted across the Python boundary.
pub(crate) const MAX_PYTHON_ROBOT_DIM: usize = 1usize << 20;

/// Station capacity of a `Constraints` object constructed without one.
const DEFAULT_CONSTRAINTS_CAPACITY: usize = 1000;

// The docstring of the Python module `copp_py.constraints`, which takes it
// from `_native._doc_constraints`.
/// Constraint rows of a path, compiled from limits or written by hand.
#[pymodule(submodule, name = "_doc_constraints")]
mod constraints_doc {}

// The docstring of the Python module `copp_py.robot`, which takes it from
// `_native._doc_robot`.
/// Robot models, paths, and limits.
///
/// Three objects describe what to plan. ``Robot`` is the model: its configuration
/// space, a ``Space``, and its inverse dynamics. ``PathInstance`` is one path of
/// the robot on a grid of stations, created by ``Robot.track``; it holds no
/// limits. ``LimitSet`` holds limits in physical terms, ``KinematicLimits`` and
/// ``TorqueLimits`` with ``Bound`` and ``SignedBound`` values; it knows no path,
/// so one set serves any number of paths of the robot.
///
/// ``PathInstance.generate_constraints`` turns a limit set into the constraint
/// rows of a path, a ``Constraints`` object. A solver problem reads the path and
/// its rows as a pair.
///
/// ``TorqueCoefficients`` holds the terms of the inverse dynamics along a path.
/// ``PathInstance.torque_coefficients`` computes them, and an objective that
/// depends on the torques can read them from a problem that has no path instance.
#[pymodule(submodule, name = "_doc_robot")]
mod robot_doc {}

/// Register the robot, limit, path-instance, and constraint classes.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBound>()?;
    m.add_class::<PySignedBound>()?;
    m.add_class::<PyKinematicLimits>()?;
    m.add_class::<PyTorqueLimits>()?;
    m.add_class::<PySpace>()?;
    m.add_class::<PyPointMass>()?;
    m.add_class::<PyRobot>()?;
    m.add_class::<PyLimitSet>()?;
    m.add_class::<PyTorqueCoefficients>()?;
    m.add_class::<PyPathInstance>()?;
    m.add_class::<PyConstraints>()?;
    m.add_wrapped(pyo3::wrap_pymodule!(constraints_doc))?;
    m.add_wrapped(pyo3::wrap_pymodule!(robot_doc))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Callback failures
// ---------------------------------------------------------------------------

thread_local! {
    // `None` outside every callback scope of this thread; inside one, the
    // first exception a Python callback raised there, if any.
    static CALLBACK_SCOPE: RefCell<Option<Option<PyErr>>> = const { RefCell::new(None) };
}

/// Replace the callback scope of this thread and return the previous one.
fn swap_callback_scope(next: Option<Option<PyErr>>) -> Option<Option<PyErr>> {
    CALLBACK_SCOPE
        .try_with(|cell| {
            cell.try_borrow_mut()
                .ok()
                .map(|mut slot| std::mem::replace(&mut *slot, next))
        })
        .ok()
        .flatten()
        .flatten()
}

/// Run `run` in a new callback scope.
///
/// Returns the result of `run` and the first exception a Python callback raised
/// while it ran. Scopes nest: the enclosing scope is restored afterwards, also
/// when `run` unwinds.
pub(crate) fn callback_scope<T>(run: impl FnOnce() -> T) -> (T, Option<PyErr>) {
    struct Restore(Option<Option<Option<PyErr>>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(previous) = self.0.take() {
                drop(swap_callback_scope(previous));
            }
        }
    }

    let mut restore = Restore(Some(swap_callback_scope(Some(None))));
    let value = run();
    let previous = restore.0.take().unwrap_or(None);
    let failure = swap_callback_scope(previous).flatten();
    (value, failure)
}

/// Record the exception of a failed Python callback for the call that runs it.
///
/// The first exception of a scope wins. Gives `error` back when no callback
/// scope is active on this thread.
pub(crate) fn record_callback_failure(error: PyErr) -> Result<(), PyErr> {
    let mut pending = Some(error);
    let mut ignored = None;
    let _ = CALLBACK_SCOPE.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut()
            && let Some(failure) = slot.as_mut()
        {
            if failure.is_none() {
                *failure = pending.take();
            } else {
                ignored = pending.take();
            }
        }
    });
    drop(ignored);
    pending.map_or(Ok(()), Err)
}

/// Release the GIL and run `run` in a callback scope.
///
/// When `run` fails after a Python callback raised, the exception of the
/// callback is raised in place of the error it caused.
pub(crate) fn detach_with_callbacks<T, F>(py: Python<'_>, run: F) -> PyResult<T>
where
    F: FnOnce() -> Result<T, CoppError> + Send,
    T: Send,
{
    let (result, failure) = py.detach(move || callback_scope(run));
    result.map_err(|error| failure.unwrap_or_else(|| to_py_err(error)))
}

/// Lock a mutex, ignoring poisoning: the data it guards stays consistent.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One reference to a Python callable, shared by a core adapter and the
/// Python object that reports it to the garbage collector.
pub(crate) struct CallbackSlot {
    /// The callable; `None` after the garbage collector cleared it.
    callable: Mutex<Option<Py<PyAny>>>,
}

impl CallbackSlot {
    /// A slot that owns `callable`.
    pub(crate) fn new(callable: Py<PyAny>) -> Arc<Self> {
        Arc::new(Self {
            callable: Mutex::new(Some(callable)),
        })
    }

    /// A new reference to the callable.
    pub(crate) fn get(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        lock(&self.callable)
            .as_ref()
            .map(|callable| callable.clone_ref(py))
            .ok_or_else(|| {
                PyRuntimeError::new_err("the callback was cleared by the garbage collector")
            })
    }

    /// A new slot that holds its own reference to the same callable.
    pub(crate) fn duplicate(&self, py: Python<'_>) -> PyResult<Arc<Self>> {
        Ok(Self::new(self.get(py)?))
    }

    /// Report the callable to the garbage collector without blocking.
    pub(crate) fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Ok(guard) = self.callable.try_lock() {
            visit.call(guard.as_ref())?;
        }
        Ok(())
    }

    /// Drop the callable for the garbage collector without blocking.
    pub(crate) fn clear(&self) {
        let cleared = self
            .callable
            .try_lock()
            .ok()
            .and_then(|mut guard| guard.take());
        drop(cleared);
    }

    /// The Python representation of the callable.
    pub(crate) fn repr(&self, py: Python<'_>) -> String {
        self.get(py)
            .and_then(|callable| Ok(callable.bind(py).repr()?.to_string()))
            .unwrap_or_else(|_| "<cleared>".to_owned())
    }
}

/// Report every slot of `slots` to the garbage collector without blocking.
fn visit_slots(
    slots: &Mutex<Vec<Arc<CallbackSlot>>>,
    visit: &PyVisit<'_>,
) -> Result<(), PyTraverseError> {
    if let Ok(slots) = slots.try_lock() {
        for slot in slots.iter() {
            slot.visit(visit)?;
        }
    }
    Ok(())
}

/// Drop the callables of `slots` for the garbage collector without blocking.
fn clear_slots(slots: &Mutex<Vec<Arc<CallbackSlot>>>) {
    if let Ok(slots) = slots.try_lock() {
        for slot in slots.iter() {
            slot.clear();
        }
    }
}

// ---------------------------------------------------------------------------
// Inverse dynamics and function bounds
// ---------------------------------------------------------------------------

/// Inverse dynamics given by a Python callable `f(q, dq, ddq)` or by an object
/// with an `inverse_dynamics(q, dq, ddq)` method.
struct PythonDynamics {
    /// Number of joints.
    dim: usize,
    /// The callable or the object.
    callback: Arc<CallbackSlot>,
}

impl Dynamics for PythonDynamics {
    fn dim(&self) -> usize {
        self.dim
    }

    fn inverse_dynamics(
        &self,
        q: &[f64],
        dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError> {
        Python::attach(|py| {
            call_inverse_dynamics(py, &self.callback, self.dim, q, dq, ddq, tau).map_err(|error| {
                let message = error.to_string();
                let _ = record_callback_failure(error);
                RobotDynamicsError::new(message)
            })
        })
    }
}

/// Call the inverse dynamics of Python and write the torques into `tau`.
fn call_inverse_dynamics(
    py: Python<'_>,
    callback: &CallbackSlot,
    dim: usize,
    q: &[f64],
    dq: &[f64],
    ddq: &[f64],
    tau: &mut [f64],
) -> PyResult<()> {
    let callable = callback.get(py)?;
    let callable = callable.bind(py);
    let q = PyArray1::from_slice(py, q);
    let dq = PyArray1::from_slice(py, dq);
    let ddq = PyArray1::from_slice(py, ddq);
    let result = if callable.is_callable() {
        callable.call1((&q, &dq, &ddq))?
    } else {
        callable.call_method1("inverse_dynamics", (&q, &dq, &ddq))?
    };
    if result.is_none() {
        return Err(PyValueError::new_err(format!(
            "`inverse_dynamics` returned None; expected a one-dimensional float64 array of length {dim}"
        )));
    }
    let wrong_shape = |array: &Bound<'_, PyAny>| {
        let shape = array
            .getattr("shape")
            .and_then(|shape| shape.str().map(|text| text.to_string_lossy().into_owned()))
            .unwrap_or_else(|_| "unknown".to_owned());
        PyValueError::new_err(format!(
            "`inverse_dynamics` must return a one-dimensional float64 array of length {dim}; got shape {shape}"
        ))
    };
    let (raw, ndim) = as_real_ndarray("inverse_dynamics", &result)?;
    if ndim != 1 {
        return Err(wrong_shape(&raw));
    }
    let array_obj = require_contiguous_aligned_float64("inverse_dynamics", &raw)?;
    let array = array_obj
        .extract::<PyReadonlyArray1<'_, f64>>()
        .map_err(|_| wrong_shape(&array_obj))?;
    let values = array.as_slice().map_err(|_| {
        PyValueError::new_err(
            "`inverse_dynamics` must return a contiguous one-dimensional float64 array",
        )
    })?;
    if values.len() != dim {
        return Err(PyValueError::new_err(format!(
            "`inverse_dynamics` returned {} values; expected {dim}",
            values.len()
        )));
    }
    tau.copy_from_slice(values);
    Ok(())
}

/// Check that `callback` is callable or has a callable `inverse_dynamics`.
fn validate_inverse_dynamics(py: Python<'_>, callback: &Py<PyAny>) -> PyResult<()> {
    let callback = callback.bind(py);
    if callback.is_callable() {
        return Ok(());
    }
    if callback.hasattr("inverse_dynamics")? && callback.getattr("inverse_dynamics")?.is_callable()
    {
        return Ok(());
    }
    Err(PyValueError::new_err(
        "`inverse_dynamics` must be a callable or define an `inverse_dynamics(q, dq, ddq)` method",
    ))
}

/// A core bound that calls the Python function of `callback`.
///
/// On failure the values stay `NaN`, which the core reports; the exception of
/// the function is recorded for the call that compiles the rows.
fn function_bound(callback: Arc<CallbackSlot>) -> CoreBound {
    CoreBound::from_fn(move |s, out| {
        Python::attach(|py| {
            if let Err(error) = call_bound_function(py, &callback, s, out) {
                out.fill(f64::NAN);
                let _ = record_callback_failure(error);
            }
        });
    })
}

/// Call a Python bound function at `s` and write its values into `out`.
fn call_bound_function(
    py: Python<'_>,
    callback: &CallbackSlot,
    s: f64,
    out: &mut [f64],
) -> PyResult<()> {
    let callable = callback.get(py)?;
    let result = callable.bind(py).call1((s,))?;
    let values = array_like_to_vec_f64("bound function result", &result)?;
    if values.len() != out.len() {
        return Err(PyValueError::new_err(format!(
            "a bound function returned {} values at s = {s}; expected {}, one per component",
            values.len(),
            out.len()
        )));
    }
    out.copy_from_slice(&values);
    Ok(())
}

// ---------------------------------------------------------------------------
// Bounds and limits
// ---------------------------------------------------------------------------

/// The value of a bound as Python gives it.
enum BoundKind {
    /// The same value for every component and every station.
    Constant(f64),
    /// One value per component.
    PerComponent(Vec<f64>),
    /// One value per component and per station of a path instance: one row
    /// per component, one column per station.
    PerStation(Arc<DMatrix<f64>>),
    /// A piecewise-constant function of the path parameter.
    Piecewise(Piecewise),
    /// A Python function of the path parameter.
    Function(Arc<CallbackSlot>),
}

impl BoundKind {
    /// A copy that holds its own reference to a function.
    fn clone_ref(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(match self {
            Self::Constant(value) => Self::Constant(*value),
            Self::PerComponent(values) => Self::PerComponent(values.clone()),
            Self::PerStation(values) => Self::PerStation(Arc::clone(values)),
            Self::Piecewise(piecewise) => Self::Piecewise(piecewise.clone()),
            Self::Function(slot) => Self::Function(slot.duplicate(py)?),
        })
    }

    /// The core bound; a function gets a new slot, pushed to `adapters`.
    fn to_core(
        &self,
        py: Python<'_>,
        adapters: &mut Vec<Arc<CallbackSlot>>,
    ) -> PyResult<CoreBound> {
        Ok(match self {
            Self::Constant(value) => CoreBound::Constant(*value),
            Self::PerComponent(values) => CoreBound::PerComponent(values.clone()),
            Self::PerStation(values) => CoreBound::PerStation(values.as_ref().clone()),
            Self::Piecewise(piecewise) => CoreBound::Piecewise(piecewise.clone()),
            Self::Function(slot) => {
                let adapter = slot.duplicate(py)?;
                adapters.push(Arc::clone(&adapter));
                function_bound(adapter)
            }
        })
    }

    /// The name of the kind, as `Bound.kind` returns it.
    fn name(&self) -> &'static str {
        match self {
            Self::Constant(_) => "constant",
            Self::PerComponent(_) => "per_component",
            Self::PerStation(_) => "per_station",
            Self::Piecewise(_) => "piecewise",
            Self::Function(_) => "function",
        }
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Self::Function(slot) = self {
            slot.visit(visit)?;
        }
        Ok(())
    }

    fn clear(&self) {
        if let Self::Function(slot) = self {
            slot.clear();
        }
    }

    fn repr(&self, py: Python<'_>) -> String {
        match self {
            Self::Constant(value) => format!("Bound({})", float_repr(*value)),
            Self::PerComponent(values) => format!("Bound({})", list_repr(values)),
            Self::PerStation(values) => format!(
                "Bound.per_station(shape=({}, {}))",
                values.nrows(),
                values.ncols()
            ),
            Self::Piecewise(piecewise) => format!(
                "Bound.piecewise({}, {})",
                list_repr(piecewise.breaks()),
                list_repr(piecewise.values())
            ),
            Self::Function(slot) => format!("Bound.function({})", slot.repr(py)),
        }
    }
}

/// Format a float the way Python prints it.
pub(crate) fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    // The shortest digits that read back as `value`, with a decimal exponent.
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .unwrap_or((scientific.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..16).contains(&exponent) {
        let plain = format!("{value}");
        if plain.contains('.') {
            plain
        } else {
            format!("{plain}.0")
        }
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    }
}

/// Format floats as a Python list.
pub(crate) fn list_repr(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().map(|&value| float_repr(value)).collect();
    format!("[{}]", items.join(", "))
}

/// Read a per-station bound: a two-dimensional array with one row per
/// component and one column per station.
fn per_station_from_value(name: &str, value: &Bound<'_, PyAny>) -> PyResult<BoundKind> {
    let (rows, cols, data) = array_like_to_vec2_f64(name, value)?;
    Ok(BoundKind::PerStation(Arc::new(DMatrix::from_row_slice(
        rows, cols, &data,
    ))))
}

/// Read a `Bound`, a number, one number per component, or a two-dimensional
/// array of per-station values as a bound.
fn bound_from_value(value: &Bound<'_, PyAny>) -> PyResult<BoundKind> {
    if let Ok(bound) = value.cast::<PyBound>() {
        return bound.get().kind.clone_ref(value.py());
    }
    if let Ok(constant) = value.extract::<f64>() {
        return Ok(BoundKind::Constant(constant));
    }
    // An interrupt or an exhausted allocator is passed on as it is, not
    // reported as a wrong bound.
    let py = value.py();
    let fatal = |error: &PyErr| {
        error.is_instance_of::<PyKeyboardInterrupt>(py) || error.is_instance_of::<PyMemoryError>(py)
    };
    match array_like_to_vec_f64("bound", value) {
        Ok(values) => return Ok(BoundKind::PerComponent(values)),
        Err(error) if fatal(&error) => return Err(error),
        Err(_) => {}
    }
    per_station_from_value("bound", value).map_err(|error| {
        if fatal(&error) {
            return error;
        }
        PyTypeError::new_err(
            "a bound must be a Bound, a number, a sequence with one number per component, \
             or a two-dimensional array with one row per component and one column per station",
        )
    })
}

/// Argument parser for a bound: a `Bound`, a number, one number per component,
/// or a two-dimensional array of per-station values.
struct BoundArg(BoundKind);

impl FromPyObject<'_, '_> for BoundArg {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        bound_from_value(&obj.to_owned()).map(Self)
    }
}

/// Upper and lower values of a two-sided bound.
struct SignedValue {
    /// Upper value; must be positive.
    max: BoundKind,
    /// Lower value; must be negative.
    min: BoundKind,
}

impl SignedValue {
    fn clone_ref(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            max: self.max.clone_ref(py)?,
            min: self.min.clone_ref(py)?,
        })
    }

    fn to_core(
        &self,
        py: Python<'_>,
        adapters: &mut Vec<Arc<CallbackSlot>>,
    ) -> PyResult<CoreSignedBound> {
        Ok(CoreSignedBound {
            max: self.max.to_core(py, adapters)?,
            min: self.min.to_core(py, adapters)?,
        })
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.max.visit(visit)?;
        self.min.visit(visit)
    }

    fn clear(&self) {
        self.max.clear();
        self.min.clear();
    }

    fn repr(&self, py: Python<'_>) -> String {
        format!(
            "SignedBound(max={}, min={})",
            self.max.repr(py),
            self.min.repr(py)
        )
    }

    /// The Python object for this value.
    fn to_python(&self, py: Python<'_>) -> PyResult<PySignedBound> {
        Ok(PySignedBound {
            value: self.clone_ref(py)?,
        })
    }
}

/// Argument parser for a two-sided bound: a `SignedBound` or a `(max, min)`
/// tuple.
struct SignedArg(SignedValue);

impl FromPyObject<'_, '_> for SignedArg {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        let obj = obj.to_owned();
        if let Ok(bound) = obj.cast::<PySignedBound>() {
            return bound.get().value.clone_ref(obj.py()).map(Self);
        }
        if let Ok(pair) = obj.cast::<PyTuple>()
            && pair.len() == 2
        {
            return Ok(Self(SignedValue {
                max: bound_from_value(&pair.get_item(0)?)?,
                min: bound_from_value(&pair.get_item(1)?)?,
            }));
        }
        Err(PyTypeError::new_err(
            "a two-sided bound must be a SignedBound or a (max, min) tuple",
        ))
    }
}

/// Copy an optional two-sided bound.
fn clone_signed(py: Python<'_>, value: &Option<SignedValue>) -> PyResult<Option<SignedValue>> {
    value.as_ref().map(|value| value.clone_ref(py)).transpose()
}

/// Format an optional two-sided bound for `__repr__`.
fn signed_repr(py: Python<'_>, value: &Option<SignedValue>) -> String {
    value
        .as_ref()
        .map_or_else(|| "None".to_owned(), |value| value.repr(py))
}

/// Values of one bound, for every component and every station.
///
/// A bound gives a value ``b_i(s)`` for every component ``i`` at every
/// station ``s``; in the configuration space, the components are the joints.
/// Upper values must be positive and lower values negative; an infinite value
/// sets no limit and adds no row. The values at a station are computed when
/// the limit becomes constraint rows there, so one bound serves any number of
/// paths.
///
/// Wherever a bound is expected, a number, a sequence, or a two-dimensional
/// array works directly:
///
/// - ``Bound(2.0)`` or ``2.0``: the same value for every component and
///   station, ``b_i(s) = 2``.
/// - ``Bound([1.0, 2.0])`` or ``[1.0, 2.0]``: one value per component,
///   ``b_i(s) = b_i``.
/// - ``Bound.per_station(values)`` or a two-dimensional array: one value per
///   component and per station of a path instance.
/// - ``Bound.piecewise(breaks, values)``: a piecewise-constant function of
///   ``s``, the same for every component.
/// - ``Bound.function(f)``: any function of ``s``; ``f(s)`` returns one value
///   per component.
///
/// Parameters
/// ----------
/// value : float | ArrayLike | Bound
///     A number gives ``b_i(s) = value`` for every component ``i``. A
///     one-dimensional sequence gives ``b_i(s) = value[i]``. A two-dimensional
///     array gives the bound of ``Bound.per_station``.
///
/// Raises
/// ------
/// TypeError
///     If ``value`` is none of these.
#[pyclass(name = "Bound", module = "copp_py._native", frozen)]
pub(crate) struct PyBound {
    /// The value of the bound.
    kind: BoundKind,
}

#[pymethods]
impl PyBound {
    /// Create a bound from a number, a sequence, or a two-dimensional array.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(text_signature = "(value)")]
    fn new(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            kind: bound_from_value(value)?,
        })
    }

    /// Construct a bound with one value per component and per station of a
    /// path instance.
    ///
    /// ``values`` is a two-dimensional array shaped ``(k, n)``, with ``k`` the
    /// number of components and ``n`` the number of stations. Column ``j``
    /// holds the values at station ``j`` of the instance, counted from 0. A
    /// bound with one component takes a ``(1, n)`` array.
    ///
    /// Such a bound fits only path instances with ``n`` stations and is an
    /// error on any other. To limit a part of a longer path, use a path
    /// instance on just these stations; see ``Constraints.add_limits``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``values`` is not a two-dimensional float64 array.
    #[staticmethod]
    #[pyo3(text_signature = "(values)")]
    fn per_station(values: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            kind: per_station_from_value("values", values)?,
        })
    }

    /// Construct a piecewise-constant bound, the same for every component.
    ///
    /// ``breaks`` holds ``m + 1`` strictly increasing parameters and
    /// ``values`` holds ``m`` values: ``b_i(s) = values[k]`` for
    /// ``breaks[k] <= s < breaks[k + 1]``. At a break, the stricter of the two
    /// neighboring values applies. Every station must lie in
    /// ``[breaks[0], breaks[m]]``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If an argument is not a one-dimensional float64 array.
    /// CoppError
    ///     If the lengths do not match, or ``breaks`` is not finite and
    ///     strictly increasing.
    #[staticmethod]
    #[pyo3(text_signature = "(breaks, values)")]
    fn piecewise(breaks: &Bound<'_, PyAny>, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        let breaks = array_like_to_vec_f64("breaks", breaks)?;
        let values = array_like_to_vec_f64("values", values)?;
        let piecewise = Piecewise::new(&breaks, &values).map_err(to_py_err)?;
        Ok(Self {
            kind: BoundKind::Piecewise(piecewise),
        })
    }

    /// Construct a bound given by a Python function of the path parameter.
    ///
    /// ``f(s)`` receives the parameter ``s`` of a station as a float and must
    /// return one value per component, as a sequence of numbers. It runs when
    /// the limit becomes constraint rows, in
    /// ``PathInstance.generate_constraints`` and ``Constraints.add_limits``.
    /// An exception it raises reaches the caller of that method unchanged. A
    /// ``NaN`` value is an error.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``f`` is not callable.
    #[staticmethod]
    #[pyo3(text_signature = "(f)")]
    fn function(py: Python<'_>, f: Py<PyAny>) -> PyResult<Self> {
        if !f.bind(py).is_callable() {
            return Err(PyTypeError::new_err("`f` must be callable"));
        }
        Ok(Self {
            kind: BoundKind::Function(CallbackSlot::new(f)),
        })
    }

    /// The kind of the bound, one of ``"constant"``, ``"per_component"``,
    /// ``"per_station"``, ``"piecewise"``, and ``"function"``.
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind.name()
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self, py: Python<'_>) -> String {
        self.kind.repr(py)
    }

    /// Expose a stored Python function to the cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.kind.visit(&visit)
    }

    /// Drop a stored Python function to break reference cycles.
    fn __clear__(&self) {
        self.kind.clear();
    }
}

/// Upper and lower values of a two-sided bound.
///
/// It bounds a quantity ``c_i`` of every component ``i`` from both sides,
/// ``min_i(s) <= c_i <= max_i(s)``. Each side is a bound: a number, one number
/// per component, a two-dimensional array of per-station values, or a
/// ``Bound``. The two sides need not be symmetric. Where a two-sided bound is
/// expected, a ``(max, min)`` tuple works directly.
///
/// The signs are checked when the limits are added to a ``LimitSet``. The
/// values of a bound function are checked when the set becomes constraint
/// rows.
///
/// Parameters
/// ----------
/// max : float | ArrayLike | Bound
///     Upper value ``max_i(s)``; must be positive.
/// min : float | ArrayLike | Bound
///     Lower value ``min_i(s)``; must be negative.
#[pyclass(name = "SignedBound", module = "copp_py._native", frozen)]
pub(crate) struct PySignedBound {
    /// The upper and lower values.
    value: SignedValue,
}

#[pymethods]
impl PySignedBound {
    /// Create a two-sided bound from its upper and lower values.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(text_signature = "(max, min)")]
    fn new(max: BoundArg, min: BoundArg) -> Self {
        Self {
            value: SignedValue {
                max: max.0,
                min: min.0,
            },
        }
    }

    /// Construct the symmetric bound with the upper value ``limit`` and the
    /// lower value ``-limit``, for a constant positive ``limit``.
    #[staticmethod]
    #[pyo3(text_signature = "(limit)")]
    fn symmetric(limit: f64) -> Self {
        Self {
            value: SignedValue {
                max: BoundKind::Constant(limit),
                min: BoundKind::Constant(-limit),
            },
        }
    }

    /// Upper value ``max_i(s)`` as a ``Bound``.
    #[getter]
    fn max(&self, py: Python<'_>) -> PyResult<PyBound> {
        Ok(PyBound {
            kind: self.value.max.clone_ref(py)?,
        })
    }

    /// Lower value ``min_i(s)`` as a ``Bound``.
    #[getter]
    fn min(&self, py: Python<'_>) -> PyResult<PyBound> {
        Ok(PyBound {
            kind: self.value.min.clone_ref(py)?,
        })
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self, py: Python<'_>) -> String {
        self.value.repr(py)
    }

    /// Expose stored Python functions to the cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.value.visit(&visit)
    }

    /// Drop stored Python functions to break reference cycles.
    fn __clear__(&self) {
        self.value.clear();
    }
}

/// Kinematic limits on a space of a robot: bounds on the velocity,
/// acceleration, and jerk of each of its coordinates.
///
/// Kinematic means velocity, acceleration, and jerk, as opposed to forces and
/// torques, which ``TorqueLimits`` bound. Pass the limits to
/// ``LimitSet.add_kinematic`` together with the space they bound. The object
/// is immutable: the ``with_*`` methods return a new object.
///
/// In the configuration space the velocity is ``r = dq/dt``, and the fields
/// bound each joint or axis ``i``:
///
/// - ``component_velocity``: ``min_i <= r_i <= max_i``, with ``r_i``
///   component ``i`` of ``r``;
/// - ``component_acceleration``: ``min_i <= dr_i/dt <= max_i``;
/// - ``component_jerk``: ``min_i <= d2r_i/dt2 <= max_i``.
///
/// Every field is optional and is a ``SignedBound`` or a ``(max, min)``
/// tuple. The jerk field needs third derivatives of the path. Constraint rows
/// are added in a fixed order: velocity, acceleration, and jerk.
///
/// Parameters
/// ----------
/// component_velocity : SignedBound | tuple | None, default=None
///     Bounds ``min_i <= r_i <= max_i`` on each component of the velocity.
/// component_acceleration : SignedBound | tuple | None, default=None
///     Bounds ``min_i <= dr_i/dt <= max_i`` on the acceleration of each
///     component.
/// component_jerk : SignedBound | tuple | None, default=None
///     Bounds ``min_i <= d2r_i/dt2 <= max_i`` on the jerk of each component.
///
/// Raises
/// ------
/// TypeError
///     If a field is not a ``SignedBound`` or a ``(max, min)`` tuple of
///     bounds.
#[pyclass(name = "KinematicLimits", module = "copp_py._native", frozen)]
pub(crate) struct PyKinematicLimits {
    /// Bounds on the velocity of every component.
    component_velocity: Option<SignedValue>,
    /// Bounds on the acceleration of every component.
    component_acceleration: Option<SignedValue>,
    /// Bounds on the jerk of every component.
    component_jerk: Option<SignedValue>,
}

#[pymethods]
impl PyKinematicLimits {
    /// Create kinematic limits; every field defaults to no limit.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(
        signature = (component_velocity = None, component_acceleration = None, component_jerk = None),
        text_signature = "(component_velocity=None, component_acceleration=None, component_jerk=None)"
    )]
    fn new(
        component_velocity: Option<SignedArg>,
        component_acceleration: Option<SignedArg>,
        component_jerk: Option<SignedArg>,
    ) -> Self {
        Self {
            component_velocity: component_velocity.map(|arg| arg.0),
            component_acceleration: component_acceleration.map(|arg| arg.0),
            component_jerk: component_jerk.map(|arg| arg.0),
        }
    }

    /// Bounds ``min_i <= r_i <= max_i`` on each component of the velocity, or
    /// ``None``.
    #[getter]
    fn component_velocity(&self, py: Python<'_>) -> PyResult<Option<PySignedBound>> {
        self.component_velocity
            .as_ref()
            .map(|value| value.to_python(py))
            .transpose()
    }

    /// Bounds ``min_i <= dr_i/dt <= max_i`` on the acceleration of each
    /// component, or ``None``.
    #[getter]
    fn component_acceleration(&self, py: Python<'_>) -> PyResult<Option<PySignedBound>> {
        self.component_acceleration
            .as_ref()
            .map(|value| value.to_python(py))
            .transpose()
    }

    /// Bounds ``min_i <= d2r_i/dt2 <= max_i`` on the jerk of each component,
    /// or ``None``. Needs third derivatives of the path.
    #[getter]
    fn component_jerk(&self, py: Python<'_>) -> PyResult<Option<PySignedBound>> {
        self.component_jerk
            .as_ref()
            .map(|value| value.to_python(py))
            .transpose()
    }

    /// Return a copy with ``min_i <= r_i <= max_i`` on each component of the
    /// velocity.
    #[pyo3(text_signature = "($self, max, min)")]
    fn with_component_velocity(
        &self,
        py: Python<'_>,
        max: BoundArg,
        min: BoundArg,
    ) -> PyResult<Self> {
        let mut limits = self.duplicate(py)?;
        limits.component_velocity = Some(SignedValue {
            max: max.0,
            min: min.0,
        });
        Ok(limits)
    }

    /// Return a copy with ``min_i <= dr_i/dt <= max_i`` on the acceleration
    /// of each component.
    #[pyo3(text_signature = "($self, max, min)")]
    fn with_component_acceleration(
        &self,
        py: Python<'_>,
        max: BoundArg,
        min: BoundArg,
    ) -> PyResult<Self> {
        let mut limits = self.duplicate(py)?;
        limits.component_acceleration = Some(SignedValue {
            max: max.0,
            min: min.0,
        });
        Ok(limits)
    }

    /// Return a copy with ``min_i <= d2r_i/dt2 <= max_i`` on the jerk of each
    /// component.
    #[pyo3(text_signature = "($self, max, min)")]
    fn with_component_jerk(&self, py: Python<'_>, max: BoundArg, min: BoundArg) -> PyResult<Self> {
        let mut limits = self.duplicate(py)?;
        limits.component_jerk = Some(SignedValue {
            max: max.0,
            min: min.0,
        });
        Ok(limits)
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self, py: Python<'_>) -> String {
        let mut text = format!(
            "KinematicLimits(component_velocity={}, component_acceleration={}, component_jerk={}",
            signed_repr(py, &self.component_velocity),
            signed_repr(py, &self.component_acceleration),
            signed_repr(py, &self.component_jerk)
        );
        text.push(')');
        text
    }

    /// Expose stored Python functions to the cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in [
            &self.component_velocity,
            &self.component_acceleration,
            &self.component_jerk,
        ]
        .into_iter()
        .flatten()
        {
            value.visit(&visit)?;
        }
        Ok(())
    }

    /// Drop stored Python functions to break reference cycles.
    fn __clear__(&self) {
        for value in [
            &self.component_velocity,
            &self.component_acceleration,
            &self.component_jerk,
        ]
        .into_iter()
        .flatten()
        {
            value.clear();
        }
    }
}

impl PyKinematicLimits {
    /// A copy that holds its own references to bound functions.
    fn duplicate(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            component_velocity: clone_signed(py, &self.component_velocity)?,
            component_acceleration: clone_signed(py, &self.component_acceleration)?,
            component_jerk: clone_signed(py, &self.component_jerk)?,
        })
    }

    /// The core limits; function bounds get new slots, pushed to `adapters`.
    fn to_core(
        &self,
        py: Python<'_>,
        adapters: &mut Vec<Arc<CallbackSlot>>,
    ) -> PyResult<CoreKinematicLimits> {
        let mut limits = CoreKinematicLimits::new();
        if let Some(value) = &self.component_velocity {
            limits.component_velocity = Some(value.to_core(py, adapters)?);
        }
        if let Some(value) = &self.component_acceleration {
            limits.component_acceleration = Some(value.to_core(py, adapters)?);
        }
        if let Some(value) = &self.component_jerk {
            limits.component_jerk = Some(value.to_core(py, adapters)?);
        }
        Ok(limits)
    }
}

/// Torque limits on the joints of a robot.
///
/// ``torque`` bounds ``min_i <= tau_i <= max_i`` on the torque or force of
/// every joint ``i`` at every station. The torques come from the inverse
/// dynamics given to the robot, so the robot needs them when the limits
/// become constraint rows; ``PointMass`` gives ``tau = ddq``, with the joint
/// acceleration ``ddq``. Pass the limits to ``LimitSet.add_dynamic``. The
/// object is immutable: ``with_torque`` returns a new object.
///
/// Parameters
/// ----------
/// torque : SignedBound | tuple | None, default=None
///     Bounds ``min_i <= tau_i <= max_i``; ``None`` sets no limit.
///
/// Raises
/// ------
/// TypeError
///     If ``torque`` is not a ``SignedBound`` or a ``(max, min)`` tuple of
///     bounds.
#[pyclass(name = "TorqueLimits", module = "copp_py._native", frozen)]
pub(crate) struct PyTorqueLimits {
    /// Bounds on the joint torques.
    torque: Option<SignedValue>,
}

#[pymethods]
impl PyTorqueLimits {
    /// Create torque limits.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(signature = (torque = None), text_signature = "(torque=None)")]
    fn new(torque: Option<SignedArg>) -> Self {
        Self {
            torque: torque.map(|arg| arg.0),
        }
    }

    /// Bounds ``min_i <= tau_i <= max_i`` on the joint torques, or ``None``.
    #[getter]
    fn torque(&self, py: Python<'_>) -> PyResult<Option<PySignedBound>> {
        self.torque
            .as_ref()
            .map(|value| value.to_python(py))
            .transpose()
    }

    /// Return a copy with ``min <= tau_i <= max`` on the joint torques.
    #[pyo3(text_signature = "($self, max, min)")]
    fn with_torque(&self, max: BoundArg, min: BoundArg) -> Self {
        Self {
            torque: Some(SignedValue {
                max: max.0,
                min: min.0,
            }),
        }
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self, py: Python<'_>) -> String {
        format!("TorqueLimits(torque={})", signed_repr(py, &self.torque))
    }

    /// Expose stored Python functions to the cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(value) = &self.torque {
            value.visit(&visit)?;
        }
        Ok(())
    }

    /// Drop stored Python functions to break reference cycles.
    fn __clear__(&self) {
        if let Some(value) = &self.torque {
            value.clear();
        }
    }
}

impl PyTorqueLimits {
    /// The core limits; function bounds get new slots, pushed to `adapters`.
    fn to_core(
        &self,
        py: Python<'_>,
        adapters: &mut Vec<Arc<CallbackSlot>>,
    ) -> PyResult<CoreTorqueLimits> {
        let mut limits = CoreTorqueLimits::new();
        if let Some(value) = &self.torque {
            limits.torque = Some(value.to_core(py, adapters)?);
        }
        Ok(limits)
    }
}

// ---------------------------------------------------------------------------
// Arguments of tracking
// ---------------------------------------------------------------------------

/// Read station parameters: finite values of a one-dimensional array.
fn stations_arg(s: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let s = array_like_to_vec_f64("s", s)?;
    if !s.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err("`s` entries must be finite"));
    }
    Ok(s)
}

/// Read a derivative matrix shaped `(dim, n)`.
fn derivative_arg(
    name: &str,
    value: &Bound<'_, PyAny>,
    dim: usize,
    n: usize,
) -> PyResult<DMatrix<f64>> {
    let (rows, cols, data) = array_like_to_vec2_f64(name, value)?;
    if rows != dim || cols != n {
        return Err(PyValueError::new_err(format!(
            "`{name}` has shape ({rows}, {cols}); expected (dim, len(s)) = ({dim}, {n})"
        )));
    }
    try_row_major_to_dmatrix(rows, cols, &data)
}

/// Read the source of a path instance: a `Path`, or a tuple of derivatives
/// `(q, dq, ddq)` or `(q, dq, ddq, dddq)` shaped `(dim, n)`, with `dim` the
/// number of coordinates of the space of the path.
///
/// Returns the core source and the Python path, if the source is one.
fn source_arg(
    source: &Bound<'_, PyAny>,
    dim: usize,
    n: usize,
) -> PyResult<(PathSource, Option<Py<PyPath>>)> {
    if let Ok(path) = source.cast::<PyPath>() {
        let shared = path.borrow().shared_path();
        return Ok((PathSource::Path(shared), Some(path.clone().unbind())));
    }
    if let Ok(arrays) = source.cast::<PyTuple>() {
        if !(3..=4).contains(&arrays.len()) {
            return Err(PyValueError::new_err(format!(
                "a tuple of derivatives holds (q, dq, ddq) or (q, dq, ddq, dddq); got {} arrays",
                arrays.len()
            )));
        }
        let q = derivative_arg("q", &arrays.get_item(0)?, dim, n)?;
        let dq = derivative_arg("dq", &arrays.get_item(1)?, dim, n)?;
        let ddq = derivative_arg("ddq", &arrays.get_item(2)?, dim, n)?;
        // A `None` jerk, as `PathInstance.eval` returns it, means no third
        // derivatives.
        let dddq = match arrays.len() {
            4 => {
                let dddq = arrays.get_item(3)?;
                if dddq.is_none() {
                    None
                } else {
                    Some(derivative_arg("dddq", &dddq, dim, n)?)
                }
            }
            _ => None,
        };
        let derivatives = PathDerivatives {
            q,
            dq: Some(dq),
            ddq: Some(ddq),
            dddq,
        };
        return Ok((PathSource::Derivatives(derivatives), None));
    }
    Err(PyTypeError::new_err(
        "`source` must be a Path or a tuple (q, dq, ddq) or (q, dq, ddq, dddq) of arrays shaped (dim, len(s))",
    ))
}

// ---------------------------------------------------------------------------
// Shared values and the input of a problem
// ---------------------------------------------------------------------------

/// State of a value that calls share and change.
enum Slot<T> {
    /// Available; readers and solvers share it.
    Ready(Arc<T>),
    /// Taken out by a change that has not returned yet.
    Busy,
    /// Lost by a change that unwound.
    Broken,
}

/// A value that readers share and a change takes out for its duration.
pub(crate) struct ShareCell<T> {
    /// The value or why it is not available.
    slot: Mutex<Slot<T>>,
    /// The name of the value in error messages.
    noun: &'static str,
    /// Who shares the value and when it can change, for the error of a change
    /// that finds the value shared.
    sharers: &'static str,
}

impl<T> ShareCell<T> {
    fn new(value: T, noun: &'static str, sharers: &'static str) -> Self {
        Self {
            slot: Mutex::new(Slot::Ready(Arc::new(value))),
            noun,
            sharers,
        }
    }

    /// The error of a value that is not available.
    fn unavailable(&self, slot: &Slot<T>) -> PyErr {
        let noun = self.noun;
        PyRuntimeError::new_err(match slot {
            Slot::Ready(_) => format!("the {noun} is in use by {}", self.sharers),
            Slot::Busy => format!(
                "the {noun} is busy: another call is changing it, for example the call that runs this callback"
            ),
            Slot::Broken => format!("the {noun} is unusable after an internal error"),
        })
    }

    /// Share the value with a reader or a solver.
    fn share(&self) -> PyResult<Arc<T>> {
        match &*lock(&self.slot) {
            Slot::Ready(value) => Ok(Arc::clone(value)),
            other => Err(self.unavailable(other)),
        }
    }

    /// Take the value out for a change; nobody else may hold it.
    fn take(&self) -> PyResult<(T, Taken<'_, T>)> {
        let mut slot = lock(&self.slot);
        match std::mem::replace(&mut *slot, Slot::Busy) {
            Slot::Ready(shared) => match Arc::try_unwrap(shared) {
                Ok(value) => Ok((value, Taken { cell: Some(self) })),
                Err(shared) => {
                    let error = self.unavailable(&Slot::Ready(Arc::clone(&shared)));
                    *slot = Slot::Ready(shared);
                    Err(error)
                }
            },
            other => {
                let error = self.unavailable(&other);
                *slot = other;
                Err(error)
            }
        }
    }

    /// A short description of the state for `__repr__`.
    fn state(&self) -> Option<&'static str> {
        match &*lock(&self.slot) {
            Slot::Ready(_) => None,
            Slot::Busy => Some("busy"),
            Slot::Broken => Some("broken"),
        }
    }
}

/// A taken value's return ticket: the cell is broken unless the value comes
/// back.
struct Taken<'a, T> {
    /// The cell that waits for its value; `None` once the value is back.
    cell: Option<&'a ShareCell<T>>,
}

impl<T> Taken<'_, T> {
    /// Put the value back.
    fn restore(mut self, value: T) {
        if let Some(cell) = self.cell.take() {
            *lock(&cell.slot) = Slot::Ready(Arc::new(value));
        }
    }
}

impl<T> Drop for Taken<'_, T> {
    fn drop(&mut self) {
        if let Some(cell) = self.cell.take() {
            *lock(&cell.slot) = Slot::Broken;
        }
    }
}

type ConstraintsCell = ShareCell<CoreConstraints>;

/// The input of a solver problem: a `Constraints` object, alone or paired
/// with the path instance whose stations it describes.
pub(crate) struct ProblemInputArg {
    /// The Python object given as input, kept for the `input` attribute and
    /// the collector.
    object: Py<PyAny>,
    /// The path instance of a pair.
    instance: Option<Arc<CoreInstance<'static>>>,
    /// The constraint rows.
    constraints: Arc<ConstraintsCell>,
}

/// The input lent to one solver call.
pub(crate) struct SharedInput {
    /// The path instance of a pair.
    instance: Option<Arc<CoreInstance<'static>>>,
    /// The constraint rows.
    constraints: Arc<CoreConstraints>,
}

impl ProblemInputArg {
    /// Read the `input` argument of a problem.
    pub(crate) fn new(input: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(constraints) = input.cast::<PyConstraints>() {
            return Ok(Self {
                object: input.clone().unbind(),
                instance: None,
                constraints: Arc::clone(&constraints.get().cell),
            });
        }
        if let Ok(pair) = input.cast::<PyTuple>()
            && pair.len() == 2
        {
            let first = pair.get_item(0)?;
            let second = pair.get_item(1)?;
            if let (Ok(instance), Ok(constraints)) = (
                first.cast::<PyPathInstance>(),
                second.cast::<PyConstraints>(),
            ) {
                return Ok(Self {
                    object: input.clone().unbind(),
                    instance: Some(instance.get().instance.share()?),
                    constraints: Arc::clone(&constraints.get().cell),
                });
            }
        }
        if input.cast::<PyPathInstance>().is_ok() {
            return Err(PyTypeError::new_err(
                "a PathInstance holds no constraint rows; pass (instance, constraints), \
                 with constraints = instance.generate_constraints(limits)",
            ));
        }
        Err(PyTypeError::new_err(
            "`input` must be a Constraints object or a (PathInstance, Constraints) tuple",
        ))
    }

    /// The Python object given as input.
    pub(crate) fn object(&self, py: Python<'_>) -> Py<PyAny> {
        self.object.clone_ref(py)
    }

    /// Share the input with one solver call.
    pub(crate) fn share(&self) -> PyResult<SharedInput> {
        Ok(SharedInput {
            instance: self.instance.clone(),
            constraints: self.constraints.share()?,
        })
    }

    /// Report the Python object of the input to the cycle collector.
    pub(crate) fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.object)
    }
}

impl SharedInput {
    /// The problem input of the core.
    pub(crate) fn input(&self) -> ProblemInput<'_> {
        match &self.instance {
            Some(instance) => ProblemInput::from((instance.as_ref(), self.constraints.as_ref())),
            None => ProblemInput::from(self.constraints.as_ref()),
        }
    }
}

// ---------------------------------------------------------------------------
// Row queries of Constraints
// ---------------------------------------------------------------------------

/// Default a half-open station interval to the stored stations.
fn default_interval(
    rows: &CoreConstraints,
    idx_s_from: Option<usize>,
    idx_s_to: Option<usize>,
) -> (usize, usize) {
    (
        idx_s_from.unwrap_or_else(|| rows.idx_s_start()),
        idx_s_to.unwrap_or_else(|| rows.idx_s_end()),
    )
}

fn rows_s_values<'py>(
    py: Python<'py>,
    rows: &CoreConstraints,
    idx_s_from: Option<usize>,
    idx_s_to: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (from, to) = default_interval(rows, idx_s_from, idx_s_to);
    let values = rows
        .s_vec(from, to)
        .map_err(|error| to_py_err(error.into()))?;
    Ok(PyArray1::from_vec(py, values))
}

fn rows_amax_values<'py>(
    py: Python<'py>,
    rows: &CoreConstraints,
    idx_s_from: Option<usize>,
    idx_s_to: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (from, to) = default_interval(rows, idx_s_from, idx_s_to);
    let values = rows
        .amax_vec(from, to)
        .map_err(|error| to_py_err(error.into()))?;
    Ok(PyArray1::from_vec(py, values))
}

fn rows_exceed_topp2(
    rows: &CoreConstraints,
    a: &Bound<'_, PyAny>,
    idx_s_start: usize,
) -> PyResult<(f64, f64)> {
    let a = array_like_to_vec_f64("a", a)?;
    Ok(rows.exceed_topp2(idx_s_start, &a))
}

fn rows_exceed_topp3(
    rows: &CoreConstraints,
    a: &Bound<'_, PyAny>,
    b: Option<&Bound<'_, PyAny>>,
    num_stationary: Option<(usize, usize)>,
    idx_s_start: usize,
) -> PyResult<(f64, f64, f64)> {
    if let Ok(profile) = a.cast::<PyProfile3rd>() {
        if b.is_some() || num_stationary.is_some() {
            return Err(PyValueError::new_err(
                "pass either a `Profile3rd` or `a`, `b`, and `num_stationary`, not both",
            ));
        }
        let profile = profile.borrow();
        let (a, b, num_stationary) = profile.as_parts();
        return Ok(rows.exceed_topp3(idx_s_start, a, b, num_stationary));
    }
    let b =
        b.ok_or_else(|| PyValueError::new_err("`b` is required unless `a` is a `Profile3rd`"))?;
    let a = array_like_to_vec_f64("a", a)?;
    let b = array_like_to_vec_f64("b", b)?;
    Ok(rows.exceed_topp3(idx_s_start, &a, &b, num_stationary.unwrap_or((0, 0))))
}

/// Parser for `MatrixLayout | str | None` arguments of the raw row methods.
#[derive(Clone, Copy)]
struct MatrixLayoutArg(PyMatrixLayout);

impl FromPyObject<'_, '_> for MatrixLayoutArg {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        if obj.is_none() {
            return Ok(Self(PyMatrixLayout::SampleMajor));
        }
        if let Ok(layout) = obj.extract::<PyMatrixLayout>() {
            return Ok(Self(layout));
        }
        if let Ok(text) = obj.extract::<String>() {
            return match normalize_token(&text).as_str() {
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

/// Normalize user-facing option strings for lenient matching.
fn normalize_token(text: &str) -> String {
    text.trim().to_ascii_lowercase().replace('-', "_")
}

/// Convert a Python matrix to a core `(rows, n_samples)` matrix.
fn matrix_to_dmatrix(
    name: &str,
    value: &Bound<'_, PyAny>,
    layout: PyMatrixLayout,
) -> PyResult<DMatrix<f64>> {
    let (rows, cols, data) = array_like_to_vec2_f64(name, value)?;
    match layout {
        PyMatrixLayout::SampleMajor => Ok(DMatrix::from_vec(cols, rows, data)),
        PyMatrixLayout::DimMajor => try_row_major_to_dmatrix(rows, cols, &data),
    }
}

/// The error of an object whose references the garbage collector cleared.
fn cleared_by_collector(noun: &str) -> PyErr {
    PyRuntimeError::new_err(format!(
        "the {noun} was cleared by the garbage collector"
    ))
}

// ---------------------------------------------------------------------------
// Space
// ---------------------------------------------------------------------------

/// Handle of a space of a robot.
///
/// Every robot has the configuration space, returned by ``Robot.config()``:
/// the coordinates the robot drives, such as joints or machine axes, along
/// which the path is planned. Limits name the space they bound, and a path is
/// given in a space.
///
/// A handle is a small immutable value. Handles of the same space compare
/// equal and hash alike. A handle is valid only with the robot that created
/// it; using it with another robot is an error.
#[pyclass(
    name = "Space",
    module = "copp_py._native",
    frozen,
    eq,
    hash,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PySpace {
    /// The core handle.
    space: CoreSpace,
    /// Number of coordinates of the space.
    dim: usize,
}

impl PySpace {
    /// The handle of `space`, a space of `robot`.
    pub(crate) fn new(robot: &CoreRobot, space: CoreSpace) -> Self {
        Self {
            space,
            dim: robot.space_dim(space),
        }
    }

    /// The representation of the handle.
    pub(crate) fn repr(&self) -> String {
        format!("Space(index={}, dim={})", self.space.index(), self.dim)
    }
}

#[pymethods]
impl PySpace {
    /// Number of coordinates of the space; for the configuration space, the
    /// number of joints.
    #[getter]
    fn dim(&self) -> usize {
        self.dim
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        self.repr()
    }
}

// ---------------------------------------------------------------------------
// PointMass
// ---------------------------------------------------------------------------

/// Inverse dynamics of a unit point mass per joint, ``tau = ddq``.
///
/// Torque limits and torque objectives need inverse dynamics. Pass a
/// ``PointMass`` as ``inverse_dynamics`` to ``Robot`` when the torque of each
/// joint is its acceleration, for example to bound the accelerations with a
/// torque limit, or to penalize them with a torque objective. The library
/// computes these torques itself and calls no Python code for them.
///
/// Parameters
/// ----------
/// dim : int
///     Number of joints. It must equal the ``dim`` of the robot.
#[pyclass(name = "PointMass", module = "copp_py._native", frozen)]
pub(crate) struct PyPointMass {
    /// Number of joints.
    dim: usize,
}

#[pymethods]
impl PyPointMass {
    /// Create point masses for ``dim`` joints.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(signature = (dim), text_signature = "(dim)")]
    fn new(dim: usize) -> Self {
        Self { dim }
    }

    /// Number of joints.
    #[getter]
    fn dim(&self) -> usize {
        self.dim
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!("PointMass(dim={})", self.dim)
    }
}

// ---------------------------------------------------------------------------
// Robot
// ---------------------------------------------------------------------------

/// A robot model: its configuration space and its dynamics.
///
/// The model describes the machine; a path describes where it goes, and
/// limits describe how fast it may move.
///
/// - The configuration space, ``robot.config()``, holds the ``dim``
///   coordinates the robot drives, such as joints or machine axes; paths are
///   given in it.
/// - ``track`` puts a path on a grid of stations and returns a
///   ``PathInstance``.
/// - A ``LimitSet`` holds the limits, each in one space of the robot, and
///   serves any number of paths of this robot.
///   ``PathInstance.generate_constraints`` turns it into the constraint rows
///   of a path, which the solvers read.
///
/// The path instances of a robot share it.
///
/// Parameters
/// ----------
/// dim : int
///     Number of joints, the dimension of the configuration space.
/// inverse_dynamics : PointMass | callable | object | None, default=None
///     ``PointMass(dim)`` for ``tau = ddq``; or ``f(q, dq, ddq)``, or an
///     object with an ``inverse_dynamics(q, dq, ddq)`` method, returning the
///     joint torques of one state. The arguments are the joint positions,
///     velocities, and accelerations, each a one-dimensional float64 array
///     of length ``dim``; the result must convert to such an array. The
///     torques must have the form given in the notes below. ``None`` gives a
///     robot without joint torques: torque limits and torque objectives
///     raise ``CoppError`` on it. The dynamics are fixed for the life of
///     the robot. They run when torque limits become constraint rows and
///     when COPP problems with torque objectives are built; an exception
///     they raise reaches the caller unchanged.
///
/// Raises
/// ------
/// ValueError
///     If ``dim`` is zero or too large, ``inverse_dynamics`` is a
///     ``PointMass`` of another dimension, or it is neither callable nor has
///     a callable ``inverse_dynamics`` method.
///
/// Notes
/// -----
/// The inverse dynamics must give the torques in the form
/// ``tau = M(q) ddq + C(q, dq) dq + g(q) + f(q, sgn(dq))``, where ``M(q)`` is
/// the inertia matrix, ``C(q, dq)`` the Coriolis and centrifugal matrix with
/// ``C(q, k dq) = k C(q, dq)`` for any scalar ``k``, ``g(q)`` the gravity
/// term, and ``f`` the friction, with the sign taken element-wise. The sign
/// function must map zero and near-zero velocities to 0, for example
/// ``abs(dq[i]) <= 1e-16``.
///
/// The friction ``f`` may only be Coulomb friction, or no friction
/// (``f = 0``). Coulomb friction may depend on the joint positions and on the
/// direction of each joint velocity, but not on the size of the velocity, and
/// it is zero for a joint whose velocity is zero. It may be asymmetric: for
/// example ``f[i]`` is ``f_plus[i]``, ``-f_minus[i]``, or 0 when
/// ``dq[i] > 0``, ``dq[i] < 0``, or ``dq[i] == 0``, respectively, where the
/// magnitudes ``f_plus[i]`` and ``f_minus[i]`` of the two directions may
/// differ and may depend on ``q``. Viscous friction, such as ``D dq``, and
/// any other friction that changes with the size of the velocity are not
/// supported: the library does not detect them, and torque limits and torque
/// objectives then use wrong torques.
#[pyclass(name = "Robot", module = "copp_py._native", frozen)]
pub(crate) struct PyRobot {
    /// The model, shared with the path instances of the robot.
    model: ShareCell<CoreRobot>,
    /// The configuration space.
    config: PySpace,
    /// The Python inverse dynamics, if any.
    dynamics: Option<Arc<CallbackSlot>>,
    /// Whether the model has inverse dynamics, from Python or a point mass.
    has_dynamics: bool,
}

/// Who shares the model of a robot, for the error of a change that finds it
/// shared.
const MODEL_SHARERS: &str = "a path instance or another call";

impl PyRobot {
    /// The Python object of `model`, whose dynamics call `dynamics`.
    fn from_model(model: CoreRobot, dynamics: Option<Arc<CallbackSlot>>) -> Self {
        let config = PySpace::new(&model, model.config());
        let has_dynamics = model.has_dynamics();
        Self {
            model: ShareCell::new(model, "Robot object", MODEL_SHARERS),
            config,
            dynamics,
            has_dynamics,
        }
    }

    /// The Python object of `model`. With `inverse_dynamics`, the model gets
    /// these dynamics first: a `PointMass`, attached as the point mass of the
    /// library, or a callable `f(q, dq, ddq)` or an object with an
    /// `inverse_dynamics(q, dq, ddq)` method.
    pub(crate) fn with_dynamics(
        py: Python<'_>,
        model: CoreRobot,
        inverse_dynamics: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if let Some(object) = inverse_dynamics.as_ref()
            && let Ok(point_mass) = object.bind(py).cast::<PyPointMass>()
        {
            let (dim, joints) = (point_mass.get().dim, model.dim());
            if dim != joints {
                return Err(PyValueError::new_err(format!(
                    "`inverse_dynamics` is a PointMass for {dim} joints, but the robot has {joints}"
                )));
            }
            let model = model.with_dynamics(CorePointMass::new(dim)).map_err(to_py_err)?;
            return Ok(Self::from_model(model, None));
        }
        if let Some(callback) = inverse_dynamics.as_ref() {
            validate_inverse_dynamics(py, callback)?;
        }
        let dim = model.dim();
        let dynamics = inverse_dynamics.map(CallbackSlot::new);
        let model = match &dynamics {
            Some(callback) => model
                .with_dynamics(PythonDynamics {
                    dim,
                    callback: Arc::clone(callback),
                })
                .map_err(to_py_err)?,
            None => model,
        };
        Ok(Self::from_model(model, dynamics))
    }

    /// Share the model with one call or one path instance.
    pub(crate) fn model(&self) -> PyResult<Arc<CoreRobot>> {
        self.model.share()
    }
}

#[pymethods]
impl PyRobot {
    /// Create a robot.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(
        signature = (dim, inverse_dynamics = None),
        text_signature = "(dim, inverse_dynamics=None)"
    )]
    fn new(py: Python<'_>, dim: usize, inverse_dynamics: Option<Py<PyAny>>) -> PyResult<Self> {
        if dim == 0 {
            return Err(PyValueError::new_err("`dim` must be a positive integer"));
        }
        if dim > MAX_PYTHON_ROBOT_DIM {
            return Err(PyValueError::new_err(format!(
                "`dim` ({dim}) exceeds maximum supported robot dimension ({MAX_PYTHON_ROBOT_DIM})"
            )));
        }
        let model = CoreRobot::new(dim).map_err(to_py_err)?;
        Self::with_dynamics(py, model, inverse_dynamics)
    }

    /// Number of joints, the dimension of the configuration space.
    #[getter]
    fn dim(&self) -> usize {
        self.config.dim
    }

    /// Whether the robot has inverse dynamics, a ``PointMass`` or a Python
    /// function, and with them joint torques.
    #[getter]
    fn has_inverse_dynamics(&self) -> bool {
        self.has_dynamics
    }

    /// Return the configuration space: the coordinates the robot drives.
    ///
    /// Returns
    /// -------
    /// Space
    ///     The handle of the configuration space, to pass to ``track``,
    ///     ``LimitSet.add_kinematic``, and ``PathInstance.eval``.
    fn config(&self) -> PySpace {
        self.config
    }

    /// Put a path on the stations ``s``.
    ///
    /// The returned instance holds no limits:
    /// ``PathInstance.generate_constraints`` turns a ``LimitSet`` into
    /// constraint rows on its stations.
    ///
    /// Parameters
    /// ----------
    /// space : Space
    ///     The space the path is given in, for example ``robot.config()``:
    ///     the path then gives the joint positions.
    /// source : Path | tuple
    ///     A ``Path``, which the instance can evaluate anywhere in its range,
    ///     or a tuple of derivatives ``(q, dq, ddq)`` or
    ///     ``(q, dq, ddq, dddq)`` with respect to ``s``, each a
    ///     two-dimensional array shaped ``(space.dim, len(s))``: one column
    ///     per station. A ``None`` ``dddq`` means no third derivatives, as
    ///     ``PathInstance.eval`` returns it. Jerk limits need ``dddq`` or a
    ///     path with third derivatives.
    /// s : ArrayLike
    ///     Strictly increasing, finite path parameters of the stations; at
    ///     least one.
    /// idx_s_start : int, default=0
    ///     Station id of the first station. Station ids say where the path
    ///     lies within a longer one, whose ``Constraints`` grow batch by
    ///     batch: ``Constraints.add_limits`` puts the rows at these ids. For
    ///     the batch after the last one, pass ``constraints.idx_s_end``.
    /// path_regularity_tol : float | None, default=None
    ///     Tolerance of the path regularity check that problems run on the
    ///     instance: finite and non-negative, or ``inf`` to skip the check.
    ///     ``None`` uses the default, ``0.2``.
    ///
    /// Returns
    /// -------
    /// PathInstance
    ///     The stations and the path on them. It shares the robot and the
    ///     path, and keeps working after the caller drops them.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If an array has the wrong shape or ``s`` is not finite.
    /// TypeError
    ///     If ``space`` is not a ``Space``, or ``source`` is neither a
    ///     ``Path`` nor a tuple of arrays.
    /// CoppError
    ///     If ``space`` belongs to another robot, ``s`` is empty or not
    ///     strictly increasing, the path does not cover ``s`` or has the
    ///     wrong dimension, the derivatives are not finite, the station ids
    ///     exceed the range of integers, or ``path_regularity_tol`` is
    ///     negative or ``NaN``. An exception raised by a path evaluator is
    ///     raised unchanged.
    #[pyo3(
        signature = (space, source, s, *, idx_s_start = 0, path_regularity_tol = None),
        text_signature = "($self, space, source, s, *, idx_s_start=0, path_regularity_tol=None)"
    )]
    fn track(
        slf: &Bound<'_, Self>,
        space: PySpace,
        source: &Bound<'_, PyAny>,
        s: &Bound<'_, PyAny>,
        idx_s_start: usize,
        path_regularity_tol: Option<f64>,
    ) -> PyResult<PyPathInstance> {
        let py = slf.py();
        let model = slf.get().model()?;
        model
            .check_space(space.space, "Robot::track")
            .map_err(to_py_err)?;
        let s = stations_arg(s)?;
        let (source, path) = source_arg(source, space.dim, s.len())?;
        let instance = detach_with_callbacks(py, move || {
            let instance = model
                .track_shared(space.space, source, &s)?
                .with_idx_s_start(idx_s_start)?;
            match path_regularity_tol {
                Some(tol) => instance.with_path_regularity_tol(tol),
                None => Ok(instance),
            }
        })?;
        Ok(PyPathInstance {
            instance: ShareCell::new(instance, "path instance", INSTANCE_SHARERS),
            robot: Mutex::new(Some(slf.clone().unbind())),
            path: Mutex::new(path),
        })
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        let has_inverse_dynamics = if self.has_dynamics {
            "True"
        } else {
            "False"
        };
        format!(
            "Robot(dim={}, has_inverse_dynamics={has_inverse_dynamics})",
            self.config.dim
        )
    }

    /// Expose the stored Python callables to the cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(dynamics) = &self.dynamics {
            dynamics.visit(&visit)?;
        }
        Ok(())
    }

    /// Drop the stored Python callables to break reference cycles.
    fn __clear__(&self) {
        if let Some(dynamics) = &self.dynamics {
            dynamics.clear();
        }
    }
}

// ---------------------------------------------------------------------------
// LimitSet
// ---------------------------------------------------------------------------

/// One limit of a set, as Python gave it.
enum StoredLimits {
    /// Kinematic limits and the space they bound.
    Kinematic(CoreSpace, Py<PyKinematicLimits>),
    /// Torque limits.
    Dynamic(Py<PyTorqueLimits>),
}

impl StoredLimits {
    /// A new reference to the same limits.
    fn clone_ref(&self, py: Python<'_>) -> Self {
        match self {
            Self::Kinematic(space, limits) => Self::Kinematic(*space, limits.clone_ref(py)),
            Self::Dynamic(limits) => Self::Dynamic(limits.clone_ref(py)),
        }
    }

    /// Add the limits to `set`; function bounds get new slots, pushed to
    /// `adapters`.
    fn add_to(
        &self,
        py: Python<'_>,
        set: &mut CoreLimitSet,
        adapters: &mut Vec<Arc<CallbackSlot>>,
    ) -> PyResult<()> {
        match self {
            Self::Kinematic(space, limits) => {
                let limits = limits.get().to_core(py, adapters)?;
                set.add_kinematic(*space, limits).map_err(to_py_err)?;
            }
            Self::Dynamic(limits) => {
                let limits = limits.get().to_core(py, adapters)?;
                set.add_dynamic(limits).map_err(to_py_err)?;
            }
        }
        Ok(())
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        match self {
            Self::Kinematic(_, limits) => visit.call(limits),
            Self::Dynamic(limits) => visit.call(limits),
        }
    }
}

/// Limits in physical terms: how fast a machine, a tool, or a process may
/// move.
///
/// A set holds any number of limits. ``add_kinematic`` bounds the motion in
/// one space of the robot, and ``add_dynamic`` bounds the torque. Limits may
/// overlap: each one gives its own constraint rows, so the stricter limit
/// holds.
///
/// Bound at least the velocity and the acceleration of every joint. Without
/// acceleration or torque limits, the speed jumps between neighboring
/// stations, for example from rest to full speed. When no limit bounds the
/// motion at some station, the solver raises an error.
///
/// A set belongs to one robot, but it knows no path and no station, so it
/// serves any number of paths of this robot. It becomes constraint rows on
/// the stations of a ``PathInstance`` in one of two ways:
///
/// - ``PathInstance.generate_constraints`` creates the ``Constraints`` of one
///   path;
/// - ``Constraints.add_limits`` adds rows to existing constraints, for new
///   stations after the last one or for stations that are there already.
///
/// Mistakes are reported as early as they can be known:
///
/// - When a limit is added: a space of another robot, a wrong number of
///   values, an upper value that is not positive, a lower value that is not
///   negative, or ``NaN``.
/// - When the set becomes constraint rows: a piecewise bound that does not
///   cover the stations, a per-station bound without one column per station,
///   or a wrong value from a bound function.
///
/// Parameters
/// ----------
/// robot : Robot
///     The robot whose paths the limits bound.
#[pyclass(name = "LimitSet", module = "copp_py._native", frozen)]
pub(crate) struct PyLimitSet {
    /// The core set. A change replaces it by a changed copy while a reader
    /// still holds it.
    core: Mutex<Arc<CoreLimitSet>>,
    /// The limits in the order they were added; a copy of the set builds its
    /// own core set from them.
    limits: Mutex<Vec<StoredLimits>>,
    /// The robot of the set.
    robot: Mutex<Option<Py<PyRobot>>>,
    /// Python functions of the bounds of the core set.
    adapters: Mutex<Vec<Arc<CallbackSlot>>>,
}

impl PyLimitSet {
    /// Share the core set with one call that reads it.
    pub(crate) fn share(&self) -> Arc<CoreLimitSet> {
        Arc::clone(&lock(&self.core))
    }

    /// A new reference to the robot of the set.
    fn robot_ref(&self, py: Python<'_>) -> PyResult<Py<PyRobot>> {
        lock(&self.robot)
            .as_ref()
            .map(|robot| robot.clone_ref(py))
            .ok_or_else(|| cleared_by_collector("limit set"))
    }

    /// Add one limit to the core set and remember it.
    fn add(&self, py: Python<'_>, limits: StoredLimits) -> PyResult<()> {
        let mut adapters = Vec::new();
        {
            // Function bounds are not called here, so no Python code runs
            // while the lock is held.
            let mut core = lock(&self.core);
            let mut changed = CoreLimitSet::clone(&core);
            limits.add_to(py, &mut changed, &mut adapters)?;
            *core = Arc::new(changed);
        }
        lock(&self.adapters).extend(adapters);
        lock(&self.limits).push(limits);
        Ok(())
    }
}

#[pymethods]
impl PyLimitSet {
    /// Create a set without limits.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(text_signature = "(robot)")]
    fn new(robot: &Bound<'_, PyRobot>) -> PyResult<Self> {
        let core = CoreLimitSet::new(&*robot.get().model()?);
        Ok(Self {
            core: Mutex::new(Arc::new(core)),
            limits: Mutex::new(Vec::new()),
            robot: Mutex::new(Some(robot.clone().unbind())),
            adapters: Mutex::new(Vec::new()),
        })
    }

    /// The robot whose paths the limits bound.
    #[getter]
    fn robot(&self, py: Python<'_>) -> PyResult<Py<PyRobot>> {
        self.robot_ref(py)
    }

    /// Whether the set has no limits.
    #[getter]
    fn is_empty(&self) -> bool {
        lock(&self.core).is_empty()
    }

    /// Bound the motion in ``space``.
    ///
    /// Parameters
    /// ----------
    /// space : Space
    ///     The space the limits bound, for example ``robot.config()``.
    /// limits : KinematicLimits
    ///     The bounds; see ``KinematicLimits``.
    ///
    /// Returns
    /// -------
    /// LimitSet
    ///     This set, so that calls can be chained.
    ///
    /// Raises
    /// ------
    /// CoppError
    ///     If ``space`` belongs to another robot, a bound has the wrong
    ///     number of values, an upper value is not positive, a lower value is
    ///     not negative, or a value is ``NaN``. The set is then unchanged.
    #[pyo3(text_signature = "($self, space, limits)")]
    fn add_kinematic<'py>(
        slf: &Bound<'py, Self>,
        space: PySpace,
        limits: &Bound<'py, PyKinematicLimits>,
    ) -> PyResult<Bound<'py, Self>> {
        let stored = StoredLimits::Kinematic(space.space, limits.clone().unbind());
        slf.get().add(slf.py(), stored)?;
        Ok(slf.clone())
    }

    /// Bound the torque that the dynamics of the robot give.
    ///
    /// The torques come from the inverse dynamics given to the robot;
    /// ``PointMass`` gives ``tau = ddq``. The robot needs the dynamics when
    /// the rows are generated, not yet when the limit is added.
    ///
    /// Parameters
    /// ----------
    /// limits : TorqueLimits
    ///     The bounds; see ``TorqueLimits``.
    ///
    /// Returns
    /// -------
    /// LimitSet
    ///     This set, so that calls can be chained.
    ///
    /// Raises
    /// ------
    /// CoppError
    ///     If the bound does not have one value per joint, an upper value is
    ///     not positive, a lower value is not negative, or a value is ``NaN``.
    ///     The set is then unchanged.
    #[pyo3(text_signature = "($self, limits)")]
    fn add_dynamic<'py>(
        slf: &Bound<'py, Self>,
        limits: &Bound<'py, PyTorqueLimits>,
    ) -> PyResult<Bound<'py, Self>> {
        let stored = StoredLimits::Dynamic(limits.clone().unbind());
        slf.get().add(slf.py(), stored)?;
        Ok(slf.clone())
    }

    /// Return a copy of the set, with the same limits.
    ///
    /// The copy and the set change independently, so one set can be the
    /// common part of several: copy it, then add the limits that differ.
    fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        let robot = self.robot_ref(py)?;
        let limits: Vec<StoredLimits> = lock(&self.limits)
            .iter()
            .map(|limits| limits.clone_ref(py))
            .collect();
        let mut core = CoreLimitSet::new(&*robot.get().model()?);
        let mut adapters = Vec::new();
        for limits in &limits {
            limits.add_to(py, &mut core, &mut adapters)?;
        }
        Ok(Self {
            core: Mutex::new(Arc::new(core)),
            limits: Mutex::new(limits),
            robot: Mutex::new(Some(robot)),
            adapters: Mutex::new(adapters),
        })
    }

    /// Return a copy of the set, as ``copy`` does.
    fn __copy__(&self, py: Python<'_>) -> PyResult<Self> {
        self.copy(py)
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!("LimitSet(limits={})", lock(&self.limits).len())
    }

    /// Expose the robot, the limits, and the stored Python functions to the
    /// cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Ok(robot) = self.robot.try_lock() {
            visit.call(robot.as_ref())?;
        }
        if let Ok(limits) = self.limits.try_lock() {
            for limits in limits.iter() {
                limits.visit(&visit)?;
            }
        }
        visit_slots(&self.adapters, &visit)
    }

    /// Drop the references to Python objects to break reference cycles.
    fn __clear__(&self) {
        clear_slots(&self.adapters);
        let limits = self
            .limits
            .try_lock()
            .map(|mut limits| std::mem::take(&mut *limits))
            .unwrap_or_default();
        let robot = self
            .robot
            .try_lock()
            .ok()
            .and_then(|mut robot| robot.take());
        drop((limits, robot));
    }
}

// ---------------------------------------------------------------------------
// TorqueCoefficients
// ---------------------------------------------------------------------------

/// Torque coefficients on consecutive stations.
///
/// At station ``k`` the joint torque is affine in ``a_k = (ds/dt)^2`` and
/// ``b_k = d2s/dt2``::
///
///     tau_k = A_k * a_k + B_k * b_k + G_k
///
/// Column ``j`` of ``a``, ``b``, and ``g`` holds ``A_k``, ``B_k``, and
/// ``G_k``, where ``k = idx_s_start + j`` is the station id.
///
/// A COPP problem computes the coefficients from the robot dynamics when its
/// input has a ``PathInstance``. When the input is a ``Constraints`` object
/// alone and an objective uses torque, pass the coefficients to the problem
/// as ``torque_coefficients``, for example the ones
/// ``PathInstance.torque_coefficients`` returns. For a problem whose stations
/// come from several path instances, join the arrays of their coefficients
/// column by column. The object is immutable.
///
/// Parameters
/// ----------
/// idx_s_start : int
///     Station id of the first column.
/// a, b, g : ArrayLike
///     Two-dimensional arrays of one shape ``(dim, n)``, with ``dim`` the
///     number of joints and ``n`` the number of stations: one column per
///     station.
///
/// Raises
/// ------
/// ValueError
///     If an argument is not a two-dimensional float64 array.
/// CoppError
///     If the three arrays differ in shape, have no rows, or hold a value
///     that is not finite.
#[pyclass(name = "TorqueCoefficients", module = "copp_py._native", frozen)]
pub(crate) struct PyTorqueCoefficients {
    /// The coefficients, shared with the problems that read them.
    inner: Arc<CoreTorqueCoefficients>,
}

impl PyTorqueCoefficients {
    /// The Python object of coefficients that a problem or the core holds.
    pub(crate) fn from_shared(inner: Arc<CoreTorqueCoefficients>) -> Self {
        Self { inner }
    }

    /// Share the coefficients with a problem.
    pub(crate) fn share(&self) -> Arc<CoreTorqueCoefficients> {
        Arc::clone(&self.inner)
    }
}

#[pymethods]
impl PyTorqueCoefficients {
    /// Create torque coefficients from three arrays of one shape.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(text_signature = "(idx_s_start, a, b, g)")]
    fn new(
        idx_s_start: usize,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        g: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let read = |name: &str, value: &Bound<'_, PyAny>| -> PyResult<DMatrix<f64>> {
            let (rows, cols, data) = array_like_to_vec2_f64(name, value)?;
            Ok(DMatrix::from_row_slice(rows, cols, &data))
        };
        let coefficients =
            CoreTorqueCoefficients::new(idx_s_start, read("a", a)?, read("b", b)?, read("g", g)?)
                .map_err(to_py_err)?;
        Ok(Self::from_shared(Arc::new(coefficients)))
    }

    /// Station id of the first column.
    #[getter]
    fn idx_s_start(&self) -> usize {
        self.inner.idx_s_start()
    }

    /// Number of stations covered.
    #[getter]
    fn len(&self) -> usize {
        self.inner.len()
    }

    /// Return ``len(coefficients)``, the number of stations covered.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Number of joints, the number of rows of each array.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// Coefficients ``A_k`` of ``a_k``, shaped ``(dim, len)`` with one column
    /// per station.
    ///
    /// A fresh NumPy array is returned on each access.
    #[getter]
    fn a<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        matrix_to_pyarray2(py, self.inner.a(), PyMatrixLayout::DimMajor)
    }

    /// Coefficients ``B_k`` of ``b_k``, shaped ``(dim, len)`` with one column
    /// per station.
    ///
    /// A fresh NumPy array is returned on each access.
    #[getter]
    fn b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        matrix_to_pyarray2(py, self.inner.b(), PyMatrixLayout::DimMajor)
    }

    /// Constant terms ``G_k``, shaped ``(dim, len)`` with one column per
    /// station.
    ///
    /// A fresh NumPy array is returned on each access.
    #[getter]
    fn g<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        matrix_to_pyarray2(py, self.inner.g(), PyMatrixLayout::DimMajor)
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        format!(
            "TorqueCoefficients(idx_s_start={}, dim={}, len={})",
            self.inner.idx_s_start(),
            self.inner.dim(),
            self.inner.len()
        )
    }
}

// ---------------------------------------------------------------------------
// PathInstance
// ---------------------------------------------------------------------------

/// A path of a robot on a grid of stations.
///
/// ``Robot.track`` creates it. The instance holds the path and what follows
/// from the path and the robot: the path parameter ``s`` and the id of every
/// station, the derivatives of the path at every station, and the path
/// itself, for ``eval``. It holds no limits and no constraint rows, and it
/// never changes.
///
/// ``generate_constraints`` turns a ``LimitSet`` into the constraint rows of
/// this path, and ``Constraints.add_limits`` adds further rows. Both only
/// read the instance, so one instance serves any number of limit sets.
///
/// Give a problem the instance and its rows as a pair,
/// ``(instance, constraints)``. The problem then checks that the path is
/// regular enough to be time-parameterized, and takes the torque coefficients
/// of COPP objectives from the instance.
///
/// The instance shares the robot and the path, so it keeps working after the
/// caller drops them. For online planning, create one instance per batch of
/// stations, and number them with the ``idx_s_start`` argument of
/// ``Robot.track``.
#[pyclass(name = "PathInstance", module = "copp_py._native", frozen)]
pub(crate) struct PyPathInstance {
    /// The core instance; it shares the robot and the path.
    instance: ShareCell<CoreInstance<'static>>,
    /// The robot, kept reachable for the cycle collector while the instance
    /// uses its callables.
    robot: Mutex<Option<Py<PyRobot>>>,
    /// The Python path the instance evaluates, if the source is one.
    path: Mutex<Option<Py<PyPath>>>,
}

/// Who shares a path instance, for the error of a call that needs it alone.
const INSTANCE_SHARERS: &str = "a problem or another call";

impl PyPathInstance {
    /// The first station id and the number of stations of the closed interval
    /// `[idx_s_start, idx_s_final]`; `None` means the end of the instance.
    fn station_span(
        &self,
        idx_s_start: Option<usize>,
        idx_s_final: Option<usize>,
    ) -> PyResult<(usize, usize)> {
        let instance = self.instance.share()?;
        let idx_s_start = idx_s_start.unwrap_or_else(|| instance.idx_s_start());
        let idx_s_final =
            idx_s_final.unwrap_or_else(|| instance.idx_s_start() + (instance.len() - 1));
        let Some(s_len) = idx_s_final
            .checked_sub(idx_s_start)
            .and_then(|d| d.checked_add(1))
        else {
            return Err(PyValueError::new_err(format!(
                "idx_s_final ({idx_s_final}) must be >= idx_s_start ({idx_s_start})"
            )));
        };
        Ok((idx_s_start, s_len))
    }
}

#[pymethods]
impl PyPathInstance {
    /// Number of joints of the robot.
    #[getter]
    fn dim(&self) -> PyResult<usize> {
        Ok(self.instance.share()?.robot().dim())
    }

    /// Number of stations, at least one.
    #[getter]
    fn len(&self) -> PyResult<usize> {
        Ok(self.instance.share()?.len())
    }

    /// Return ``len(instance)``, the number of stations.
    fn __len__(&self) -> PyResult<usize> {
        Ok(self.instance.share()?.len())
    }

    /// Station id of the first station, ``0`` unless ``Robot.track`` got
    /// another ``idx_s_start``.
    #[getter]
    fn idx_s_start(&self) -> PyResult<usize> {
        Ok(self.instance.share()?.idx_s_start())
    }

    /// The path parameters of the stations, in increasing order.
    ///
    /// A fresh NumPy array is returned on each access.
    #[getter]
    fn s<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(PyArray1::from_slice(py, self.instance.share()?.s()))
    }

    /// The space the path is given in.
    #[getter]
    fn source(&self) -> PyResult<PySpace> {
        let instance = self.instance.share()?;
        Ok(PySpace::new(instance.robot(), instance.source()))
    }

    /// The robot of this instance.
    #[getter]
    fn robot(&self, py: Python<'_>) -> PyResult<Py<PyRobot>> {
        lock(&self.robot)
            .as_ref()
            .map(|robot| robot.clone_ref(py))
            .ok_or_else(|| cleared_by_collector("path instance"))
    }

    /// Tolerance of the path regularity check that problems run on this
    /// instance; ``inf`` skips the check.
    ///
    /// It is set by the ``path_regularity_tol`` argument of ``Robot.track``
    /// and defaults to ``0.2``.
    #[getter]
    fn path_regularity_tol(&self) -> PyResult<f64> {
        Ok(self.instance.share()?.path_regularity_tol())
    }

    /// Check that the path is regular enough for a problem of ``order`` on
    /// the stations ``[idx_s_start, idx_s_final]``.
    ///
    /// A second-order problem needs a path with a continuous first
    /// derivative and a bounded second derivative; a third-order problem
    /// also needs a continuous second derivative. The solvers see the
    /// derivatives only at the stations, so both requirements are tested
    /// interval by interval: the trapezoidal step of the next derivative
    /// must reproduce the change across the interval, within ``tol`` times
    /// the derivative scale. The test of the second derivative needs third
    /// derivatives, which the instance has once a jerk limit needed them, or
    /// when the given derivatives include them; otherwise only the first
    /// test runs. Problems run this check with ``path_regularity_tol``.
    ///
    /// Parameters
    /// ----------
    /// idx_s_start, idx_s_final : int | None, default=None
    ///     Station ids of the first and the last station, both included.
    ///     ``None`` means the first and the last station of the instance.
    /// order : int, default=2
    ///     ``2`` or ``3``: the order of the problem.
    /// tol : float | None, default=None
    ///     Tolerance; ``None`` uses ``path_regularity_tol``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``idx_s_final < idx_s_start``.
    /// CoppError
    ///     If the path is not regular, the stations are not in the instance,
    ///     or ``order`` or ``tol`` is invalid. The message names the interval
    ///     and the remedy.
    #[pyo3(
        signature = (idx_s_start = None, idx_s_final = None, order = 2, tol = None),
        text_signature = "($self, idx_s_start=None, idx_s_final=None, order=2, tol=None)"
    )]
    fn check_path_regularity(
        &self,
        idx_s_start: Option<usize>,
        idx_s_final: Option<usize>,
        order: u8,
        tol: Option<f64>,
    ) -> PyResult<()> {
        let instance = self.instance.share()?;
        let (idx_s_start, s_len) = self.station_span(idx_s_start, idx_s_final)?;
        let tol = tol.unwrap_or_else(|| instance.path_regularity_tol());
        instance
            .check_path_regularity(idx_s_start, s_len, order, tol)
            .map_err(to_py_err)
    }

    /// Return the torque coefficients of the robot dynamics on the stations
    /// ``[idx_s_start, idx_s_final]``.
    ///
    /// A problem given the instance takes them by itself. Call this when a
    /// COPP problem reads a ``Constraints`` object alone and an objective
    /// uses torque, and pass the result to the problem as
    /// ``torque_coefficients``. Coefficients that a torque limit computed are
    /// copied from the instance; the others are computed from the robot
    /// dynamics.
    ///
    /// Parameters
    /// ----------
    /// idx_s_start, idx_s_final : int | None, default=None
    ///     Station ids of the first and the last station, both included.
    ///     ``None`` means the first and the last station of the instance.
    ///
    /// Returns
    /// -------
    /// TorqueCoefficients
    ///     The coefficients ``A_k``, ``B_k``, and ``G_k`` of
    ///     ``tau_k = A_k * a_k + B_k * b_k + G_k`` on these stations.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``idx_s_final < idx_s_start``.
    /// CoppError
    ///     If the robot has no inverse dynamics, a station is not in the
    ///     instance, or the dynamics fail at a station. An exception raised by
    ///     the inverse dynamics is raised unchanged.
    #[pyo3(
        signature = (idx_s_start = None, idx_s_final = None),
        text_signature = "($self, idx_s_start=None, idx_s_final=None)"
    )]
    fn torque_coefficients(
        &self,
        py: Python<'_>,
        idx_s_start: Option<usize>,
        idx_s_final: Option<usize>,
    ) -> PyResult<PyTorqueCoefficients> {
        let (idx_s_start, s_len) = self.station_span(idx_s_start, idx_s_final)?;
        let instance = self.instance.share()?;
        let coefficients =
            detach_with_callbacks(py, move || instance.torque_coefficients(idx_s_start, s_len))?;
        Ok(PyTorqueCoefficients::from_shared(Arc::new(coefficients)))
    }

    /// Evaluate the path in ``space`` at the parameters ``s``, with
    /// derivatives with respect to ``s``.
    ///
    /// For example, after solving, evaluate the configuration space on a time
    /// grid to get the commands of every axis. ``s`` needs no order. A
    /// ``Path`` source is evaluated anywhere in its range; derivatives given
    /// as arrays are known only at their stations.
    ///
    /// Parameters
    /// ----------
    /// space : Space
    ///     The space to evaluate in, for example ``robot.config()``.
    /// s : ArrayLike
    ///     Finite parameters to evaluate.
    ///
    /// Returns
    /// -------
    /// tuple
    ///     ``(q, dq, ddq, dddq)``: arrays shaped ``(space.dim, len(s))`` of
    ///     the position and its derivatives with respect to ``s``, one column
    ///     per value of ``s``. ``dddq`` is ``None`` when the source has no
    ///     third derivatives.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``s`` is not finite.
    /// CoppError
    ///     If ``space`` belongs to another robot, or a parameter is outside
    ///     the path or not a station of given derivatives. An exception
    ///     raised by a path evaluator is raised unchanged.
    #[pyo3(text_signature = "($self, space, s)")]
    #[allow(clippy::type_complexity)]
    fn eval<'py>(
        &self,
        py: Python<'py>,
        space: PySpace,
        s: &Bound<'py, PyAny>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Option<Bound<'py, PyArray2<f64>>>,
    )> {
        let s = stations_arg(s)?;
        let instance = self.instance.share()?;
        let derivatives = detach_with_callbacks(py, move || instance.eval(space.space, &s))?;
        let to_array =
            |matrix: &DMatrix<f64>| matrix_to_pyarray2(py, matrix, PyMatrixLayout::DimMajor);
        let missing = || PyRuntimeError::new_err("the path evaluation returned no derivatives");
        let dq = derivatives.dq.as_ref().ok_or_else(missing)?;
        let ddq = derivatives.ddq.as_ref().ok_or_else(missing)?;
        Ok((
            to_array(&derivatives.q)?,
            to_array(dq)?,
            to_array(ddq)?,
            derivatives.dddq.as_ref().map(to_array).transpose()?,
        ))
    }

    /// Turn limits into constraint rows on every station of this path.
    ///
    /// The rows carry the station ids of the instance and refer to neither
    /// the instance nor the limits. Give a problem both the instance and the
    /// rows, ``(instance, constraints)``: it then checks that the path can be
    /// time-parameterized, and its objectives may use the torque. From the
    /// ``Constraints`` object alone, it reads only the rows.
    ///
    /// To add further limits to the rows, or the stations of the next path,
    /// use ``Constraints.add_limits``.
    ///
    /// Parameters
    /// ----------
    /// limits : LimitSet
    ///     The limits, of the robot of this instance.
    ///
    /// Returns
    /// -------
    /// Constraints
    ///     The constraint rows on the stations of this path.
    ///
    /// Raises
    /// ------
    /// CoppError
    ///     The errors of ``Constraints.add_limits``.
    #[pyo3(text_signature = "($self, limits)")]
    fn generate_constraints(
        &self,
        py: Python<'_>,
        limits: &Bound<'_, PyLimitSet>,
    ) -> PyResult<PyConstraints> {
        let instance = self.instance.share()?;
        let limits = limits.get().share();
        let rows = detach_with_callbacks(py, move || instance.generate_constraints(&limits))?;
        Ok(PyConstraints::from_core(rows))
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        match self.instance.share() {
            Ok(instance) => format!(
                "PathInstance(dim={}, len={}, idx_s_start={})",
                instance.robot().dim(),
                instance.len(),
                instance.idx_s_start()
            ),
            Err(_) => format!(
                "PathInstance({})",
                self.instance.state().unwrap_or("unavailable")
            ),
        }
    }

    /// Expose the robot and the path to the cycle collector.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Ok(robot) = self.robot.try_lock() {
            visit.call(robot.as_ref())?;
        }
        if let Ok(path) = self.path.try_lock() {
            visit.call(path.as_ref())?;
        }
        Ok(())
    }

    /// Drop the references to Python objects to break reference cycles.
    fn __clear__(&self) {
        let path = self.path.try_lock().ok().and_then(|mut path| path.take());
        let robot = self
            .robot
            .try_lock()
            .ok()
            .and_then(|mut robot| robot.take());
        drop((path, robot));
    }
}

// ---------------------------------------------------------------------------
// Constraints
// ---------------------------------------------------------------------------

/// Constraint rows on stations of the path parameter: the inequalities that
/// solver problems read.
///
/// ``PathInstance.generate_constraints`` creates the rows of one path from a
/// ``LimitSet``, and ``add_limits`` adds rows to existing constraints: on new
/// stations after the last one, as online planning does, or on stations that
/// are there already. Rows can also be written by hand with ``append_s`` and
/// the ``add_constraint_*`` methods, alone or on top of rows that come from
/// limits.
///
/// Pass the object as the ``input`` of a problem, alone or as the pair
/// ``(instance, constraints)`` with the path instance whose stations it
/// describes. Alone, the problem skips the path regularity check, and COPP
/// objectives that use torque need the pair or the ``torque_coefficients``
/// of the problem.
///
/// Stations have ids. The first station has the id ``idx_s_start``, which
/// grows as stations are dropped from the front, and ``idx_s_end`` is one
/// past the last. Matrices of the ``add_constraint_*`` methods default to
/// ``MatrixLayout.SAMPLE_MAJOR``: rows are stations and columns are
/// constraint rows.
///
/// Parameters
/// ----------
/// capacity : int | None, default=None
///     Number of stations to allocate up front; ``None`` allocates 1000.
///     The buffer grows as needed.
///
/// Raises
/// ------
/// ValueError
///     If ``capacity`` is zero or too large to allocate.
#[pyclass(name = "Constraints", module = "copp_py._native", frozen)]
pub(crate) struct PyConstraints {
    /// The rows, shared with the problems that read them.
    cell: Arc<ConstraintsCell>,
}

impl PyConstraints {
    /// The Python object of rows that the core created.
    pub(crate) fn from_core(rows: CoreConstraints) -> Self {
        Self {
            cell: Arc::new(ShareCell::new(
                rows,
                "Constraints object",
                "a solver or another call; change it after that call returns",
            )),
        }
    }

    /// Run a change on the rows; no Python code runs meanwhile.
    fn change<R>(&self, run: impl FnOnce(&mut CoreConstraints) -> R) -> PyResult<R> {
        let (mut rows, taken) = self.cell.take()?;
        let result = run(&mut rows);
        taken.restore(rows);
        Ok(result)
    }

    /// Run a change that may call Python code, with the GIL released.
    fn change_with_callbacks<R: Send>(
        &self,
        py: Python<'_>,
        run: impl FnOnce(&mut CoreConstraints) -> Result<R, CoppError> + Send,
    ) -> PyResult<R> {
        let (mut rows, taken) = self.cell.take()?;
        let (rows, result, failure) = py.detach(move || {
            let (result, failure) = callback_scope(|| run(&mut rows));
            (rows, result, failure)
        });
        taken.restore(rows);
        result.map_err(|error| failure.unwrap_or_else(|| to_py_err(error)))
    }
}

#[pymethods]
impl PyConstraints {
    /// Create an empty constraint buffer.
    // The arguments are documented on the class, because Python does not show
    // the text written on a constructor.
    #[new]
    #[pyo3(signature = (capacity = None), text_signature = "(capacity=None)")]
    fn new(capacity: Option<usize>) -> PyResult<Self> {
        if capacity == Some(0) {
            return Err(PyValueError::new_err(
                "`capacity` must be a positive integer or None",
            ));
        }
        let rows = CoreConstraints::with_capacity(capacity.unwrap_or(DEFAULT_CONSTRAINTS_CAPACITY))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self::from_core(rows))
    }

    /// Number of stations.
    #[getter]
    fn len(&self) -> PyResult<usize> {
        Ok(self.cell.share()?.len())
    }

    /// Whether the buffer has no station.
    #[getter]
    fn is_empty(&self) -> PyResult<bool> {
        Ok(self.cell.share()?.is_empty())
    }

    /// Station id of the first station.
    #[getter]
    fn idx_s_start(&self) -> PyResult<usize> {
        Ok(self.cell.share()?.idx_s_start())
    }

    /// Station id one past the last station, which is the id that the next
    /// station gets.
    #[getter]
    fn idx_s_end(&self) -> PyResult<usize> {
        Ok(self.cell.share()?.idx_s_end())
    }

    /// Station-id range ``(idx_s_start, idx_s_end)``, half-open.
    #[getter]
    fn idx_s_range(&self) -> PyResult<(usize, usize)> {
        let rows = self.cell.share()?;
        Ok((rows.idx_s_start(), rows.idx_s_end()))
    }

    /// Return ``len(constraints)``, the number of stations.
    fn __len__(&self) -> PyResult<usize> {
        self.len()
    }

    /// Return whether the buffer has at least one station.
    fn __bool__(&self) -> PyResult<bool> {
        Ok(!self.is_empty()?)
    }

    /// Return a compact representation for interactive Python sessions.
    fn __repr__(&self) -> String {
        if let Some(state) = self.cell.state() {
            return format!("Constraints({state})");
        }
        match self.cell.share() {
            Ok(rows) => format!(
                "Constraints(len={}, idx_s_range=({}, {}))",
                rows.len(),
                rows.idx_s_start(),
                rows.idx_s_end()
            ),
            Err(_) => "Constraints()".to_owned(),
        }
    }

    /// Add the rows of ``limits`` on the stations of ``path``.
    ///
    /// The station ids of ``path`` choose between two uses:
    ///
    /// - They start right after the last station: the stations are added,
    ///   with their rows. Online planning grows one ``Constraints`` object in
    ///   this way, batch by batch, and each batch brings its own limits.
    ///   Number a batch with the ``idx_s_start`` argument of ``Robot.track``
    ///   and ``idx_s_end``; new constraints start at station id 0.
    /// - They name stations that exist, at the same path parameters: these
    ///   stations get more rows, and the stricter limit holds. Use a short
    ///   path instance to limit only a part of a path.
    ///
    /// Parameters
    /// ----------
    /// limits : LimitSet
    ///     The limits, of the robot of ``path``.
    /// path : PathInstance
    ///     The path instance whose stations get the rows.
    ///
    /// Returns
    /// -------
    /// Constraints
    ///     This object, so that calls can be chained.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If a solver or another call uses the constraints.
    /// CoppError
    ///     If the station ids of ``path`` do neither, a path parameter of an
    ///     existing station differs, the parameters of new stations do not
    ///     increase from the last one, ``limits`` belongs to another robot, a
    ///     piecewise bound does not cover the stations, a per-station bound
    ///     does not have one column per station of ``path``, a bound function
    ///     gives ``NaN`` or a value with the wrong sign, a jerk limit meets a
    ///     path without third derivatives, a torque limit meets a robot
    ///     without inverse dynamics, or the dynamics fail. The constraints are
    ///     then unchanged. An exception raised by the inverse
    ///     dynamics, a bound function, or a path evaluator is raised
    ///     unchanged.
    #[pyo3(text_signature = "($self, limits, path)")]
    fn add_limits<'py>(
        slf: &Bound<'py, Self>,
        limits: &Bound<'py, PyLimitSet>,
        path: &Bound<'py, PyPathInstance>,
    ) -> PyResult<Bound<'py, Self>> {
        let limits = limits.get().share();
        let instance = path.get().instance.share()?;
        slf.get().change_with_callbacks(slf.py(), move |rows| {
            rows.add_limits(&limits, &instance).map(|_| ())
        })?;
        Ok(slf.clone())
    }

    /// Append strictly increasing station parameters.
    ///
    /// ``s`` may be any one-dimensional ArrayLike value convertible to
    /// float64. If the buffer already has stations, ``s[0]`` must be greater
    /// than the last one.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``s`` is not a one-dimensional float64 array or is not finite.
    /// ConstraintError
    ///     If ``s`` is not strictly increasing after the stored stations.
    #[pyo3(text_signature = "($self, s)")]
    fn append_s(&self, s: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = stations_arg(s)?;
        self.change(|rows| rows.with_s(&s).map(|_| ()))?
            .map_err(|error| to_py_err(error.into()))
    }

    /// Return the station parameters ``s`` over ``[idx_s_from, idx_s_to)``.
    ///
    /// The interval defaults to every station.
    #[pyo3(
        signature = (idx_s_from = None, idx_s_to = None),
        text_signature = "($self, idx_s_from=None, idx_s_to=None)"
    )]
    fn s_values<'py>(
        &self,
        py: Python<'py>,
        idx_s_from: Option<usize>,
        idx_s_to: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let rows = self.cell.share()?;
        rows_s_values(py, &rows, idx_s_from, idx_s_to)
    }

    /// Return the first-order upper bounds ``a <= amax`` over
    /// ``[idx_s_from, idx_s_to)``.
    ///
    /// ``a = (ds/dt)^2``; the interval defaults to every station.
    #[pyo3(
        signature = (idx_s_from = None, idx_s_to = None),
        text_signature = "($self, idx_s_from=None, idx_s_to=None)"
    )]
    fn amax_values<'py>(
        &self,
        py: Python<'py>,
        idx_s_from: Option<usize>,
        idx_s_to: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let rows = self.cell.share()?;
        rows_amax_values(py, &rows, idx_s_from, idx_s_to)
    }

    /// Return the parameter ``s`` of the station with the id ``idx_s``.
    ///
    /// Raises
    /// ------
    /// ConstraintError
    ///     If the station is not in the buffer.
    #[pyo3(text_signature = "($self, idx_s)")]
    fn s_value(&self, idx_s: usize) -> PyResult<f64> {
        self.cell
            .share()?
            .get_s(idx_s)
            .map_err(|error| to_py_err(error.into()))
    }

    /// Return the first-order upper bound ``amax`` of the station with the id
    /// ``idx_s``.
    ///
    /// Raises
    /// ------
    /// ConstraintError
    ///     If the station is not in the buffer.
    #[pyo3(text_signature = "($self, idx_s)")]
    fn amax_value(&self, idx_s: usize) -> PyResult<f64> {
        self.cell
            .share()?
            .get_amax(idx_s)
            .map_err(|error| to_py_err(error.into()))
    }

    /// Remove every station and row.
    ///
    /// With ``keep_idx_s=True`` the next station gets the id that the first
    /// station had, ``idx_s_start``; otherwise ids restart at ``0``.
    #[pyo3(signature = (*, keep_idx_s = false), text_signature = "($self, *, keep_idx_s=False)")]
    fn clear(&self, keep_idx_s: bool) -> PyResult<()> {
        self.change(|rows| rows.clear(keep_idx_s))
    }

    /// Remove ``n_cols`` stations from the front.
    ///
    /// The other stations keep their ids.
    #[pyo3(text_signature = "($self, n_cols)")]
    fn pop_front_n(&self, n_cols: usize) -> PyResult<()> {
        self.change(|rows| rows.pop_front(ModePopConstraints::PopNCols(n_cols)))
    }

    /// Remove ``n_cols`` stations from the back.
    #[pyo3(text_signature = "($self, n_cols)")]
    fn pop_back_n(&self, n_cols: usize) -> PyResult<()> {
        self.change(|rows| rows.pop_back(ModePopConstraints::PopNCols(n_cols)))
    }

    /// Remove front stations until the kept stations start at ``idx_s_cut``.
    #[pyo3(text_signature = "($self, idx_s_cut)")]
    fn pop_front_until(&self, idx_s_cut: usize) -> PyResult<()> {
        self.change(|rows| rows.pop_front(ModePopConstraints::CutAtIdxS(idx_s_cut)))
    }

    /// Remove back stations until the kept stations end before ``idx_s_cut``.
    #[pyo3(text_signature = "($self, idx_s_cut)")]
    fn pop_back_until(&self, idx_s_cut: usize) -> PyResult<()> {
        self.change(|rows| rows.pop_back(ModePopConstraints::CutAtIdxS(idx_s_cut)))
    }

    /// Add or tighten first-order rows ``a <= amax``.
    ///
    /// ``amax`` holds the bounds of the stations starting at the id
    /// ``idx_s``; with ``SAMPLE_MAJOR`` layout each matrix row is a station
    /// and each column a constraint row. Each station keeps the smallest bound.
    #[pyo3(
        signature = (amax, idx_s, *, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "($self, amax, idx_s, *, layout='sample_major')"
    )]
    fn add_constraint_1st(
        &self,
        amax: &Bound<'_, PyAny>,
        idx_s: usize,
        layout: MatrixLayoutArg,
    ) -> PyResult<()> {
        let amax = matrix_to_dmatrix("amax", amax, layout.0)?;
        self.change(|rows| {
            rows.with_constraint_1order(&amax.as_view(), idx_s)
                .map(|_| ())
        })?
        .map_err(|error| to_py_err(error.into()))
    }

    /// Add second-order rows ``acc_a * a + acc_b * b <= acc_max``.
    ///
    /// ``a = (ds/dt)^2`` and ``b = d2s/dt2``. Each matrix holds the rows of the
    /// stations starting at the id ``idx_s``; with ``SAMPLE_MAJOR`` layout
    /// each matrix row is a station and each column a constraint row.
    ///
    /// ``is_negative=True`` flips the sign of every matrix, ``acc_max``
    /// included, so the rows read ``acc_a * a + acc_b * b >= acc_max``. Pass
    /// the lower values as ``acc_max`` to get the lower side of a two-sided
    /// bound from the same matrices.
    #[pyo3(
        signature = (acc_a, acc_b, acc_max, idx_s, *, is_negative = false, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "($self, acc_a, acc_b, acc_max, idx_s, *, is_negative=False, layout='sample_major')"
    )]
    fn add_constraint_2nd(
        &self,
        acc_a: &Bound<'_, PyAny>,
        acc_b: &Bound<'_, PyAny>,
        acc_max: &Bound<'_, PyAny>,
        idx_s: usize,
        is_negative: bool,
        layout: MatrixLayoutArg,
    ) -> PyResult<()> {
        let acc_a = matrix_to_dmatrix("acc_a", acc_a, layout.0)?;
        let acc_b = matrix_to_dmatrix("acc_b", acc_b, layout.0)?;
        let acc_max = matrix_to_dmatrix("acc_max", acc_max, layout.0)?;
        self.change(|rows| {
            rows.with_constraint_2order(
                &acc_a.as_view(),
                &acc_b.as_view(),
                &acc_max.as_view(),
                idx_s,
                is_negative,
            )
            .map(|_| ())
        })?
        .map_err(|error| to_py_err(error.into()))
    }

    /// Add third-order rows
    /// ``sqrt(a) * (jerk_a * a + jerk_b * b + jerk_c * c + jerk_d) <= jerk_max``.
    ///
    /// Each matrix holds the rows of the stations starting at the id
    /// ``idx_s``; with ``SAMPLE_MAJOR`` layout each matrix row is a station
    /// and each column a constraint row.
    ///
    /// ``is_negative=True`` flips the sign of every matrix, ``jerk_max``
    /// included, so the rows read
    /// ``sqrt(a) * (jerk_a * a + jerk_b * b + jerk_c * c + jerk_d) >= jerk_max``.
    #[pyo3(
        signature = (jerk_a, jerk_b, jerk_c, jerk_d, jerk_max, idx_s, *, is_negative = false, layout = MatrixLayoutArg(PyMatrixLayout::SampleMajor)),
        text_signature = "($self, jerk_a, jerk_b, jerk_c, jerk_d, jerk_max, idx_s, *, is_negative=False, layout='sample_major')"
    )]
    #[allow(clippy::too_many_arguments)]
    fn add_constraint_3rd(
        &self,
        jerk_a: &Bound<'_, PyAny>,
        jerk_b: &Bound<'_, PyAny>,
        jerk_c: &Bound<'_, PyAny>,
        jerk_d: &Bound<'_, PyAny>,
        jerk_max: &Bound<'_, PyAny>,
        idx_s: usize,
        is_negative: bool,
        layout: MatrixLayoutArg,
    ) -> PyResult<()> {
        let jerk_a = matrix_to_dmatrix("jerk_a", jerk_a, layout.0)?;
        let jerk_b = matrix_to_dmatrix("jerk_b", jerk_b, layout.0)?;
        let jerk_c = matrix_to_dmatrix("jerk_c", jerk_c, layout.0)?;
        let jerk_d = matrix_to_dmatrix("jerk_d", jerk_d, layout.0)?;
        let jerk_max = matrix_to_dmatrix("jerk_max", jerk_max, layout.0)?;
        self.change(|rows| {
            rows.with_constraint_3order(
                &jerk_a.as_view(),
                &jerk_b.as_view(),
                &jerk_c.as_view(),
                &jerk_d.as_view(),
                &jerk_max.as_view(),
                idx_s,
                is_negative,
            )
            .map(|_| ())
        })?
        .map_err(|error| to_py_err(error.into()))
    }

    /// Evaluate maximum TOPP2 constraint violations of an ``a`` profile.
    ///
    /// The path acceleration of each interval is reconstructed by the TOPP2
    /// relation ``b[k] = (a[k+1] - a[k]) / (2 * ds[k])``, and the second-order
    /// rows of both endpoint stations are checked against that interval's
    /// ``b``.
    ///
    /// Parameters
    /// ----------
    /// a : ArrayLike
    ///     One-dimensional node profile ``a = (ds/dt)^2`` convertible to
    ///     float64, sampled on the stations starting at ``idx_s_start``.
    /// idx_s_start : int, default=0
    ///     Station id of ``a[0]``.
    ///
    /// Returns
    /// -------
    /// tuple[float, float]
    ///     ``(exceed_1st, exceed_2nd)``. Each value is ``<= 0`` when the
    ///     profile is feasible and positive when violated. The first-order
    ///     term covers ``0 <= a[k] <= amax[k]``. Both values are NaN if the
    ///     station range is unavailable or ``b`` cannot be reconstructed,
    ///     i.e. fewer than two stations are given, the station grid is not
    ///     strictly increasing, or ``a`` contains non-finite values. A solver
    ///     meets active limits only within its tolerance, so compare the
    ///     values of a solved profile with a small positive tolerance rather
    ///     than with zero.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``a`` cannot be converted to a one-dimensional float64 array.
    #[pyo3(
        signature = (a, *, idx_s_start = 0),
        text_signature = "($self, a, *, idx_s_start=0)"
    )]
    fn exceed_topp2(&self, a: &Bound<'_, PyAny>, idx_s_start: usize) -> PyResult<(f64, f64)> {
        let rows = self.cell.share()?;
        rows_exceed_topp2(&rows, a, idx_s_start)
    }

    /// Evaluate maximum TOPP3 constraint violations of an ``(a, b)`` profile.
    ///
    /// The third-order term uses the original nonlinear ``sqrt(a)`` form, not
    /// the linearized rows, so it audits the profile that is actually
    /// delivered. Run it after post-processing such as
    /// ``Profile3rd.force_positive_a``. The third-order term skips the two
    /// stationary boundary blocks described by ``num_stationary``.
    ///
    /// Parameters
    /// ----------
    /// a : ArrayLike | Profile3rd
    ///     One-dimensional node profile ``a = (ds/dt)^2`` convertible to
    ///     float64, or a ``Profile3rd`` supplying ``a``, ``b``, and
    ///     ``num_stationary`` together.
    /// b : ArrayLike | None, default=None
    ///     Node profile ``b = d2s/dt2`` with the same length as ``a``.
    ///     Required unless ``a`` is a ``Profile3rd``.
    /// num_stationary : tuple[int, int] | None, default=None
    ///     Stationary boundary interval counts ``(start, end)``. ``None``
    ///     means ``(0, 0)`` for array input. Must be omitted when ``a`` is a
    ///     ``Profile3rd``, whose own counts are used.
    /// idx_s_start : int, default=0
    ///     Station id of ``a[0]``.
    ///
    /// Returns
    /// -------
    /// tuple[float, float, float]
    ///     ``(exceed_1st, exceed_2nd, exceed_3rd)``. Each value is ``<= 0``
    ///     when the profile is feasible and positive when violated. All values
    ///     are NaN if fewer than two stations are given, the station range is
    ///     unavailable, the station grid is not strictly increasing, ``a``
    ///     and ``b`` disagree in length, or ``a`` or ``b`` contains non-finite
    ///     values. A solver meets active limits only within its tolerance, so
    ///     compare the values of a solved profile with a small positive
    ///     tolerance rather than with zero.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If an array cannot be converted to a one-dimensional float64 array,
    ///     if ``b`` is missing for array input, or if ``b`` or
    ///     ``num_stationary`` is combined with a ``Profile3rd``.
    #[pyo3(
        signature = (a, b = None, *, num_stationary = None, idx_s_start = 0),
        text_signature = "($self, a, b=None, *, num_stationary=None, idx_s_start=0)"
    )]
    fn exceed_topp3(
        &self,
        a: &Bound<'_, PyAny>,
        b: Option<&Bound<'_, PyAny>>,
        num_stationary: Option<(usize, usize)>,
        idx_s_start: usize,
    ) -> PyResult<(f64, f64, f64)> {
        let rows = self.cell.share()?;
        rows_exceed_topp3(&rows, a, b, num_stationary, idx_s_start)
    }
}
