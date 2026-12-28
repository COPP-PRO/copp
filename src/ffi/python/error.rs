//! Error conversion utilities for the Python binding layer.
//!
//! The Python API keeps wrapper argument errors as standard Python exceptions
//! such as `ValueError`, while errors returned by the Rust COPP core become
//! [`CoppError`].

use crate::diag::CoppError as RustCoppError;
use pyo3::prelude::*;

// Python-visible exception classes for errors of the COPP core.
// `create_exception!` takes a docstring only as a string literal, which
// cannot hold a language group. The docstring of each class is therefore
// the doc comment of the empty module after it, and `register` copies it
// onto the class.
pyo3::create_exception!(copp_py, CoppError, pyo3::exceptions::PyException);

/// Base exception for errors reported by the COPP core.
///
/// Python wrapper argument errors, such as invalid dtype or mutually exclusive
/// keyword arguments, use standard Python exceptions like ``ValueError``. This
/// exception is reserved for errors returned by the underlying COPP library.
#[pymodule(submodule, name = "_doc_copp_error")]
mod copp_error_doc {}

pyo3::create_exception!(copp_py, ConstraintError, CoppError);

/// Exception for errors reported by the constraint storage and query APIs of
/// the COPP core.
///
/// This is a subclass of ``CoppError``.
#[pymodule(submodule, name = "_doc_constraint_error")]
mod constraint_error_doc {}

pyo3::create_exception!(copp_py, PathError, CoppError);

/// Exception for errors reported by the path construction and evaluation APIs
/// of the COPP core.
///
/// This is a subclass of ``CoppError``.
#[pymodule(submodule, name = "_doc_path_error")]
mod path_error_doc {}

pyo3::create_exception!(copp_py, InfeasibleError, CoppError);

/// Exception raised when a solver reports that the problem is infeasible.
///
/// The limits, the boundary values, and the path admit no motion together. A
/// solver of the Clarabel backend reports an infeasible problem as a
/// ``SolverError`` that names the Clarabel status. This is a subclass of
/// ``CoppError``.
#[pymodule(submodule, name = "_doc_infeasible_error")]
mod infeasible_error_doc {}

pyo3::create_exception!(copp_py, UnboundedError, CoppError);

/// Exception raised when a solver reports that the problem is unbounded.
///
/// The motion has no upper limit at some station, for example because no limit
/// bounds the speed there. A solver of the Clarabel backend reports an unbounded
/// problem as a ``SolverError`` that names the Clarabel status. This is a
/// subclass of ``CoppError``.
#[pymodule(submodule, name = "_doc_unbounded_error")]
mod unbounded_error_doc {}

pyo3::create_exception!(copp_py, SolverError, CoppError);

/// Exception raised when a solver fails at run time.
///
/// The Clarabel backend reported an error, or ended with a status that the
/// options do not accept: for example an iteration limit, or a status that
/// reports an infeasible or unbounded problem. A solver that cannot finish for
/// another reason raises it too. The message names the solver and the cause.
/// This is a subclass of ``CoppError``.
#[pymodule(submodule, name = "_doc_solver_error")]
mod solver_error_doc {}

/// Convert the crate-wide Rust error type into the Python [`CoppError`] class
/// or the subclass of its category.
///
/// The Rust display message becomes the Python exception text. Solver
/// outcomes map to [`InfeasibleError`], [`UnboundedError`], and
/// [`SolverError`]; invalid input and options stay plain [`CoppError`].
pub(crate) fn to_py_err(error: RustCoppError) -> PyErr {
    let message = error.to_string();
    match error {
        RustCoppError::ConstraintError(_) => ConstraintError::new_err(message),
        RustCoppError::PathError(_) => PathError::new_err(message),
        RustCoppError::Infeasible(..) => InfeasibleError::new_err(message),
        RustCoppError::Unbounded(..) => UnboundedError::new_err(message),
        RustCoppError::ClarabelSolverError(..)
        | RustCoppError::ClarabelSolverStatus(..)
        | RustCoppError::Other(..) => SolverError::new_err(message),
        _ => CoppError::new_err(message),
    }
}

// The docstring of the Python module `copp_py.core`, which takes it from
// `_native._doc_core`.
/// Core types shared by the Python facade.
#[pymodule(submodule, name = "_doc_core")]
mod core_doc {}

/// Register Python exception classes on the native [`PyModule`].
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_exception::<CoppError>(m, pyo3::wrap_pymodule!(copp_error_doc))?;
    add_exception::<ConstraintError>(m, pyo3::wrap_pymodule!(constraint_error_doc))?;
    add_exception::<PathError>(m, pyo3::wrap_pymodule!(path_error_doc))?;
    add_exception::<InfeasibleError>(m, pyo3::wrap_pymodule!(infeasible_error_doc))?;
    add_exception::<UnboundedError>(m, pyo3::wrap_pymodule!(unbounded_error_doc))?;
    add_exception::<SolverError>(m, pyo3::wrap_pymodule!(solver_error_doc))?;
    m.add_wrapped(pyo3::wrap_pymodule!(core_doc))?;
    Ok(())
}

/// Add the exception class `T` to `m`, with the docstring of the module that
/// `doc` creates.
fn add_exception<T: pyo3::PyTypeInfo>(
    m: &Bound<'_, PyModule>,
    doc: &impl Fn(Python<'_>) -> Py<PyModule>,
) -> PyResult<()> {
    let py = m.py();
    let class = py.get_type::<T>();
    class.setattr("__doc__", doc(py).bind(py).getattr("__doc__")?)?;
    m.add(class.name()?, class)
}
