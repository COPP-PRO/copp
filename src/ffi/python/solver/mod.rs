//! Python wrappers for solver problem descriptors, options, and calls.
//!
//! The public Python API remains flat on `copp_py._native`, while this Rust
//! module is split by solver family to keep bindings maintainable.

use pyo3::prelude::*;

mod clarabel;
mod common;
mod copp2;
mod copp3;
mod scp;
mod scp_solver;
mod topp2;
mod topp3;

// The docstring of the Python module `copp_py.solver`, which takes it from
// `_native._doc_solver`.
/// Solver entry namespace following the Rust ``solver`` module layout.
#[pymodule(submodule, name = "_doc_solver")]
mod solver_doc {}

/// Register solver-related classes and functions on the native [`PyModule`].
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    common::register(m)?;
    clarabel::register(m)?;
    topp2::register(m)?;
    topp3::register(m)?;
    copp2::register(m)?;
    copp3::register(m)?;
    scp::register(m)?;
    scp_solver::register(m)?;
    m.add_wrapped(pyo3::wrap_pymodule!(solver_doc))?;
    Ok(())
}
