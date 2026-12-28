//! Shared helpers for Python solver wrappers.

#![allow(clippy::clone_on_copy)]

use crate::diag::{Verbosity as RustVerbosity, VerbosityOutput as RustVerbosityOutput};
use crate::ffi::python::error::to_py_err;
use pyo3::Borrowed;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;
use std::path::PathBuf;

/// Register shared solver enums on the native [`PyModule`].
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVerbosity>()?;
    m.add_class::<PyVerbosityOutput>()?;
    m.add_function(wrap_pyfunction!(set_verbosity_output, m)?)?;
    m.add_function(wrap_pyfunction!(verbosity_output, m)?)?;
    m.add_function(wrap_pyfunction!(set_verbosity_log_file, m)?)?;
    m.add_function(wrap_pyfunction!(verbosity_log_file, m)?)?;
    install_logging_bridge();
    Ok(())
}

/// Verbosity level used by Rust solver diagnostics.
#[pyclass(
    name = "Verbosity",
    module = "copp_py._native",
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PyVerbosity {
    /// Disable solver diagnostic logging.
    Silent,
    /// Emit start/end and summary-level solver messages.
    Summary,
    /// Emit detailed solver messages.
    Debug,
    /// Emit very detailed per-step solver messages.
    Trace,
}

impl PyVerbosity {
    /// Return the Python-facing enum representation string.
    pub(super) fn repr_name(self) -> &'static str {
        match self {
            Self::Silent => "Verbosity.SILENT",
            Self::Summary => "Verbosity.SUMMARY",
            Self::Debug => "Verbosity.DEBUG",
            Self::Trace => "Verbosity.TRACE",
        }
    }

    /// Convert from the Python enum to the Rust diagnostics enum.
    pub(super) fn to_rust(self) -> RustVerbosity {
        match self {
            Self::Silent => RustVerbosity::Silent,
            Self::Summary => RustVerbosity::Summary,
            Self::Debug => RustVerbosity::Debug,
            Self::Trace => RustVerbosity::Trace,
        }
    }

    /// Convert from the Rust diagnostics enum to the Python enum.
    pub(super) fn from_rust(value: RustVerbosity) -> Self {
        match value {
            RustVerbosity::Silent => Self::Silent,
            RustVerbosity::Summary => Self::Summary,
            RustVerbosity::Debug => Self::Debug,
            RustVerbosity::Trace => Self::Trace,
        }
    }
}

/// Internal parser for `Verbosity | str | None` solver-option arguments.
#[derive(Clone, Copy)]
pub(super) struct VerbosityArg(
    /// Parsed verbosity level.
    pub(super) PyVerbosity,
);

impl FromPyObject<'_, '_> for VerbosityArg {
    /// [`PyErr`] returned when parsing fails.
    type Error = PyErr;

    /// Parse enum values, accepted strings, or `None`.
    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        if obj.is_none() {
            return Ok(Self(PyVerbosity::from_rust(RustVerbosity::default())));
        }

        if let Ok(verbosity) = obj.extract::<PyVerbosity>() {
            return Ok(Self(verbosity));
        }

        if let Ok(text) = obj.extract::<&str>() {
            return match normalize_token(text).as_str() {
                "silent" => Ok(Self(PyVerbosity::Silent)),
                "summary" => Ok(Self(PyVerbosity::Summary)),
                "debug" => Ok(Self(PyVerbosity::Debug)),
                "trace" => Ok(Self(PyVerbosity::Trace)),
                _ => Err(PyValueError::new_err(
                    "`verbosity` must be Verbosity.SILENT, Verbosity.SUMMARY, Verbosity.DEBUG, Verbosity.TRACE, or one of \"silent\", \"summary\", \"debug\", \"trace\"",
                )),
            };
        }

        Err(PyValueError::new_err(
            "`verbosity` must be a Verbosity value or a string",
        ))
    }
}

/// Parse a Python value into `Verbosity`.
pub(super) fn parse_verbosity(value: &Bound<'_, PyAny>) -> PyResult<PyVerbosity> {
    VerbosityArg::extract(value.as_borrowed()).map(|verbosity| verbosity.0)
}

/// Where solver messages go.
///
/// ``set_verbosity_output`` and ``set_verbosity_log_file`` choose the output
/// for the whole process; ``verbosity_output`` returns the current choice.
#[pyclass(
    name = "VerbosityOutput",
    module = "copp_py._native",
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PyVerbosityOutput {
    /// Print to the standard output of the process. This is the default.
    Println,
    /// Send to the Python logger named ``copp_py``.
    Log,
    /// Append to the log file chosen with ``set_verbosity_log_file``.
    File,
}

/// Internal parser for `VerbosityOutput | str` arguments.
#[derive(Clone, Copy)]
struct VerbosityOutputArg(
    /// Parsed output.
    PyVerbosityOutput,
);

impl FromPyObject<'_, '_> for VerbosityOutputArg {
    /// Error returned when parsing fails.
    type Error = PyErr;

    /// Parse enum values or accepted strings.
    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
        if let Ok(output) = obj.extract::<PyVerbosityOutput>() {
            return Ok(Self(output));
        }

        if let Ok(text) = obj.extract::<&str>() {
            return match normalize_token(text).as_str() {
                "println" => Ok(Self(PyVerbosityOutput::Println)),
                "log" => Ok(Self(PyVerbosityOutput::Log)),
                "file" => Ok(Self(PyVerbosityOutput::File)),
                _ => Err(PyValueError::new_err(
                    "`output` must be VerbosityOutput.PRINTLN, VerbosityOutput.LOG, \"println\", or \"log\"",
                )),
            };
        }

        Err(PyValueError::new_err(
            "`output` must be a VerbosityOutput value or a string",
        ))
    }
}

/// Choose where solver messages go.
///
/// The choice holds for the whole process and for every solver. A solver
/// writes messages only when its options ask for them through ``verbosity``.
///
/// Parameters
/// ----------
/// output : VerbosityOutput | str
///     ``VerbosityOutput.PRINTLN`` (``"println"``) prints to the standard
///     output of the process; this is the default. ``VerbosityOutput.LOG``
///     (``"log"``) sends the messages to the Python logger named
///     ``copp_py``. To write to a file, call ``set_verbosity_log_file``.
///
/// Raises
/// ------
/// ValueError
///     If ``output`` is not one of these values, or is
///     ``VerbosityOutput.FILE``.
///
/// Notes
/// -----
/// ``VerbosityOutput.PRINTLN`` writes to the output stream of the operating
/// system process, not to ``sys.stdout``. A Jupyter notebook, or a test
/// runner that captures ``sys.stdout``, does not show these messages; use
/// ``VerbosityOutput.LOG`` there.
///
/// With ``VerbosityOutput.LOG``, messages of ``Verbosity.SUMMARY`` have the
/// level ``logging.INFO``, messages of ``Verbosity.DEBUG`` the level
/// ``logging.DEBUG``, and messages of ``Verbosity.TRACE`` the numeric level
/// 5. Set up the logger with the ``logging`` module as usual. An exception
/// raised by a logging handler does not stop the solver; Python reports it
/// as an unraisable exception.
///
/// Examples
/// --------
/// >>> import logging
/// >>> import copp_py as copp
/// >>> logging.basicConfig(level=logging.INFO)
/// >>> copp.set_verbosity_output(copp.VerbosityOutput.LOG)
/// >>> copp.verbosity_output()
/// VerbosityOutput.LOG
#[pyfunction]
#[pyo3(signature = (output), text_signature = "(output)")]
fn set_verbosity_output(output: VerbosityOutputArg) -> PyResult<()> {
    let output = match output.0 {
        PyVerbosityOutput::Println => RustVerbosityOutput::Println,
        PyVerbosityOutput::Log => RustVerbosityOutput::Log,
        PyVerbosityOutput::File => {
            return Err(PyValueError::new_err(
                "a log file needs a path; call `set_verbosity_log_file(path)`",
            ));
        }
    };
    crate::diag::set_verbosity_output(output).map_err(to_py_err)
}

/// Return where solver messages go.
///
/// Returns
/// -------
/// VerbosityOutput
///     The current output. For ``VerbosityOutput.FILE``,
///     ``verbosity_log_file`` returns the path of the file.
#[pyfunction]
fn verbosity_output() -> PyVerbosityOutput {
    match crate::diag::verbosity_output() {
        RustVerbosityOutput::Println => PyVerbosityOutput::Println,
        RustVerbosityOutput::Log => PyVerbosityOutput::Log,
        RustVerbosityOutput::File(_) => PyVerbosityOutput::File,
    }
}

/// Send solver messages to a log file.
///
/// Opens the file for appending, creates its parent folders when they are
/// missing, and switches the output to ``VerbosityOutput.FILE``. Every
/// message becomes one line that starts with the local time and the level
/// ``INFO``, ``DEBUG``, or ``TRACE``.
///
/// Parameters
/// ----------
/// path : str | os.PathLike
///     Path of the log file.
///
/// Raises
/// ------
/// CoppError
///     If a folder cannot be created or the file cannot be opened.
#[pyfunction]
#[pyo3(signature = (path), text_signature = "(path)")]
fn set_verbosity_log_file(path: PathBuf) -> PyResult<()> {
    crate::diag::set_verbosity_log_file(path).map_err(to_py_err)
}

/// Return the path of the log file that receives solver messages.
///
/// Returns
/// -------
/// str | None
///     The path given to ``set_verbosity_log_file``, or ``None`` when the
///     output is not ``VerbosityOutput.FILE``.
#[pyfunction]
fn verbosity_log_file() -> Option<String> {
    match crate::diag::verbosity_output() {
        RustVerbosityOutput::File(path) => Some(path),
        _ => None,
    }
}

/// Name of the Python logger that receives solver messages.
const LOGGER_NAME: &str = "copp_py";

/// Hands the messages of this library to the Python `logging` module.
struct LoggingBridge;

/// The one bridge of the process.
static LOGGING_BRIDGE: LoggingBridge = LoggingBridge;

impl log::Log for LoggingBridge {
    /// Accept the messages of this library only.
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.target().starts_with("copp")
    }

    /// Pass one message to the Python logger.
    ///
    /// The message is dropped while the interpreter shuts down. An exception
    /// of a logging handler is reported as unraisable: it must not fail the
    /// solver that wrote the message.
    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let level = match record.level() {
            log::Level::Error => 40,
            log::Level::Warn => 30,
            log::Level::Info => 20,
            log::Level::Debug => 10,
            log::Level::Trace => 5,
        };
        let message = record.args().to_string();
        let _ = Python::try_attach(|py| {
            let sent = py
                .import("logging")
                .and_then(|logging| logging.call_method1("getLogger", (LOGGER_NAME,)))
                .and_then(|logger| logger.call_method1("log", (level, message)));
            if let Err(error) = sent {
                error.write_unraisable(py, None);
            }
        });
    }

    /// Nothing is buffered here.
    fn flush(&self) {}
}

/// Install the bridge to the Python `logging` module, once per process.
///
/// Messages reach it only after `set_verbosity_output` selects the logger.
fn install_logging_bridge() {
    if log::set_logger(&LOGGING_BRIDGE).is_ok() {
        log::set_max_level(log::LevelFilter::Trace);
    }
}

/// Format a Rust `bool` using Python literal casing (`True` / `False`).
pub(super) fn py_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// Format an `Option<f64>` using Python literal conventions (`None` or number).
pub(super) fn py_opt_f64(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{v}"),
        None => "None".to_owned(),
    }
}

/// Normalize user-facing option strings for lenient matching.
pub(super) fn normalize_token(text: &str) -> String {
    text.trim().to_ascii_lowercase().replace('-', "_")
}
