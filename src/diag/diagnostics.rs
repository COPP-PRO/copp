//! Diagnostics utilities for TOPP/COPP algorithms.

use std::cell::Cell;
use std::fs::{File, OpenOptions, create_dir_all};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use super::error::CoppError;

/// Output backend used by verbosity logging.
///
/// Default is [`Println`](VerbosityOutput::Println) to preserve current behavior.
#[derive(Default, Eq, PartialEq, Clone, Debug)]
pub enum VerbosityOutput {
    /// Emit messages with `println!`.
    ///
    /// Typical usage:
    /// ```rust,no_run
    /// use copp::diag::{VerbosityOutput, set_verbosity_output};
    ///
    /// set_verbosity_output(VerbosityOutput::Println)?;
    /// # Ok::<(), copp::diag::CoppError>(())
    /// ```
    #[default]
    Println,
    /// Emit messages through the [`log`] facade (`info/debug/trace`).
    ///
    /// Before selecting this mode, initialize a global logger in your app/test.
    ///
    /// Typical usage:
    /// ```rust,no_run
    /// use log::LevelFilter;
    /// use std::sync::Once;
    /// use copp::diag::{VerbosityOutput, set_verbosity_output};
    ///
    /// static INIT: Once = Once::new();
    /// INIT.call_once(|| {
    ///     let _ = env_logger::Builder::new()
    ///         .filter_level(LevelFilter::Info)
    ///         .is_test(true)
    ///         .try_init();
    /// });
    /// set_verbosity_output(VerbosityOutput::Log)?;
    /// # Ok::<(), copp::diag::CoppError>(())
    /// ```
    Log,
    /// Emit messages to a configured log file.
    ///
    /// Typical usage:
    /// ```rust,no_run
    /// use copp::diag::{VerbosityOutput, set_verbosity_output};
    ///
    /// // Auto-creates parent directories and opens file in append mode.
    /// set_verbosity_output(VerbosityOutput::File("logs/copp/run.log".into()))?;
    /// # Ok::<(), copp::diag::CoppError>(())
    /// ```
    File(String),
}

const VERBOSITY_MODE_PRINTLN: u8 = 0;
const VERBOSITY_MODE_LOG: u8 = 1;
const VERBOSITY_MODE_FILE: u8 = 2;

static VERBOSITY_OUTPUT: AtomicU8 = AtomicU8::new(VERBOSITY_MODE_PRINTLN);
static VERBOSITY_FILE: Mutex<Option<File>> = Mutex::new(None);
static VERBOSITY_FILE_PATH: Mutex<Option<String>> = Mutex::new(None);

std::thread_local! {
    static SUBSOLVER_SUMMARY_SUPPRESSED: Cell<bool> = const { Cell::new(false) };
}

struct SubsolverSummaryGuard(bool);

impl Drop for SubsolverSummaryGuard {
    fn drop(&mut self) {
        SUBSOLVER_SUMMARY_SUPPRESSED.with(|suppressed| suppressed.set(self.0));
    }
}

/// Returns `true` when running inside a nested internal sub-solver call whose
/// outer `Summary` lines should be suppressed.
#[inline]
pub(crate) fn is_subsolver_summary_suppressed() -> bool {
    SUBSOLVER_SUMMARY_SUPPRESSED.with(Cell::get)
}

/// Suppress nested sub-solver `Verbosity::Summary` start/finish lines while
/// keeping `Debug`/`Trace` stage diagnostics active.
#[inline]
pub(crate) fn without_subsolver_summary<T>(solve: impl FnOnce() -> T) -> T {
    let _guard = SubsolverSummaryGuard(
        SUBSOLVER_SUMMARY_SUPPRESSED.with(|suppressed| suppressed.replace(true)),
    );
    solve()
}

fn set_non_file_verbosity_output(mode: u8) {
    let old_file = {
        let mut file_slot = VERBOSITY_FILE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut path_slot = VERBOSITY_FILE_PATH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        VERBOSITY_OUTPUT.store(mode, Ordering::Release);
        *path_slot = None;
        file_slot.take()
    };
    drop(old_file);
}

/// Set output backend for all verbosity messages.
///
/// This is a global process-wide switch.
pub fn set_verbosity_output(output: VerbosityOutput) -> Result<(), CoppError> {
    match output {
        VerbosityOutput::Println => {
            set_non_file_verbosity_output(VERBOSITY_MODE_PRINTLN);
            Ok(())
        }
        VerbosityOutput::Log => {
            set_non_file_verbosity_output(VERBOSITY_MODE_LOG);
            Ok(())
        }
        VerbosityOutput::File(path) => set_verbosity_log_file(path),
    }
}

/// Get current output backend for verbosity messages.
pub fn verbosity_output() -> VerbosityOutput {
    match VERBOSITY_OUTPUT.load(Ordering::Acquire) {
        VERBOSITY_MODE_LOG => VerbosityOutput::Log,
        VERBOSITY_MODE_FILE => {
            let path = VERBOSITY_FILE_PATH
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
                .unwrap_or_else(|| "<unknown>".to_string());
            VerbosityOutput::File(path)
        }
        _ => VerbosityOutput::Println,
    }
}

/// Configure a log file as verbosity output backend.
///
/// The parent directory is created automatically if it does not exist.
/// File is opened in append mode.
pub fn set_verbosity_log_file(path: impl AsRef<Path>) -> Result<(), CoppError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        create_dir_all(parent)?;
    }
    let file = OpenOptions::new().create(true).append(true).open(path)?;
    let path_string = path.to_string_lossy().to_string();
    let old_file = {
        let mut file_slot = VERBOSITY_FILE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut path_slot = VERBOSITY_FILE_PATH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = file_slot.replace(file);
        *path_slot = Some(path_string);
        VERBOSITY_OUTPUT.store(VERBOSITY_MODE_FILE, Ordering::Release);
        prev
    };
    drop(old_file);
    Ok(())
}

/// The verbosity level for logging.
/// The default value is [`Silent`](Verbosity::Silent).
/// [`Trace`](Verbosity::Trace) > [`Debug`](Verbosity::Debug) > [`Summary`](Verbosity::Summary) > [`Silent`](Verbosity::Silent).
#[repr(u8)]
#[derive(Default, Eq, PartialEq, PartialOrd, Ord, Clone, Copy)]
pub enum Verbosity {
    /// No log will be emitted.
    #[default]
    Silent = 0,
    /// Outer solver lifecycle summary, including:
    /// + Start of the public solver with input grid length.
    /// + Completion status, total elapsed time, and final objective when available.
    ///
    /// Nested internal sub-solver summaries are automatically suppressed.
    Summary = 1,
    /// Stage-level debug information, including:
    /// + Solver options, stage progress, optimality gaps, and failure diagnostics.
    Debug = 2,
    /// Per-station / per-iteration trace information, including:
    /// + Reachable sets, intermediate profiles, and inner solver step traces.
    Trace = 3,
}

fn emit_stdout_line(message: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(message.as_bytes());
    let _ = out.write_all(b"\n");
    let _ = out.flush();
}

/// Emit one verbosity message using the configured backend.
pub(crate) fn emit_verbosity_line(level: Verbosity, message: impl AsRef<str>) {
    let level_tag = match level {
        Verbosity::Silent => return,
        Verbosity::Summary => "INFO",
        Verbosity::Debug => "DEBUG",
        Verbosity::Trace => "TRACE",
    };
    let message = message.as_ref();
    match VERBOSITY_OUTPUT.load(Ordering::Acquire) {
        VERBOSITY_MODE_LOG => emit_verbosity_line_to_log(level, message),
        VERBOSITY_MODE_FILE => {
            let mut file_slot = VERBOSITY_FILE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(file) = file_slot.as_mut() {
                let now = chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
                let _ = writeln!(file, "[{now}] [{level_tag}] {message}");
                let _ = file.flush();
            } else {
                emit_stdout_line(message);
            }
        }
        _ => emit_stdout_line(message),
    }
}

fn emit_verbosity_line_to_log(level: Verbosity, message: &str) {
    match level {
        Verbosity::Silent => {}
        Verbosity::Summary => {
            {
                log::info!("{message}");
            }
        }
        Verbosity::Debug => {
            log::debug!("{message}");
        }
        Verbosity::Trace => {
            log::trace!("{message}");
        }
    }
}

/// Error category shown in the outer solver's `Summary` log.
pub(crate) fn error_summary_category(error: &CoppError) -> &'static str {
    match error {
        CoppError::IoError(_) => "I/O error",
        CoppError::ConstraintError(_) => "constraint error",
        CoppError::PathError(_) => "path error",
        CoppError::RobotDynamicsError(_) => "robot dynamics error",
        CoppError::Infeasible(..) => "infeasible",
        CoppError::Unbounded(..) => "unbounded",
        CoppError::InvalidInput(..) => "invalid input",
        CoppError::InvalidOptions(..) => "invalid options",
        CoppError::ClarabelSolverError(..) | CoppError::ClarabelSolverStatus(..) => {
            "solver failure"
        }
        CoppError::Other(..) => "computation failed",
    }
}

/// Completion state of a public solver for `Verbosity::Summary` reporting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SolverSummaryOutcome {
    Completed,
    Feasible,
    Stopped,
    NoAcceptedSolution,
}

/// Emit the unified outer `Verbosity::Summary` start line when enabled.
#[inline]
pub(crate) fn log_solver_start(verboser: &impl Verboser, name: &'static str, len: usize) {
    if verboser.is_enabled(Verbosity::Summary) {
        crate::diag::copp_log!(Verbosity::Summary, "{name} started: len = {len}.");
    }
}

/// Emit the unified outer `Verbosity::Summary` completion line when enabled.
#[inline]
pub(crate) fn log_solver_ok(
    verboser: &impl Verboser,
    name: &'static str,
    outcome: SolverSummaryOutcome,
    objective: Option<f64>,
) {
    if verboser.is_enabled(Verbosity::Summary) {
        let elapsed = format_duration_human(verboser.elapsed());
        match outcome {
            SolverSummaryOutcome::NoAcceptedSolution => {
                crate::diag::copp_log!(
                    Verbosity::Summary,
                    "{name} finished without an accepted solution in {elapsed}."
                );
            }
            SolverSummaryOutcome::Completed
            | SolverSummaryOutcome::Feasible
            | SolverSummaryOutcome::Stopped => {
                let status = match outcome {
                    SolverSummaryOutcome::Completed => "finished successfully",
                    SolverSummaryOutcome::Feasible => "returned a feasible profile",
                    SolverSummaryOutcome::Stopped => "stopped early; returned a feasible profile",
                    SolverSummaryOutcome::NoAcceptedSolution => unreachable!(),
                };
                match objective {
                    Some(obj) => crate::diag::copp_log!(
                        Verbosity::Summary,
                        "{name} {status} in {elapsed}, final objective = {obj}."
                    ),
                    None => crate::diag::copp_log!(
                        Verbosity::Summary,
                        "{name} {status} in {elapsed}."
                    ),
                }
            }
        }
    }
}

/// Emit the unified outer `Verbosity::Summary` failure line and `Verbosity::Debug`
/// error detail when enabled.
#[inline]
pub(crate) fn log_solver_err(verboser: &impl Verboser, name: &'static str, error: &CoppError) {
    if verboser.is_enabled(Verbosity::Summary) {
        let elapsed = format_duration_human(verboser.elapsed());
        let category = error_summary_category(error);
        crate::diag::copp_log!(
            Verbosity::Summary,
            "{name} failed in {elapsed}: {category}."
        );
    }
    if verboser.is_enabled(Verbosity::Debug) {
        crate::diag::copp_log!(Verbosity::Debug, "{name} error detail: {error:?}");
    }
}

pub(crate) trait Verboser {
    /// The verbosity level for logging.
    fn level(&self) -> Verbosity;
    /// Check if the current verbosity level is greater than or equal to the given level.
    #[inline(always)]
    fn is_enabled(&self, level: Verbosity) -> bool {
        self.level() >= level
    }
    fn record_start_time(&mut self);
    fn elapsed(&self) -> Duration;
}

/// Compile-time silent level: every gated log folds away.
pub(crate) struct SilentVerboser;

impl Verboser for SilentVerboser {
    #[inline(always)]
    fn level(&self) -> Verbosity {
        Verbosity::Silent
    }
    #[inline(always)]
    fn record_start_time(&mut self) {}
    #[inline(always)]
    fn elapsed(&self) -> Duration {
        Duration::ZERO
    }
}
/// All non-silent levels share one instantiation; the level is read at run time.
pub(crate) struct NonSilentVerboser {
    level: Verbosity,
    start_time: Instant,
}
impl NonSilentVerboser {
    pub fn new(level: Verbosity) -> Self {
        Self {
            level,
            start_time: Instant::now(),
        }
    }
}
impl Verboser for NonSilentVerboser {
    #[inline(always)]
    fn level(&self) -> Verbosity {
        {
            self.level
        }
    }
    #[inline(always)]
    fn record_start_time(&mut self) {
        self.start_time = Instant::now();
    }
    #[inline(always)]
    fn elapsed(&self) -> Duration {
        self.start_time.elapsed()
    }
}

/// Format a [`Duration`](std::time::Duration) into a human-readable string with appropriate units (ns, us, ms, s, min, h).
pub(crate) fn format_duration_human(d: Duration) -> String {
    let secs = d.as_secs_f64();

    fn fmt(v: f64, unit: &str) -> String {
        if v >= 100.0 {
            format!("{v:.0} {unit}")
        } else if v >= 10.0 {
            format!("{v:.1} {unit}")
        } else {
            format!("{v:.3} {unit}")
        }
    }

    if secs < 1e-6 {
        fmt(secs * 1e9, "ns")
    } else if secs < 1e-3 {
        fmt(secs * 1e6, "us")
    } else if secs < 1.0 {
        fmt(secs * 1e3, "ms")
    } else if secs < 60.0 {
        fmt(secs, "s")
    } else if secs < 3600.0 {
        fmt(secs / 60.0, "min")
    } else {
        fmt(secs / 3600.0, "h")
    }
}
