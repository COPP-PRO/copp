//! Diagnostic message selection and the crate-wide logging macro.

/// Select the detailed diagnostic value. The first argument is a compact
/// summary wording of the same message.
macro_rules! copp_diag {
    ($public:expr, $internal:expr $(,)?) => {{
        {
            $internal
        }
    }};
}

/// Unified COPP logging macro routed through the configured [`VerbosityOutput`](crate::diag::VerbosityOutput) backend.
///
/// Requires a static [`Verbosity`](crate::diag::Verbosity) level token (`Summary`, `Debug`, or `Trace`):
/// - `Summary`: outer solver lifecycle summary (suppressed inside nested sub-solvers
///   via [`without_subsolver_summary`](crate::diag::without_subsolver_summary)).
/// - `Debug` / `Trace`: internal stage progress and per-step traces.
macro_rules! copp_log {
    (Summary, $($arg:tt)+) => {{
        if !$crate::diag::is_subsolver_summary_suppressed() {
            $crate::diag::emit_verbosity_line($crate::diag::Verbosity::Summary, format!($($arg)+));
        }
    }};
    (Verbosity::Summary, $($arg:tt)+) => {
        $crate::diag::copp_log!(Summary, $($arg)+)
    };
    (super::Verbosity::Summary, $($arg:tt)+) => {
        $crate::diag::copp_log!(Summary, $($arg)+)
    };
    (crate::diag::Verbosity::Summary, $($arg:tt)+) => {
        $crate::diag::copp_log!(Summary, $($arg)+)
    };

    (Debug, $($arg:tt)+) => {{
        $crate::diag::emit_verbosity_line($crate::diag::Verbosity::Debug, format!($($arg)+));
    }};
    (Verbosity::Debug, $($arg:tt)+) => {
        $crate::diag::copp_log!(Debug, $($arg)+)
    };
    (super::Verbosity::Debug, $($arg:tt)+) => {
        $crate::diag::copp_log!(Debug, $($arg)+)
    };
    (crate::diag::Verbosity::Debug, $($arg:tt)+) => {
        $crate::diag::copp_log!(Debug, $($arg)+)
    };

    (Trace, $($arg:tt)+) => {{
        $crate::diag::emit_verbosity_line($crate::diag::Verbosity::Trace, format!($($arg)+));
    }};
    (Verbosity::Trace, $($arg:tt)+) => {
        $crate::diag::copp_log!(Trace, $($arg)+)
    };
    (super::Verbosity::Trace, $($arg:tt)+) => {
        $crate::diag::copp_log!(Trace, $($arg)+)
    };
    (crate::diag::Verbosity::Trace, $($arg:tt)+) => {
        $crate::diag::copp_log!(Trace, $($arg)+)
    };

    ($level:expr, $($arg:tt)+) => {
        compile_error!(
            "copp_log! requires a static level token (`Summary` / `Debug` / `Trace` or `Verbosity::*`)."
        )
    };
}

pub(crate) use copp_diag;
pub(crate) use copp_log;
