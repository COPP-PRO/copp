//! Shared C ABI verbosity types.

use crate::diag::Verbosity;
use crate::ffi::c::CoppStatus;
use crate::ffi::c::core::status::set_last_error_message;

/// C ABI verbosity level for solver diagnostics.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoppVerbosity(pub i32);

#[allow(non_upper_case_globals)]
impl CoppVerbosity {
    /// No log will be emitted.
    pub const Silent: Self = Self(0);
    /// Only summary information will be emitted.
    pub const Summary: Self = Self(1);
    /// Detailed debug information will be emitted.
    pub const Debug: Self = Self(2);
    /// Very detailed trace information will be emitted.
    pub const Trace: Self = Self(3);
}

impl TryFrom<CoppVerbosity> for Verbosity {
    type Error = CoppStatus;

    fn try_from(verbosity: CoppVerbosity) -> Result<Self, Self::Error> {
        match verbosity {
            CoppVerbosity::Silent => Ok(Self::Silent),
            CoppVerbosity::Summary => Ok(Self::Summary),
            CoppVerbosity::Debug => Ok(Self::Debug),
            CoppVerbosity::Trace => Ok(Self::Trace),
            other => {
                set_last_error_message(
                    CoppStatus::InvalidArgument,
                    format!(
                        "verbosity = {} is not a valid CoppVerbosity value",
                        other.0
                    ),
                );
                Err(CoppStatus::InvalidArgument)
            }
        }
    }
}

impl From<Verbosity> for CoppVerbosity {
    fn from(verbosity: Verbosity) -> Self {
        match verbosity {
            Verbosity::Silent => Self::Silent,
            Verbosity::Summary => Self::Summary,
            Verbosity::Debug => Self::Debug,
            Verbosity::Trace => Self::Trace,
        }
    }
}
