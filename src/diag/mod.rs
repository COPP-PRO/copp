//! Error types and solver log settings shared by all modules.
//!
//! - Output: common errors, verbosity/logging abstractions, and validation helpers.
//! - Scenario: import from here when you need unified error handling
//!   ([`crate::diag::CoppError`]) or solver verbosity control across modules.

pub(crate) mod diagnostics;
pub(crate) mod error;
mod messages;

pub(crate) use messages::{copp_diag, copp_log};

pub use diagnostics::*;
pub use error::*;
