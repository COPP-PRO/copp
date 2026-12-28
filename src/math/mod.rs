//! Shared math kernels for geometry and numerical optimization.
//!
//! # Method identity
//! This namespace contains reusable low-level utilities used by TOPP/COPP
//! implementations; each submodule's documentation describes its scope.
//!
//! # Export policy
//! Submodules are crate-private and consumed by higher-level solver layers.

pub(crate) mod float;
pub(crate) mod numerical;
