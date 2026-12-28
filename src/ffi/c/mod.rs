//! C ABI surface for COPP.
//!
//! This module exposes only C-compatible `#[repr(C)]` types, opaque handles,
//! and `extern "C"` functions.  Higher-level implementation details stay behind this
//! boundary.

pub mod core;
pub mod formulation;
pub mod interpolation;
pub mod path;
pub mod robot;
pub mod scp;
pub mod solver;

pub use core::{
    CoppMatrixF64, CoppMatrixLayout, CoppMatrixViewF64, CoppSliceF64, CoppSliceMutF64,
    CoppSliceUsize, CoppStatus, CoppVecF64, CoppVecUsize, CoppVerbosity,
};
pub use formulation::{
    Copp2Problem, Copp3Problem, CoppObjective, CoppObjectiveKind, CoppProfile3rd, CoppScpOptions,
    CoppScpResult, CoppScpSolverSettings, CoppScpStopReason, Topp2Problem, Topp3Problem,
};
pub use path::{
    CoppJet3, CoppPath, CoppPathEvaluate2ndFn, CoppPathEvaluate3rdFn, CoppPathOptions,
    CoppPathOutOfRangeMode, CoppPathParametricFn, CoppPathParametrization, CoppSmoothingOptions,
    CoppSmoothingReport,
};
pub use robot::{
    CoppBound, CoppBoundFn, CoppBoundKind, CoppConstraints, CoppInverseDynamicsFn,
    CoppKinematicLimits, CoppLimitSet, CoppPathInstance, CoppRobot, CoppSignedBound, CoppSpace,
    CoppTorqueCoefficients, CoppTorqueLimits,
};
pub use scp::CoppScpSolver;
pub use solver::{
    Copp2SocpResult, Copp3SocpResult, CoppClarabelDirectSolveMethod, CoppClarabelLinearSolverInfo,
    CoppClarabelOptions, CoppClarabelSettings, CoppClarabelSolverStatus, CoppReachSet2Result,
    Topp2RaOptions,
};
