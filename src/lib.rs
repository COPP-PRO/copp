//! `copp` crate public API.
//!
//! Product website: [copp.pro](https://copp.pro). Tutorials and detailed
//! documentation: [docs.copp.pro](https://docs.copp.pro).
//!
//! # What problem does this library solve?
//! This library targets **OPP** (Optimal Path Parameterization) problems.
//! Given a geometric path parameterization
//! $q = q(s)$, the solver finds a time law $s = s(t)$ that optimizes a given
//! objective function subject to the constraints.
//!
//! In short, we convert geometry-space motion into time-space scheduling:
//! $$
//! q = q(s) \quad \Longrightarrow \quad s = s(t),
//! $$
//! and solve for globally optimal / KKT-satisfying / heuristic near-optimal
//! trajectories.
//!
//! # Objective families: TOPP vs COPP
//! - **TOPP**: Time-Optimal Path Parameterization (typical objective is minimum
//!   traversal time).
//! - **COPP**: Convex-Objective Path Parameterization (supports richer convex
//!   objectives beyond pure time-optimality, e.g., thermal energy and torque
//!   smoothness).
//!
//! For non-convex objectives, a practical approach is
//! **sequential convex programming (SCP)**: perform difference-of-convex (DC)
//! decomposition and iterative objective linearization. Constraint
//! linearization (notably for third-order models) is already implemented in this
//! crate. For objective modeling details, see COPP solver families and
//! [`CoppObjective`](crate::prelude::CoppObjective)-related APIs.
//!
//! # Constraint-order families: 2nd vs 3rd order
//! - **2nd-order** (TOPP2/COPP2): commonly covers velocity, acceleration,
//!   and torque-related constraints.
//! - **3rd-order** (TOPP3/COPP3): additionally models jerk-level constraints.
//!
//! User-defined constraints are supported at different abstraction levels:
//! - prefer [`robot::LimitSet`] for limits with physical meaning, such as velocities and torques;
//! - use [`constraints::Constraints`] directly for maximum low-level flexibility.
//!
//! # Supported problem classes
//! This crate provides solvers for four major classes, one for each pairing of
//! objective family and constraint order:
//!
//! | Constraint order | TOPP (time-optimal) | COPP (convex objective) |
//! |---|---|---|
//! | 2nd-order | `TOPP2` | `COPP2` |
//! | 3rd-order | `TOPP3` | `COPP3` |
//!
//! # Recommended onboarding path
//! 1. Describe the robot, the path, and the limits with the [`robot`] module,
//!    and generate the constraints from them (or write
//!    [`constraints::Constraints`] directly for advanced customization).
//! 2. Choose a solver family from [`solver`] based on objective/accuracy/runtime.
//! 3. Start quickly with [`prelude`] for common imports.

// Crate-wide `clippy::pedantic` policy.
//
// The lints below flag deliberate design decisions; following their suggestions
// would change generated machine code, floating-point results, or the public
// API. They are allowed in source (not in `[lints]` of `Cargo.toml`) because
// in-source levels keep applying when the group is enabled from the command
// line: `cargo clippy -- -W clippy::pedantic -D warnings`.
#![allow(
    // Hot-path kernel fusion relies on `#[inline(always)]` by design.
    clippy::inline_always,
    // Solver kernels are kept as single functions; splitting them would change
    // inlining and stack frames of numerically audited code.
    clippy::too_many_lines,
    // Local constants and helper items are declared next to their single use.
    clippy::items_after_statements,
    // Exact IEEE-754 comparisons are intentional (bit-exact oracles, sentinel
    // values, sign/zero predicates) and must not become epsilon tests.
    clippy::float_cmp,
    // `(a + b) / 2.0` is kept verbatim: `midpoint` rounds differently near the
    // range limits.
    clippy::manual_midpoint,
    // Non-short-circuit `&` keeps validity scans branch-free.
    clippy::needless_bitwise_bool,
    // Index, counter, and exponent conversions use `as` in the numeric kernels;
    // checked conversions would add branches to hot loops.
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    // Identifiers follow the mathematical notation of the underlying papers
    // (`a`, `b`, `u`, `s`, `ds`/`dds`, `q`/`dq`/`ddq`, ...).
    clippy::many_single_char_names,
    clippy::similar_names,
    // The public API shape is shared with the C/C++/Python/MATLAB bindings: no
    // new `#[must_use]` diagnostics for downstream callers, and no signature or
    // option-struct layout changes.
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::needless_pass_by_value,
    clippy::struct_excessive_bools,
    // Per-function `# Errors` / `# Panics` sections are not part of this
    // crate's documentation convention.
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    // Docs embed LaTeX rendered by MathJax (`$a_k = \dot{s}_k^2$`); the lint
    // misreads subscripted symbols as code identifiers, and its suggested
    // backticks would break the formulas.
    clippy::doc_markdown
)]

pub(crate) mod copp;
pub mod diag;
pub(crate) mod math;
pub mod path;
pub mod robot;
pub(crate) mod runtime;

#[cfg(any(feature = "c", feature = "cpp", feature = "python"))]
#[doc(hidden)]
pub mod ffi;

pub use crate::copp::constraints;

/// Solver entry points for TOPP2, TOPP3, COPP2 and COPP3.
///
/// Each submodule exposes a solver family with stable public paths.
/// Read the submodule summary first, then choose by objective and runtime budget.
pub mod solver {
    /// TOPP2 reachable-set construction.
    ///
    /// - Input: TOPP2 problem + reach-set options.
    /// - Output: reachable interval `[a_min[k], a_max[k]]` of squared parameter speed `a = (ds/dt)^2` at each station `k`.
    /// - Scenario: feasibility analysis or as a precursor for TOPP2/TOPP3 pipelines.
    ///
    /// # Example
    /// ```rust, no_run
    #[doc = include_str!("../examples/solvers/reach_set2.rs")]
    /// ```
    pub mod reach_set2 {
        pub use crate::copp::copp2::stable::reach_set2::*;
        pub use crate::topp2_basic::*;
    }

    /// TOPP2 reachability-analysis solver.
    ///
    /// - Input: TOPP2 problem + RA options.
    /// - Output: time-optimal feasible `a` profile under second-order constraints.
    /// - Scenario: fast and reliable TOPP2 baseline for production pipelines.
    ///
    /// # Example
    /// ```rust, no_run
    #[doc = include_str!("../examples/solvers/topp2_ra.rs")]
    /// ```
    pub mod topp2_ra {
        pub use crate::copp::copp2::stable::topp2_ra::*;
        pub use crate::topp2_basic::*;
    }

    /// COPP2 SOCP backend (Clarabel).
    ///
    /// - Input: COPP2 problem + convex objective + SOCP/Clarabel options.
    /// - Output: conic-optimization based solution and conversion helpers.
    /// - Scenario: convex objectives beyond minimum time, such as thermal energy
    ///   or torque total variation.
    ///
    /// # Example
    /// ```rust, no_run
    #[doc = include_str!("../examples/solvers/copp2_socp.rs")]
    /// ```
    pub mod copp2_socp {
        pub use crate::copp::clarabel_backend::{
            ClarabelOptions, ClarabelOptionsBuilder, clarabel_to_copp2_solution,
        };
        pub use crate::copp::copp2::stable::copp2_socp::*;
        pub use crate::copp2_basic::*;
    }

    /// Third-order solves by sequential convex programming (SCP), the
    /// recommended way to solve a third-order problem.
    ///
    /// [`ScpSolver`](crate::solver::scp::ScpSolver) linearizes the third-order
    /// constraints around a reference profile and solves the resulting problem.
    /// By default, [`ScpOptions`](crate::solver::scp::ScpOptions) sets
    /// `max_iterations = 1`, so each call performs one third-order solve.
    /// Generating a missing reference with TOPP2-RA does not count toward this
    /// limit. Increase [`max_iterations`](crate::solver::scp::ScpOptionsBuilder::max_iterations)
    /// to allow repeated solves around the updated profile.
    ///
    /// Choose the backend with [`topp3_lp`](crate::solver::scp::ScpSolver::topp3_lp),
    /// [`topp3_socp`](crate::solver::scp::ScpSolver::topp3_socp), or
    /// [`copp3_socp`](crate::solver::scp::ScpSolver::copp3_socp). Each solve
    /// returns a [`ScpResult`](crate::solver::scp::ScpResult).
    ///
    /// To run single linearization steps by hand, build the problem around a
    /// reference of your own with
    /// [`Topp3ProblemBuilder`](crate::solver::topp3_socp::Topp3ProblemBuilder)
    /// or [`Copp3ProblemBuilder`](crate::solver::copp3_socp::Copp3ProblemBuilder).
    ///
    /// # Example
    /// ```rust, no_run
    #[doc = include_str!("../examples/solvers/topp3_socp.rs")]
    /// ```
    pub mod scp {
        pub use crate::copp::copp3::stable::basic::{
            ScpOptions, ScpOptionsBuilder, ScpResult, ScpStopReason,
        };
        pub use crate::copp::copp3::stable::scp::{Copp3Boundary, ScpSolver, ScpSolverBuilder};
    }

    /// COPP3 SOCP backend (Clarabel).
    ///
    /// - Input: COPP3 problem + convex objective + SOCP/Clarabel options.
    /// - Output: [`Topp3Profile`](crate::solver::copp3_socp::Topp3Profile) and expert conic-program diagnostics.
    /// - Scenario: third-order convex optimization via conic programming.
    ///
    /// The recommended way to use this backend is
    /// [`ScpSolver::copp3_socp`](crate::solver::scp::ScpSolver::copp3_socp), as in
    /// the example below. The solver functions of this module solve a single
    /// linearized problem.
    ///
    /// # Example
    /// ```rust, no_run
    #[doc = include_str!("../examples/solvers/copp3_socp.rs")]
    /// ```
    pub mod copp3_socp {
        pub use crate::copp::clarabel_backend::{
            ClarabelOptions, ClarabelOptionsBuilder, clarabel_to_copp3_solution,
        };
        pub use crate::copp::copp3::stable::copp3_socp::*;
        pub use crate::copp3_basic::*;
    }

    /// TOPP3 LP backend (Clarabel).
    ///
    /// - Input: TOPP3 problem + LP/Clarabel options.
    /// - Output: LP-based [`Topp3Profile`](crate::solver::topp3_lp::Topp3Profile) in third-order setting.
    /// - Scenario: linear-programming formulation for TOPP3.
    ///
    /// The recommended way to use this backend is
    /// [`ScpSolver::topp3_lp`](crate::solver::scp::ScpSolver::topp3_lp), as in
    /// the example below. The solver functions of this module solve a single
    /// linearized problem.
    ///
    /// # Example
    /// ```rust, no_run
    #[doc = include_str!("../examples/solvers/topp3_lp.rs")]
    /// ```
    pub mod topp3_lp {
        pub use crate::copp::clarabel_backend::{
            ClarabelOptions, ClarabelOptionsBuilder, clarabel_to_copp3_solution,
        };
        pub use crate::copp::copp3::stable::topp3_lp::*;
        pub use crate::topp3_basic::*;
    }

    /// TOPP3 SOCP backend (Clarabel).
    ///
    /// - Input: TOPP3 problem + SOCP/Clarabel options.
    /// - Output: SOCP-based [`Topp3Profile`](crate::solver::topp3_socp::Topp3Profile).
    /// - Scenario: conic alternative to LP for TOPP3.
    ///
    /// The recommended way to use this backend is
    /// [`ScpSolver::topp3_socp`](crate::solver::scp::ScpSolver::topp3_socp), as in
    /// the example below. The solver functions of this module solve a single
    /// linearized problem.
    ///
    /// # Example
    /// ```rust, no_run
    #[doc = include_str!("../examples/solvers/topp3_socp.rs")]
    /// ```
    pub mod topp3_socp {
        pub use crate::copp::clarabel_backend::{
            ClarabelOptions, ClarabelOptionsBuilder, clarabel_to_copp3_solution,
        };
        pub use crate::copp::copp3::stable::topp3_socp::*;
        pub use crate::topp3_basic::*;
    }
}

/// Time-grid interpolation policy used when converting trajectory profiles to time-domain samples.
///
/// Import via `use copp::InterpolationMode;` ; this is the single canonical path.
/// All solver submodules ([`solver::topp2_ra`], [`solver::topp3_lp`], etc.) accept this type
/// in their interpolation helpers ([`t_to_s_topp2`](crate::solver::topp2_ra::t_to_s_topp2), [`t_to_s_topp3`](crate::solver::topp3_socp::t_to_s_topp3), ...
pub use crate::copp::general::InterpolationMode;

/// Common TOPP2 types and helpers re-exported by the TOPP2 solver modules.
mod topp2_basic {
    pub use crate::copp::ProblemInput;
    pub use crate::copp::copp2::stable::basic::{
        Topp2Problem, Topp2ProblemBuilder, a_to_b_topp2, s_to_t_topp2, t_to_s_topp2,
    };
}

/// Common COPP2 types and helpers re-exported by the COPP2 solver modules.
mod copp2_basic {
    pub use crate::copp::copp2::stable::basic::{
        Copp2Problem, Copp2ProblemBuilder, a_to_b_topp2, s_to_t_topp2, t_to_s_topp2,
    };
    pub use crate::copp::objectives::CoppObjective;
    pub use crate::copp::{ProblemInput, TorqueCoefficients};
}

/// Common TOPP3 types and helpers re-exported by the TOPP3 solver modules.
mod topp3_basic {
    pub use crate::copp::ProblemInput;
    pub use crate::copp::copp3::stable::basic::{
        LinearizationModeTopp3, ScpOptions, ScpOptionsBuilder, ScpResult, ScpStopReason,
        Topp3Problem, Topp3ProblemBuilder, Topp3Profile, Topp3ProfileMut, Topp3ProfileRef,
        s_to_t_topp3, t_to_s_topp3,
    };
}

/// Common COPP3 types and helpers re-exported by the COPP3 solver modules.
mod copp3_basic {
    pub use crate::copp::copp3::stable::basic::{
        Copp3Problem, Copp3ProblemBuilder, LinearizationModeTopp3, ScpOptions, ScpOptionsBuilder,
        ScpResult, ScpStopReason, Topp3Profile, Topp3ProfileMut, Topp3ProfileRef, s_to_t_topp3,
        t_to_s_topp3,
    };
    pub use crate::copp::objectives::CoppObjective;
    pub use crate::copp::{ProblemInput, TorqueCoefficients};
}

/// Commonly used public imports for application code.
///
/// - Output: unified symbols for robot, constraints, solvers, and utility types.
/// - Scenario: rapid prototyping and application-layer code with minimal import boilerplate.
///
/// Typical usage: `use copp::prelude::*;`
///
/// # Import ordering (mirrors recommended onboarding path)
/// 1. **Robot & constraints**: [`robot::Robot`], [`robot::PathInstance`], [`robot::LimitSet`], [`robot::KinematicLimits`], [`robot::Dynamics`], [`constraints::Constraints`].
/// 2. **Solver builders**: Problem/options builders for each solver family.
/// 3. **Utility types**: [`InterpolationMode`], [`CoppObjective`](crate::prelude::CoppObjective), [`diag::CoppError`], [`diag::Verbosity`].
/// 4. **Path & AD**: [`path::Path`], [`path::Jet3`], math helpers.
/// 5. **Solver submodules**: for calling solver entry functions directly.
pub mod prelude {
    // 1. Robot model, path instances, limits, and the constraint container
    pub use crate::constraints::{Constraints, DEFAULT_PATH_REGULARITY_TOL};
    pub use crate::robot::*;

    // 2. Solver builders (Problem builders and options builders)
    pub use crate::solver::copp2_socp::{
        ClarabelOptions, ClarabelOptionsBuilder, Copp2Problem, Copp2ProblemBuilder,
    };
    pub use crate::solver::copp3_socp::{Copp3Problem, Copp3ProblemBuilder};
    pub use crate::solver::scp::{Copp3Boundary, ScpSolver, ScpSolverBuilder};
    pub use crate::solver::topp2_ra::{ReachSet2OptionsBuilder, Topp2Problem, Topp2ProblemBuilder};
    pub use crate::solver::topp3_lp::{
        LinearizationModeTopp3, ScpOptions, ScpOptionsBuilder, ScpResult, ScpStopReason,
        Topp3Problem, Topp3ProblemBuilder,
    };

    // 3. Shared utility types
    pub use crate::InterpolationMode;
    pub use crate::copp::objectives::CoppObjective;
    pub use crate::diag::{
        CoppError, Verbosity, VerbosityOutput, set_verbosity_log_file, set_verbosity_output,
        verbosity_output,
    };

    // 4. Path building and automatic differentiation
    pub use crate::path::{
        Jet3, Parametrization, Path, PathDerivatives, PathEvaluator, PathEvaluator2nd,
        PathEvaluator3rd, SmoothingConfig, SmoothingReport, SmoothingTolerance, SplineConfig, cos,
        exp, ln, powi, sin, sqrt,
    };

    // 5. Solver submodule namespaces (for calling solver entry functions)
    pub use crate::solver::{copp2_socp, copp3_socp, reach_set2, topp2_ra, topp3_lp, topp3_socp};
}
