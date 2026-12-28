//! Bridge of the whole-path SCP solver of the C++ facade.
//!
//! The C++ `copp::solver::scp::Solver` keeps its settings, its reference
//! profile and the result of its last successful solve. Each solve builds the
//! Rust `ScpSolver` over them again, so the rows are read at every solve, as
//! the Rust solver reads them, and returns what the C++ object must keep: the
//! result of a successful solve, and the reference whenever it changed. A
//! failed solve also returns the reference that TOPP2-RA created before the
//! failure, which the Rust solver keeps as well.

use super::{
    Profile3rdResult, ScpRunResult, catch_bridge_panic, clarabel_options_from_bridge,
    copp_error_to_bridge_message, ffi, objectives_from_bridge, scp_options_from_bridge,
    with_callback_scope,
};
use crate::copp::CoppObjective;
use crate::copp::constraints::Constraints;
use crate::diag::CoppError;
use crate::solver::scp::{Copp3Boundary, ScpSolver, ScpSolverBuilder};
use crate::solver::topp3_lp::ScpResult;

const CALLER: &str = "scp::Solver";

/// What one solve of the C++ SCP solver gives back.
pub struct ScpSolverRun {
    /// The result of a successful solve; empty after a failed one.
    result: Option<ScpRunResult>,
    /// The reference after the solve, when it differs from the one given.
    a_ref: Option<Vec<f64>>,
    /// The error of a failed solve, as the other bridge errors spell it;
    /// empty after a successful one.
    error: String,
}

/// The empty result that `result` returns after a failed solve.
static NO_RESULT: ScpRunResult = ScpRunResult {
    profile: Profile3rdResult {
        a: Vec::new(),
        b: Vec::new(),
        num_stationary: (0, 0),
    },
    iterations: 0,
    stop_reason: 0,
};

impl ScpSolverRun {
    /// Whether the solve succeeded.
    pub(super) fn solved(&self) -> bool {
        self.result.is_some()
    }

    /// The result of a successful solve; empty after a failed one.
    pub(super) fn result(&self) -> &ScpRunResult {
        self.result.as_ref().unwrap_or(&NO_RESULT)
    }

    /// Whether the reference changed.
    pub(super) fn has_a_ref(&self) -> bool {
        self.a_ref.is_some()
    }

    /// The reference after the solve; empty when it did not change.
    pub(super) fn a_ref(&self) -> &[f64] {
        self.a_ref.as_deref().unwrap_or(&[])
    }

    /// The error of a failed solve; empty after a successful one.
    pub(super) fn error(&self) -> &str {
        &self.error
    }
}

/// A copy of `values` that reports a failed allocation as an error.
fn vector_from_values(values: &[f64]) -> Result<Vec<f64>, String> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(values.len()).map_err(|_| {
        copp_error_to_bridge_message(CoppError::InvalidInput(
            CALLER.into(),
            "could not allocate the reference".into(),
        ))
    })?;
    copy.extend_from_slice(values);
    Ok(copy)
}

/// The error of a solve kind that the bridge function does not know.
fn unknown_kind(kind: u8) -> String {
    copp_error_to_bridge_message(CoppError::InvalidInput(
        CALLER.into(),
        format!("unknown solver kind {kind}"),
    ))
}

impl ffi::ProblemInputBridge<'_> {
    /// The Rust solver over the settings of the C++ solver.
    fn scp_solver<'a>(
        &'a self,
        rows: &'a Constraints,
        settings: ffi::ScpSolverSettingsBridge,
        a_ref: &'a [f64],
        objectives: &'a [CoppObjective<'a>],
    ) -> Result<ScpSolver<'a>, CoppError> {
        if self.torque.coefficients.is_some() {
            return Err(CoppError::InvalidInput(
                CALLER.into(),
                "torque coefficients given by hand are not supported; give the path instance \
                 together with the constraints"
                    .into(),
            ));
        }
        let boundary = Copp3Boundary {
            a_boundary: (settings.a_start, settings.a_final),
            b_boundary: (settings.b_start, settings.b_final),
            num_stationary_max: (
                settings.num_stationary_max_start,
                settings.num_stationary_max_end,
            ),
        };
        let mut builder = ScpSolverBuilder::new(
            self.input(rows),
            (settings.idx_s_start, settings.idx_s_final),
            boundary,
        )
        .with_objectives(objectives)
        .with_a_linearization_floor(settings.a_linearization_floor);
        if !a_ref.is_empty() {
            builder = builder.with_a_ref(a_ref);
        }
        if settings.has_path_regularity_tol {
            builder = builder.with_path_regularity_tol(settings.path_regularity_tol);
        }
        builder.build()
    }

    /// Check the settings of a C++ solver on the current rows.
    pub(super) fn scp_solver_check(
        &self,
        settings: ffi::ScpSolverSettingsBridge,
        a_ref: &[f64],
        objectives: &[ffi::ObjectiveDescriptor],
        objective_data: &[f64],
    ) -> Result<(), String> {
        catch_bridge_panic(|| {
            let rows = self.rows.read()?;
            let objectives = objectives_from_bridge(objectives, objective_data)?;
            with_callback_scope(|| {
                self.scp_solver(&rows, settings, a_ref, &objectives)
                    .map(drop)
            })
        })
    }

    /// Run one solve of a C++ solver with a Clarabel-based algorithm:
    /// `step.kind` `0` TOPP3-LP, `1` TOPP3-SOCP, `2` COPP3-SOCP.
    pub(super) fn scp_solver_run_clarabel(
        &self,
        settings: ffi::ScpSolverSettingsBridge,
        a_ref: &[f64],
        objectives: &[ffi::ObjectiveDescriptor],
        objective_data: &[f64],
        step: ffi::ScpSolverStepBridge,
        call_objectives: &[ffi::ObjectiveDescriptor],
        call_objective_data: &[f64],
        options: ffi::ClarabelOptionsBridge,
        options_scp: ffi::ScpOptionsBridge,
    ) -> Result<Box<ScpSolverRun>, String> {
        catch_bridge_panic(|| {
            let kind = step.kind;
            if kind > 2 {
                return Err(unknown_kind(kind));
            }
            let options = clarabel_options_from_bridge(options)?;
            let options_scp = scp_options_from_bridge(options_scp)?;
            self.scp_solver_run(
                settings,
                a_ref,
                (objectives, objective_data),
                step,
                (call_objectives, call_objective_data),
                |solver, update, call_objectives| match kind {
                    0 => solver.topp3_lp(&options, &options_scp, update),
                    1 => solver.topp3_socp(&options, &options_scp, update),
                    _ => solver.copp3_socp(&options, &options_scp, update, call_objectives),
                },
            )
        })
    }


    /// Run one solve of a C++ solver: `solve` calls the solver once.
    ///
    /// An error in the settings or the rows is returned as an error; an error
    /// of the solve itself is returned in the result, together with the
    /// reference that the solve created.
    fn scp_solver_run(
        &self,
        settings: ffi::ScpSolverSettingsBridge,
        a_ref: &[f64],
        (objectives, objective_data): (&[ffi::ObjectiveDescriptor], &[f64]),
        step: ffi::ScpSolverStepBridge,
        (call_objectives, call_objective_data): (&[ffi::ObjectiveDescriptor], &[f64]),
        solve: impl for<'s> FnOnce(
            &'s mut ScpSolver<'_>,
            bool,
            Option<&[CoppObjective<'_>]>,
        ) -> Result<&'s ScpResult, CoppError>,
    ) -> Result<Box<ScpSolverRun>, String> {
        let rows = self.rows.read()?;
        let objectives = objectives_from_bridge(objectives, objective_data)?;
        let call_objectives = step
            .has_objectives
            .then(|| objectives_from_bridge(call_objectives, call_objective_data))
            .transpose()?;
        let mut solver =
            with_callback_scope(|| self.scp_solver(&rows, settings, a_ref, &objectives))?;
        let update = step.update_reference;
        let outcome =
            with_callback_scope(|| solve(&mut solver, update, call_objectives.as_deref()).cloned());
        // The solver replaces an empty reference by the profile of TOPP2-RA
        // before the third-order solves, and a successful solve with
        // `update_reference` by its own `a`.
        let reference = solver.a_ref();
        let changed = (a_ref.is_empty() && !reference.is_empty()) || (update && outcome.is_ok());
        let a_ref = changed.then(|| vector_from_values(reference)).transpose()?;
        let (result, error) = match outcome {
            Ok(result) => (Some(ScpRunResult::from(result)), String::new()),
            Err(error) => (None, error),
        };
        Ok(Box::new(ScpSolverRun {
            result,
            a_ref,
            error,
        }))
    }
}
