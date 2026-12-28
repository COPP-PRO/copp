//! C ABI of the SCP solver for a whole station interval.
//!
//! A C solver keeps its settings, a copy of its objectives, its reference
//! profile, and the profile of its last successful solve. Each solve builds
//! the Rust `ScpSolver` over them again, on the rows that the call passes, so
//! the rows are read at every solve, as the Rust solver reads them. The
//! reference that the Rust solver holds after a solve is copied back, also
//! after a failure that follows the TOPP2-RA seed.

use crate::copp::copp3::Topp3Profile;
use crate::copp::{ClarabelOptions, CoppObjective as RustObjective, ProblemInput};
use crate::diag::CoppError;
use crate::ffi::c::core::borrow::FfiCell;
use crate::ffi::c::core::status::set_last_error_message;
use crate::ffi::c::core::types::checked_out_ptr;
use crate::ffi::c::formulation::{CoppObjective, ProblemRows, objective_slice, rust_objectives};
use crate::ffi::c::path::with_callback_scope;
use crate::ffi::c::robot::{guarded, handle_out, status_of};
use crate::ffi::c::{
    CoppClarabelOptions, CoppConstraints, CoppPathInstance, CoppProfile3rd, CoppScpOptions,
    CoppScpResult, CoppScpSolverSettings, CoppStatus, CoppVecF64,
};
use crate::solver::scp::{Copp3Boundary, ScpSolver, ScpSolverBuilder};
use crate::solver::topp3_socp::{ScpOptions, ScpResult};
use std::ptr::NonNull;

type ScpCell = FfiCell<ScpState>;

const SOLVER: &str = "CoppScpSolver";

/// Opaque handle of an SCP solver: a third-order solver for a whole station
/// interval that keeps its reference profile and the result of its last
/// successful solve between solves.
///
/// This is the recommended way to solve a third-order problem. Each solve
/// runs sequential convex programming (SCP) with TOPP3-LP, TOPP3-SOCP, or
/// COPP3-SOCP. Each iteration linearizes the jerk constraints around the
/// reference profile and solves the resulting problem.
/// By default, `copp_scp_default_options` sets `max_iterations` to 1, so each
/// call performs one third-order solve. Increase `CoppScpOptions.max_iterations`
/// to allow further iterations around each new profile.
///
/// Without `a_ref`, the first call computes the reference with TOPP2-RA
/// and keeps it even if the subsequent third-order solve fails.
/// A solve with a non-zero `update_reference` replaces the
/// reference by the `a` of its profile, so that the next solve starts from
/// it; otherwise the reference stays. Use it to solve the same rows several
/// times, for example with different solvers or objectives, or to continue a
/// run. To solve a single step around a reference of your own, fill a
/// `Topp3Problem` or `Copp3Problem` with it as `a_linearization` instead.
///
/// The solver holds no handle: every solve takes the path instance and the
/// constraint rows again and reads the rows as they are then. Torque
/// objectives read the coefficients of that path instance. Create a solver
/// with `copp_scp_solver_create`, copy it with `copp_scp_solver_clone`, and
/// release each solver exactly once with `copp_scp_solver_free`.
pub struct CoppScpSolver;

/// An objective with copies of its values.
enum OwnedObjective {
    Time(f64),
    Linear(f64, Vec<f64>, Vec<f64>),
    ThermalEnergy(f64, Vec<f64>),
    TotalVariationTorque(f64, Vec<f64>),
}

impl OwnedObjective {
    fn copy(objective: &RustObjective<'_>) -> Result<Self, CoppStatus> {
        Ok(match *objective {
            RustObjective::Time(weight) => Self::Time(weight),
            RustObjective::Linear(weight, alpha, beta) => {
                Self::Linear(weight, copy_values(alpha)?, copy_values(beta)?)
            }
            RustObjective::ThermalEnergy(weight, normalize) => {
                Self::ThermalEnergy(weight, copy_values(normalize)?)
            }
            RustObjective::TotalVariationTorque(weight, normalize) => {
                Self::TotalVariationTorque(weight, copy_values(normalize)?)
            }
        })
    }

    fn as_rust(&self) -> RustObjective<'_> {
        match self {
            Self::Time(weight) => RustObjective::Time(*weight),
            Self::Linear(weight, alpha, beta) => RustObjective::Linear(*weight, alpha, beta),
            Self::ThermalEnergy(weight, normalize) => {
                RustObjective::ThermalEnergy(*weight, normalize)
            }
            Self::TotalVariationTorque(weight, normalize) => {
                RustObjective::TotalVariationTorque(*weight, normalize)
            }
        }
    }
}

/// What a C solver keeps between solves.
struct ScpState {
    interval: (usize, usize),
    boundary: Copp3Boundary,
    objectives: Vec<OwnedObjective>,
    a_linearization_floor: f64,
    path_regularity_tol: Option<f64>,
    /// The reference of the next solve; empty while there is none.
    a_ref: Vec<f64>,
    /// The result of the last successful solve.
    result: Option<ScpResult>,
}

impl ScpState {
    fn try_clone(&self) -> Result<Self, CoppStatus> {
        let mut objectives = Vec::new();
        objectives
            .try_reserve_exact(self.objectives.len())
            .map_err(|_| out_of_memory())?;
        for objective in &self.objectives {
            objectives.push(OwnedObjective::copy(&objective.as_rust())?);
        }
        Ok(Self {
            interval: self.interval,
            boundary: self.boundary,
            objectives,
            a_linearization_floor: self.a_linearization_floor,
            path_regularity_tol: self.path_regularity_tol,
            a_ref: copy_values(&self.a_ref)?,
            result: self.result.as_ref().map(copy_result).transpose()?,
        })
    }

    /// The objectives of the solver, as the Rust solver reads them.
    fn rust_objectives(&self) -> Result<Vec<RustObjective<'_>>, CoppStatus> {
        let mut objectives = Vec::new();
        objectives
            .try_reserve_exact(self.objectives.len())
            .map_err(|_| out_of_memory())?;
        objectives.extend(self.objectives.iter().map(OwnedObjective::as_rust));
        Ok(objectives)
    }

    /// The Rust solver over these settings, on the rows of `input`.
    fn rust_solver<'a>(
        &'a self,
        input: ProblemInput<'a>,
        objectives: &'a [RustObjective<'a>],
    ) -> Result<ScpSolver<'a>, CoppError> {
        let mut builder = ScpSolverBuilder::new(input, self.interval, self.boundary)
            .with_objectives(objectives)
            .with_a_linearization_floor(self.a_linearization_floor);
        if !self.a_ref.is_empty() {
            builder = builder.with_a_ref(&self.a_ref);
        }
        if let Some(tol) = self.path_regularity_tol {
            builder = builder.with_path_regularity_tol(tol);
        }
        builder.build()
    }
}

/// The algorithm of one solve with its options, and for COPP3 the objectives
/// that replace those of the solver.
enum Algorithm<'a> {
    Topp3Lp(ClarabelOptions),
    Topp3Socp(ClarabelOptions),
    Copp3Socp(ClarabelOptions, Option<Vec<RustObjective<'a>>>),
}

fn out_of_memory() -> CoppStatus {
    set_last_error_message(
        CoppStatus::AllocationFailed,
        "not enough memory to copy the values of the SCP solver",
    );
    CoppStatus::AllocationFailed
}

fn copy_values(values: &[f64]) -> Result<Vec<f64>, CoppStatus> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(values.len())
        .map_err(|_| out_of_memory())?;
    copy.extend_from_slice(values);
    Ok(copy)
}

fn copy_profile(profile: &Topp3Profile) -> Result<Topp3Profile, CoppStatus> {
    Ok(Topp3Profile::new(
        copy_values(&profile.a)?,
        copy_values(&profile.b)?,
        profile.num_stationary,
    ))
}

fn copy_result(result: &ScpResult) -> Result<ScpResult, CoppStatus> {
    Ok(ScpResult {
        profile: copy_profile(&result.profile)?,
        iterations: result.iterations,
        stop_reason: result.stop_reason,
    })
}

/// The objectives of a C call: none for a null `objectives` with
/// `num_objectives` zero, which then stand for the default objectives.
///
/// # Safety
/// A non-null `objectives` must be valid for `num_objectives` reads, and the
/// slices of the descriptors for reads, during the call.
unsafe fn step_objectives<'a>(
    objectives: *const CoppObjective,
    num_objectives: usize,
) -> Result<Option<Vec<RustObjective<'a>>>, CoppStatus> {
    if objectives.is_null() && num_objectives == 0 {
        return Ok(None);
    }
    // SAFETY: The caller forwards the C ABI contract of the descriptors.
    let objectives = unsafe { objective_slice(objectives, num_objectives)? };
    // SAFETY: Same contract as above.
    unsafe { rust_objectives(objectives, true) }.map(Some)
}

/// Run one solve of a C solver and write its result.
///
/// # Safety
/// `solver` must be a live handle, `constraints` a live handle, and
/// `instance` a live handle or null.
unsafe fn solve(
    solver: *mut CoppScpSolver,
    instance: *const CoppPathInstance,
    constraints: *const CoppConstraints,
    algorithm: &Algorithm<'_>,
    options_scp: &ScpOptions,
    update_reference: bool,
    out_result: NonNull<CoppScpResult>,
) -> Result<CoppStatus, CoppStatus> {
    // SAFETY: The C ABI contract requires `solver` to be a live handle.
    let mut state = unsafe { ScpCell::write(solver, SOLVER)? };
    // SAFETY: The C ABI contract covers both row handles.
    let rows = unsafe { ProblemRows::borrow(instance, constraints)? };
    let (outcome, reference) = {
        let state: &ScpState = &state;
        let objectives = state.rust_objectives()?;
        let mut rust =
            with_callback_scope(|| state.rust_solver(rows.input(), &objectives), status_of)?;
        let outcome = with_callback_scope(
            || {
                match algorithm {
                    Algorithm::Topp3Lp(options) => {
                        rust.topp3_lp(options, options_scp, update_reference)
                    }
                    Algorithm::Topp3Socp(options) => {
                        rust.topp3_socp(options, options_scp, update_reference)
                    }
                    Algorithm::Copp3Socp(options, objectives) => rust.copp3_socp(
                        options,
                        options_scp,
                        update_reference,
                        objectives.as_deref(),
                    ),
                }
                .map(copy_result)
            },
            status_of,
        )
        .and_then(|result| result);
        // The Rust solver replaces a missing reference by the profile of
        // TOPP2-RA before the third-order solves, and a successful solve with
        // `update_reference` by its own `a`.
        let reference = rust.a_ref();
        let changed = (state.a_ref.is_empty() && !reference.is_empty())
            || (update_reference && outcome.is_ok());
        let reference = changed.then(|| copy_values(reference)).transpose()?;
        (outcome, reference)
    };
    if let Some(reference) = reference {
        state.a_ref = reference;
    }
    let result = outcome?;
    state.result = Some(copy_result(&result)?);
    // SAFETY: The caller validated `out_result`.
    unsafe { out_result.as_ptr().write(CoppScpResult::from(result)) };
    Ok(CoppStatus::Ok)
}

/// Check a result output location and clear it.
fn result_out(out_result: *mut CoppScpResult) -> Result<NonNull<CoppScpResult>, CoppStatus> {
    let out_result = checked_out_ptr(out_result)?;
    // SAFETY: `out_result` was validated by `checked_out_ptr`.
    unsafe { out_result.as_ptr().write(CoppScpResult::empty()) };
    Ok(out_result)
}

/// Check a profile output location and clear it.
fn profile_out(out_profile: *mut CoppProfile3rd) -> Result<NonNull<CoppProfile3rd>, CoppStatus> {
    let out_profile = checked_out_ptr(out_profile)?;
    // SAFETY: `out_profile` was validated by `checked_out_ptr`.
    unsafe { out_profile.as_ptr().write(CoppProfile3rd::empty()) };
    Ok(out_profile)
}

/// Create an SCP solver and check its settings on the current rows.
///
/// The solver copies the station interval, the boundary values, the
/// stationary bounds, `a_linearization_floor`, the path regularity fields, the
/// objectives with their values, and a non-empty `a_ref` of `settings`; it
/// keeps no pointer. The objectives are those of the COPP3 solves that bring
/// none of their own; with `settings.objectives` null and
/// `settings.num_objectives` zero, these solves minimize time with weight `1`.
/// Torque objectives read the coefficients of the path instance that each
/// solve passes, and each solve checks the path regularity with
/// `settings.path_regularity_tol` when `settings.has_path_regularity_tol` is
/// non-zero, otherwise with the tolerance of that path instance.
///
/// On success, `*out_solver` receives a non-null handle that must be released
/// with `copp_scp_solver_free`.
///
/// # Example
/// The example below creates a solver for all `n` stations of a path
/// instance, at rest at both ends, solves with TOPP3-SOCP and keeps its
/// profile as the reference, then refines it with COPP3-SOCP.
///
/// ```c
/// struct CoppScpSolverSettings settings = {
///     instance, constraints, 0, n - 1, {NULL, 0}, 0.0, 0.0, 0.0, 0.0, 1, 1, 1e-10,
///     objectives, num_objectives,
/// };
/// struct CoppScpSolver *solver = NULL;
/// struct CoppClarabelOptions options;
/// struct CoppScpOptions options_scp;
/// struct CoppScpResult fast = {{{0}, {0}, 0, 0}, 0, 0};
/// struct CoppScpResult smooth = {{{0}, {0}, 0, 0}, 0, 0};
///
/// check(copp_clarabel_default_options(&options));
/// check(copp_scp_default_options(&options_scp));
/// check(copp_scp_solver_create(settings, &solver));
/// check(copp_scp_solver_topp3_socp(solver, instance, constraints, options, options_scp, 1,
///                                  &fast));
/// options_scp.max_iterations = 5;
/// check(copp_scp_solver_copp3_socp(solver, instance, constraints, NULL, 0, options, options_scp,
///                                  0, &smooth));
/// copp_scp_result_free(smooth);
/// copp_scp_result_free(fast);
/// copp_scp_solver_free(solver);
/// ```
///
/// # Errors
/// Returns `COPP_STATUS_SOLVER_INVALID_INPUT` when the stations are not in
/// the rows, a boundary value or `a_ref` is invalid, `a_linearization_floor`
/// is not positive and finite, `settings.path_regularity_tol` is read and
/// negative or `NaN`, an objective does not fit the interval, or a torque
/// objective has no path instance whose robot has inverse dynamics.
///
/// # Safety
/// `settings.constraints` must be a live handle and `settings.instance` a live
/// handle or null; a non-empty `settings.a_ref` must be valid for reads, and
/// a non-null `settings.objectives` for `settings.num_objectives` reads, with
/// the slices of the descriptors. They are read during this call only.
/// `out_solver` must be valid for one pointer write; it is set to null first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_solver_create(
    settings: CoppScpSolverSettings,
    out_solver: *mut *mut CoppScpSolver,
) -> CoppStatus {
    guarded(|| {
        let out_solver = handle_out(out_solver)?;
        // SAFETY: The C ABI contract covers both row handles.
        let rows = unsafe { ProblemRows::borrow(settings.instance, settings.constraints)? };
        // SAFETY: The C ABI contract covers a non-empty `a_ref`.
        let a_ref = unsafe { settings.a_ref.as_slice()? };
        let mut owned = Vec::new();
        // SAFETY: The C ABI contract covers the objective descriptors.
        match unsafe { step_objectives(settings.objectives, settings.num_objectives)? } {
            None => owned.push(OwnedObjective::Time(1.0)),
            Some(objectives) => {
                owned
                    .try_reserve_exact(objectives.len())
                    .map_err(|_| out_of_memory())?;
                for objective in &objectives {
                    owned.push(OwnedObjective::copy(objective)?);
                }
            }
        }
        let state = ScpState {
            interval: (settings.idx_s_start, settings.idx_s_final),
            boundary: Copp3Boundary {
                a_boundary: (settings.a_start, settings.a_final),
                b_boundary: (settings.b_start, settings.b_final),
                num_stationary_max: (
                    settings.num_stationary_max_start,
                    settings.num_stationary_max_end,
                ),
            },
            objectives: owned,
            a_linearization_floor: settings.a_linearization_floor,
            path_regularity_tol: (settings.has_path_regularity_tol != 0)
                .then_some(settings.path_regularity_tol),
            a_ref: copy_values(a_ref)?,
            result: None,
        };
        {
            let objectives = state.rust_objectives()?;
            with_callback_scope(
                || state.rust_solver(rows.input(), &objectives).map(drop),
                status_of,
            )?;
        }
        // SAFETY: `out_solver` was validated by `handle_out`.
        unsafe { out_solver.as_ptr().write(ScpCell::into_handle(state)) };
        Ok(CoppStatus::Ok)
    })
}

/// Create a solver with the settings, the reference, and the last profile of
/// another one.
///
/// The two solvers are independent afterwards: a solve of one leaves the
/// other unchanged. On success, `*out_solver` receives a non-null handle that
/// must be released with `copp_scp_solver_free`.
///
/// # Safety
/// `solver` must be a live handle. `out_solver` must be valid for one pointer
/// write; it is set to null first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_solver_clone(
    solver: *const CoppScpSolver,
    out_solver: *mut *mut CoppScpSolver,
) -> CoppStatus {
    guarded(|| {
        let out_solver = handle_out(out_solver)?;
        // SAFETY: The C ABI contract requires `solver` to be a live handle.
        let copy = unsafe { ScpCell::read(solver, SOLVER)? }.try_clone()?;
        // SAFETY: `out_solver` was validated by `handle_out`.
        unsafe { out_solver.as_ptr().write(ScpCell::into_handle(copy)) };
        Ok(CoppStatus::Ok)
    })
}

/// Release an SCP solver. A null handle is ignored.
///
/// # Safety
/// `solver` must be null or a live handle, released only once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_solver_free(solver: *mut CoppScpSolver) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires `solver` to be null or live.
        unsafe { ScpCell::free(solver, SOLVER) };
    }));
}

/// Solve with TOPP3-LP and keep the result.
///
/// The first third-order solve of the run makes the jerk rows linear around
/// the reference, every later one around the profile of the solve before it,
/// and `options_scp` says when the run stops. To stop early, the run compares
/// the linear objective of TOPP3-LP, `-sum_k w_k a_k`, of consecutive solves
/// rather than the motion time; the weights `w_k` depend only on the stations
/// and the stationary intervals.
/// Every solve uses `options`. A missing reference is computed with TOPP2-RA
/// and its default options. A non-zero `update_reference` makes the `a` of
/// the profile the reference of the next solve.
///
/// On success, `out_result` holds the profile of the last third-order solve
/// of the run, the number of third-order solves, and the reason the run
/// stopped; release it with `copp_scp_result_free`. The solver keeps a copy
/// of it.
///
/// # Example
/// The example below creates a solver for all `n` stations of a path
/// instance, at rest at both ends, and allows up to five third-order solves.
///
/// ```c
/// struct CoppScpSolverSettings settings = {
///     instance, constraints, 0, n - 1, {NULL, 0}, 0.0, 0.0, 0.0, 0.0, 1, 1, 1e-10,
/// };
/// struct CoppScpSolver *solver = NULL;
/// struct CoppClarabelOptions options;
/// struct CoppScpOptions options_scp;
/// struct CoppScpResult result = {{{0}, {0}, 0, 0}, 0, 0};
///
/// check(copp_clarabel_default_options(&options));
/// check(copp_scp_default_options(&options_scp));
/// options_scp.max_iterations = 5;
/// check(copp_scp_solver_create(settings, &solver));
/// check(copp_scp_solver_topp3_lp(solver, instance, constraints, options, options_scp, 0,
///                                &result));
/// copp_scp_result_free(result);
/// copp_scp_solver_free(solver);
/// ```
///
/// # Errors
/// Returns an error status when an option is invalid, the rows no longer fit
/// the solver, TOPP2-RA or a third-order solve fails, or `options` does not
/// accept the status of a solve. The solver then keeps the result of its last
/// successful solve, and a reference that TOPP2-RA created.
///
/// # Safety
/// `solver` and `constraints` must be live handles and `instance` a live
/// handle or null, the instance and rows of the solve. `out_result` must be
/// valid for one `CoppScpResult` write; it is cleared first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_solver_topp3_lp(
    solver: *mut CoppScpSolver,
    instance: *const CoppPathInstance,
    constraints: *const CoppConstraints,
    options: CoppClarabelOptions,
    options_scp: CoppScpOptions,
    update_reference: u8,
    out_result: *mut CoppScpResult,
) -> CoppStatus {
    guarded(|| {
        let out_result = result_out(out_result)?;
        let algorithm = Algorithm::Topp3Lp(options.build()?);
        let options_scp = options_scp.build()?;
        // SAFETY: The C ABI contract covers the handles.
        unsafe {
            solve(
                solver,
                instance,
                constraints,
                &algorithm,
                &options_scp,
                update_reference != 0,
                out_result,
            )
        }
    })
}

/// Minimize time with TOPP3-SOCP and keep the result.
///
/// To stop early, the run compares the discrete motion time
/// `sum_k w_k / sqrt(a_k)` of the stations in motion, not the time that
/// `copp_s_to_t_3rd` reconstructs. The other arguments, the outcome, and the
/// errors work as in `copp_scp_solver_topp3_lp`.
///
/// # Safety
/// `solver` and `constraints` must be live handles and `instance` a live
/// handle or null, the instance and rows of the solve. `out_result` must be
/// valid for one `CoppScpResult` write; it is cleared first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_solver_topp3_socp(
    solver: *mut CoppScpSolver,
    instance: *const CoppPathInstance,
    constraints: *const CoppConstraints,
    options: CoppClarabelOptions,
    options_scp: CoppScpOptions,
    update_reference: u8,
    out_result: *mut CoppScpResult,
) -> CoppStatus {
    guarded(|| {
        let out_result = result_out(out_result)?;
        let algorithm = Algorithm::Topp3Socp(options.build()?);
        let options_scp = options_scp.build()?;
        // SAFETY: The C ABI contract covers the handles.
        unsafe {
            solve(
                solver,
                instance,
                constraints,
                &algorithm,
                &options_scp,
                update_reference != 0,
                out_result,
            )
        }
    })
}

/// Minimize objectives with COPP3-SOCP and keep the result.
///
/// `objectives` replace the objectives of the solver for this solve only;
/// pass null and `num_objectives` zero to minimize those of the solver. To
/// stop early, the run evaluates the weighted objectives on each profile:
/// time by the discrete quadrature of COPP3-SOCP, the total variation of
/// torque by absolute differences. The other arguments, the outcome, and the
/// errors work as in `copp_scp_solver_topp3_lp`; an objective that does not
/// fit the interval fails as well.
///
/// # Safety
/// `solver` and `constraints` must be live handles and `instance` a live
/// handle or null, the instance and rows of the solve. A non-null
/// `objectives` must be valid for `num_objectives` reads, and the slices of
/// the descriptors for reads, during the call. `out_result` must be valid for
/// one `CoppScpResult` write; it is cleared first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_solver_copp3_socp(
    solver: *mut CoppScpSolver,
    instance: *const CoppPathInstance,
    constraints: *const CoppConstraints,
    objectives: *const CoppObjective,
    num_objectives: usize,
    options: CoppClarabelOptions,
    options_scp: CoppScpOptions,
    update_reference: u8,
    out_result: *mut CoppScpResult,
) -> CoppStatus {
    guarded(|| {
        let out_result = result_out(out_result)?;
        // SAFETY: The C ABI contract covers the objective descriptors.
        let step = unsafe { step_objectives(objectives, num_objectives)? };
        let algorithm = Algorithm::Copp3Socp(options.build()?, step);
        let options_scp = options_scp.build()?;
        // SAFETY: The C ABI contract covers the handles.
        unsafe {
            solve(
                solver,
                instance,
                constraints,
                &algorithm,
                &options_scp,
                update_reference != 0,
                out_result,
            )
        }
    })
}


/// Copy the reference that the next solve starts from.
///
/// `out_present` tells whether the solver has a reference: it has none
/// before its first solve when `settings.a_ref` was empty. When it has one,
/// `out_a_ref` holds one value per station; release the values with
/// `copp_vec_f64_free`.
///
/// # Safety
/// `solver` must be a live handle. `out_present` must be valid for one `bool`
/// write and `out_a_ref` for one `CoppVecF64` write; both are cleared first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_solver_a_ref(
    solver: *const CoppScpSolver,
    out_present: *mut bool,
    out_a_ref: *mut CoppVecF64,
) -> CoppStatus {
    guarded(|| {
        let out_present = checked_out_ptr(out_present)?;
        // SAFETY: `out_present` was validated by `checked_out_ptr`.
        unsafe { out_present.as_ptr().write(false) };
        let out_a_ref = CoppVecF64::out_ptr(out_a_ref)?;
        // SAFETY: `out_a_ref` was validated by `out_ptr`.
        unsafe { CoppVecF64::write_empty_to(out_a_ref) };
        // SAFETY: The C ABI contract requires `solver` to be a live handle.
        let state = unsafe { ScpCell::read(solver, SOLVER)? };
        if !state.a_ref.is_empty() {
            let values = copy_values(&state.a_ref)?;
            // SAFETY: Both output locations were validated above.
            unsafe {
                CoppVecF64::write_vec_to(out_a_ref, values);
                out_present.as_ptr().write(true);
            }
        }
        Ok(CoppStatus::Ok)
    })
}

/// Copy the profile of the last successful solve.
///
/// `out_present` tells whether a solve has succeeded; only then does
/// `out_profile` hold the profile. Release it with `copp_profile_3rd_free`.
///
/// # Safety
/// `solver` must be a live handle. `out_present` must be valid for one `bool`
/// write and `out_profile` for one `CoppProfile3rd` write; both are cleared
/// first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_solver_profile(
    solver: *const CoppScpSolver,
    out_present: *mut bool,
    out_profile: *mut CoppProfile3rd,
) -> CoppStatus {
    guarded(|| {
        let out_present = checked_out_ptr(out_present)?;
        // SAFETY: `out_present` was validated by `checked_out_ptr`.
        unsafe { out_present.as_ptr().write(false) };
        let out_profile = profile_out(out_profile)?;
        // SAFETY: The C ABI contract requires `solver` to be a live handle.
        let state = unsafe { ScpCell::read(solver, SOLVER)? };
        if let Some(result) = &state.result {
            let (a, b, num_stationary) = copy_profile(&result.profile)?.into_parts();
            // SAFETY: Both output locations were validated above.
            unsafe {
                out_profile
                    .as_ptr()
                    .write(CoppProfile3rd::from_parts(a, b, num_stationary));
                out_present.as_ptr().write(true);
            }
        }
        Ok(CoppStatus::Ok)
    })
}

/// Copy the result of the last successful solve.
///
/// `out_present` tells whether a solve has succeeded; only then does
/// `out_result` hold the result: the profile, the number of third-order
/// solves, and the reason the run stopped. Release it with
/// `copp_scp_result_free`.
///
/// # Safety
/// `solver` must be a live handle. `out_present` must be valid for one `bool`
/// write and `out_result` for one `CoppScpResult` write; both are cleared
/// first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_solver_result(
    solver: *const CoppScpSolver,
    out_present: *mut bool,
    out_result: *mut CoppScpResult,
) -> CoppStatus {
    guarded(|| {
        let out_present = checked_out_ptr(out_present)?;
        // SAFETY: `out_present` was validated by `checked_out_ptr`.
        unsafe { out_present.as_ptr().write(false) };
        let out_result = result_out(out_result)?;
        // SAFETY: The C ABI contract requires `solver` to be a live handle.
        let state = unsafe { ScpCell::read(solver, SOLVER)? };
        if let Some(result) = &state.result {
            let copy = copy_result(result)?;
            // SAFETY: Both output locations were validated above.
            unsafe {
                out_result.as_ptr().write(CoppScpResult::from(copy));
                out_present.as_ptr().write(true);
            }
        }
        Ok(CoppStatus::Ok)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::c::core::status::current_last_error_message_lossy;
    use crate::ffi::c::formulation::{CoppObjectiveKind, CoppScpStopReason, copp_scp_default_options};
    use crate::ffi::c::robot::{
        copp_constraints_free, copp_limit_set_add_kinematic, copp_limit_set_create,
        copp_limit_set_free, copp_path_instance_free, copp_path_instance_generate_constraints,
        copp_point_mass_dynamics, copp_robot_config, copp_robot_create, copp_robot_free,
        copp_robot_track_derivatives,
    };
    use crate::ffi::c::solver::copp2::socp::copp_clarabel_default_options;
    use crate::ffi::c::{
        CoppBound, CoppBoundKind, CoppKinematicLimits, CoppLimitSet, CoppMatrixLayout,
        CoppMatrixViewF64, CoppRobot, CoppSignedBound, CoppSliceF64, CoppSpace,
    };
    use std::mem::MaybeUninit;
    use std::ptr;

    const REST: Copp3Boundary = Copp3Boundary {
        a_boundary: (0.0, 0.0),
        b_boundary: (0.0, 0.0),
        num_stationary_max: (1, 1),
    };

    const EMPTY: CoppSliceF64 = CoppSliceF64 {
        data: ptr::null(),
        len: 0,
    };

    fn slice(values: &[f64]) -> CoppSliceF64 {
        CoppSliceF64 {
            data: values.as_ptr(),
            len: values.len(),
        }
    }

    // One row of values, one column per station.
    fn row(values: &[f64]) -> CoppMatrixViewF64 {
        CoppMatrixViewF64 {
            data: values.as_ptr(),
            rows: 1,
            cols: values.len(),
            layout: CoppMatrixLayout::ColumnMajor,
            leading_dim: 1,
        }
    }

    fn constant(value: f64) -> CoppBound {
        CoppBound {
            kind: CoppBoundKind::Constant,
            value,
            values: EMPTY,
            breaks: EMPTY,
            function: None,
            user_data: ptr::null_mut(),
            matrix: CoppMatrixViewF64::empty(),
        }
    }

    fn message() -> String {
        current_last_error_message_lossy().unwrap_or_default()
    }

    // The handles of the path `q = s` of a robot with one joint, at the
    // stations `0.125 * i`, with `|dq| <= 2`, `|ddq| <= 1`, and `|dddq| <= 2`.
    struct Rows {
        robot: *mut CoppRobot,
        limits: *mut CoppLimitSet,
        instance: *mut CoppPathInstance,
        constraints: *mut CoppConstraints,
    }

    impl Rows {
        fn new(count: u32) -> Self {
            let s: Vec<f64> = (0..count).map(|i| 0.125 * f64::from(i)).collect();
            let ones = vec![1.0; s.len()];
            let zeros = vec![0.0; s.len()];
            let mut robot = ptr::null_mut();
            let status = unsafe {
                copp_robot_create(
                    1,
                    Some(copp_point_mass_dynamics),
                    ptr::null_mut(),
                    &mut robot,
                )
            };
            assert_eq!(status, CoppStatus::Ok);
            let mut config = MaybeUninit::<CoppSpace>::uninit();
            let status = unsafe { copp_robot_config(robot, config.as_mut_ptr()) };
            assert_eq!(status, CoppStatus::Ok);
            let config = unsafe { config.assume_init() };
            let mut instance = ptr::null_mut();
            let status = unsafe {
                copp_robot_track_derivatives(
                    robot,
                    config,
                    row(&s),
                    row(&ones),
                    row(&zeros),
                    row(&zeros),
                    slice(&s),
                    &mut instance,
                )
            };
            assert_eq!(status, CoppStatus::Ok, "{}", message());
            let mut limits = ptr::null_mut();
            let status = unsafe { copp_limit_set_create(robot, &mut limits) };
            assert_eq!(status, CoppStatus::Ok);
            let signed = |max: f64| CoppSignedBound {
                max: constant(max),
                min: constant(-max),
            };
            let kinematic = CoppKinematicLimits {
                component_velocity: signed(2.0),
                component_acceleration: signed(1.0),
                component_jerk: signed(2.0),
            };
            let status = unsafe { copp_limit_set_add_kinematic(limits, config, &kinematic) };
            assert_eq!(status, CoppStatus::Ok, "{}", message());
            let mut constraints = ptr::null_mut();
            let status = unsafe {
                copp_path_instance_generate_constraints(instance, limits, &mut constraints)
            };
            assert_eq!(status, CoppStatus::Ok, "{}", message());
            Self {
                robot,
                limits,
                instance,
                constraints,
            }
        }

        // Solver settings over the stations `first..=last`, at rest at both
        // ends, with the default objectives.
        fn settings(&self, first: usize, last: usize) -> CoppScpSolverSettings {
            CoppScpSolverSettings {
                instance: self.instance,
                constraints: self.constraints,
                idx_s_start: first,
                idx_s_final: last,
                a_ref: EMPTY,
                a_start: 0.0,
                a_final: 0.0,
                b_start: 0.0,
                b_final: 0.0,
                num_stationary_max_start: 1,
                num_stationary_max_end: 1,
                a_linearization_floor: 1e-10,
                objectives: ptr::null(),
                num_objectives: 0,
                has_path_regularity_tol: 0,
                path_regularity_tol: 0.0,
            }
        }

        // The Rust solver over the stations `first..=last`, at rest at both
        // ends, with the default objectives.
        fn rust(&self, first: usize, last: usize, run: impl FnOnce(ScpSolver<'_>)) {
            let rows = unsafe { ProblemRows::borrow(self.instance, self.constraints) }.unwrap();
            run(ScpSolverBuilder::new(rows.input(), (first, last), REST)
                .build()
                .unwrap());
        }
    }

    impl Drop for Rows {
        fn drop(&mut self) {
            unsafe {
                copp_constraints_free(self.constraints);
                copp_path_instance_free(self.instance);
                copp_limit_set_free(self.limits);
                copp_robot_free(self.robot);
            }
        }
    }

    // The options that a C function fills with their defaults.
    fn defaults<T>(fill: unsafe extern "C" fn(*mut T) -> CoppStatus) -> T {
        let mut options = MaybeUninit::uninit();
        assert_eq!(unsafe { fill(options.as_mut_ptr()) }, CoppStatus::Ok);
        unsafe { options.assume_init() }
    }

    fn time(weight: f64) -> CoppObjective {
        CoppObjective {
            kind: CoppObjectiveKind::Time,
            weight,
            alpha: EMPTY,
            beta: EMPTY,
            normalize: EMPTY,
        }
    }

    fn create(settings: CoppScpSolverSettings) -> *mut CoppScpSolver {
        let mut solver = ptr::null_mut();
        let status = unsafe { copp_scp_solver_create(settings, &mut solver) };
        assert_eq!(status, CoppStatus::Ok, "{}", message());
        assert!(!solver.is_null());
        solver
    }

    // The values of a vector that COPP returned; the vector is released.
    fn taken(vec: CoppVecF64) -> Vec<f64> {
        let values = if vec.len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(vec.data, vec.len) }.to_vec()
        };
        vec.free();
        values
    }

    // A result as the C solver writes it.
    type Parts = (Topp3Profile, usize, CoppScpStopReason);

    fn parts(result: &ScpResult) -> Parts {
        (
            result.profile.clone(),
            result.iterations,
            result.stop_reason.into(),
        )
    }

    // The profile that a call wrote, or the status of a failed call, whose
    // output must stay empty.
    fn profile_outcome(
        status: CoppStatus,
        profile: CoppProfile3rd,
    ) -> Result<Topp3Profile, CoppStatus> {
        let num_stationary = (profile.num_stationary_start, profile.num_stationary_end);
        let CoppProfile3rd { a, b, .. } = profile;
        if status != CoppStatus::Ok {
            assert!(a.data.is_null() && a.len == 0 && b.data.is_null() && b.len == 0);
            assert_eq!(num_stationary, (0, 0));
            return Err(status);
        }
        Ok(Topp3Profile::new(taken(a), taken(b), num_stationary))
    }

    // The result that a call wrote, or the status of a failed call, whose
    // output must stay empty.
    fn outcome(status: CoppStatus, result: CoppScpResult) -> Result<Parts, CoppStatus> {
        let CoppScpResult {
            profile,
            iterations,
            stop_reason,
        } = result;
        let profile = profile_outcome(status, profile);
        if profile.is_err() {
            assert_eq!(
                (iterations, stop_reason),
                (0, CoppScpStopReason::IterationLimit)
            );
        }
        Ok((profile?, iterations, stop_reason))
    }

    // A result that a call must clear before it writes its own.
    fn stale() -> CoppScpResult {
        CoppScpResult {
            iterations: 7,
            stop_reason: CoppScpStopReason::ObjectiveTolerance,
            ..CoppScpResult::empty()
        }
    }

    // Run a solve that writes a result.
    fn run(solve: impl FnOnce(*mut CoppScpResult) -> CoppStatus) -> Result<Parts, CoppStatus> {
        let mut result = stale();
        let status = solve(&mut result);
        outcome(status, result)
    }

    fn reference(solver: *const CoppScpSolver) -> Option<Vec<f64>> {
        let mut present = true;
        let mut values = CoppVecF64::empty();
        let status = unsafe { copp_scp_solver_a_ref(solver, &mut present, &mut values) };
        assert_eq!(status, CoppStatus::Ok);
        if present {
            Some(taken(values))
        } else {
            assert_eq!(values.len, 0);
            None
        }
    }

    fn last_result(solver: *const CoppScpSolver) -> Option<Parts> {
        let mut present = true;
        let mut result = stale();
        let status = unsafe { copp_scp_solver_result(solver, &mut present, &mut result) };
        assert_eq!(status, CoppStatus::Ok);
        let result = outcome(status, result).unwrap();
        if present {
            Some(result)
        } else {
            let empty = (Topp3Profile::new(Vec::new(), Vec::new(), (0, 0)), 0);
            assert_eq!((result.0, result.1), empty);
            None
        }
    }

    fn last_profile(solver: *const CoppScpSolver) -> Option<Topp3Profile> {
        let mut present = true;
        let mut profile = CoppProfile3rd::empty();
        let status = unsafe { copp_scp_solver_profile(solver, &mut present, &mut profile) };
        let profile = profile_outcome(status, profile).unwrap();
        if present {
            Some(profile)
        } else {
            assert_eq!(profile, Topp3Profile::new(Vec::new(), Vec::new(), (0, 0)));
            None
        }
    }

    fn topp3_lp(solver: *mut CoppScpSolver, rows: &Rows, update: bool) -> Result<Parts, CoppStatus> {
        run(|out| unsafe {
            copp_scp_solver_topp3_lp(
                solver,
                rows.instance,
                rows.constraints,
                defaults(copp_clarabel_default_options),
                defaults(copp_scp_default_options),
                u8::from(update),
                out,
            )
        })
    }

    fn topp3_socp(
        solver: *mut CoppScpSolver,
        rows: &Rows,
        update: bool,
    ) -> Result<Parts, CoppStatus> {
        run(|out| unsafe {
            copp_scp_solver_topp3_socp(
                solver,
                rows.instance,
                rows.constraints,
                defaults(copp_clarabel_default_options),
                defaults(copp_scp_default_options),
                u8::from(update),
                out,
            )
        })
    }

    fn copp3_socp(
        solver: *mut CoppScpSolver,
        rows: &Rows,
        objectives: Option<&[CoppObjective]>,
        update: bool,
    ) -> Result<Parts, CoppStatus> {
        let (objectives, num_objectives) = objectives.map_or((ptr::null(), 0), |objectives| {
            (objectives.as_ptr(), objectives.len())
        });
        run(|out| unsafe {
            copp_scp_solver_copp3_socp(
                solver,
                rows.instance,
                rows.constraints,
                objectives,
                num_objectives,
                defaults(copp_clarabel_default_options),
                defaults(copp_scp_default_options),
                u8::from(update),
                out,
            )
        })
    }

    #[test]
    fn solves_as_the_rust_solver_does() {
        let rows = Rows::new(21);
        let clarabel = defaults(copp_clarabel_default_options);
        let scp = CoppScpOptions {
            max_iterations: 2,
            ..defaults(copp_scp_default_options)
        };
        let mut expected = Vec::new();
        let mut seed = Vec::new();
        rows.rust(2, 18, |mut rust| {
            let clarabel = clarabel.build().unwrap();
            let scp = scp.build().unwrap();
            expected.push(parts(rust.topp3_lp(&clarabel, &scp, false).unwrap()));
            seed = rust.a_ref().to_vec();
            expected.push(parts(rust.topp3_socp(&clarabel, &scp, false).unwrap()));
            expected.push(parts(
                rust.copp3_socp(&clarabel, &scp, true, None).unwrap(),
            ));
        });

        let solver = create(rows.settings(2, 18));
        assert_eq!(reference(solver), None);
        assert_eq!(last_result(solver), None);
        assert_eq!(last_profile(solver), None);
        let lp = run(|out| unsafe {
            copp_scp_solver_topp3_lp(
                solver,
                rows.instance,
                rows.constraints,
                clarabel,
                scp,
                0,
                out,
            )
        });
        assert_eq!(lp.as_ref(), Ok(&expected[0]), "{}", message());
        assert_eq!(reference(solver), Some(seed.clone()));
        let socp = run(|out| unsafe {
            copp_scp_solver_topp3_socp(
                solver,
                rows.instance,
                rows.constraints,
                clarabel,
                scp,
                0,
                out,
            )
        });
        assert_eq!(socp.as_ref(), Ok(&expected[1]));
        assert_eq!(reference(solver), Some(seed));
        let copp = run(|out| unsafe {
            copp_scp_solver_copp3_socp(
                solver,
                rows.instance,
                rows.constraints,
                ptr::null(),
                0,
                clarabel,
                scp,
                1,
                out,
            )
        });
        assert_eq!(copp.as_ref(), Ok(&expected[2]));
        assert_eq!(reference(solver), Some(expected[2].0.a.clone()));
        assert_eq!(last_result(solver).as_ref(), Some(&expected[2]));
        assert_eq!(last_profile(solver).as_ref(), Some(&expected[2].0));
        unsafe { copp_scp_solver_free(solver) };
    }

    #[test]
    fn a_failed_solve_keeps_the_seed_and_the_last_result() {
        let rows = Rows::new(17);
        let solver = create(rows.settings(0, 16));
        let none: [CoppObjective; 1] = [time(1.0)];
        // Objectives given but empty are rejected after the seed.
        assert_eq!(
            copp3_socp(solver, &rows, Some(&none[..0]), true),
            Err(CoppStatus::SolverInvalidInput)
        );
        assert!(message().contains("objective"), "{}", message());
        let seed = reference(solver).expect("the seed stays");
        assert_eq!(seed.len(), 17);
        assert_eq!(last_result(solver), None);
        let solved = topp3_lp(solver, &rows, false).unwrap();
        assert_eq!(
            copp3_socp(solver, &rows, Some(&none[..0]), true),
            Err(CoppStatus::SolverInvalidInput)
        );
        assert_eq!(last_result(solver), Some(solved.clone()));
        assert_eq!(last_profile(solver), Some(solved.0));
        assert_eq!(reference(solver), Some(seed));
        unsafe { copp_scp_solver_free(solver) };
    }

    #[test]
    fn a_given_reference_stays_unless_updated() {
        let rows = Rows::new(17);
        let mut given = [0.5; 17];
        given[0] = 0.0;
        given[16] = 0.0;
        let kept = given.to_vec();
        let solver = create(CoppScpSolverSettings {
            a_ref: slice(&given),
            a_linearization_floor: 1e-9,
            ..rows.settings(0, 16)
        });
        // The solver keeps a copy of the reference.
        given.fill(0.25);
        assert_eq!(reference(solver), Some(kept.clone()));
        let first = topp3_socp(solver, &rows, false).unwrap();
        assert_eq!(reference(solver), Some(kept));
        let second = topp3_socp(solver, &rows, true).unwrap();
        assert_eq!(second, first);
        assert_eq!(reference(solver), Some(second.0.a));
        unsafe { copp_scp_solver_free(solver) };
    }

    #[test]
    fn clones_are_independent_and_objectives_apply_per_solve() {
        let rows = Rows::new(17);
        let solver = create(rows.settings(0, 16));
        let time_optimal = copp3_socp(solver, &rows, None, true).unwrap();
        let mut copy = ptr::null_mut();
        assert_eq!(
            unsafe { copp_scp_solver_clone(solver, &mut copy) },
            CoppStatus::Ok
        );
        assert_eq!(reference(copy), reference(solver));
        assert_eq!(last_result(copy).as_ref(), Some(&time_optimal));
        // A feasibility solve of the copy that updates its reference.
        let feasibility = [time(0.0)];
        let other = copp3_socp(copy, &rows, Some(&feasibility), true).unwrap();
        assert_ne!(other.0, time_optimal.0);
        assert_eq!(reference(copy), Some(other.0.a.clone()));
        assert_eq!(last_result(copy).as_ref(), Some(&other));
        assert_eq!(reference(solver), Some(time_optimal.0.a.clone()));
        assert_eq!(last_result(solver).as_ref(), Some(&time_optimal));
        // The objectives of the solver apply again without objectives.
        let again = copp3_socp(copy, &rows, Some(&[time(1.0)]), false).unwrap();
        assert_eq!(copp3_socp(copy, &rows, None, false), Ok(again));
        unsafe {
            copp_scp_solver_free(copy);
            copp_scp_solver_free(solver);
        }
    }

    #[test]
    fn create_checks_the_settings() {
        let rows = Rows::new(12);
        let short = [0.5; 9];
        let objectives = [time(1.0)];
        let base = rows.settings(0, 9);
        let cases = [
            (
                CoppScpSolverSettings {
                    instance: ptr::null(),
                    has_path_regularity_tol: 1,
                    path_regularity_tol: -1.0,
                    ..base
                },
                CoppStatus::SolverInvalidInput,
            ),
            (rows.settings(4, 3), CoppStatus::SolverInvalidInput),
            (rows.settings(4, 4), CoppStatus::SolverInvalidInput),
            (rows.settings(0, usize::MAX), CoppStatus::SolverInvalidInput),
            (
                CoppScpSolverSettings {
                    a_ref: slice(&short),
                    ..base
                },
                CoppStatus::SolverInvalidInput,
            ),
            (
                CoppScpSolverSettings {
                    a_linearization_floor: 0.0,
                    ..base
                },
                CoppStatus::SolverInvalidInput,
            ),
            (
                CoppScpSolverSettings {
                    objectives: objectives.as_ptr(),
                    num_objectives: 0,
                    ..base
                },
                CoppStatus::SolverInvalidInput,
            ),
            (
                CoppScpSolverSettings {
                    objectives: ptr::null(),
                    num_objectives: 1,
                    ..base
                },
                CoppStatus::NullPointer,
            ),
            (
                CoppScpSolverSettings {
                    constraints: ptr::null(),
                    ..base
                },
                CoppStatus::NullPointer,
            ),
        ];
        for (settings, status) in cases {
            let mut solver = ptr::NonNull::dangling().as_ptr();
            let got = unsafe { copp_scp_solver_create(settings, &mut solver) };
            assert_eq!(got, status, "{}", message());
            assert!(solver.is_null());
        }
        let mut solver = ptr::NonNull::dangling().as_ptr();
        assert_ne!(
            unsafe { copp_scp_solver_create(rows.settings(8, 12), &mut solver) },
            CoppStatus::Ok
        );
        assert!(solver.is_null());
        assert_eq!(
            unsafe { copp_scp_solver_create(base, ptr::null_mut()) },
            CoppStatus::NullPointer
        );
    }

    #[test]
    fn null_handles_and_outputs_are_rejected() {
        let rows = Rows::new(12);
        let solver = create(rows.settings(0, 9));
        let mut present = true;
        let mut values = CoppVecF64::empty();
        let status = unsafe { copp_scp_solver_a_ref(ptr::null(), &mut present, &mut values) };
        assert_eq!(status, CoppStatus::NullPointer);
        assert!(!present);
        let mut present = true;
        let mut profile = CoppProfile3rd::empty();
        let status = unsafe { copp_scp_solver_profile(ptr::null(), &mut present, &mut profile) };
        assert_eq!(status, CoppStatus::NullPointer);
        assert!(!present);
        let mut present = true;
        let mut result = stale();
        let status = unsafe { copp_scp_solver_result(ptr::null(), &mut present, &mut result) };
        assert_eq!(outcome(status, result), Err(CoppStatus::NullPointer));
        assert!(!present);
        let status = unsafe { copp_scp_solver_result(solver, &mut present, ptr::null_mut()) };
        assert_eq!(status, CoppStatus::NullPointer);
        let status =
            unsafe { copp_scp_solver_a_ref(solver, ptr::null_mut(), &mut CoppVecF64::empty()) };
        assert_eq!(status, CoppStatus::NullPointer);
        assert_eq!(
            topp3_lp(ptr::null_mut(), &rows, false),
            Err(CoppStatus::NullPointer)
        );
        assert_eq!(
            topp3_socp(ptr::null_mut(), &rows, false),
            Err(CoppStatus::NullPointer)
        );
        let status = unsafe {
            copp_scp_solver_topp3_lp(
                solver,
                rows.instance,
                rows.constraints,
                defaults(copp_clarabel_default_options),
                defaults(copp_scp_default_options),
                0,
                ptr::null_mut(),
            )
        };
        assert_eq!(status, CoppStatus::NullPointer);
        let options_scp = CoppScpOptions {
            max_iterations: 0,
            ..defaults(copp_scp_default_options)
        };
        let failed = run(|out| unsafe {
            copp_scp_solver_topp3_socp(
                solver,
                rows.instance,
                rows.constraints,
                defaults(copp_clarabel_default_options),
                options_scp,
                0,
                out,
            )
        });
        assert!(failed.is_err());
        assert_eq!(reference(solver), None);
        let mut copy = ptr::NonNull::dangling().as_ptr();
        let status = unsafe { copp_scp_solver_clone(ptr::null(), &mut copy) };
        assert_eq!(status, CoppStatus::NullPointer);
        assert!(copy.is_null());
        unsafe {
            copp_scp_solver_free(ptr::null_mut());
            copp_scp_solver_free(solver);
        }
    }

}
