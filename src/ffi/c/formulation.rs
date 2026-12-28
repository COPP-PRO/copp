//! C ABI problem and objective descriptors shared by solver entry points.

use crate::constraints::Constraints;
use crate::copp::{CoppObjective as RustCoppObjective, ProblemInput, TorqueCoefficients};
use crate::ffi::c::core::borrow::FfiRef;
use crate::ffi::c::core::status::{panic_to_status, set_last_error_message};
use crate::ffi::c::{
    CoppConstraints, CoppPathInstance, CoppSliceF64, CoppStatus, CoppTorqueCoefficients, CoppVecF64,
};
use crate::robot::PathInstance;
use crate::solver::copp2_socp::Copp2ProblemBuilder as RustCopp2ProblemBuilder;
use crate::solver::copp3_socp::{
    Copp3Problem as RustCopp3Problem, Copp3ProblemBuilder as RustCopp3ProblemBuilder,
};
use crate::solver::topp2_ra::Topp2ProblemBuilder as RustTopp2ProblemBuilder;
use crate::solver::topp3_socp::{
    LinearizationModeTopp3, ScpOptions, ScpOptionsBuilder, ScpResult, ScpStopReason,
    Topp3Problem as RustTopp3Problem, Topp3ProblemBuilder as RustTopp3ProblemBuilder,
};
use crate::ffi::c::core::types::{checked_out_ptr, checked_slice};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// COPP objective descriptor kind shared by second- and third-order solvers.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoppObjectiveKind(pub i32);

#[allow(non_upper_case_globals)]
impl CoppObjectiveKind {
    /// Time objective: `weight * integral dt`.
    pub const Time: Self = Self(0);
    /// Linear objective over solver-specific profile variables.
    ///
    /// For COPP2, `alpha` is node-based over `a` and `beta` is interval-based
    /// over second-order `b`.
    /// For COPP3, both `alpha` and `beta` are node-based over third-order
    /// `a` and `b`.
    pub const Linear: Self = Self(1);
    /// Thermal-energy objective.
    pub const ThermalEnergy: Self = Self(2);
    /// Total-variation torque objective.
    pub const TotalVariationTorque: Self = Self(3);
}

/// Borrowed objective descriptor for COPP solvers.
///
/// For `Time`, only `weight` is used.
/// For `Linear`, `alpha` and `beta` are interpreted by each solver family:
/// COPP2 uses node-based `alpha` and interval-based `beta`, while COPP3 uses
/// node-based `alpha` and node-based `beta`.
/// For `ThermalEnergy` and `TotalVariationTorque`, `normalize` must have
/// length equal to the robot dimension. Torque objectives need the path
/// instance of the problem or torque coefficients given with the problem.
/// With the path instance alone, the torques come from the inverse dynamics of
/// its robot, which must have them: `copp_point_mass_dynamics` gives
/// `tau = ddq`.
///
/// # Example
/// The example below combines a time objective with a thermal-energy
/// objective for a three-axis robot.
///
/// ```c
/// struct CoppSliceF64 empty = {NULL, 0};
/// double normalize[] = {1.0, 1.0, 1.0};
/// struct CoppObjective objectives[2] = {
///     {COPP_OBJECTIVE_KIND_TIME, 1.0, empty, empty, empty},
///     {
///         COPP_OBJECTIVE_KIND_THERMAL_ENERGY,
///         0.1,
///         empty,
///         empty,
///         (struct CoppSliceF64){normalize, 3},
///     },
/// };
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoppObjective {
    /// Objective kind.
    pub kind: CoppObjectiveKind,
    /// Objective weight.
    pub weight: f64,
    /// Linear objective coefficient for variable `a`.
    pub alpha: CoppSliceF64,
    /// Linear objective coefficient for variable `b`.
    pub beta: CoppSliceF64,
    /// Torque objective normalization vector.
    pub normalize: CoppSliceF64,
}

impl CoppObjective {
    pub(crate) unsafe fn as_rust_objective<'a>(
        &self,
        allow_total_variation_torque: bool,
    ) -> Result<RustCoppObjective<'a>, CoppStatus> {
        match self.kind {
            CoppObjectiveKind::Time => Ok(RustCoppObjective::Time(self.weight)),
            CoppObjectiveKind::Linear => {
                // SAFETY: The C ABI contract requires non-empty slices to
                // point to valid contiguous `double` arrays for this call.
                let alpha = unsafe { self.alpha.as_slice()? };
                // SAFETY: Same input-slice contract as above.
                let beta = unsafe { self.beta.as_slice()? };
                Ok(RustCoppObjective::Linear(self.weight, alpha, beta))
            }
            CoppObjectiveKind::ThermalEnergy => {
                // SAFETY: The C ABI contract requires non-empty slices to
                // point to valid contiguous `double` arrays for this call.
                let normalize = unsafe { self.normalize.as_slice()? };
                Ok(RustCoppObjective::ThermalEnergy(self.weight, normalize))
            }
            CoppObjectiveKind::TotalVariationTorque => {
                if !allow_total_variation_torque {
                    set_last_error_message(
                        CoppStatus::InvalidArgument,
                        "TotalVariationTorque objective is not supported by this solver",
                    );
                    return Err(CoppStatus::InvalidArgument);
                }
                // SAFETY: The C ABI contract requires non-empty slices to
                // point to valid contiguous `double` arrays for this call.
                let normalize = unsafe { self.normalize.as_slice()? };
                Ok(RustCoppObjective::TotalVariationTorque(
                    self.weight,
                    normalize,
                ))
            }
            other => {
                set_last_error_message(
                    CoppStatus::InvalidArgument,
                    format!(
                        "objective kind = {} is not a valid CoppObjectiveKind value",
                        other.0
                    ),
                );
                Err(CoppStatus::InvalidArgument)
            }
        }
    }
}

/// Borrowed value descriptor for a COPP2 problem solved from C.
///
/// This is not an owning handle. The handles, `objectives`, and their slices
/// are borrowed only during the solver call, and the solver does not store
/// those pointers after the call returns.
///
/// `constraints` holds the constraint rows and is required. `instance` is the
/// path instance behind the rows and may be null. An instance must cover the
/// stations of the problem, with equal station indices at equal path
/// parameters.
///
/// | `instance` | Path regularity check | Torque coefficients of torque objectives |
/// |---|---|---|
/// | live handle | yes | `torque_coefficients` when set, otherwise from the robot dynamics |
/// | null | no | `torque_coefficients`, which is then required |
///
/// # Example
/// The example below describes a COPP2 problem over the full station grid of a
/// path instance and borrows an objective array for one solver call.
///
/// ```c
/// struct Copp2Problem problem = {
///     instance,
///     constraints,
///     0,
///     n - 1,
///     0.0,
///     0.0,
///     objectives,
///     2,
/// };
/// ```
///
/// `torque_coefficients` and the path regularity fields come last, so a
/// positional initializer that omits them, such as the one above, leaves the
/// coefficients null and keeps the tolerance of the path instance.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Copp2Problem {
    /// Path instance behind the constraint rows, or null.
    pub instance: *const CoppPathInstance,
    /// Constraint rows the problem reads.
    pub constraints: *const CoppConstraints,
    /// Closed start station index.
    pub idx_s_start: usize,
    /// Closed final station index.
    pub idx_s_final: usize,
    /// Boundary value `a(idx_s_start) = (ds/dt)^2`.
    pub a_start: f64,
    /// Boundary value `a(idx_s_final) = (ds/dt)^2`.
    pub a_final: f64,
    /// Objective descriptor array.
    pub objectives: *const CoppObjective,
    /// Number of objective descriptors.
    pub num_objectives: usize,
    /// Torque coefficients for torque objectives, or null.
    ///
    /// When set, torque objectives use these coefficients instead of the robot
    /// dynamics. They must cover the stations of the problem. Create them with
    /// `copp_path_instance_torque_coefficients` or
    /// `copp_torque_coefficients_create`.
    pub torque_coefficients: *const CoppTorqueCoefficients,
    /// Whether `path_regularity_tol` replaces the tolerance of the path
    /// instance (`0` = false, non-zero = true). Zero, as zero-initialization
    /// gives, keeps the tolerance of the instance.
    pub has_path_regularity_tol: u8,
    /// Tolerance of the path regularity check, read only when
    /// `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
    /// the check. Without a path instance there is no check; with one, a
    /// negative or `NaN` value gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
    pub path_regularity_tol: f64,
}

impl Copp2Problem {
    /// A COPP2 problem builder over the borrowed handles of this descriptor,
    /// with the torque coefficients when the descriptor names some.
    pub(crate) fn builder<'a>(
        &self,
        rows: &'a ProblemRows<'_>,
        torque: Option<&'a TorqueCoefficients>,
        objectives: &'a [RustCoppObjective<'a>],
    ) -> RustCopp2ProblemBuilder<'a> {
        let builder = RustCopp2ProblemBuilder::new(
            rows.input(),
            (self.idx_s_start, self.idx_s_final),
            (self.a_start, self.a_final),
            objectives,
        );
        let builder = match torque {
            Some(torque) => builder.with_torque_coefficients(torque),
            None => builder,
        };
        match problem_path_regularity_tol(self.has_path_regularity_tol, self.path_regularity_tol) {
            Some(tol) => builder.with_path_regularity_tol(tol),
            None => builder,
        }
    }
}

/// Borrowed value descriptor for a TOPP2 problem solved from C.
///
/// This is not an owning handle. The handles are borrowed only during TOPP2
/// solver calls such as `topp2_ra` and `copp_reach_set2_*`, and no pointer is
/// stored after the call returns.
///
/// `constraints` holds the constraint rows and is required. `instance` is the
/// path instance behind the rows and may be null: with it, the solver checks
/// the path regularity on the stations of the problem. The instance must cover
/// those stations, with equal station indices at equal path parameters.
///
/// # Example
/// The example below describes a TOPP2 problem over the full station grid of a
/// path instance, at rest at both ends.
///
/// ```c
/// struct Topp2Problem problem = {instance, constraints, 0, n - 1, 0.0, 0.0};
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Topp2Problem {
    /// Path instance behind the constraint rows, or null.
    pub instance: *const CoppPathInstance,
    /// Constraint rows the problem reads.
    pub constraints: *const CoppConstraints,
    /// Closed start station index.
    pub idx_s_start: usize,
    /// Closed final station index.
    pub idx_s_final: usize,
    /// Boundary value `a(idx_s_start) = (ds/dt)^2`.
    pub a_start: f64,
    /// Boundary value `a(idx_s_final) = (ds/dt)^2`.
    pub a_final: f64,
    /// Whether `path_regularity_tol` replaces the tolerance of the path
    /// instance (`0` = false, non-zero = true). Zero, as zero-initialization
    /// gives, keeps the tolerance of the instance.
    pub has_path_regularity_tol: u8,
    /// Tolerance of the path regularity check, read only when
    /// `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
    /// the check. Without a path instance there is no check; with one, a
    /// negative or `NaN` value gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
    pub path_regularity_tol: f64,
}

impl Topp2Problem {
    /// A TOPP2 problem builder over the borrowed handles of this descriptor,
    /// with the tolerance of the path regularity check when the descriptor sets
    /// one.
    pub(crate) fn builder<'a>(&self, rows: &'a ProblemRows<'_>) -> RustTopp2ProblemBuilder<'a> {
        let builder = RustTopp2ProblemBuilder::new(
            rows.input(),
            (self.idx_s_start, self.idx_s_final),
            (self.a_start, self.a_final),
        );
        match problem_path_regularity_tol(self.has_path_regularity_tol, self.path_regularity_tol) {
            Some(tol) => builder.with_path_regularity_tol(tol),
            None => builder,
        }
    }
}

/// Owned third-order profile returned by TOPP3/COPP3 C ABI solvers.
///
/// `a[k]` stores `dot{s}_k^2`, `b[k]` stores `ddot{s}_k`, and
/// `num_stationary_*` stores the effective stationary head/tail interval
/// counts returned by the solver. Both vectors are library-owned and must be
/// released together with `copp_profile_3rd_free`.
///
/// # Example
/// The example below receives a third-order solver profile, reads the first
/// station, and releases the owned buffers.
///
/// ```c
/// struct CoppProfile3rd profile = {{0}, {0}, 0, 0};
/// check(topp3_socp(problem, options, &profile));
///
/// double a0 = profile.a.data[0];
/// double b0 = profile.b.data[0];
/// copp_profile_3rd_free(profile);
/// ```
#[repr(C)]
#[derive(Debug)]
pub struct CoppProfile3rd {
    /// Node-based profile `a[k] = dot{s}_k^2`.
    pub a: CoppVecF64,
    /// Node-based profile `b[k] = ddot{s}_k`.
    pub b: CoppVecF64,
    /// Effective stationary interval count at the start.
    pub num_stationary_start: usize,
    /// Effective stationary interval count at the end.
    pub num_stationary_end: usize,
}

impl CoppProfile3rd {
    pub(crate) const fn empty() -> Self {
        Self {
            a: CoppVecF64::empty(),
            b: CoppVecF64::empty(),
            num_stationary_start: 0,
            num_stationary_end: 0,
        }
    }

    pub(crate) fn from_parts(a: Vec<f64>, b: Vec<f64>, num_stationary: (usize, usize)) -> Self {
        Self {
            a: CoppVecF64::from_vec(a),
            b: CoppVecF64::from_vec(b),
            num_stationary_start: num_stationary.0,
            num_stationary_end: num_stationary.1,
        }
    }

    pub(crate) fn free(self) {
        self.a.free();
        self.b.free();
    }
}

/// Release a third-order profile returned by COPP.
///
/// # Safety
/// `profile` must either be zero-initialized or have been returned by a
/// successful third-order C ABI solver call. Passing arbitrary pointers or
/// modified capacity fields is invalid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_profile_3rd_free(profile: CoppProfile3rd) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        profile.free();
    }));
}

/// Borrowed value descriptor for a TOPP3 problem solved from C.
///
/// This is not an owning handle. The handles and every slice are borrowed only
/// during the solver call. Each solver call builds and linearizes its own
/// internal TOPP3 problem and only reads the rows.
///
/// `constraints` holds the constraint rows and is required. `instance` is the
/// path instance behind the rows and may be null: with it, the solver checks
/// the path regularity on the stations of the problem. The instance must cover
/// those stations, with equal station indices at equal path parameters.
///
/// # Example
/// The example below builds a TOPP3 descriptor on a path instance, using a seed
/// `a` profile for third-order constraint linearization.
///
/// ```c
/// struct Topp3Problem problem = {
///     instance,
///     constraints,
///     0,
///     (struct CoppSliceF64){a_seed.data, a_seed.len},
///     0.0,
///     0.0,
///     0.0,
///     0.0,
///     1,
///     1,
///     1e-10,
/// };
/// ```
///
/// `b_linearization`, `amax_substitute`, and the path regularity fields come
/// last, so a positional initializer that omits them, such as the one above,
/// leaves them empty or zero: it selects direct linearization and keeps the
/// first-order bounds of the rows and the tolerance of the path instance.
/// The example below refines around a previously solved third-order `profile`
/// with adaptive linearization.
///
/// ```c
/// struct Topp3Problem refined = problem;
/// refined.a_linearization = (struct CoppSliceF64){profile.a.data, profile.a.len};
/// refined.b_linearization = (struct CoppSliceF64){profile.b.data, profile.b.len};
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Topp3Problem {
    /// Path instance behind the constraint rows, or null.
    pub instance: *const CoppPathInstance,
    /// Constraint rows the problem reads.
    pub constraints: *const CoppConstraints,
    /// Start station index. The final index is derived from
    /// `a_linearization.len - 1`.
    pub idx_s_start: usize,
    /// Reference profile `a[k]` used to linearize third-order constraints.
    pub a_linearization: CoppSliceF64,
    /// Boundary value `a(idx_s_start) = dot{s}^2`.
    pub a_start: f64,
    /// Boundary value `a(idx_s_final) = dot{s}^2`.
    pub a_final: f64,
    /// Boundary value `b(idx_s_start) = ddot{s}`.
    pub b_start: f64,
    /// Boundary value `b(idx_s_final) = ddot{s}`.
    pub b_final: f64,
    /// User-input stationary upper bound at the start.
    pub num_stationary_max_start: usize,
    /// User-input stationary upper bound at the end.
    pub num_stationary_max_end: usize,
    /// Positive lower bound on the squared speed used as a linearization point.
    pub a_linearization_floor: f64,
    /// Optional path acceleration `b[k]` paired with `a_linearization`.
    ///
    /// Leave empty (`data = NULL`, `len = 0`, as zero-initialization does) to
    /// linearize every third-order row at station `k` at the same point
    /// `max(a_linearization[k], a_linearization_floor)`.
    /// When non-empty, each row is instead anchored where that row is nearly
    /// active at the feasible state `(a_linearization, b_linearization)`, so a
    /// slack row is anchored high and a tight one stays near the state. It must
    /// then have the same length as `a_linearization`, otherwise the solver
    /// returns `COPP_STATUS_SOLVER_INVALID_INPUT` when it builds the problem,
    /// and the two must be the `a` and `b` of one previously solved
    /// third-order profile; the `b` of a TOPP2 profile is discretized
    /// differently and must not be used.
    ///
    /// Prefer adaptive mode when `a` varies widely, especially when it
    /// approaches zero (about `1e-10`). With finite, distinct upper and lower
    /// jerk limits on one axis, adding the two directly linearized rows
    /// cancels `b` and `c` and gives the additional bound
    /// `a[k] <= 3 * max(a_linearization[k], a_linearization_floor)`. On profiles that
    /// stay well away from zero the two modes agree closely, and leaving this
    /// field empty is cheaper.
    pub b_linearization: CoppSliceF64,
    /// Optional first-order upper bounds `a[k] <= amax_substitute[k]` that
    /// replace the bounds of the rows on the stations of the problem.
    ///
    /// Leave empty (`data = NULL`, `len = 0`) to keep the bounds of the rows.
    /// When non-empty, entry `k` bounds station `idx_s_start + k`, with one
    /// entry per station of the problem; a value must not be `NaN` or negative,
    /// otherwise the solver returns `COPP_STATUS_SOLVER_INVALID_INPUT` when it
    /// builds the problem. A common choice is a TOPP2-RA profile, which
    /// tightens the linearized third-order rows. The rows do not change, and
    /// `copp_constraints_exceed_topp3` keeps checking the bounds of the rows.
    pub amax_substitute: CoppSliceF64,
    /// Whether `path_regularity_tol` replaces the tolerance of the path
    /// instance (`0` = false, non-zero = true). Zero, as zero-initialization
    /// gives, keeps the tolerance of the instance.
    pub has_path_regularity_tol: u8,
    /// Tolerance of the path regularity check, read only when
    /// `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
    /// the check. Without a path instance there is no check; with one, a
    /// negative or `NaN` value gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
    pub path_regularity_tol: f64,
}

impl Topp3Problem {
    /// Convert this C descriptor into an internal TOPP3 problem and run `solve`
    /// while holding a shared borrow of the rows.
    ///
    /// # Safety
    /// `self.constraints` must be a live handle, `self.instance` a live handle
    /// or null, and the slices must be valid for reads during the call.
    pub(crate) unsafe fn with_rust_problem<R>(
        self,
        solve: impl for<'a> FnOnce(RustTopp3Problem<'a>) -> Result<R, CoppStatus>,
    ) -> Result<R, CoppStatus> {
        // SAFETY: The C ABI contract requires the rows handle to be live for
        // the duration of this call.
        let rows = unsafe { ProblemRows::borrow(self.instance, self.constraints)? };
        // SAFETY: The C ABI contract requires non-empty slices to point to
        // valid contiguous `double` arrays for the duration of this call.
        let a_linearization = unsafe { self.a_linearization.as_slice()? };
        // SAFETY: Same input-slice contract as above.
        let linearization_mode = unsafe { linearization_mode(self.b_linearization)? };
        // SAFETY: Same input-slice contract as above.
        let amax_substitute = unsafe { self.amax_substitute.as_slice()? };

        let mut builder = RustTopp3ProblemBuilder::new(
            rows.input(),
            self.idx_s_start,
            a_linearization,
            (self.a_start, self.a_final),
            (self.b_start, self.b_final),
        )
        .with_num_stationary_max_pair((self.num_stationary_max_start, self.num_stationary_max_end))
        .with_a_linearization_floor(self.a_linearization_floor)
        .with_linearization_mode(linearization_mode);
        if !amax_substitute.is_empty() {
            builder = builder.with_amax_substitute(amax_substitute);
        }
        if let Some(tol) =
            problem_path_regularity_tol(self.has_path_regularity_tol, self.path_regularity_tol)
        {
            builder = builder.with_path_regularity_tol(tol);
        }
        let problem = builder
            .build_with_linearization()
            .map_err(|error| CoppStatus::from(&error))?;

        solve(problem)
    }
}

/// Borrowed value descriptor for a COPP3 problem solved from C.
///
/// This extends [`Topp3Problem`] with borrowed objective descriptors. It is
/// not an owning handle; all pointers are used only during the solver call.
///
/// `constraints` holds the constraint rows and is required. `instance` is the
/// path instance behind the rows and may be null. An instance must cover the
/// stations of the problem, with equal station indices at equal path
/// parameters.
///
/// | `instance` | Path regularity check | Torque coefficients of torque objectives |
/// |---|---|---|
/// | live handle | yes | `torque_coefficients` when set, otherwise from the robot dynamics |
/// | null | no | `torque_coefficients`, which is then required |
///
/// # Example
/// The example below extends a TOPP3 descriptor with borrowed objective
/// descriptors for a COPP3 solver call.
///
/// ```c
/// struct Copp3Problem problem = {
///     instance,
///     constraints,
///     0,
///     (struct CoppSliceF64){a_seed.data, a_seed.len},
///     0.0,
///     0.0,
///     0.0,
///     0.0,
///     1,
///     1,
///     1e-10,
///     objectives,
///     num_objectives,
/// };
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Copp3Problem {
    /// Path instance behind the constraint rows, or null.
    pub instance: *const CoppPathInstance,
    /// Constraint rows the problem reads.
    pub constraints: *const CoppConstraints,
    /// Start station index. The final index is derived from
    /// `a_linearization.len - 1`.
    pub idx_s_start: usize,
    /// Reference profile `a[k]` used to linearize third-order constraints.
    pub a_linearization: CoppSliceF64,
    /// Boundary value `a(idx_s_start) = dot{s}^2`.
    pub a_start: f64,
    /// Boundary value `a(idx_s_final) = dot{s}^2`.
    pub a_final: f64,
    /// Boundary value `b(idx_s_start) = ddot{s}`.
    pub b_start: f64,
    /// Boundary value `b(idx_s_final) = ddot{s}`.
    pub b_final: f64,
    /// User-input stationary upper bound at the start.
    pub num_stationary_max_start: usize,
    /// User-input stationary upper bound at the end.
    pub num_stationary_max_end: usize,
    /// Positive lower bound on the squared speed used as a linearization point.
    pub a_linearization_floor: f64,
    /// Objective descriptor array.
    pub objectives: *const CoppObjective,
    /// Number of objective descriptors.
    pub num_objectives: usize,
    /// Optional path acceleration `b[k]` paired with `a_linearization`.
    ///
    /// Leave empty (`data = NULL`, `len = 0`, as zero-initialization does) to
    /// linearize every third-order row at station `k` at the same point
    /// `max(a_linearization[k], a_linearization_floor)`.
    /// When non-empty, each row is instead anchored where that row is nearly
    /// active at the feasible state `(a_linearization, b_linearization)`, so a
    /// slack row is anchored high and a tight one stays near the state. It must
    /// then have the same length as `a_linearization`, otherwise the solver
    /// returns `COPP_STATUS_SOLVER_INVALID_INPUT` when it builds the problem,
    /// and the two must be the `a` and `b` of one previously solved
    /// third-order profile; the `b` of a TOPP2 profile is discretized
    /// differently and must not be used.
    ///
    /// Prefer adaptive mode when `a` varies widely, especially when it
    /// approaches zero (about `1e-10`). With finite, distinct upper and lower
    /// jerk limits on one axis, adding the two directly linearized rows
    /// cancels `b` and `c` and gives the additional bound
    /// `a[k] <= 3 * max(a_linearization[k], a_linearization_floor)`. On profiles that
    /// stay well away from zero the two modes agree closely, and leaving this
    /// field empty is cheaper.
    pub b_linearization: CoppSliceF64,
    /// Optional first-order upper bounds `a[k] <= amax_substitute[k]` that
    /// replace the bounds of the rows on the stations of the problem.
    ///
    /// Leave empty (`data = NULL`, `len = 0`) to keep the bounds of the rows.
    /// When non-empty, entry `k` bounds station `idx_s_start + k`, with one
    /// entry per station of the problem; a value must not be `NaN` or negative,
    /// otherwise the solver returns `COPP_STATUS_SOLVER_INVALID_INPUT` when it
    /// builds the problem. A common choice is a TOPP2-RA profile, which
    /// tightens the linearized third-order rows. The rows do not change, and
    /// `copp_constraints_exceed_topp3` keeps checking the bounds of the rows.
    pub amax_substitute: CoppSliceF64,
    /// Torque coefficients for torque objectives, or null.
    ///
    /// When set, torque objectives use these coefficients instead of the robot
    /// dynamics. They must cover the stations of the problem. Create them with
    /// `copp_path_instance_torque_coefficients` or
    /// `copp_torque_coefficients_create`.
    pub torque_coefficients: *const CoppTorqueCoefficients,
    /// Whether `path_regularity_tol` replaces the tolerance of the path
    /// instance (`0` = false, non-zero = true). Zero, as zero-initialization
    /// gives, keeps the tolerance of the instance.
    pub has_path_regularity_tol: u8,
    /// Tolerance of the path regularity check, read only when
    /// `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
    /// the check. Without a path instance there is no check; with one, a
    /// negative or `NaN` value gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
    pub path_regularity_tol: f64,
}

impl Copp3Problem {
    /// Convert borrowed C objective descriptors to internal objective descriptors.
    ///
    /// # Safety
    /// `self.objectives` must be valid for `self.num_objectives` reads when
    /// `self.num_objectives` is non-zero. Any non-empty objective slices must
    /// be valid for reads during the call.
    pub(crate) unsafe fn rust_objectives<'a>(
        self,
        allow_total_variation_torque: bool,
    ) -> Result<Vec<RustCoppObjective<'a>>, CoppStatus> {
        // SAFETY: Objective descriptors are borrowed only during this call.
        let objectives = unsafe { objective_slice(self.objectives, self.num_objectives)? };
        // SAFETY: Objective descriptors and their borrowed slices are used
        // only during this call.
        unsafe { rust_objectives(objectives, allow_total_variation_torque) }
    }

    /// Build an internal COPP3 problem from the C rows and run `solve` immediately.
    ///
    /// The closure form avoids returning an internal problem that borrows the
    /// temporary converted objective vector.
    ///
    /// # Safety
    /// Same pointer and slice validity requirements as `Topp3Problem` plus
    /// the objective requirements documented by the objective conversion helper.
    pub(crate) unsafe fn with_rust_problem<R>(
        self,
        allow_total_variation_torque: bool,
        solve: impl for<'a> FnOnce(RustCopp3Problem<'a>) -> Result<R, CoppStatus>,
    ) -> Result<R, CoppStatus> {
        // SAFETY: The C ABI contract requires the rows handle to be live for
        // the duration of this call.
        let rows = unsafe { ProblemRows::borrow(self.instance, self.constraints)? };
        // SAFETY: The C ABI contract requires non-empty slices to point to
        // valid contiguous `double` arrays for the duration of this call.
        let a_linearization = unsafe { self.a_linearization.as_slice()? };
        // SAFETY: Same input-slice contract as above.
        let linearization_mode = unsafe { linearization_mode(self.b_linearization)? };
        // SAFETY: Same input-slice contract as above.
        let amax_substitute = unsafe { self.amax_substitute.as_slice()? };
        // SAFETY: Objective descriptors are borrowed only during this call.
        let objectives = unsafe { self.rust_objectives(allow_total_variation_torque)? };
        // SAFETY: The C ABI contract requires a non-null handle to be live
        // for the duration of this call.
        let torque = unsafe { problem_torque_coefficients(self.torque_coefficients)? };

        let mut builder = RustCopp3ProblemBuilder::new(
            rows.input(),
            &objectives,
            self.idx_s_start,
            a_linearization,
            (self.a_start, self.a_final),
            (self.b_start, self.b_final),
        )
        .with_num_stationary_max_pair((self.num_stationary_max_start, self.num_stationary_max_end))
        .with_a_linearization_floor(self.a_linearization_floor)
        .with_linearization_mode(linearization_mode);
        if !amax_substitute.is_empty() {
            builder = builder.with_amax_substitute(amax_substitute);
        }
        if let Some(torque) = torque.as_deref() {
            builder = builder.with_torque_coefficients(torque);
        }
        if let Some(tol) =
            problem_path_regularity_tol(self.has_path_regularity_tol, self.path_regularity_tol)
        {
            builder = builder.with_path_regularity_tol(tol);
        }
        let problem = builder
            .build_with_linearization()
            .map_err(|error| CoppStatus::from(&error))?;

        solve(problem)
    }
}

/// Settings of the outer loop of sequential convex programming (SCP).
///
/// Each solve of an SCP solver (`CoppScpSolver`) repeats a third-order
/// solve. The first solve makes the jerk rows linear around a reference
/// profile of `a`, every later solve around the `a` of the solve before it. Fill the settings with
/// `copp_scp_default_options` and change single fields; the defaults do a
/// single third-order solve.
///
/// The run compares the objective values `old` and `new` of two consecutive
/// solves. They are a hit when
/// `abs(new - old) <= objective_rel_tol * max(abs(old), abs(new))`; a miss
/// sets the number of hits back to zero. The run stops after
/// `max_iterations` solves or after `consecutive_hits` hits in a row. Neither
/// proves that the profile is optimal. Each solve function of
/// `CoppScpSolver` says which objective it compares. The values are checked when a run starts: a zero
/// count, or an `objective_rel_tol` in use that is negative or not finite,
/// gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
///
/// # Example
/// The example below allows up to five solves and stops after two hits in a
/// row.
///
/// ```c
/// struct CoppScpOptions options_scp;
/// check(copp_scp_default_options(&options_scp));
/// options_scp.max_iterations = 5;
/// options_scp.consecutive_hits = 2;
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoppScpOptions {
    /// Largest number of third-order solves, at least one. The TOPP2-RA solve
    /// that computes a missing reference does not count. Default `1`.
    pub max_iterations: usize,
    /// Whether the objective change can stop the run (`0` = false, non-zero =
    /// true). With zero, the run does `max_iterations` solves. Default true.
    pub has_objective_rel_tol: u8,
    /// Relative tolerance of the objective change, finite and not negative;
    /// `0` asks for equal objective values. Read only when
    /// `has_objective_rel_tol` is non-zero. Default `1e-4`.
    pub objective_rel_tol: f64,
    /// Number of hits in a row that stops the run, at least one. It has no
    /// effect when `has_objective_rel_tol` is zero. Default `1`.
    pub consecutive_hits: usize,
    /// Whether the reference replaces the first-order upper bounds of the rows
    /// on the stations of the problem (`0` = false, non-zero = true). Default
    /// false.
    ///
    /// The reference is the given `a_ref`, or the profile of TOPP2-RA when the
    /// problem gives none. Every third-order solve of the run reads it as the
    /// upper bounds of `a`; later solves change only the linearization. It
    /// replaces the bounds instead of tightening them, so a given `a_ref` must
    /// be a suitable upper bound: otherwise it may loosen a speed limit or
    /// exclude wanted states. The rows do not change, and the next run sees
    /// their own bounds again.
    pub amax_substitute: u8,
}

impl CoppScpOptions {
    pub(crate) fn default_options() -> Self {
        let options = ScpOptions::default();
        Self {
            max_iterations: options.max_iterations(),
            has_objective_rel_tol: u8::from(options.objective_rel_tol().is_some()),
            objective_rel_tol: options.objective_rel_tol().unwrap_or(0.0),
            consecutive_hits: options.consecutive_hits(),
            amax_substitute: u8::from(options.amax_substitute()),
        }
    }

    pub(crate) fn build(self) -> Result<ScpOptions, CoppStatus> {
        ScpOptionsBuilder::new()
            .max_iterations(self.max_iterations)
            .objective_rel_tol((self.has_objective_rel_tol != 0).then_some(self.objective_rel_tol))
            .consecutive_hits(self.consecutive_hits)
            .amax_substitute(self.amax_substitute != 0)
            .build()
            .map_err(|error| CoppStatus::from(&error))
    }
}

/// Write the default SCP settings into `out_options`.
///
/// The defaults do a single third-order solve: `max_iterations = 1`, an
/// objective tolerance of `1e-4` with `consecutive_hits = 1`, and
/// `amax_substitute` off.
///
/// # Safety
/// `out_options` must be valid for one `CoppScpOptions` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_default_options(out_options: *mut CoppScpOptions) -> CoppStatus {
    crate::ffi::c::core::status::clear_last_error();
    let out_options = match checked_out_ptr(out_options) {
        Ok(ptr) => ptr,
        Err(status) => return status.into_ffi_status(),
    };
    match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `out_options` was validated via `checked_out_ptr` above.
        unsafe {
            out_options
                .as_ptr()
                .write(CoppScpOptions::default_options());
        }
        Ok(CoppStatus::Ok)
    })) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

/// Why an SCP run stopped. Neither reason proves that the profile is optimal.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoppScpStopReason(pub i32);

#[allow(non_upper_case_globals)]
impl CoppScpStopReason {
    /// The run did `max_iterations` third-order solves.
    pub const IterationLimit: Self = Self(0);
    /// The objective changed less than `objective_rel_tol` allows
    /// `consecutive_hits` times in a row.
    pub const ObjectiveTolerance: Self = Self(1);
}

impl From<ScpStopReason> for CoppScpStopReason {
    fn from(reason: ScpStopReason) -> Self {
        match reason {
            ScpStopReason::IterationLimit => Self::IterationLimit,
            ScpStopReason::ObjectiveTolerance => Self::ObjectiveTolerance,
        }
    }
}

/// Result of an SCP run, owned by the caller.
///
/// When a solve of the run fails, the run returns its status and an empty
/// result; it never returns the profile of an earlier solve instead. Release
/// a result with `copp_scp_result_free`.
#[repr(C)]
#[derive(Debug)]
pub struct CoppScpResult {
    /// Profile of the last third-order solve.
    pub profile: CoppProfile3rd,
    /// Number of third-order solves, without the TOPP2-RA solve that computes
    /// a missing reference.
    pub iterations: usize,
    /// Why the run stopped.
    pub stop_reason: CoppScpStopReason,
}

impl CoppScpResult {
    pub(crate) const fn empty() -> Self {
        Self {
            profile: CoppProfile3rd::empty(),
            iterations: 0,
            stop_reason: CoppScpStopReason::IterationLimit,
        }
    }

    pub(crate) fn free(self) {
        self.profile.free();
    }
}

impl From<ScpResult> for CoppScpResult {
    fn from(result: ScpResult) -> Self {
        let (a, b, num_stationary) = result.profile.into_parts();
        Self {
            profile: CoppProfile3rd::from_parts(a, b, num_stationary),
            iterations: result.iterations,
            stop_reason: result.stop_reason.into(),
        }
    }
}

/// Release an SCP result returned by COPP.
///
/// # Safety
/// `result` must either be empty or have been written by a successful call
/// of a `CoppScpSolver` function. Passing arbitrary pointers or modified
/// capacity fields is invalid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_scp_result_free(result: CoppScpResult) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        result.free();
    }));
}

/// Borrowed value descriptor of the settings of an SCP solver, which
/// `copp_scp_solver_create` reads.
///
/// It gives the station interval, the boundary values, the stationary bounds,
/// `a_linearization_floor`, the objectives, the optional reference `a_ref`,
/// and the path regularity fields of the solver, see `CoppScpSolver`. It is
/// not an owning handle: the solver copies the values, and all pointers are
/// used only during `copp_scp_solver_create`.
///
/// `constraints` holds the constraint rows and is required. `instance` is the
/// path instance behind the rows and may be null; torque objectives need it.
/// The rows and the instance serve only to check the settings: every solve
/// takes its own path instance and constraint rows, and checks the path
/// regularity on the stations of the solver when its instance is not null,
/// with the tolerance of that instance unless `has_path_regularity_tol` is
/// non-zero.
///
/// # Example
/// The example below describes all `n` stations of a path instance, at rest
/// at both ends, with at most one stationary interval at each end, no
/// reference, and borrowed objective descriptors.
///
/// ```c
/// struct CoppScpSolverSettings settings = {
///     instance,
///     constraints,
///     0,
///     n - 1,
///     {NULL, 0},
///     0.0,
///     0.0,
///     0.0,
///     0.0,
///     1,
///     1,
///     1e-10,
///     objectives,
///     num_objectives,
/// };
/// ```
///
/// The path regularity fields come last, so a positional initializer that
/// omits them, such as the one above, keeps the tolerance of the path
/// instance.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoppScpSolverSettings {
    /// Path instance behind the constraint rows, or null.
    pub instance: *const CoppPathInstance,
    /// Constraint rows that the settings are checked on.
    pub constraints: *const CoppConstraints,
    /// Closed start station index.
    pub idx_s_start: usize,
    /// Closed final station index.
    pub idx_s_final: usize,
    /// Initial reference of `a = (ds/dt)^2`: one finite value per station,
    /// not negative; zeros are allowed. Empty (`data = NULL`, `len = 0`) when
    /// there is none: the first solve then computes it with TOPP2-RA. The
    /// values are read, never changed.
    pub a_ref: CoppSliceF64,
    /// Boundary value `a(idx_s_start) = (ds/dt)^2`.
    pub a_start: f64,
    /// Boundary value `a(idx_s_final) = (ds/dt)^2`.
    pub a_final: f64,
    /// Boundary value `b(idx_s_start) = d^2s/dt^2`.
    pub b_start: f64,
    /// Boundary value `b(idx_s_final) = d^2s/dt^2`.
    pub b_final: f64,
    /// Upper bound of the number of station intervals at rest, `a = b = 0`,
    /// next to the start.
    pub num_stationary_max_start: usize,
    /// Upper bound of the number of station intervals at rest, `a = b = 0`,
    /// next to the end.
    pub num_stationary_max_end: usize,
    /// Positive lower limit of the denominators when the jerk rows are made
    /// linear near `a = 0`; `1e-10` is the default of the other bindings.
    pub a_linearization_floor: f64,
    /// Objective descriptor array, whose weighted sum every COPP3 solve that
    /// brings no objectives of its own minimizes; null with
    /// `num_objectives = 0` for time with weight `1`. Values that belong to
    /// stations count from `idx_s_start`.
    pub objectives: *const CoppObjective,
    /// Number of objective descriptors.
    pub num_objectives: usize,
    /// Whether `path_regularity_tol` replaces the tolerance of the path
    /// instance (`0` = false, non-zero = true). Zero, as zero-initialization
    /// gives, keeps the tolerance of the instance.
    pub has_path_regularity_tol: u8,
    /// Tolerance of the path regularity check, read only when
    /// `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
    /// the check. A negative or `NaN` value gives
    /// `COPP_STATUS_SOLVER_INVALID_INPUT`, also without a path instance.
    pub path_regularity_tol: f64,
}

// The tolerance of the path regularity check that a descriptor sets, or
// `None` when the descriptor keeps the tolerance of the path instance.
fn problem_path_regularity_tol(has_tol: u8, tol: f64) -> Option<f64> {
    (has_tol != 0).then_some(tol)
}

/// Handles of a C problem descriptor, borrowed for one solver call: the
/// constraint rows and, when the descriptor names one, the path instance
/// behind them.
pub(crate) struct ProblemRows<'a> {
    instance: Option<FfiRef<'a, PathInstance<'static>>>,
    constraints: FfiRef<'a, Constraints>,
}

impl ProblemRows<'_> {
    /// Borrow the handles of a descriptor: `constraints` is required, and
    /// `instance` may be null.
    ///
    /// # Safety
    /// Each non-null pointer must be a live handle of its type.
    pub(crate) unsafe fn borrow<'a>(
        instance: *const CoppPathInstance,
        constraints: *const CoppConstraints,
    ) -> Result<ProblemRows<'a>, CoppStatus> {
        if constraints.is_null() {
            set_last_error_message(
                CoppStatus::NullPointer,
                "the problem needs `constraints`: create them with \
                 copp_path_instance_generate_constraints",
            );
            return Err(CoppStatus::NullPointer);
        }
        let instance = if instance.is_null() {
            None
        } else {
            // SAFETY: The caller guarantees that a non-null handle is live.
            Some(unsafe { CoppPathInstance::read(instance)? })
        };
        // SAFETY: Same handle contract as above.
        let constraints = unsafe { CoppConstraints::read(constraints)? };
        Ok(ProblemRows {
            instance,
            constraints,
        })
    }

    /// The rows as builder input; a path instance also brings its path.
    pub(crate) fn input(&self) -> ProblemInput<'_> {
        match &self.instance {
            Some(instance) => ProblemInput::from((&**instance, &*self.constraints)),
            None => ProblemInput::from(&*self.constraints),
        }
    }
}

/// Borrow the torque coefficients that a COPP descriptor names, if any.
///
/// # Safety
/// A non-null pointer must be a live `CoppTorqueCoefficients` handle.
pub(crate) unsafe fn problem_torque_coefficients<'a>(
    coefficients: *const CoppTorqueCoefficients,
) -> Result<Option<FfiRef<'a, TorqueCoefficients>>, CoppStatus> {
    if coefficients.is_null() {
        return Ok(None);
    }
    // SAFETY: The caller guarantees that a non-null handle is live.
    unsafe { CoppTorqueCoefficients::read(coefficients) }.map(Some)
}

/// Convert borrowed C objective descriptors to internal objective descriptors.
///
/// # Safety
/// Any non-empty slice of an objective descriptor must be valid for reads for
/// the returned lifetime.
pub(crate) unsafe fn rust_objectives<'a>(
    objectives: &[CoppObjective],
    allow_total_variation_torque: bool,
) -> Result<Vec<RustCoppObjective<'a>>, CoppStatus> {
    let mut out = Vec::new();
    out.try_reserve_exact(objectives.len())
        .map_err(|_| CoppStatus::AllocationFailed)?;
    for objective in objectives {
        // SAFETY: Objective descriptors and their borrowed slices are used
        // only during this call.
        out.push(unsafe { objective.as_rust_objective(allow_total_variation_torque)? });
    }
    Ok(out)
}

/// # Safety
/// When `num_objectives > 0`, `objectives` must point to at least
/// `num_objectives` initialized `CoppObjective` values that remain valid for
/// the returned lifetime. The caller must choose a lifetime no longer than the
/// C-provided storage.
pub(crate) unsafe fn objective_slice<'a>(
    objectives: *const CoppObjective,
    num_objectives: usize,
) -> Result<&'a [CoppObjective], CoppStatus> {
    // SAFETY: The caller guarantees that `objectives` is valid for
    // `num_objectives` reads when `num_objectives` is non-zero.
    unsafe { checked_slice(objectives, num_objectives) }
}

/// Select the third-order linearization mode requested by a C descriptor.
///
/// An empty `b_linearization` selects [`LinearizationModeTopp3::Direct`]; a
/// non-empty one selects [`LinearizationModeTopp3::GivenFeasibleAdaptive`].
/// The problem builder checks that it matches `a_linearization` in length.
///
/// # Safety
/// A non-empty `b_linearization` must point to at least `len` initialized
/// `f64` values that remain valid for the returned lifetime.
unsafe fn linearization_mode<'a>(
    b_linearization: CoppSliceF64,
) -> Result<LinearizationModeTopp3<'a>, CoppStatus> {
    // SAFETY: The caller forwards the C ABI input-slice contract.
    let b_linearization = unsafe { b_linearization.as_slice()? };
    if b_linearization.is_empty() {
        return Ok(LinearizationModeTopp3::Direct);
    }
    Ok(LinearizationModeTopp3::GivenFeasibleAdaptive(
        b_linearization,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::c::core::status::current_last_error_message_lossy;
    use crate::ffi::c::robot::{
        copp_constraints_free, copp_limit_set_add_kinematic, copp_limit_set_create,
        copp_limit_set_free, copp_path_instance_free, copp_path_instance_generate_constraints,
        copp_path_instance_torque_coefficients, copp_point_mass_dynamics, copp_robot_config,
        copp_robot_create, copp_robot_free, copp_robot_track_derivatives,
        copp_torque_coefficients_free,
    };
    use crate::ffi::c::solver::copp2::socp::{copp_clarabel_default_options, copp2_socp};
    use crate::ffi::c::solver::copp3::socp::copp3_socp;
    use crate::ffi::c::solver::topp2::ra::{topp2_ra, topp2_ra_default_options};
    use crate::ffi::c::solver::topp3::socp::topp3_socp;
    use crate::ffi::c::solver::{CoppClarabelOptions, Topp2RaOptions};
    use crate::ffi::c::{
        CoppBound, CoppBoundKind, CoppKinematicLimits, CoppLimitSet, CoppMatrixLayout,
        CoppMatrixViewF64, CoppRobot, CoppSignedBound, CoppSpace,
    };
    use std::mem::MaybeUninit;
    use std::ptr;

    const STATIONS: usize = 9;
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

    fn last_message() -> String {
        current_last_error_message_lossy().unwrap_or_default()
    }

    // The handles of a one-axis problem on the line `q = s` over `[0, 1]`, with
    // symmetric limits on the velocity, acceleration, and jerk of the axis.
    struct Handles {
        robot: *mut CoppRobot,
        limits: *mut CoppLimitSet,
        instance: *mut CoppPathInstance,
        constraints: *mut CoppConstraints,
    }

    impl Handles {
        fn new() -> Self {
            let s: Vec<f64> = (0..STATIONS)
                .map(|k| k as f64 / (STATIONS - 1) as f64)
                .collect();
            Self::on_path(1, &s, &s, &[1.0; STATIONS])
        }

        // Two axes on a path that turns by a right angle from one station to
        // the next, which the default tolerance of the path regularity check
        // rejects.
        fn corner() -> Self {
            Self::on_path(
                2,
                &[0.0, 0.25, 0.5, 0.75, 1.0],
                &[0.0, 0.0, 0.25, 0.0, 0.5, 0.0, 0.5, 0.25, 0.5, 0.5],
                &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            )
        }

        // The handles of `dim` axes on the path with the column-major values
        // `q` and derivatives `dq` at the stations `s`, and zero higher
        // derivatives.
        fn on_path(dim: usize, s: &[f64], q: &[f64], dq: &[f64]) -> Self {
            let zeros = vec![0.0; q.len()];
            let view = |values: &[f64]| CoppMatrixViewF64 {
                data: values.as_ptr(),
                rows: dim,
                cols: values.len() / dim,
                layout: CoppMatrixLayout::ColumnMajor,
                leading_dim: dim,
            };
            let constant = |value: f64| CoppBound {
                kind: CoppBoundKind::Constant,
                value,
                values: EMPTY,
                breaks: EMPTY,
                function: None,
                user_data: ptr::null_mut(),
                matrix: CoppMatrixViewF64::empty(),
            };
            let symmetric = |limit: f64| CoppSignedBound {
                max: constant(limit),
                min: constant(-limit),
            };
            let mut kinematic = CoppKinematicLimits::unset();
            kinematic.component_velocity = symmetric(1.0);
            kinematic.component_acceleration = symmetric(2.0);
            kinematic.component_jerk = symmetric(50.0);

            let mut handles = Self {
                robot: ptr::null_mut(),
                limits: ptr::null_mut(),
                instance: ptr::null_mut(),
                constraints: ptr::null_mut(),
            };
            unsafe {
                assert_eq!(
                    copp_robot_create(
                        dim,
                        Some(copp_point_mass_dynamics),
                        ptr::null_mut(),
                        &mut handles.robot
                    ),
                    CoppStatus::Ok
                );
                let mut joints = MaybeUninit::<CoppSpace>::uninit();
                assert_eq!(
                    copp_robot_config(handles.robot, joints.as_mut_ptr()),
                    CoppStatus::Ok
                );
                let joints = joints.assume_init();
                assert_eq!(
                    copp_limit_set_create(handles.robot, &mut handles.limits),
                    CoppStatus::Ok
                );
                assert_eq!(
                    copp_limit_set_add_kinematic(handles.limits, joints, &kinematic),
                    CoppStatus::Ok
                );
                assert_eq!(
                    copp_robot_track_derivatives(
                        handles.robot,
                        joints,
                        view(q),
                        view(dq),
                        view(&zeros),
                        view(&zeros),
                        slice(s),
                        &mut handles.instance,
                    ),
                    CoppStatus::Ok
                );
                assert_eq!(
                    copp_path_instance_generate_constraints(
                        handles.instance,
                        handles.limits,
                        &mut handles.constraints,
                    ),
                    CoppStatus::Ok
                );
            }
            handles
        }

        // Torque coefficients of the first `len` stations.
        fn torque_coefficients(&self, len: usize) -> *mut CoppTorqueCoefficients {
            let mut coefficients = ptr::null_mut();
            let status = unsafe {
                copp_path_instance_torque_coefficients(self.instance, 0, len, &mut coefficients)
            };
            assert_eq!(status, CoppStatus::Ok);
            coefficients
        }

        fn free(self) {
            unsafe {
                copp_constraints_free(self.constraints);
                copp_path_instance_free(self.instance);
                copp_limit_set_free(self.limits);
                copp_robot_free(self.robot);
            }
        }
    }

    fn clarabel_options() -> CoppClarabelOptions {
        let mut options = MaybeUninit::<CoppClarabelOptions>::uninit();
        unsafe {
            assert_eq!(
                copp_clarabel_default_options(options.as_mut_ptr()),
                CoppStatus::Ok
            );
            options.assume_init()
        }
    }

    // A time objective and a torque objective of kind `torque` on one axis.
    fn objectives(torque: CoppObjectiveKind, normalize: &[f64; 1]) -> [CoppObjective; 2] {
        [
            CoppObjective {
                kind: CoppObjectiveKind::Time,
                weight: 1.0,
                alpha: EMPTY,
                beta: EMPTY,
                normalize: EMPTY,
            },
            CoppObjective {
                kind: torque,
                weight: 0.1,
                alpha: EMPTY,
                beta: EMPTY,
                normalize: slice(normalize),
            },
        ]
    }

    #[test]
    fn empty_b_linearization_selects_direct_mode() {
        let empty = CoppSliceF64 {
            data: ptr::null(),
            len: 0,
        };
        let mode = unsafe { linearization_mode(empty) }.unwrap();
        assert_eq!(mode, LinearizationModeTopp3::Direct);
    }

    #[test]
    fn nonempty_b_linearization_selects_adaptive_mode() {
        let b = [0.0, 0.5, -0.5];
        let mode = unsafe { linearization_mode(slice(&b)) }.unwrap();
        assert_eq!(mode, LinearizationModeTopp3::GivenFeasibleAdaptive(&b));
    }

    #[test]
    fn invalid_b_linearization_is_rejected() {
        // The length check against `a_linearization` belongs to the problem
        // builder; this layer only rejects an unreadable slice.
        let null = CoppSliceF64 {
            data: ptr::null(),
            len: 3,
        };
        assert!(matches!(
            unsafe { linearization_mode(null) },
            Err(CoppStatus::NullPointer)
        ));
    }

    #[test]
    fn a_descriptor_tolerance_replaces_that_of_the_instance() {
        let handles = Handles::corner();
        let a = [0.0, 0.25, 0.25, 0.25, 0.0];
        let time = [CoppObjective {
            kind: CoppObjectiveKind::Time,
            weight: 1.0,
            alpha: EMPTY,
            beta: EMPTY,
            normalize: EMPTY,
        }];
        let rust_time = [RustCoppObjective::Time(1.0)];
        // What building each of the four problems returns on the corner path.
        let build = |instance: *const CoppPathInstance, has_tol: u8, tol: f64| {
            let constraints = handles.constraints.cast_const();
            let topp2 = Topp2Problem {
                instance,
                constraints,
                idx_s_start: 0,
                idx_s_final: 4,
                a_start: 0.0,
                a_final: 0.0,
                has_path_regularity_tol: has_tol,
                path_regularity_tol: tol,
            };
            let copp2 = Copp2Problem {
                instance,
                constraints,
                idx_s_start: 0,
                idx_s_final: 4,
                a_start: 0.0,
                a_final: 0.0,
                objectives: time.as_ptr(),
                num_objectives: time.len(),
                torque_coefficients: ptr::null(),
                has_path_regularity_tol: has_tol,
                path_regularity_tol: tol,
            };
            let topp3 = Topp3Problem {
                instance,
                constraints,
                idx_s_start: 0,
                a_linearization: slice(&a),
                a_start: 0.0,
                a_final: 0.0,
                b_start: 0.0,
                b_final: 0.0,
                num_stationary_max_start: 1,
                num_stationary_max_end: 1,
                a_linearization_floor: 1e-10,
                b_linearization: EMPTY,
                amax_substitute: EMPTY,
                has_path_regularity_tol: has_tol,
                path_regularity_tol: tol,
            };
            let copp3 = Copp3Problem {
                instance,
                constraints,
                idx_s_start: 0,
                a_linearization: slice(&a),
                a_start: 0.0,
                a_final: 0.0,
                b_start: 0.0,
                b_final: 0.0,
                num_stationary_max_start: 1,
                num_stationary_max_end: 1,
                a_linearization_floor: 1e-10,
                objectives: time.as_ptr(),
                num_objectives: time.len(),
                b_linearization: EMPTY,
                amax_substitute: EMPTY,
                torque_coefficients: ptr::null(),
                has_path_regularity_tol: has_tol,
                path_regularity_tol: tol,
            };
            let status = |result: Result<(), CoppStatus>| result.err().unwrap_or(CoppStatus::Ok);
            unsafe {
                let rows = ProblemRows::borrow(instance, constraints).unwrap();
                [
                    status(
                        topp2
                            .builder(&rows)
                            .build()
                            .map(|_| ())
                            .map_err(|error| CoppStatus::from(&error)),
                    ),
                    status(
                        copp2
                            .builder(&rows, None, &rust_time)
                            .build()
                            .map(|_| ())
                            .map_err(|error| CoppStatus::from(&error)),
                    ),
                    status(topp3.with_rust_problem(|_| Ok(()))),
                    status(copp3.with_rust_problem(false, |_| Ok(()))),
                ]
            }
        };
        let instance = handles.instance.cast_const();
        let invalid = CoppStatus::SolverInvalidInput;

        // The tolerance of the instance rejects the corner, a skipped check
        // admits it, and a negative tolerance is refused.
        assert_eq!(build(instance, 0, -1.0), [invalid; 4]);
        assert_eq!(build(instance, 1, f64::INFINITY), [CoppStatus::Ok; 4]);
        assert_eq!(build(instance, 1, -1.0), [invalid; 4]);
        assert_eq!(build(instance, 1, f64::NAN), [invalid; 4]);
        // Without an instance the problems do not read the tolerance.
        assert_eq!(build(ptr::null(), 1, -1.0), [CoppStatus::Ok; 4]);
        handles.free();
    }

    #[test]
    fn a_problem_needs_constraints_and_may_omit_the_instance() {
        let handles = Handles::new();
        let mut options = MaybeUninit::<Topp2RaOptions>::uninit();
        let options = unsafe {
            assert_eq!(
                topp2_ra_default_options(options.as_mut_ptr()),
                CoppStatus::Ok
            );
            options.assume_init()
        };
        let solve = |instance: *const CoppPathInstance, constraints: *const CoppConstraints| {
            let problem = Topp2Problem {
                instance,
                constraints,
                idx_s_start: 0,
                idx_s_final: STATIONS - 1,
                a_start: 0.0,
                a_final: 0.0,
                has_path_regularity_tol: 0,
                path_regularity_tol: 0.0,
            };
            let mut a = CoppVecF64::empty();
            let status = unsafe { topp2_ra(problem, options, &mut a) };
            (status, taken(a))
        };

        let (status, with_instance) = solve(handles.instance, handles.constraints);
        assert_eq!(status, CoppStatus::Ok, "{}", last_message());
        assert_eq!(with_instance.len(), STATIONS);
        assert!(with_instance[STATIONS / 2] > 0.0);
        let (status, rows_only) = solve(ptr::null(), handles.constraints);
        assert_eq!(status, CoppStatus::Ok, "{}", last_message());
        assert_eq!(rows_only, with_instance);

        // The instance alone names no rows.
        let (status, none) = solve(handles.instance, ptr::null());
        assert_eq!(status, CoppStatus::NullPointer);
        assert!(none.is_empty());
        assert!(last_message().contains("copp_path_instance_generate_constraints"));
        handles.free();
    }

    #[test]
    fn torque_objectives_take_the_instance_or_the_given_coefficients() {
        let handles = Handles::new();
        let options = clarabel_options();
        let normalize = [1.0];
        let objectives = objectives(CoppObjectiveKind::ThermalEnergy, &normalize);
        let all = handles.torque_coefficients(STATIONS);
        let part = handles.torque_coefficients(STATIONS - 2);
        let solve = |instance: *const CoppPathInstance,
                     torque_coefficients: *const CoppTorqueCoefficients| {
            let problem = Copp2Problem {
                instance,
                constraints: handles.constraints,
                idx_s_start: 0,
                idx_s_final: STATIONS - 1,
                a_start: 0.0,
                a_final: 0.0,
                objectives: objectives.as_ptr(),
                num_objectives: objectives.len(),
                torque_coefficients,
                has_path_regularity_tol: 0,
                path_regularity_tol: 0.0,
            };
            let mut a = CoppVecF64::empty();
            let status = unsafe { copp2_socp(problem, options, &mut a) };
            (status, taken(a))
        };

        let (status, from_dynamics) = solve(handles.instance, ptr::null());
        assert_eq!(status, CoppStatus::Ok, "{}", last_message());
        assert_eq!(from_dynamics.len(), STATIONS);
        let (status, from_coefficients) = solve(ptr::null(), all);
        assert_eq!(status, CoppStatus::Ok, "{}", last_message());
        assert_eq!(from_coefficients, from_dynamics);
        let (status, from_both) = solve(handles.instance, all);
        assert_eq!(status, CoppStatus::Ok, "{}", last_message());
        assert_eq!(from_both, from_dynamics);

        // Without the instance and without coefficients there is no torque.
        let (status, none) = solve(ptr::null(), ptr::null());
        assert_eq!(status, CoppStatus::SolverInvalidInput);
        assert!(none.is_empty());
        assert!(last_message().contains("constraints alone carry no robot"));
        // Given coefficients must cover the stations of the problem, also
        // when the instance could compute them.
        for instance in [ptr::null(), handles.instance.cast_const()] {
            let (status, none) = solve(instance, part);
            assert_eq!(status, CoppStatus::SolverInvalidInput);
            assert!(none.is_empty());
            assert!(
                last_message().contains("cover stations"),
                "{}",
                last_message()
            );
        }

        unsafe {
            copp_torque_coefficients_free(part);
            copp_torque_coefficients_free(all);
        }
        handles.free();
    }

    #[test]
    fn third_order_problems_read_the_same_handles() {
        let handles = Handles::new();
        let options = clarabel_options();
        let a_seed = [0.5; STATIONS];
        let normalize = [1.0];
        let objectives = objectives(CoppObjectiveKind::TotalVariationTorque, &normalize);
        let all = handles.torque_coefficients(STATIONS);
        let profile_of = |status: CoppStatus, profile: CoppProfile3rd| {
            let stationary = (profile.num_stationary_start, profile.num_stationary_end);
            (status, taken(profile.a), taken(profile.b), stationary)
        };
        let topp3 = |instance: *const CoppPathInstance, constraints: *const CoppConstraints| {
            let problem = Topp3Problem {
                instance,
                constraints,
                idx_s_start: 0,
                a_linearization: slice(&a_seed),
                a_start: 0.0,
                a_final: 0.0,
                b_start: 0.0,
                b_final: 0.0,
                num_stationary_max_start: 1,
                num_stationary_max_end: 1,
                a_linearization_floor: 1.0e-10,
                b_linearization: EMPTY,
                amax_substitute: EMPTY,
                has_path_regularity_tol: 0,
                path_regularity_tol: 0.0,
            };
            let mut profile = CoppProfile3rd::empty();
            let status = unsafe { topp3_socp(problem, options, &mut profile) };
            profile_of(status, profile)
        };
        let copp3 = |instance: *const CoppPathInstance,
                     torque_coefficients: *const CoppTorqueCoefficients| {
            let problem = Copp3Problem {
                instance,
                constraints: handles.constraints,
                idx_s_start: 0,
                a_linearization: slice(&a_seed),
                a_start: 0.0,
                a_final: 0.0,
                b_start: 0.0,
                b_final: 0.0,
                num_stationary_max_start: 1,
                num_stationary_max_end: 1,
                a_linearization_floor: 1.0e-10,
                objectives: objectives.as_ptr(),
                num_objectives: objectives.len(),
                b_linearization: EMPTY,
                amax_substitute: EMPTY,
                torque_coefficients,
                has_path_regularity_tol: 0,
                path_regularity_tol: 0.0,
            };
            let mut profile = CoppProfile3rd::empty();
            let status = unsafe { copp3_socp(problem, options, &mut profile) };
            profile_of(status, profile)
        };

        // TOPP3: the instance is optional and the rows are required.
        let with_instance = topp3(handles.instance, handles.constraints);
        assert_eq!(with_instance.0, CoppStatus::Ok, "{}", last_message());
        assert_eq!(with_instance.1.len(), STATIONS);
        let rows_only = topp3(ptr::null(), handles.constraints);
        assert_eq!(rows_only, with_instance);
        let none = topp3(handles.instance, ptr::null());
        assert_eq!(none.0, CoppStatus::NullPointer);
        assert!(none.1.is_empty() && none.2.is_empty());

        // COPP3: torque objectives take the instance or the coefficients.
        let from_dynamics = copp3(handles.instance, ptr::null());
        assert_eq!(from_dynamics.0, CoppStatus::Ok, "{}", last_message());
        assert_eq!(from_dynamics.1.len(), STATIONS);
        let from_coefficients = copp3(ptr::null(), all);
        assert_eq!(from_coefficients, from_dynamics);
        let none = copp3(ptr::null(), ptr::null());
        assert_eq!(none.0, CoppStatus::SolverInvalidInput);
        assert!(last_message().contains("constraints alone carry no robot"));

        unsafe { copp_torque_coefficients_free(all) };
        handles.free();
    }

    fn scp_options() -> CoppScpOptions {
        let mut options = MaybeUninit::<CoppScpOptions>::uninit();
        unsafe {
            assert_eq!(
                copp_scp_default_options(options.as_mut_ptr()),
                CoppStatus::Ok
            );
            options.assume_init()
        }
    }

    #[test]
    fn scp_options_default_to_one_solve_and_are_checked() {
        let options = scp_options();
        assert_eq!(
            options,
            CoppScpOptions {
                max_iterations: 1,
                has_objective_rel_tol: 1,
                objective_rel_tol: 1e-4,
                consecutive_hits: 1,
                amax_substitute: 0,
            }
        );
        let built = options.build().unwrap();
        assert_eq!(built.max_iterations(), 1);
        assert_eq!(built.objective_rel_tol(), Some(1e-4));
        assert_eq!(built.consecutive_hits(), 1);
        assert!(!built.amax_substitute());
        // Without a tolerance its value is not read.
        let built = CoppScpOptions {
            has_objective_rel_tol: 0,
            objective_rel_tol: f64::NAN,
            amax_substitute: 2,
            ..options
        }
        .build()
        .unwrap();
        assert_eq!(built.objective_rel_tol(), None);
        assert!(built.amax_substitute());
        for invalid in [
            CoppScpOptions {
                max_iterations: 0,
                ..options
            },
            CoppScpOptions {
                consecutive_hits: 0,
                ..options
            },
            CoppScpOptions {
                objective_rel_tol: -1e-3,
                ..options
            },
            CoppScpOptions {
                objective_rel_tol: f64::INFINITY,
                ..options
            },
        ] {
            assert_eq!(invalid.build().err(), Some(CoppStatus::SolverInvalidInput));
        }
        assert_eq!(
            unsafe { copp_scp_default_options(ptr::null_mut()) },
            CoppStatus::NullPointer
        );
    }
}
