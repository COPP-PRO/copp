//! C ABI wrappers for the robot model, limit sets, path instances, and
//! constraint rows.
//!
//! - `CoppRobot` is the robot model: its dimension and its dynamics.
//! - `CoppLimitSet` holds limits in physical terms, such as the velocity or the
//!   torque of each joint. It knows no path, so one set serves any number of
//!   paths of its robot.
//! - `CoppPathInstance` is a path of a robot on a grid of stations.
//!   `copp_robot_track_path` and `copp_robot_track_derivatives` create it. It
//!   holds no limits and no constraint rows, and its stations never change.
//! - `CoppConstraints` holds constraint rows: the inequalities that limits give
//!   at each station. `copp_path_instance_generate_constraints` creates the
//!   rows of one path, `copp_constraints_add_limits` adds rows to them, and
//!   `copp_constraints_create` starts rows written by hand. Solver problems
//!   read a path instance and its rows as a pair, or the rows alone.
//! - `CoppTorqueCoefficients` holds the torque coefficients that torque
//!   objectives need when a problem reads the rows alone.
//!
//! A path instance shares its robot and its path, so both handles can be
//! released while the instance is in use. A limit set and constraint rows
//! refer to no other handle: they stay valid when the robot, the path, and the
//! instance are released.

use crate::constraints::{Constraints, ModePopConstraints};
use crate::copp::TorqueCoefficients;
use crate::diag::{CoppError, RobotDynamicsError, check_alloc_bytes, try_reserve_vec};
use crate::ffi::c::core::borrow::{FfiCell, FfiMut, FfiRef};
use crate::ffi::c::core::status::{
    clear_last_error, current_last_error_message_lossy, panic_to_status, set_last_error_message,
};
use crate::ffi::c::core::types::{check_distinct_outs, checked_out_ptr};
use crate::ffi::c::path::{record_callback_failure, with_callback_scope};
use crate::ffi::c::{
    CoppMatrixF64, CoppMatrixViewF64, CoppPath, CoppSliceF64, CoppStatus, CoppVecF64,
};
use crate::path::PathDerivatives;
use crate::robot::{
    Bound, Dynamics, KinematicLimits, LimitSet, PathInstance, PathSource, PointMass, Robot,
    SignedBound, Space, TorqueLimits,
};
use std::{
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
    sync::Arc,
};

/// Opaque C handle for a robot model.
///
/// Create with `copp_robot_create` and release exactly once with
/// `copp_robot_free`. C callers must not inspect or allocate this type
/// directly.
pub struct CoppRobot;

/// Opaque C handle for a limit set: limits in physical terms, for the paths of
/// one robot.
///
/// Create with `copp_limit_set_create` or `copp_limit_set_clone` and release
/// exactly once with `copp_limit_set_free`. C callers must not inspect or
/// allocate this type directly.
pub struct CoppLimitSet;

/// Opaque C handle for a path instance: a path of a robot on a grid of
/// stations.
///
/// Create with `copp_robot_track_path` or `copp_robot_track_derivatives` and
/// release exactly once with `copp_path_instance_free`. C callers must not
/// inspect or allocate this type directly.
pub struct CoppPathInstance;

/// Opaque C handle for constraint rows: the inequalities that limits give at
/// each station, or rows written by hand.
///
/// Create with `copp_path_instance_generate_constraints` or
/// `copp_constraints_create` and release exactly once with
/// `copp_constraints_free`. C callers must not inspect or allocate this type
/// directly.
pub struct CoppConstraints;

/// Opaque C handle for torque coefficients on consecutive stations.
///
/// Create with `copp_path_instance_torque_coefficients` or
/// `copp_torque_coefficients_create` and release exactly once with
/// `copp_torque_coefficients_free`. C callers must not inspect or allocate
/// this type directly.
pub struct CoppTorqueCoefficients;

// A limit set, with the configuration space of its robot: the space handles
// that C passes are checked against it.
struct LimitSetState {
    config: Space,
    set: LimitSet,
}

// The robot is shared with its path instances, so releasing the handle never
// invalidates an instance.
type RobotCell = FfiCell<Arc<Robot>>;
type LimitSetCell = FfiCell<LimitSetState>;
type InstanceCell = FfiCell<PathInstance<'static>>;
type ConstraintsCell = FfiCell<Constraints>;
type TorqueCell = FfiCell<TorqueCoefficients>;

impl CoppRobot {
    /// Borrow the robot of a live handle with shared access.
    pub(crate) unsafe fn read<'a>(
        robot: *const Self,
    ) -> Result<FfiRef<'a, Arc<Robot>>, CoppStatus> {
        // SAFETY: The caller forwards the C ABI handle contract.
        unsafe { RobotCell::read(robot, "CoppRobot") }
    }
}

impl CoppLimitSet {
    unsafe fn read<'a>(limits: *const Self) -> Result<FfiRef<'a, LimitSetState>, CoppStatus> {
        // SAFETY: The caller forwards the C ABI handle contract.
        unsafe { LimitSetCell::read(limits, "CoppLimitSet") }
    }

    unsafe fn write<'a>(limits: *mut Self) -> Result<FfiMut<'a, LimitSetState>, CoppStatus> {
        // SAFETY: The caller forwards the C ABI handle contract.
        unsafe { LimitSetCell::write(limits, "CoppLimitSet") }
    }
}

impl CoppPathInstance {
    /// Borrow the instance of a live handle with shared access.
    pub(crate) unsafe fn read<'a>(
        instance: *const Self,
    ) -> Result<FfiRef<'a, PathInstance<'static>>, CoppStatus> {
        // SAFETY: The caller forwards the C ABI handle contract.
        unsafe { InstanceCell::read(instance, "CoppPathInstance") }
    }

    unsafe fn write<'a>(
        instance: *mut Self,
    ) -> Result<FfiMut<'a, PathInstance<'static>>, CoppStatus> {
        // SAFETY: The caller forwards the C ABI handle contract.
        unsafe { InstanceCell::write(instance, "CoppPathInstance") }
    }
}

impl CoppConstraints {
    /// Borrow the rows of a live handle with shared access.
    pub(crate) unsafe fn read<'a>(
        rows: *const Self,
    ) -> Result<FfiRef<'a, Constraints>, CoppStatus> {
        // SAFETY: The caller forwards the C ABI handle contract.
        unsafe { ConstraintsCell::read(rows, "CoppConstraints") }
    }

    unsafe fn write<'a>(rows: *mut Self) -> Result<FfiMut<'a, Constraints>, CoppStatus> {
        // SAFETY: The caller forwards the C ABI handle contract.
        unsafe { ConstraintsCell::write(rows, "CoppConstraints") }
    }
}

impl CoppTorqueCoefficients {
    /// Borrow the coefficients of a live handle with shared access.
    pub(crate) unsafe fn read<'a>(
        coefficients: *const Self,
    ) -> Result<FfiRef<'a, TorqueCoefficients>, CoppStatus> {
        // SAFETY: The caller forwards the C ABI handle contract.
        unsafe { TorqueCell::read(coefficients, "CoppTorqueCoefficients") }
    }
}

/// Handle of a space of a robot.
///
/// Every robot has the configuration space, returned by `copp_robot_config`:
/// the coordinates the robot drives, such as joints or machine axes, along
/// which the path is planned. Limits name the space they bound, and a path is
/// given in a space.
///
/// A handle is a small value that C code copies freely. COPP fills its fields;
/// do not change them. A handle is valid only with the robot that created it:
/// using it with another robot is an error. A zero-initialized handle names no
/// space.
///
/// # Example
/// The example below gets the configuration space of a robot and tracks a path
/// given in it.
///
/// ```c
/// struct CoppSpace joints = {0};
/// check(copp_robot_config(robot, &joints));
/// check(copp_robot_track_path(
///     robot, joints, path, (struct CoppSliceF64){s, n}, &instance));
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoppSpace {
    /// Identifier of the robot, or zero in a handle that names no space.
    pub robot: u64,
    /// Position of the space among the spaces of the robot; the configuration
    /// space has position zero.
    pub index: usize,
    /// Number of components of a velocity in the space.
    pub components: usize,
}

impl CoppSpace {
    // The handle of `space`, as C stores it.
    pub(crate) fn from_rust(space: Space) -> Self {
        let (robot, index, components) = space.to_parts();
        Self {
            robot,
            index,
            components,
        }
    }
}

/// C callback for inverse dynamics.
///
/// The callback receives `dim`-element vectors `q`, `dq`, `ddq`, and must write
/// `dim` torque/force values into `tau` before returning `COPP_STATUS_OK`.
/// The `tau` buffer is filled with `NaN` on entry, and an entry that is not
/// finite afterwards is an error, so callbacks must overwrite every entry. On
/// failure, return a non-OK status; outer COPP APIs report it as a robot
/// dynamics error, with the last error message the callback set, if any.
///
/// The torques must have the form
/// `tau = M(q) ddq + C(q, dq) dq + g(q) + f(q, sgn(dq))`, where `M(q)` is the
/// inertia matrix, `C(q, dq)` the Coriolis and centrifugal matrix with
/// `C(q, k dq) = k C(q, dq)` for any scalar `k`, `g(q)` the gravity term, and
/// `f` the friction, with the sign taken element-wise. The sign function must
/// map zero and near-zero velocities to `0`, for example
/// `fabs(dq[i]) <= 1e-16`.
///
/// The friction `f` may only be Coulomb friction, or no friction (`f = 0`).
/// Coulomb friction may depend on the joint positions and on the direction of
/// each joint velocity, but not on the size of the velocity, and it is zero
/// for a joint whose velocity is zero. It may be asymmetric: for example
/// `f[i]` is `f_plus[i]`, `-f_minus[i]`, or `0` when `dq[i] > 0`,
/// `dq[i] < 0`, or `dq[i] == 0`, respectively, where the magnitudes
/// `f_plus[i]` and `f_minus[i]` of the two directions may differ and may
/// depend on `q`. Viscous friction, such as `D dq`, and any other friction
/// that changes with the size of the velocity are not supported: the library
/// does not detect them, and torque limits and torque objectives then use
/// wrong torques.
///
/// `copp_point_mass_dynamics` is such a callback for unit point masses,
/// `tau = ddq`.
pub type CoppInverseDynamicsFn = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        dim: usize,
        q: *const f64,
        dq: *const f64,
        ddq: *const f64,
        tau: *mut f64,
    ) -> CoppStatus,
>;

type InverseDynamicsFn = unsafe extern "C" fn(
    user_data: *mut c_void,
    dim: usize,
    q: *const f64,
    dq: *const f64,
    ddq: *const f64,
    tau: *mut f64,
) -> CoppStatus;

/// Inverse dynamics of a unit point mass per joint, `tau = ddq`.
///
/// Torque limits and torque objectives need inverse dynamics. Pass this
/// function as `inverse_dynamics` to `copp_robot_create` when the torque of
/// each joint is its acceleration, for example to bound the accelerations with
/// a torque limit, or to penalize them with a torque objective. It copies the
/// `dim` values of `ddq` into `tau` and reads neither `user_data`, `q`, nor
/// `dq`, so the user data can be null.
///
/// # Example
/// The example below creates a two-joint robot whose torques are its
/// accelerations.
///
/// ```c
/// struct CoppRobot *robot = NULL;
/// check(copp_robot_create(2, copp_point_mass_dynamics, NULL, &robot));
/// ```
///
/// # Errors
/// Returns `COPP_STATUS_NULL_POINTER` when `dim` is non-zero and `ddq` or
/// `tau` is null, and `COPP_STATUS_INVALID_ARGUMENT` when one of them is not
/// aligned for a `double`.
///
/// # Safety
/// When `dim` is non-zero, `ddq` must be valid for `dim` reads and `tau` for
/// `dim` writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_point_mass_dynamics(
    user_data: *mut c_void,
    dim: usize,
    q: *const f64,
    dq: *const f64,
    ddq: *const f64,
    tau: *mut f64,
) -> CoppStatus {
    let _ = (user_data, q, dq);
    guarded(|| {
        if dim == 0 {
            return Ok(CoppStatus::Ok);
        }
        if ddq.is_null() || tau.is_null() {
            set_last_error_message(
                CoppStatus::NullPointer,
                "copp_point_mass_dynamics needs non-null ddq and tau",
            );
            return Err(CoppStatus::NullPointer);
        }
        if !ddq.is_aligned() || !tau.is_aligned() {
            return Err(invalid(
                "copp_point_mass_dynamics needs ddq and tau aligned for a double",
            ));
        }
        // SAFETY: The C ABI contract requires `ddq` to be valid for `dim`
        // reads and `tau` for `dim` writes, both checked non-null and aligned
        // above. `ptr::copy` allows the two to overlap.
        unsafe { ptr::copy(ddq, tau, dim) };
        Ok(CoppStatus::Ok)
    })
}

// Dynamics of a robot created from C: the inverse-dynamics callback.
struct ForeignDynamics {
    dim: usize,
    callback: InverseDynamicsFn,
    user_data: *mut c_void,
}

// SAFETY: COPP calls the callback only on threads that call into COPP with the
// robot or its path instances, and the C ABI contract of `copp_robot_create`
// requires the callback and its user data to be usable from those threads.
unsafe impl Send for ForeignDynamics {}
// SAFETY: Same reasoning as `Send`.
unsafe impl Sync for ForeignDynamics {}

impl Dynamics for ForeignDynamics {
    fn dim(&self) -> usize {
        self.dim
    }

    fn inverse_dynamics(
        &self,
        q: &[f64],
        dq: &[f64],
        ddq: &[f64],
        tau: &mut [f64],
    ) -> Result<(), RobotDynamicsError> {
        if [q.len(), dq.len(), ddq.len(), tau.len()]
            .iter()
            .any(|&len| len != self.dim)
        {
            return Err(RobotDynamicsError::new(format!(
                "inverse_dynamics received inconsistent dimensions: expected {}, got q={}, dq={}, ddq={}, tau={}",
                self.dim,
                q.len(),
                dq.len(),
                ddq.len(),
                tau.len()
            )));
        }
        // An entry the callback leaves unwritten stays NaN and is reported,
        // instead of a value of an earlier call.
        tau.fill(f64::NAN);
        // SAFETY: The C ABI contract requires the callback to stay valid while
        // the robot exists and to write exactly `dim` output entries.
        let status = unsafe {
            (self.callback)(
                self.user_data,
                self.dim,
                q.as_ptr(),
                dq.as_ptr(),
                ddq.as_ptr(),
                tau.as_mut_ptr(),
            )
        };
        if status != CoppStatus::Ok {
            let detail = current_last_error_message_lossy()
                .filter(|message| !message.is_empty())
                .unwrap_or_else(|| status.message().to_string_lossy().into_owned());
            return Err(RobotDynamicsError::new(format!(
                "foreign inverse-dynamics callback returned {status:?}: {detail}"
            )));
        }
        Ok(())
    }
}

/// Kind of a [`CoppBound`]: which of its fields hold the values.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoppBoundKind(pub i32);

#[allow(non_upper_case_globals)]
impl CoppBoundKind {
    /// No bound. A side of a `CoppSignedBound` left at this kind is unset.
    pub const None: Self = Self(0);
    /// `value` for every component at every station.
    pub const Constant: Self = Self(1);
    /// `values[i]` for component `i` at every station, one value per
    /// component.
    pub const PerComponent: Self = Self(2);
    /// A piecewise-constant function of the path parameter, the same for every
    /// component, from `breaks` and `values`.
    pub const Piecewise: Self = Self(3);
    /// The values `function` writes at the path parameter of each station.
    pub const Function: Self = Self(4);
    /// Entry `(i, j)` of `matrix` for component `i` at station `j` of a path
    /// instance, one row per component and one column per station.
    pub const PerStation: Self = Self(5);
}

/// C callback that computes the values of a bound at one station.
///
/// COPP calls it with the path parameter `s` of a station and a buffer `out`
/// of `len` entries, one per component, filled with `NaN`. The callback must
/// write every entry before it returns `COPP_STATUS_OK`. An entry left `NaN`
/// makes the call that turns the limit into constraint rows fail. A non-OK
/// status fails that call with the same status and the last error message the
/// callback set, if any.
pub type CoppBoundFn = Option<
    unsafe extern "C" fn(user_data: *mut c_void, s: f64, out: *mut f64, len: usize) -> CoppStatus,
>;

type BoundFn =
    unsafe extern "C" fn(user_data: *mut c_void, s: f64, out: *mut f64, len: usize) -> CoppStatus;

/// Values of one bound of a limit, for every component and every station.
///
/// `kind` selects the fields that hold the values; the other fields are
/// ignored:
///
/// | `kind` | Fields | Value of component `i` at a station with parameter `s` |
/// |---|---|---|
/// | `COPP_BOUND_KIND_NONE` | none | no bound |
/// | `COPP_BOUND_KIND_CONSTANT` | `value` | `value` |
/// | `COPP_BOUND_KIND_PER_COMPONENT` | `values` | `values[i]` |
/// | `COPP_BOUND_KIND_PIECEWISE` | `breaks`, `values` | `values[j]` for `breaks[j] <= s <= breaks[j + 1]` |
/// | `COPP_BOUND_KIND_FUNCTION` | `function`, `user_data` | entry `i` written by `function` |
/// | `COPP_BOUND_KIND_PER_STATION` | `matrix` | entry `(i, j)` of `matrix` at station `j` of the path instance |
///
/// Upper values must be positive and lower values negative; an infinite value
/// sets no limit. A piecewise bound has `m + 1 >= 2` finite, strictly
/// increasing `breaks` and `m` `values`. At an interior break both neighboring
/// values hold, so the stricter one applies, and every station must lie in
/// `[breaks[0], breaks[m]]`.
///
/// A per-station bound is a `k x n` matrix, with `k` the number of components
/// and `n` the number of stations of a path instance. Column `j` holds the
/// values at station `j` of the instance, counted from zero. Such a limit fits
/// only path instances with `n` stations and is an error on any other. To
/// limit a part of a longer path, use a path instance on just these stations;
/// see `copp_constraints_add_limits`.
///
/// The values at a station are computed when the limit becomes constraint rows
/// there, so one bound serves any number of paths. Slices and matrices are
/// copied when the limit is added. A function bound keeps `function` and
/// `user_data` and calls them whenever the limit becomes constraint rows, so
/// both must remain valid until the limit set that holds the limit, and every
/// limit set cloned from it, is released.
///
/// The header helpers `copp_bound_constant`, `copp_bound_per_component`,
/// `copp_bound_per_station`, `copp_bound_piecewise`, and `copp_bound_function`
/// fill this struct.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoppBound {
    /// Kind of the bound.
    pub kind: CoppBoundKind,
    /// Value of a constant bound.
    pub value: f64,
    /// Values of a per-component or piecewise bound.
    pub values: CoppSliceF64,
    /// Breaks of a piecewise bound.
    pub breaks: CoppSliceF64,
    /// Callback of a function bound.
    pub function: CoppBoundFn,
    /// User data passed to `function`.
    pub user_data: *mut c_void,
    /// Values of a per-station bound, one row per component and one column per
    /// station.
    pub matrix: CoppMatrixViewF64,
}

/// Two-sided bound `min <= c <= max` of a limit.
///
/// Set both sides, or leave both at `COPP_BOUND_KIND_NONE` to set no limit;
/// a side without a limit takes an infinite value. The two sides need not be
/// symmetric. The header helpers `copp_signed_bound` and
/// `copp_signed_bound_symmetric` fill this struct.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoppSignedBound {
    /// Upper bound; values must be positive.
    pub max: CoppBound,
    /// Lower bound; values must be negative.
    pub min: CoppBound,
}

/// Kinematic limits on the motion of a space.
///
/// In the configuration space, from `copp_robot_config`, the velocity is
/// `dq/dt = q'(s) * ds/dt` and each field bounds every joint `i`:
///
/// | Field | Bound |
/// |---|---|
/// | `component_velocity` | `min_i <= dq_i/dt <= max_i` |
/// | `component_acceleration` | `min_i <= d^2q_i/dt^2 <= max_i` |
/// | `component_jerk` | `min_i <= d^3q_i/dt^3 <= max_i` |
///
/// A field whose sides are both `COPP_BOUND_KIND_NONE` sets no limit, so a
/// zero-initialized struct sets none. Start from one,
/// `struct CoppKinematicLimits limits = {0};`, and set the fields you need: a
/// struct declared without an initializer holds arbitrary values in its other
/// fields. The jerk field needs third derivatives of the path. Constraint rows
/// are added in the order velocity, acceleration, jerk.
///
/// Bound at least the velocity and the acceleration of every joint. Without
/// acceleration or torque limits, the speed jumps between neighboring stations,
/// for example from rest to full speed. When no limit bounds the motion at some
/// station, the solver returns an error.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoppKinematicLimits {
    /// Bounds on the velocity of each component.
    pub component_velocity: CoppSignedBound,
    /// Bounds on the acceleration of each component.
    pub component_acceleration: CoppSignedBound,
    /// Bounds on the jerk of each component.
    pub component_jerk: CoppSignedBound,
}

#[cfg(test)]
impl CoppKinematicLimits {
    // Limits with every field unset, as a zero-initialized C struct has them.
    pub(crate) fn unset() -> Self {
        let empty = CoppSliceF64 {
            data: ptr::null(),
            len: 0,
        };
        let none = CoppBound {
            kind: CoppBoundKind::None,
            value: 0.0,
            values: empty,
            breaks: empty,
            function: None,
            user_data: ptr::null_mut(),
            matrix: CoppMatrixViewF64::empty(),
        };
        let unset = CoppSignedBound {
            max: none,
            min: none,
        };
        Self {
            component_velocity: unset,
            component_acceleration: unset,
            component_jerk: unset,
        }
    }
}

/// Limits on the joint torques of a robot.
///
/// `torque` bounds `min_i <= tau_i <= max_i` for each joint `i`. The torques
/// come from the inverse dynamics of the robot, so the robot needs them when
/// the limits become constraint rows; `copp_point_mass_dynamics` gives
/// `tau = ddq`. Both sides at `COPP_BOUND_KIND_NONE` set no limit, so a
/// zero-initialized struct sets none.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoppTorqueLimits {
    /// Bounds on the torque of each joint.
    pub torque: CoppSignedBound,
}

// A function bound given from C.
#[derive(Clone, Copy)]
struct ForeignBound {
    function: BoundFn,
    user_data: *mut c_void,
}

// SAFETY: COPP calls the function only on threads that call into COPP with a
// limit set that holds the limit, and the C ABI contract of `CoppBound`
// requires the function and its user data to be usable from those threads.
unsafe impl Send for ForeignBound {}
// SAFETY: Same reasoning as `Send`.
unsafe impl Sync for ForeignBound {}

impl ForeignBound {
    fn call(&self, s: f64, out: &mut [f64]) {
        // SAFETY: The C ABI contract of `CoppBound` keeps `function` and
        // `user_data` valid while the limit exists; `out` holds `len` entries.
        let status = unsafe { (self.function)(self.user_data, s, out.as_mut_ptr(), out.len()) };
        if status != CoppStatus::Ok {
            record_callback_failure(status);
            out.fill(f64::NAN);
        }
    }

    fn into_bound(self) -> Bound {
        // The closure calls a method so that it captures the whole `Send`
        // struct rather than its raw-pointer field.
        Bound::from_fn(move |s, out| self.call(s, out))
    }
}

// Copy the values of a bound; a lack of memory is an error, not an abort.
fn copied(values: &[f64], name: &str) -> Result<Vec<f64>, CoppStatus> {
    let mut owned = try_reserve_vec(values.len()).map_err(|reason| {
        set_last_error_message(CoppStatus::AllocationFailed, format!("{name}: {reason}"));
        CoppStatus::AllocationFailed
    })?;
    owned.extend_from_slice(values);
    Ok(owned)
}

impl CoppBound {
    // The bound, or `None` for `COPP_BOUND_KIND_NONE`.
    //
    // SAFETY: Non-empty slices and matrix views must point to valid `double`
    // arrays.
    unsafe fn to_rust(self, name: &str) -> Result<Option<Bound>, CoppStatus> {
        let bound = match self.kind {
            CoppBoundKind::None => return Ok(None),
            CoppBoundKind::Constant => Bound::Constant(self.value),
            CoppBoundKind::PerComponent => {
                // SAFETY: The caller forwards the C ABI input-slice contract.
                let values = unsafe { self.values.as_slice()? };
                Bound::PerComponent(copied(values, name)?)
            }
            CoppBoundKind::Piecewise => {
                // SAFETY: Same input-slice contract as above.
                let breaks = unsafe { self.breaks.as_slice()? };
                // SAFETY: Same input-slice contract as above.
                let values = unsafe { self.values.as_slice()? };
                let bytes = breaks
                    .len()
                    .checked_add(values.len())
                    .and_then(|len| len.checked_mul(std::mem::size_of::<f64>()));
                check_alloc_bytes(bytes).map_err(|reason| {
                    set_last_error_message(
                        CoppStatus::AllocationFailed,
                        format!("{name}: {reason}"),
                    );
                    CoppStatus::AllocationFailed
                })?;
                Bound::piecewise(breaks, values).map_err(status_of)?
            }
            CoppBoundKind::Function => {
                let Some(function) = self.function else {
                    set_last_error_message(
                        CoppStatus::NullPointer,
                        format!("{name}: a function bound needs a non-null `function`"),
                    );
                    return Err(CoppStatus::NullPointer);
                };
                ForeignBound {
                    function,
                    user_data: self.user_data,
                }
                .into_bound()
            }
            CoppBoundKind::PerStation => {
                // SAFETY: The caller forwards the C ABI matrix-view contract.
                Bound::PerStation(unsafe { self.matrix.to_dmatrix()? })
            }
            other => {
                return Err(invalid(format!(
                    "{name}: kind = {} is not a valid CoppBoundKind value",
                    other.0
                )));
            }
        };
        Ok(Some(bound))
    }
}

impl CoppSignedBound {
    // The bound, or `None` when both sides are unset.
    //
    // SAFETY: Same contract as `CoppBound::to_rust`.
    unsafe fn to_rust(self, name: &str) -> Result<Option<SignedBound>, CoppStatus> {
        // SAFETY: The caller forwards the C ABI input contract.
        let max = unsafe { self.max.to_rust(name)? };
        // SAFETY: Same input contract as above.
        let min = unsafe { self.min.to_rust(name)? };
        match (max, min) {
            (None, None) => Ok(None),
            (Some(max), Some(min)) => Ok(Some(SignedBound { max, min })),
            _ => Err(invalid(format!(
                "{name}: set both `max` and `min`, or neither"
            ))),
        }
    }
}

// The kinematic limits behind a C pointer.
//
// SAFETY: A non-null `kinematic` must point to one valid `CoppKinematicLimits`
// whose non-empty slices and matrix views point to valid `double` arrays.
unsafe fn kinematic_limits(
    kinematic: *const CoppKinematicLimits,
) -> Result<KinematicLimits, CoppStatus> {
    if kinematic.is_null() {
        return Err(CoppStatus::NullPointer);
    }
    if !kinematic.is_aligned() {
        return Err(invalid(
            "`kinematic` is not aligned for CoppKinematicLimits",
        ));
    }
    // SAFETY: Checked for null and alignment above; the caller guarantees
    // validity.
    let c = unsafe { &*kinematic };
    let mut out = KinematicLimits::new();
    // SAFETY: The caller forwards the C ABI input contract.
    out.component_velocity = unsafe { c.component_velocity.to_rust("component_velocity")? };
    // SAFETY: Same input contract as above.
    out.component_acceleration =
        unsafe { c.component_acceleration.to_rust("component_acceleration")? };
    // SAFETY: Same input contract as above.
    out.component_jerk = unsafe { c.component_jerk.to_rust("component_jerk")? };
    Ok(out)
}

// The torque limits behind a C pointer.
//
// SAFETY: Same contract as `kinematic_limits`, for one `CoppTorqueLimits`.
unsafe fn torque_limits(torque: *const CoppTorqueLimits) -> Result<TorqueLimits, CoppStatus> {
    if torque.is_null() {
        return Err(CoppStatus::NullPointer);
    }
    if !torque.is_aligned() {
        return Err(invalid("`torque` is not aligned for CoppTorqueLimits"));
    }
    let mut out = TorqueLimits::new();
    // SAFETY: Checked for null and alignment above; the caller guarantees
    // validity.
    out.torque = unsafe { (*torque).torque.to_rust("torque")? };
    Ok(out)
}

// Run `body` as one C ABI call: clear the last error, catch panics, and
// return the status of the call.
pub(crate) fn guarded(body: impl FnOnce() -> Result<CoppStatus, CoppStatus>) -> CoppStatus {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(status)) | Ok(Err(status)) => status.into_ffi_status(),
        Err(payload) => panic_to_status(payload).into_ffi_status(),
    }
}

pub(crate) fn invalid(message: impl AsRef<str>) -> CoppStatus {
    set_last_error_message(CoppStatus::InvalidArgument, message);
    CoppStatus::InvalidArgument
}

pub(crate) fn status_of(error: CoppError) -> CoppStatus {
    CoppStatus::from(&error)
}

// The space that a C handle names. `config` is the configuration space of the
// robot at hand.
//
// A handle of another robot converts as it is, and the core rejects it by the
// id of its robot. A handle of this robot must name one of its spaces. A
// zero-initialized handle has the robot id `0` and names no space.
pub(crate) fn space_of(config: Space, space: CoppSpace) -> Result<Space, CoppStatus> {
    if space.robot == 0 {
        return Err(invalid(
            "the space handle names no space: get one from a robot, for example with copp_robot_config",
        ));
    }
    let handle = Space::from_parts(space.robot, space.index, space.components);
    if config.check_same_robot(handle, "CoppSpace").is_ok() && handle != config {
        return Err(invalid(SPACE_NOT_OF_ROBOT));
    }
    Ok(handle)
}

const SPACE_NOT_OF_ROBOT: &str = "the space handle does not name a space of this robot";

// Derivatives from C matrix views; an empty `0 x 0` `dddq` means none.
//
// SAFETY: Non-empty views must point to valid `double` arrays for their
// declared layouts.
unsafe fn derivatives(
    q: CoppMatrixViewF64,
    dq: CoppMatrixViewF64,
    ddq: CoppMatrixViewF64,
    dddq: CoppMatrixViewF64,
) -> Result<PathDerivatives, CoppStatus> {
    // SAFETY: The caller forwards the C ABI matrix-view contract.
    let q = unsafe { q.to_dmatrix()? };
    // SAFETY: Same matrix-view contract as above.
    let dq = unsafe { dq.to_dmatrix()? };
    // SAFETY: Same matrix-view contract as above.
    let ddq = unsafe { ddq.to_dmatrix()? };
    let dddq = if dddq.rows == 0 && dddq.cols == 0 {
        None
    } else {
        // SAFETY: Same matrix-view contract as above.
        Some(unsafe { dddq.to_dmatrix()? })
    };
    Ok(PathDerivatives {
        q,
        dq: Some(dq),
        ddq: Some(ddq),
        dddq,
    })
}

// Check an output handle location and set it to null.
pub(crate) fn handle_out<T>(out: *mut *mut T) -> Result<ptr::NonNull<*mut T>, CoppStatus> {
    let out = checked_out_ptr(out)?;
    // SAFETY: `out` was validated by `checked_out_ptr`.
    unsafe { out.as_ptr().write(ptr::null_mut()) };
    Ok(out)
}

// Whether `callback` is `copp_point_mass_dynamics`. A caller on Windows that
// links the DLL without `dllimport` passes the address of an import thunk
// instead, which is not recognized: the callback then gives the same torques.
fn is_point_mass(callback: InverseDynamicsFn) -> bool {
    ptr::fn_addr_eq(callback, copp_point_mass_dynamics as InverseDynamicsFn)
}

// The handle of `robot`, with the dynamics of a C callback when one is given.
// `copp_point_mass_dynamics` becomes the point masses of the core, which
// compute the torques without calling back.
pub(crate) fn robot_handle(
    robot: Robot,
    inverse_dynamics: CoppInverseDynamicsFn,
    inverse_dynamics_user_data: *mut c_void,
) -> Result<*mut CoppRobot, CoppStatus> {
    let robot = match inverse_dynamics {
        Some(callback) if is_point_mass(callback) => {
            let dim = robot.dim();
            robot
                .with_dynamics(PointMass::new(dim))
                .map_err(status_of)?
        }
        Some(callback) => {
            let dynamics = ForeignDynamics {
                dim: robot.dim(),
                callback,
                user_data: inverse_dynamics_user_data,
            };
            robot.with_dynamics(dynamics).map_err(status_of)?
        }
        None => robot,
    };
    Ok(RobotCell::into_handle(Arc::new(robot)))
}

/// Create a robot model with `dim` joints.
///
/// `inverse_dynamics` gives the joint torques: COPP calls it with
/// `inverse_dynamics_user_data` whenever it needs them, for torque limits and
/// for torque objectives. Pass `copp_point_mass_dynamics` for unit point
/// masses, `tau = ddq`. A null `inverse_dynamics` gives a robot without joint
/// torques: torque limits and torque objectives on its paths return
/// `COPP_STATUS_SOLVER_INVALID_INPUT`. The dynamics are fixed for the life of
/// the robot.
///
/// The model describes the machine; a path describes where it goes, and a
/// limit set describes how fast it may move. `copp_robot_track_path` and
/// `copp_robot_track_derivatives` put a path on a grid of stations, and
/// `copp_limit_set_create` starts the limits.
///
/// On success, `*out_robot` receives a non-null handle that must be released
/// with `copp_robot_free`.
///
/// # Example
/// The example below creates two three-joint robots: one whose torque is the
/// acceleration times the inertia of each joint, given by a callback that
/// reads the inertias from its user data, and one of unit point masses.
///
/// ```c
/// static enum CoppStatus inertia_dynamics(
///     void *user_data,
///     size_t dim,
///     const double *q,
///     const double *dq,
///     const double *ddq,
///     double *tau)
/// {
///     const double *inertia = user_data;
///     for (size_t i = 0; i < dim; ++i) {
///         tau[i] = inertia[i] * ddq[i];
///     }
///     return COPP_STATUS_OK;
/// }
///
/// double inertia[3] = {2.0, 1.5, 0.5};
/// struct CoppRobot *robot = NULL;
/// struct CoppRobot *point_masses = NULL;
/// check(copp_robot_create(3, inertia_dynamics, inertia, &robot));
/// check(copp_robot_create(3, copp_point_mass_dynamics, NULL, &point_masses));
/// ```
///
/// # Safety
/// `out_robot` must be valid for one `CoppRobot*` write. `inverse_dynamics`,
/// when non-null, must not unwind, must write a `dim`-element `tau` vector when
/// returning `COPP_STATUS_OK`, and must be callable from every thread that uses
/// the robot or its path instances. It and `inverse_dynamics_user_data` must
/// remain valid until the robot handle and every path instance of the robot
/// are released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_robot_create(
    dim: usize,
    inverse_dynamics: CoppInverseDynamicsFn,
    inverse_dynamics_user_data: *mut c_void,
    out_robot: *mut *mut CoppRobot,
) -> CoppStatus {
    guarded(|| {
        let out_robot = handle_out(out_robot)?;
        if dim == 0 {
            return Err(invalid("robot dimension must be positive"));
        }
        check_alloc_bytes(dim.checked_mul(24 * std::mem::size_of::<f64>()))
            .map_err(|reason| invalid(format!("robot dimension {dim} is too large: {reason}")))?;
        let robot = Robot::new(dim).map_err(status_of)?;
        let handle = robot_handle(robot, inverse_dynamics, inverse_dynamics_user_data)?;
        // SAFETY: `out_robot` was validated by `handle_out`.
        unsafe { out_robot.as_ptr().write(handle) };
        Ok(CoppStatus::Ok)
    })
}

/// Return the number of joints of a robot.
///
/// # Safety
/// `robot` must be a live handle returned by `copp_robot_create`. `out_dim`
/// must be valid for one `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_robot_dim(
    robot: *const CoppRobot,
    out_dim: *mut usize,
) -> CoppStatus {
    guarded(|| {
        let out_dim = checked_out_ptr(out_dim)?;
        // SAFETY: The C ABI contract requires `robot` to be a live handle.
        let robot = unsafe { CoppRobot::read(robot)? };
        // SAFETY: `out_dim` was validated by `checked_out_ptr`.
        unsafe { out_dim.as_ptr().write(robot.dim()) };
        Ok(CoppStatus::Ok)
    })
}

/// Return the configuration space of a robot: the coordinates it drives.
///
/// Pass the handle to the functions that take a space, such as
/// `copp_robot_track_path` and `copp_limit_set_add_kinematic`. Its components
/// are the joints.
///
/// # Safety
/// `robot` must be a live handle returned by `copp_robot_create`. `out_space`
/// must be valid for one `CoppSpace` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_robot_config(
    robot: *const CoppRobot,
    out_space: *mut CoppSpace,
) -> CoppStatus {
    guarded(|| {
        let out_space = checked_out_ptr(out_space)?;
        // SAFETY: The C ABI contract requires `robot` to be a live handle.
        let robot = unsafe { CoppRobot::read(robot)? };
        // SAFETY: `out_space` was validated by `checked_out_ptr`.
        unsafe {
            out_space
                .as_ptr()
                .write(CoppSpace::from_rust(robot.config()))
        };
        Ok(CoppStatus::Ok)
    })
}

/// Create a path instance: the path `path` of a robot on the stations `s`.
///
/// `path` gives the path in `space`: in the configuration space, from
/// `copp_robot_config`, it gives the joint positions `q(s)`. `s` must be
/// finite, strictly increasing, non-empty, and within the parameter range of
/// the path. COPP evaluates the path at the stations up to second order here,
/// and up to third order when a jerk limit first needs it; jerk limits need a
/// path with third derivatives.
///
/// The instance holds no limits: `copp_path_instance_generate_constraints`
/// turns a limit set into constraint rows on its stations. It shares the robot
/// and the path, so both handles can be released before the instance. On
/// success, `*out_instance` receives a non-null handle that must be released
/// with `copp_path_instance_free`.
///
/// # Example
/// The example below tracks a path on `n` stations, turns the limits of a
/// limit set into constraint rows, and describes a TOPP2 problem on both.
///
/// ```c
/// struct CoppSpace joints = {0};
/// struct CoppPathInstance *instance = NULL;
/// struct CoppConstraints *constraints = NULL;
/// check(copp_robot_config(robot, &joints));
/// check(copp_robot_track_path(
///     robot, joints, path, (struct CoppSliceF64){s, n}, &instance));
/// check(copp_path_instance_generate_constraints(instance, limits, &constraints));
/// struct Topp2Problem problem = {instance, constraints, 0, n - 1, 0.0, 0.0};
/// ```
///
/// # Safety
/// `robot` and `path` must be live handles. `s.data` must be valid for `s.len`
/// reads when non-empty. `out_instance` must be valid for one
/// `CoppPathInstance*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_robot_track_path(
    robot: *const CoppRobot,
    space: CoppSpace,
    path: *const CoppPath,
    s: CoppSliceF64,
    out_instance: *mut *mut CoppPathInstance,
) -> CoppStatus {
    guarded(|| {
        let out_instance = handle_out(out_instance)?;
        // SAFETY: The C ABI contract requires `robot` to be a live handle.
        let robot = unsafe { CoppRobot::read(robot)? };
        // SAFETY: The C ABI contract requires `path` to be a live handle.
        let path = unsafe { CoppPath::path(path)? };
        // SAFETY: The C ABI contract covers the input slice.
        let s = unsafe { s.as_slice()? };
        let space = space_of(robot.config(), space)?;
        let source = PathSource::Path(path.shared());
        let instance = with_callback_scope(|| robot.track_shared(space, source, s), status_of)?;
        // SAFETY: `out_instance` was validated by `handle_out`.
        unsafe {
            out_instance
                .as_ptr()
                .write(InstanceCell::into_handle(instance))
        };
        Ok(CoppStatus::Ok)
    })
}

/// Create a path instance from derivatives sampled at the stations `s`.
///
/// `q`, `dq`, and `ddq` hold the path in `space` and its first two derivatives
/// with respect to `s`, as `dim x N` matrices with one column per station,
/// where `N = s.len`. `dddq` holds the third derivative in the same shape;
/// pass an empty `0 x 0` view when it is not available, and jerk limits are
/// then rejected. Contiguous column-major input is the fast path; other valid
/// layouts are copied once. The values are copied, and the instance evaluates
/// the path only at its stations.
///
/// Otherwise this matches `copp_robot_track_path`.
///
/// # Safety
/// `robot` must be a live handle. Non-empty views must point to valid `double`
/// arrays for their declared layouts, and `s.data` must be valid for `s.len`
/// reads when non-empty. `out_instance` must be valid for one
/// `CoppPathInstance*` write.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn copp_robot_track_derivatives(
    robot: *const CoppRobot,
    space: CoppSpace,
    q: CoppMatrixViewF64,
    dq: CoppMatrixViewF64,
    ddq: CoppMatrixViewF64,
    dddq: CoppMatrixViewF64,
    s: CoppSliceF64,
    out_instance: *mut *mut CoppPathInstance,
) -> CoppStatus {
    guarded(|| {
        let out_instance = handle_out(out_instance)?;
        // SAFETY: The C ABI contract requires `robot` to be a live handle.
        let robot = unsafe { CoppRobot::read(robot)? };
        // SAFETY: The C ABI contract covers the matrix views.
        let source = unsafe { derivatives(q, dq, ddq, dddq)? };
        // SAFETY: The C ABI contract covers the input slice.
        let s = unsafe { s.as_slice()? };
        let space = space_of(robot.config(), space)?;
        let instance =
            with_callback_scope(|| robot.track_shared(space, source.into(), s), status_of)?;
        // SAFETY: `out_instance` was validated by `handle_out`.
        unsafe {
            out_instance
                .as_ptr()
                .write(InstanceCell::into_handle(instance))
        };
        Ok(CoppStatus::Ok)
    })
}

/// Release a robot handle created by `copp_robot_create`.
///
/// Passing null is allowed and has no effect. Path instances of the robot keep
/// the model alive until they are released.
///
/// # Safety
/// `robot` must either be null or a handle returned by `copp_robot_create` that
/// has not already been released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_robot_free(robot: *mut CoppRobot) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires `robot` to be null or live.
        unsafe { RobotCell::free(robot, "CoppRobot") };
    }));
}

/// Create a limit set without limits, for the paths of `robot`.
///
/// A limit set holds limits in physical terms: how fast a machine, a tool, or
/// a process may move. `copp_limit_set_add_kinematic` bounds the motion in one
/// space of the robot, and `copp_limit_set_add_dynamic` bounds the torque.
/// Limits may overlap: each one gives its own constraint rows, so the stricter
/// limit holds.
///
/// A set belongs to one robot, but it knows no path and no station, so it
/// serves any number of paths of this robot. It becomes constraint rows on the
/// stations of a path instance in one of two ways:
///
/// - `copp_path_instance_generate_constraints` creates the constraint rows of
///   one path;
/// - `copp_constraints_add_limits` adds rows to existing constraint rows, for
///   new stations after the last one or for stations that are there already.
///
/// The set does not keep the robot: the robot handle can be released while the
/// set is in use. On success, `*out_limits` receives a non-null handle that
/// must be released with `copp_limit_set_free`.
///
/// # Example
/// The example below bounds the velocity, the acceleration, and the torque of
/// three joints, and turns the limits into the constraint rows of a path.
///
/// ```c
/// double vmax[] = {1.0, 1.0, 2.0};
/// double vmin[] = {-1.0, -1.0, -2.0};
/// struct CoppSpace joints = {0};
/// struct CoppKinematicLimits kinematic = {0};
/// struct CoppTorqueLimits torque = {0};
/// struct CoppLimitSet *limits = NULL;
/// struct CoppConstraints *constraints = NULL;
///
/// check(copp_robot_config(robot, &joints));
/// check(copp_limit_set_create(robot, &limits));
/// kinematic.component_velocity = copp_signed_bound(
///     copp_bound_per_component(vmax, 3), copp_bound_per_component(vmin, 3));
/// kinematic.component_acceleration = copp_signed_bound_symmetric(4.0);
/// check(copp_limit_set_add_kinematic(limits, joints, &kinematic));
/// torque.torque = copp_signed_bound_symmetric(50.0);
/// check(copp_limit_set_add_dynamic(limits, &torque));
///
/// check(copp_path_instance_generate_constraints(instance, limits, &constraints));
/// ```
///
/// # Safety
/// `robot` must be a live handle returned by `copp_robot_create`. `out_limits`
/// must be valid for one `CoppLimitSet*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_limit_set_create(
    robot: *const CoppRobot,
    out_limits: *mut *mut CoppLimitSet,
) -> CoppStatus {
    guarded(|| {
        let out_limits = handle_out(out_limits)?;
        // SAFETY: The C ABI contract requires `robot` to be a live handle.
        let robot = unsafe { CoppRobot::read(robot)? };
        let state = LimitSetState {
            config: robot.config(),
            set: LimitSet::new(&robot),
        };
        // SAFETY: `out_limits` was validated by `handle_out`.
        unsafe { out_limits.as_ptr().write(LimitSetCell::into_handle(state)) };
        Ok(CoppStatus::Ok)
    })
}

/// Add kinematic limits on the motion in `space` to a limit set.
///
/// `space` selects the space whose motion `kinematic` bounds: for the
/// configuration space, from `copp_robot_config`, the components are the
/// joints. See `CoppKinematicLimits` for the fields.
///
/// Mistakes that need no station are reported here: a space of another robot,
/// a bound with the wrong number of values, an upper value that is not
/// positive, a lower value that is not negative, or `NaN`. The others are
/// reported when the set becomes constraint rows: a piecewise bound that does
/// not cover the stations, a matrix without one column per station, or a wrong
/// value from a function. On error the set is unchanged.
///
/// # Safety
/// `limits` must be a live handle. `kinematic` must point to one valid
/// `CoppKinematicLimits` whose non-empty slices and matrix views point to valid
/// `double` arrays for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_limit_set_add_kinematic(
    limits: *mut CoppLimitSet,
    space: CoppSpace,
    kinematic: *const CoppKinematicLimits,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract covers `kinematic`, its slices, and its
        // matrix views.
        let kinematic = unsafe { kinematic_limits(kinematic)? };
        // SAFETY: The C ABI contract requires `limits` to be a live handle.
        let mut limits = unsafe { CoppLimitSet::write(limits)? };
        let space = space_of(limits.config, space)?;
        limits
            .set
            .add_kinematic(space, kinematic)
            .map_err(status_of)?;
        Ok(CoppStatus::Ok)
    })
}

/// Add limits on the joint torques to a limit set.
///
/// `torque` bounds the torques that the dynamics of the robot give; see
/// `CoppTorqueLimits`. A bound must have one value per joint. As with
/// `copp_limit_set_add_kinematic`, mistakes that need no station are reported
/// here, and on error the set is unchanged.
///
/// # Safety
/// `limits` must be a live handle. `torque` must point to one valid
/// `CoppTorqueLimits` whose non-empty slices and matrix views point to valid
/// `double` arrays for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_limit_set_add_dynamic(
    limits: *mut CoppLimitSet,
    torque: *const CoppTorqueLimits,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract covers `torque`, its slices, and its
        // matrix views.
        let torque = unsafe { torque_limits(torque)? };
        // SAFETY: The C ABI contract requires `limits` to be a live handle.
        let mut limits = unsafe { CoppLimitSet::write(limits)? };
        limits.set.add_dynamic(torque).map_err(status_of)?;
        Ok(CoppStatus::Ok)
    })
}

/// Report whether a limit set has no limits.
///
/// # Safety
/// `limits` must be a live handle. `out_is_empty` must be valid for one `bool`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_limit_set_is_empty(
    limits: *const CoppLimitSet,
    out_is_empty: *mut bool,
) -> CoppStatus {
    guarded(|| {
        let out_is_empty = checked_out_ptr(out_is_empty)?;
        // SAFETY: The C ABI contract requires `limits` to be a live handle.
        let is_empty = unsafe { CoppLimitSet::read(limits)? }.set.is_empty();
        // SAFETY: `out_is_empty` was validated by `checked_out_ptr`.
        unsafe { out_is_empty.as_ptr().write(is_empty) };
        Ok(CoppStatus::Ok)
    })
}

/// Create a limit set with the limits of another one.
///
/// The two sets are independent afterwards: adding a limit to one leaves the
/// other unchanged. For example, keep the limits of the machine in one set, and
/// add the limits of each process to a clone of it. A function bound is shared:
/// its `function` and `user_data` must remain valid until both sets are
/// released.
///
/// On success, `*out_limits` receives a non-null handle that must be released
/// with `copp_limit_set_free`.
///
/// # Safety
/// `limits` must be a live handle. `out_limits` must be valid for one
/// `CoppLimitSet*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_limit_set_clone(
    limits: *const CoppLimitSet,
    out_limits: *mut *mut CoppLimitSet,
) -> CoppStatus {
    guarded(|| {
        let out_limits = handle_out(out_limits)?;
        // SAFETY: The C ABI contract requires `limits` to be a live handle.
        let limits = unsafe { CoppLimitSet::read(limits)? };
        let state = LimitSetState {
            config: limits.config,
            set: limits.set.clone(),
        };
        // SAFETY: `out_limits` was validated by `handle_out`.
        unsafe { out_limits.as_ptr().write(LimitSetCell::into_handle(state)) };
        Ok(CoppStatus::Ok)
    })
}

/// Release a limit set handle.
///
/// Passing null is allowed and has no effect. Constraint rows created from the
/// set are not affected.
///
/// # Safety
/// `limits` must either be null or a live handle that has not already been
/// released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_limit_set_free(limits: *mut CoppLimitSet) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires `limits` to be null or live.
        unsafe { LimitSetCell::free(limits, "CoppLimitSet") };
    }));
}

// Write one value read from the instance of `instance` to `out`.
fn instance_value<T>(
    instance: *const CoppPathInstance,
    out: *mut T,
    read: impl FnOnce(&PathInstance<'static>) -> T,
) -> CoppStatus {
    guarded(|| {
        let out = checked_out_ptr(out)?;
        // SAFETY: The C ABI contract requires `instance` to be a live handle.
        let value = read(&*unsafe { CoppPathInstance::read(instance)? });
        // SAFETY: `out` was validated by `checked_out_ptr`.
        unsafe { out.as_ptr().write(value) };
        Ok(CoppStatus::Ok)
    })
}

/// Number the stations of a path instance from `idx_s_start` on, instead of
/// from zero.
///
/// Station ids say where the path lies within a longer one, whose constraint
/// rows grow batch by batch: `copp_constraints_add_limits` puts the rows at
/// these ids. For the batch after the last one, pass the value that
/// `copp_constraints_idx_s_end` returns.
///
/// Call it right after the instance is created. Constraint rows keep the ids
/// they were created with, so renumbering an instance afterwards does not move
/// its rows. On error the instance is unchanged.
///
/// # Example
/// The example below adds the next batch of stations of a long path to its
/// constraint rows.
///
/// ```c
/// size_t next = 0;
/// struct CoppPathInstance *batch = NULL;
/// check(copp_constraints_idx_s_end(constraints, &next));
/// check(copp_robot_track_path(
///     robot, joints, path, (struct CoppSliceF64){s_batch, n_batch}, &batch));
/// check(copp_path_instance_set_idx_s_start(batch, next));
/// check(copp_constraints_add_limits(constraints, limits, batch));
/// ```
///
/// # Safety
/// `instance` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_set_idx_s_start(
    instance: *mut CoppPathInstance,
    idx_s_start: usize,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract requires `instance` to be a live handle.
        unsafe { CoppPathInstance::write(instance)? }
            .set_idx_s_start(idx_s_start)
            .map_err(status_of)?;
        Ok(CoppStatus::Ok)
    })
}

/// Set the tolerance of the path-regularity check that solver problems run on
/// a path instance.
///
/// `tol` must be nonnegative; positive infinity disables the check. On error
/// the instance is unchanged.
///
/// # Safety
/// `instance` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_set_path_regularity_tol(
    instance: *mut CoppPathInstance,
    tol: f64,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract requires `instance` to be a live handle.
        unsafe { CoppPathInstance::write(instance)? }
            .set_path_regularity_tol(tol)
            .map_err(status_of)?;
        Ok(CoppStatus::Ok)
    })
}

/// Return the tolerance of the path-regularity check that solver problems run
/// on a path instance.
///
/// # Safety
/// `instance` must be a live handle. `out_tol` must be valid for one `double`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_path_regularity_tol(
    instance: *const CoppPathInstance,
    out_tol: *mut f64,
) -> CoppStatus {
    instance_value(instance, out_tol, |instance| instance.path_regularity_tol())
}

/// Return the number of joints of the robot of a path instance.
///
/// # Safety
/// `instance` must be a live handle. `out_dim` must be valid for one `size_t`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_dim(
    instance: *const CoppPathInstance,
    out_dim: *mut usize,
) -> CoppStatus {
    instance_value(instance, out_dim, |instance| instance.robot().dim())
}

/// Return the space the path of an instance is given in.
///
/// # Safety
/// `instance` must be a live handle. `out_space` must be valid for one
/// `CoppSpace` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_source(
    instance: *const CoppPathInstance,
    out_space: *mut CoppSpace,
) -> CoppStatus {
    instance_value(instance, out_space, |instance| {
        CoppSpace::from_rust(instance.source())
    })
}

/// Return the number of stations of a path instance, at least one.
///
/// # Safety
/// `instance` must be a live handle. `out_len` must be valid for one `size_t`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_len(
    instance: *const CoppPathInstance,
    out_len: *mut usize,
) -> CoppStatus {
    instance_value(instance, out_len, |instance| instance.len())
}

/// Return the station id of the first station of a path instance.
///
/// It is zero, unless `copp_path_instance_set_idx_s_start` set another one. The
/// stations have the ids `[idx_s_start, idx_s_start + len)`.
///
/// # Safety
/// `instance` must be a live handle. `out_idx_s_start` must be valid for one
/// `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_idx_s_start(
    instance: *const CoppPathInstance,
    out_idx_s_start: *mut usize,
) -> CoppStatus {
    instance_value(instance, out_idx_s_start, |instance| instance.idx_s_start())
}

/// Export the path parameters of the stations of a path instance, in
/// increasing order.
///
/// On success, `out_s` owns a COPP-allocated vector that must be released with
/// `copp_vec_f64_free`.
///
/// # Safety
/// `instance` must be a live handle. `out_s` must be valid for one `CoppVecF64`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_s(
    instance: *const CoppPathInstance,
    out_s: *mut CoppVecF64,
) -> CoppStatus {
    guarded(|| {
        let out_s = CoppVecF64::out_ptr(out_s)?;
        // SAFETY: `out_s` was validated by `out_ptr`.
        unsafe { CoppVecF64::write_empty_to(out_s) };
        // SAFETY: The C ABI contract requires `instance` to be a live handle.
        let instance = unsafe { CoppPathInstance::read(instance)? };
        let s = copied(instance.s(), "s")?;
        // SAFETY: Same checked output location as above.
        unsafe { CoppVecF64::write_vec_to(out_s, s) };
        Ok(CoppStatus::Ok)
    })
}

/// Evaluate the path of an instance at the parameters `s`, in `space`.
///
/// The four outputs receive `dim x s.len` column-major matrices with the
/// position and its first three derivatives with respect to `s`. For example,
/// after solving, evaluate the configuration space on a time grid to get the
/// commands of every axis. `s` needs no order. A parameter must lie within the
/// source of the instance: within the range of a path, or on a station of
/// sampled derivatives. When the source has no third derivative, `out_dddq`
/// receives an empty matrix. Every output must be released with
/// `copp_matrix_f64_free`.
///
/// # Safety
/// `instance` must be a live handle. `s.data` must be valid for `s.len` reads
/// when non-empty. Every output pointer must be valid for one `CoppMatrixF64`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_eval(
    instance: *const CoppPathInstance,
    space: CoppSpace,
    s: CoppSliceF64,
    out_q: *mut CoppMatrixF64,
    out_dq: *mut CoppMatrixF64,
    out_ddq: *mut CoppMatrixF64,
    out_dddq: *mut CoppMatrixF64,
) -> CoppStatus {
    guarded(|| {
        let outs = [
            CoppMatrixF64::out_ptr(out_q)?,
            CoppMatrixF64::out_ptr(out_dq)?,
            CoppMatrixF64::out_ptr(out_ddq)?,
            CoppMatrixF64::out_ptr(out_dddq)?,
        ];
        check_distinct_outs(&outs)?;
        for out in outs {
            // SAFETY: Output pointers were checked for null, alignment, and aliasing.
            unsafe { CoppMatrixF64::write_empty_to(out) };
        }
        // SAFETY: The C ABI contract requires `instance` to be a live handle.
        let instance = unsafe { CoppPathInstance::read(instance)? };
        // SAFETY: The C ABI contract covers the input slice.
        let s = unsafe { s.as_slice()? };
        let space = space_of(instance.robot().config(), space)?;
        let d = with_callback_scope(|| instance.eval(space, s), status_of)?;
        let (Some(dq), Some(ddq)) = (d.dq, d.ddq) else {
            return Err(CoppStatus::PathDimensionMismatch);
        };
        // SAFETY: All output locations were checked and initialized above.
        unsafe {
            CoppMatrixF64::write_matrix_to(outs[0], d.q)?;
            CoppMatrixF64::write_matrix_to(outs[1], dq)?;
            CoppMatrixF64::write_matrix_to(outs[2], ddq)?;
            if let Some(dddq) = d.dddq {
                CoppMatrixF64::write_matrix_to(outs[3], dddq)?;
            }
        }
        Ok(CoppStatus::Ok)
    })
}

/// Check the regularity of the path of an instance over the stations
/// `[idx_s_start, idx_s_final]` for `order` `2` or `3`, with tolerance `tol`.
///
/// A second-order problem needs a path with a continuous first derivative and
/// a bounded second derivative; a third-order problem also needs a continuous
/// second derivative. The solvers see the derivatives only at the stations, so
/// both requirements are tested interval by interval: the trapezoidal step of
/// the next derivative must reproduce the change across the interval, within
/// `tol` times the derivative scale. The third-order test needs the third
/// derivative, which the instance has once a jerk limit needed it, or when the
/// sampled derivatives include it; otherwise only the second-order test runs.
///
/// Solver problems that have the path instance run this check by themselves,
/// with the tolerance of `copp_path_instance_path_regularity_tol`. Call it for
/// a problem that reads the constraint rows alone. On failure, the last error
/// message names the interval and the remedy.
///
/// # Safety
/// `instance` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_check_path_regularity(
    instance: *const CoppPathInstance,
    idx_s_start: usize,
    idx_s_final: usize,
    order: u8,
    tol: f64,
) -> CoppStatus {
    guarded(|| {
        let Some(s_len) = idx_s_final
            .checked_sub(idx_s_start)
            .and_then(|d| d.checked_add(1))
        else {
            return Err(invalid(format!(
                "idx_s_final ({idx_s_final}) must be >= idx_s_start ({idx_s_start})"
            )));
        };
        // SAFETY: The C ABI contract requires `instance` to be a live handle.
        unsafe { CoppPathInstance::read(instance)? }
            .check_path_regularity(idx_s_start, s_len, order, tol)
            .map_err(status_of)?;
        Ok(CoppStatus::Ok)
    })
}

/// Compute the torque coefficients of the robot dynamics on the stations
/// `[idx_s_start, idx_s_start + len)` of a path instance.
///
/// A solver problem that has the path instance takes the coefficients by
/// itself. Call this when a COPP problem reads the constraint rows alone and
/// an objective uses torque, and set the result as `torque_coefficients` of
/// the problem. Coefficients that a torque limit computed are copied from the
/// instance; the others are computed from the robot dynamics.
///
/// On success, `*out_coefficients` receives a non-null handle that must be
/// released with `copp_torque_coefficients_free`.
///
/// # Safety
/// `instance` must be a live handle. `out_coefficients` must be valid for one
/// `CoppTorqueCoefficients*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_torque_coefficients(
    instance: *const CoppPathInstance,
    idx_s_start: usize,
    len: usize,
    out_coefficients: *mut *mut CoppTorqueCoefficients,
) -> CoppStatus {
    guarded(|| {
        let out_coefficients = handle_out(out_coefficients)?;
        // SAFETY: The C ABI contract requires `instance` to be a live handle.
        let instance = unsafe { CoppPathInstance::read(instance)? };
        let coefficients =
            with_callback_scope(|| instance.torque_coefficients(idx_s_start, len), status_of)?;
        // SAFETY: `out_coefficients` was validated by `handle_out`.
        unsafe {
            out_coefficients
                .as_ptr()
                .write(TorqueCell::into_handle(coefficients));
        }
        Ok(CoppStatus::Ok)
    })
}

/// Turn the limits of a limit set into constraint rows on every station of a
/// path instance.
///
/// The rows carry the station ids of the instance and refer to neither the
/// instance nor the limit set. Give a solver problem both the instance and the
/// rows: it then checks that the path can be time-parameterized, and its
/// objectives may use the torque. From the rows alone, it reads only the rows.
///
/// To add further limits to the rows, or the stations of the next path, use
/// `copp_constraints_add_limits`, which also lists the errors.
///
/// On success, `*out_constraints` receives a non-null handle that must be
/// released with `copp_constraints_free`.
///
/// # Example
/// The example below creates the constraint rows of a path and solves a TOPP2
/// problem on it.
///
/// ```c
/// struct CoppConstraints *constraints = NULL;
/// struct Topp2RaOptions options;
/// struct CoppVecF64 a = {0};
///
/// check(copp_path_instance_generate_constraints(instance, limits, &constraints));
/// struct Topp2Problem problem = {instance, constraints, 0, n - 1, 0.0, 0.0};
/// check(topp2_ra_default_options(&options));
/// check(topp2_ra(problem, options, &a));
/// ```
///
/// # Safety
/// `instance` and `limits` must be live handles. `out_constraints` must be
/// valid for one `CoppConstraints*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_generate_constraints(
    instance: *const CoppPathInstance,
    limits: *const CoppLimitSet,
    out_constraints: *mut *mut CoppConstraints,
) -> CoppStatus {
    guarded(|| {
        let out_constraints = handle_out(out_constraints)?;
        // SAFETY: The C ABI contract requires `instance` to be a live handle.
        let instance = unsafe { CoppPathInstance::read(instance)? };
        // SAFETY: The C ABI contract requires `limits` to be a live handle.
        let limits = unsafe { CoppLimitSet::read(limits)? };
        let rows = with_callback_scope(|| instance.generate_constraints(&limits.set), status_of)?;
        // SAFETY: `out_constraints` was validated by `handle_out`.
        unsafe {
            out_constraints
                .as_ptr()
                .write(ConstraintsCell::into_handle(rows));
        }
        Ok(CoppStatus::Ok)
    })
}

/// Release a path instance handle.
///
/// Passing null is allowed and has no effect. Constraint rows created on the
/// instance are not affected.
///
/// # Safety
/// `instance` must either be null or a live handle that has not already been
/// released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_path_instance_free(instance: *mut CoppPathInstance) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires `instance` to be null or live.
        unsafe { InstanceCell::free(instance, "CoppPathInstance") };
    }));
}

/// Create empty constraint rows with room for `capacity` stations.
///
/// Add stations with `copp_constraints_append_s` and rows with
/// `copp_constraints_add_raw_*`, or add the stations of a path instance with
/// the rows of a limit set with `copp_constraints_add_limits`. On success,
/// `*out_constraints` receives a non-null handle that must be released with
/// `copp_constraints_free`.
///
/// # Example
/// The example below writes the rows `a <= 4` and `|b| <= 2` of one coordinate
/// on three stations by hand.
///
/// ```c
/// double s[] = {0.0, 0.5, 1.0};
/// double amax[] = {4.0, 4.0, 4.0};
/// double acc_a[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
/// double acc_b[] = {1.0, -1.0, 1.0, -1.0, 1.0, -1.0};
/// double acc_max[] = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
/// struct CoppConstraints *rows = NULL;
/// check(copp_constraints_create(3, &rows));
/// check(copp_constraints_append_s(rows, (struct CoppSliceF64){s, 3}));
/// check(copp_constraints_add_raw_1st(rows, 0, COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(amax, 1, 3)));
/// check(copp_constraints_add_raw_2nd(
///     rows,
///     0,
///     COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_a, 2, 3),
///     COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_b, 2, 3),
///     COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_max, 2, 3)));
/// ```
///
/// # Safety
/// `out_constraints` must be valid for one `CoppConstraints*` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_create(
    capacity: usize,
    out_constraints: *mut *mut CoppConstraints,
) -> CoppStatus {
    guarded(|| {
        let out_constraints = handle_out(out_constraints)?;
        let rows =
            Constraints::with_capacity(capacity).map_err(|error| invalid(error.to_string()))?;
        // SAFETY: `out_constraints` was validated by `handle_out`.
        unsafe {
            out_constraints
                .as_ptr()
                .write(ConstraintsCell::into_handle(rows));
        }
        Ok(CoppStatus::Ok)
    })
}

/// Append strictly increasing stations to constraint rows.
///
/// Empty input is a no-op. Non-empty input must be finite, strictly
/// increasing, and start after the last station.
///
/// # Safety
/// `constraints` must be a live handle. `s.data` must be valid for `s.len`
/// reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_append_s(
    constraints: *mut CoppConstraints,
    s: CoppSliceF64,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract covers the input slice.
        let s = unsafe { s.as_slice()? };
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        unsafe { CoppConstraints::write(constraints)? }
            .with_s(s)
            .map_err(|error| CoppStatus::from(&error))?;
        Ok(CoppStatus::Ok)
    })
}

/// Add first-order rows over existing stations.
///
/// `amax` is an `R x N` matrix. For each station column, COPP reduces the `R`
/// rows to their minimum and tightens the first-order bound
/// `a <= min_r amax[r, station]` on stations `idx_s .. idx_s + N`. Contiguous
/// column-major input is the fast path; other valid layouts are copied once.
///
/// # Safety
/// `constraints` must be a live handle. Non-empty views must point to valid
/// `double` arrays for their declared layouts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_add_raw_1st(
    constraints: *mut CoppConstraints,
    idx_s: usize,
    amax: CoppMatrixViewF64,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract covers the matrix view.
        let amax = unsafe { amax.as_input_matrix()? };
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        unsafe { CoppConstraints::write(constraints)? }
            .with_constraint_1order(&amax.as_view(), idx_s)
            .map_err(|error| CoppStatus::from(&error))?;
        Ok(CoppStatus::Ok)
    })
}

/// Add second-order inequality rows over existing stations.
///
/// The matrices have the same shape `R x N`. Each row stores one inequality
/// `acc_a * a + acc_b * b <= acc_max` on stations `idx_s .. idx_s + N`;
/// negate a row to write a lower bound. Contiguous column-major input is the
/// fast path; other valid layouts are copied once.
///
/// # Safety
/// `constraints` must be a live handle. Non-empty views must point to valid
/// `double` arrays for their declared layouts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_add_raw_2nd(
    constraints: *mut CoppConstraints,
    idx_s: usize,
    acc_a: CoppMatrixViewF64,
    acc_b: CoppMatrixViewF64,
    acc_max: CoppMatrixViewF64,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract covers the matrix views.
        let (acc_a, acc_b, acc_max) = unsafe {
            (
                acc_a.as_input_matrix()?,
                acc_b.as_input_matrix()?,
                acc_max.as_input_matrix()?,
            )
        };
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        unsafe { CoppConstraints::write(constraints)? }
            .with_constraint_2order(
                &acc_a.as_view(),
                &acc_b.as_view(),
                &acc_max.as_view(),
                idx_s,
                false,
            )
            .map_err(|error| CoppStatus::from(&error))?;
        Ok(CoppStatus::Ok)
    })
}

/// Add third-order nonlinear inequality rows over existing stations.
///
/// The matrices have the same shape `R x N`. Each row stores one inequality
/// `sqrt(a) * (jerk_a*a + jerk_b*b + jerk_c*c + jerk_d) <= jerk_max` on
/// stations `idx_s .. idx_s + N`; negate a row to write a lower bound.
/// Contiguous column-major input is the fast path; other valid layouts are
/// copied once.
///
/// # Safety
/// `constraints` must be a live handle. Non-empty views must point to valid
/// `double` arrays for their declared layouts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_add_raw_3rd(
    constraints: *mut CoppConstraints,
    idx_s: usize,
    jerk_a: CoppMatrixViewF64,
    jerk_b: CoppMatrixViewF64,
    jerk_c: CoppMatrixViewF64,
    jerk_d: CoppMatrixViewF64,
    jerk_max: CoppMatrixViewF64,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract covers the matrix views.
        let (jerk_a, jerk_b, jerk_c, jerk_d, jerk_max) = unsafe {
            (
                jerk_a.as_input_matrix()?,
                jerk_b.as_input_matrix()?,
                jerk_c.as_input_matrix()?,
                jerk_d.as_input_matrix()?,
                jerk_max.as_input_matrix()?,
            )
        };
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        unsafe { CoppConstraints::write(constraints)? }
            .with_constraint_3order(
                &jerk_a.as_view(),
                &jerk_b.as_view(),
                &jerk_c.as_view(),
                &jerk_d.as_view(),
                &jerk_max.as_view(),
                idx_s,
                false,
            )
            .map_err(|error| CoppStatus::from(&error))?;
        Ok(CoppStatus::Ok)
    })
}

/// Add the rows of a limit set on the stations of a path instance.
///
/// The station ids of `instance` choose between two uses:
///
/// - They start right after the last station: the stations are added, with
///   their rows. Online planning grows one `CoppConstraints` in this way,
///   batch by batch, and each batch brings its own limits. Number a batch with
///   `copp_path_instance_set_idx_s_start` and `copp_constraints_idx_s_end`;
///   new constraint rows start at station id zero.
/// - They name stations that exist, at the same path parameters: these
///   stations get more rows, and the stricter limit holds. Use a short path
///   instance to limit only a part of a path.
///
/// This fails when the station ids of `instance` do neither, a path parameter
/// of an existing station differs, the parameters of new stations do not
/// increase from the last one, `limits` belongs to another robot, a piecewise
/// bound does not cover the stations, a per-station bound does not have one
/// column per station of `instance`, a bound function gives `NaN` or a value
/// with the wrong sign, a jerk limit meets a path without third derivatives,
/// or the dynamics fail. The constraint rows are then unchanged.
///
/// # Example
/// The example below grows constraint rows by two batches of 50 stations, each
/// with its own limit set, and then drops the first 30 stations. A problem
/// whose stations come from several batches reads the rows alone.
///
/// ```c
/// struct CoppConstraints *constraints = NULL;
/// check(copp_constraints_create(100, &constraints));
/// for (size_t k = 0; k < 2; ++k) {
///     size_t next = 0;
///     struct CoppPathInstance *batch = NULL;
///     check(copp_constraints_idx_s_end(constraints, &next));
///     check(copp_robot_track_path(
///         robot, joints, path, (struct CoppSliceF64){s + 50 * k, 50}, &batch));
///     check(copp_path_instance_set_idx_s_start(batch, next));
///     check(copp_constraints_add_limits(constraints, limits[k], batch));
///     copp_path_instance_free(batch);
/// }
/// check(copp_constraints_pop_front_n(constraints, 30));
/// struct Topp2Problem problem = {NULL, constraints, 30, 99, 0.0, 0.0};
/// ```
///
/// # Safety
/// `constraints`, `limits`, and `instance` must be live handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_add_limits(
    constraints: *mut CoppConstraints,
    limits: *const CoppLimitSet,
    instance: *const CoppPathInstance,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract requires `instance` to be a live handle.
        let instance = unsafe { CoppPathInstance::read(instance)? };
        // SAFETY: The C ABI contract requires `limits` to be a live handle.
        let limits = unsafe { CoppLimitSet::read(limits)? };
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        let mut rows = unsafe { CoppConstraints::write(constraints)? };
        with_callback_scope(
            || rows.add_limits(&limits.set, &instance).map(|_| ()),
            status_of,
        )?;
        Ok(CoppStatus::Ok)
    })
}

/// Remove every station and row.
///
/// When `keep_idx_s` is non-zero, the next appended station keeps the current
/// global station index; otherwise indices restart at zero.
///
/// # Safety
/// `constraints` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_clear(
    constraints: *mut CoppConstraints,
    keep_idx_s: u8,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        unsafe { CoppConstraints::write(constraints)? }.clear(keep_idx_s != 0);
        Ok(CoppStatus::Ok)
    })
}

/// Remove `n_cols` stations from the front.
///
/// # Safety
/// `constraints` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_pop_front_n(
    constraints: *mut CoppConstraints,
    n_cols: usize,
) -> CoppStatus {
    pop_rows(constraints, true, ModePopConstraints::PopNCols(n_cols))
}

/// Remove `n_cols` stations from the back.
///
/// # Safety
/// `constraints` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_pop_back_n(
    constraints: *mut CoppConstraints,
    n_cols: usize,
) -> CoppStatus {
    pop_rows(constraints, false, ModePopConstraints::PopNCols(n_cols))
}

/// Remove front stations so the kept window starts at `idx_s_cut` or later.
///
/// # Safety
/// `constraints` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_pop_front_until(
    constraints: *mut CoppConstraints,
    idx_s_cut: usize,
) -> CoppStatus {
    pop_rows(constraints, true, ModePopConstraints::CutAtIdxS(idx_s_cut))
}

/// Remove back stations so the kept window ends before `idx_s_cut`.
///
/// # Safety
/// `constraints` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_pop_back_until(
    constraints: *mut CoppConstraints,
    idx_s_cut: usize,
) -> CoppStatus {
    pop_rows(constraints, false, ModePopConstraints::CutAtIdxS(idx_s_cut))
}

fn pop_rows(
    constraints: *mut CoppConstraints,
    front: bool,
    mode: ModePopConstraints,
) -> CoppStatus {
    guarded(|| {
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        let mut rows = unsafe { CoppConstraints::write(constraints)? };
        if front {
            rows.pop_front(mode);
        } else {
            rows.pop_back(mode);
        }
        Ok(CoppStatus::Ok)
    })
}

/// Release a constraint rows handle.
///
/// Passing null is allowed and has no effect.
///
/// # Safety
/// `constraints` must either be null or a live handle that has not already
/// been released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_free(constraints: *mut CoppConstraints) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires `constraints` to be null or live.
        unsafe { ConstraintsCell::free(constraints, "CoppConstraints") };
    }));
}

// Write one value read from the rows of `constraints` to `out`.
fn rows_value<T>(
    constraints: *const CoppConstraints,
    out: *mut T,
    read: impl FnOnce(&Constraints) -> Result<T, CoppStatus>,
) -> CoppStatus {
    guarded(|| {
        let out = checked_out_ptr(out)?;
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        let value = read(&*unsafe { CoppConstraints::read(constraints)? })?;
        // SAFETY: `out` was validated by `checked_out_ptr`.
        unsafe { out.as_ptr().write(value) };
        Ok(CoppStatus::Ok)
    })
}

fn rows_vec(
    constraints: *const CoppConstraints,
    out: *mut CoppVecF64,
    read: impl FnOnce(&Constraints) -> Result<Vec<f64>, CoppStatus>,
) -> CoppStatus {
    guarded(|| {
        let out = CoppVecF64::out_ptr(out)?;
        // SAFETY: `out` was validated by `out_ptr`.
        unsafe { CoppVecF64::write_empty_to(out) };
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        let values = read(&*unsafe { CoppConstraints::read(constraints)? })?;
        // SAFETY: Same checked output location as above.
        unsafe { CoppVecF64::write_vec_to(out, values) };
        Ok(CoppStatus::Ok)
    })
}

// Write the rows at one station, `valid_rows x 1` each, to `outs`.
fn rows_at<const N: usize>(
    constraints: *const CoppConstraints,
    outs: [*mut CoppMatrixF64; N],
    read: impl FnOnce(&Constraints) -> Result<[nalgebra::DMatrix<f64>; N], CoppStatus>,
) -> CoppStatus {
    guarded(|| {
        let mut checked = Vec::with_capacity(N);
        for out in outs {
            checked.push(CoppMatrixF64::out_ptr(out)?);
        }
        check_distinct_outs(&checked)?;
        for &out in &checked {
            // SAFETY: Output pointers were checked for null, alignment, and aliasing.
            unsafe { CoppMatrixF64::write_empty_to(out) };
        }
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        let matrices = read(&*unsafe { CoppConstraints::read(constraints)? })?;
        let matrices = matrices
            .into_iter()
            .map(CoppMatrixF64::from_matrix)
            .collect::<Result<Vec<_>, _>>()?;
        for (out, matrix) in checked.into_iter().zip(matrices) {
            // SAFETY: Same checked output locations as above.
            unsafe { out.as_ptr().write(matrix) };
        }
        Ok(CoppStatus::Ok)
    })
}

fn get_s(rows: &Constraints, idx_s: usize) -> Result<f64, CoppStatus> {
    rows.get_s(idx_s).map_err(|error| CoppStatus::from(&error))
}

fn get_amax(rows: &Constraints, idx_s: usize) -> Result<f64, CoppStatus> {
    rows.get_amax(idx_s)
        .map_err(|error| CoppStatus::from(&error))
}

fn s_vec(rows: &Constraints, from: usize, to: usize) -> Result<Vec<f64>, CoppStatus> {
    rows.s_vec(from, to)
        .map_err(|error| CoppStatus::from(&error))
}

fn amax_vec(rows: &Constraints, from: usize, to: usize) -> Result<Vec<f64>, CoppStatus> {
    rows.amax_vec(from, to)
        .map_err(|error| CoppStatus::from(&error))
}

fn acc_at(rows: &Constraints, idx_s: usize) -> Result<[nalgebra::DMatrix<f64>; 3], CoppStatus> {
    let (a, b, max) = rows
        .get_acc_constraints(idx_s)
        .map_err(|error| CoppStatus::from(&error))?;
    Ok([a.into_owned(), b.into_owned(), max.into_owned()])
}

fn jerk_at(rows: &Constraints, idx_s: usize) -> Result<[nalgebra::DMatrix<f64>; 5], CoppStatus> {
    let (a, b, c, d, max) = rows
        .get_jerk_constraints(idx_s)
        .map_err(|error| CoppStatus::from(&error))?;
    Ok([
        a.into_owned(),
        b.into_owned(),
        c.into_owned(),
        d.into_owned(),
        max.into_owned(),
    ])
}

/// Return the number of stations of constraint rows.
///
/// # Safety
/// `constraints` must be a live handle. `out_len` must be valid for one
/// `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_len(
    constraints: *const CoppConstraints,
    out_len: *mut usize,
) -> CoppStatus {
    rows_value(constraints, out_len, |rows| Ok(rows.len()))
}

/// Report whether constraint rows have no stations.
///
/// # Safety
/// `constraints` must be a live handle. `out_is_empty` must be valid for one
/// `bool` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_is_empty(
    constraints: *const CoppConstraints,
    out_is_empty: *mut bool,
) -> CoppStatus {
    rows_value(constraints, out_is_empty, |rows| Ok(rows.is_empty()))
}

/// Return the station id of the first station of the constraint rows.
///
/// The stations are `[idx_s_start, idx_s_end)`.
///
/// # Safety
/// `constraints` must be a live handle. `out_idx_s_start` must be valid for
/// one `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_idx_s_start(
    constraints: *const CoppConstraints,
    out_idx_s_start: *mut usize,
) -> CoppStatus {
    rows_value(constraints, out_idx_s_start, |rows| Ok(rows.idx_s_start()))
}

/// Return the exclusive end of the stations of the constraint rows, in station
/// ids.
///
/// The stations are `[idx_s_start, idx_s_end)`.
///
/// # Safety
/// `constraints` must be a live handle. `out_idx_s_end` must be valid for one
/// `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_idx_s_end(
    constraints: *const CoppConstraints,
    out_idx_s_end: *mut usize,
) -> CoppStatus {
    rows_value(constraints, out_idx_s_end, |rows| Ok(rows.idx_s_end()))
}

/// Return the allocated row counts of the first-, second-, and third-order
/// constraints of constraint rows.
///
/// # Safety
/// `constraints` must be a live handle. Every output pointer must be valid for
/// one `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_constraint_rows(
    constraints: *const CoppConstraints,
    out_amax_rows: *mut usize,
    out_acc_rows: *mut usize,
    out_jerk_rows: *mut usize,
) -> CoppStatus {
    guarded(|| {
        let outs = [
            checked_out_ptr(out_amax_rows)?,
            checked_out_ptr(out_acc_rows)?,
            checked_out_ptr(out_jerk_rows)?,
        ];
        check_distinct_outs(&outs)?;
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        let rows = unsafe { CoppConstraints::read(constraints)? };
        let counts = [rows.amax_rows(), rows.acc_rows(), rows.jerk_rows()];
        for (out, count) in outs.into_iter().zip(counts) {
            // SAFETY: Each output was checked for null, alignment, and aliasing.
            unsafe { out.as_ptr().write(count) };
        }
        Ok(CoppStatus::Ok)
    })
}

/// Read the parameter `s[idx_s]` of one station of constraint rows.
///
/// # Safety
/// `constraints` must be a live handle. `out_s` must be valid for one `double`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_get_s(
    constraints: *const CoppConstraints,
    idx_s: usize,
    out_s: *mut f64,
) -> CoppStatus {
    rows_value(constraints, out_s, |rows| get_s(rows, idx_s))
}

/// Read the first-order upper bound `amax[idx_s]` of one station of constraint
/// rows.
///
/// # Safety
/// `constraints` must be a live handle. `out_amax` must be valid for one
/// `double` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_get_amax(
    constraints: *const CoppConstraints,
    idx_s: usize,
    out_amax: *mut f64,
) -> CoppStatus {
    rows_value(constraints, out_amax, |rows| get_amax(rows, idx_s))
}

/// Export the station parameters of constraint rows over
/// `[idx_s_from, idx_s_to)`.
///
/// On success, `out_s` owns a COPP-allocated vector that must be released with
/// `copp_vec_f64_free`.
///
/// # Safety
/// `constraints` must be a live handle. `out_s` must be valid for one
/// `CoppVecF64` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_s_vec(
    constraints: *const CoppConstraints,
    idx_s_from: usize,
    idx_s_to: usize,
    out_s: *mut CoppVecF64,
) -> CoppStatus {
    rows_vec(constraints, out_s, |rows| s_vec(rows, idx_s_from, idx_s_to))
}

/// Export the first-order upper bounds of constraint rows over
/// `[idx_s_from, idx_s_to)`.
///
/// On success, `out_amax` owns a COPP-allocated vector that must be released
/// with `copp_vec_f64_free`.
///
/// # Safety
/// `constraints` must be a live handle. `out_amax` must be valid for one
/// `CoppVecF64` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_amax_vec(
    constraints: *const CoppConstraints,
    idx_s_from: usize,
    idx_s_to: usize,
    out_amax: *mut CoppVecF64,
) -> CoppStatus {
    rows_vec(constraints, out_amax, |rows| {
        amax_vec(rows, idx_s_from, idx_s_to)
    })
}

/// Export the second-order rows of constraint rows at one station.
///
/// On success, the three outputs are `valid_rows x 1` column-major matrices
/// that must each be released with `copp_matrix_f64_free`.
///
/// # Safety
/// `constraints` must be a live handle. Every output pointer must be valid for
/// one `CoppMatrixF64` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_acc_constraints_at(
    constraints: *const CoppConstraints,
    idx_s: usize,
    out_acc_a: *mut CoppMatrixF64,
    out_acc_b: *mut CoppMatrixF64,
    out_acc_max: *mut CoppMatrixF64,
) -> CoppStatus {
    rows_at(constraints, [out_acc_a, out_acc_b, out_acc_max], |rows| {
        acc_at(rows, idx_s)
    })
}

/// Export the nonlinear third-order rows of constraint rows at one station.
///
/// On success, the five outputs are `valid_rows x 1` column-major matrices
/// that must each be released with `copp_matrix_f64_free`.
///
/// # Safety
/// `constraints` must be a live handle. Every output pointer must be valid for
/// one `CoppMatrixF64` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_jerk_constraints_at(
    constraints: *const CoppConstraints,
    idx_s: usize,
    out_jerk_a: *mut CoppMatrixF64,
    out_jerk_b: *mut CoppMatrixF64,
    out_jerk_c: *mut CoppMatrixF64,
    out_jerk_d: *mut CoppMatrixF64,
    out_jerk_max: *mut CoppMatrixF64,
) -> CoppStatus {
    let outs = [out_jerk_a, out_jerk_b, out_jerk_c, out_jerk_d, out_jerk_max];
    rows_at(constraints, outs, |rows| jerk_at(rows, idx_s))
}

/// Evaluate the maximum TOPP2 constraint violations of a second-order profile
/// on constraint rows.
///
/// `a` holds `a[k] = dot{s}_k^2` on the stations
/// `[idx_s_start, idx_s_start + a.len)`. The path acceleration of each
/// interval is reconstructed by the TOPP2 relation
/// `b[k] = (a[k+1] - a[k]) / (2 * (s[k+1] - s[k]))`, and the second-order rows
/// of both endpoint stations are checked against that interval's `b`.
///
/// `*out_exceed_1order` receives the maximum violation of
/// `0 <= a[k] <= amax[k]`, and `*out_exceed_2order` the maximum violation of
/// `acc_a * a + acc_b * b <= acc_max`. Each value is `<= 0` when the profile
/// satisfies that constraint order and positive when it is violated. A solver
/// meets active limits only within its tolerance, so compare the values of a
/// solved profile with a small positive tolerance rather than with `0`.
///
/// If the station range is not stored or `b` cannot be reconstructed from `a`,
/// this still returns `COPP_STATUS_OK` and writes `NaN` to both outputs.
///
/// # Safety
/// `constraints` must be a live handle. `a.data` must be valid for `a.len`
/// reads when non-empty. Every output pointer must be valid for one `double`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_constraints_exceed_topp2(
    constraints: *const CoppConstraints,
    idx_s_start: usize,
    a: CoppSliceF64,
    out_exceed_1order: *mut f64,
    out_exceed_2order: *mut f64,
) -> CoppStatus {
    guarded(|| {
        let outs = [
            checked_out_ptr(out_exceed_1order)?,
            checked_out_ptr(out_exceed_2order)?,
        ];
        check_distinct_outs(&outs)?;
        // SAFETY: The C ABI contract covers the input slice.
        let a = unsafe { a.as_slice()? };
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        let (first, second) =
            unsafe { CoppConstraints::read(constraints)? }.exceed_topp2(idx_s_start, a);
        // SAFETY: Each output was checked for null, alignment, and aliasing.
        unsafe {
            outs[0].as_ptr().write(first);
            outs[1].as_ptr().write(second);
        }
        Ok(CoppStatus::Ok)
    })
}

/// Evaluate the maximum TOPP3 constraint violations of a third-order profile
/// on constraint rows.
///
/// `a` and `b` hold `a[k] = dot{s}_k^2` and `b[k] = ddot{s}_k` on the stations
/// `[idx_s_start, idx_s_start + a.len)`. `num_stationary_start` and
/// `num_stationary_end` are the profile's effective stationary interval counts,
/// as returned in `CoppProfile3rd`.
///
/// `*out_exceed_1order` receives the maximum violation of
/// `0 <= a[k] <= amax[k]`, `*out_exceed_2order` the maximum violation of
/// `acc_a * a[k] + acc_b * b[k] <= acc_max`, and `*out_exceed_3order` the
/// maximum violation of the original nonlinear rows
/// `sqrt(a) * (jerk_a*a + jerk_b*b + jerk_c*c + jerk_d) <= jerk_max`, not their
/// linearization. Each interval contributes `c = (b[k+1] - b[k]) / (s[k+1] - s[k])`
/// at both of its endpoints; the two stationary blocks are skipped because
/// their constant-jerk model is not a finite difference of `b`. Each value is
/// `<= 0` when the profile satisfies that constraint order and positive when it
/// is violated. A solver meets active limits only within its tolerance, so
/// compare the values of a solved profile with a small positive tolerance rather
/// than with `0`.
///
/// This certifies the profile that is actually delivered, so call it after any
/// post-processing such as `copp_force_positive_a_3rd`, which rewrites `a` and
/// `b` without knowing about the acceleration and jerk limits.
///
/// If the station range is not stored, `a` and `b` differ in length or have
/// fewer than two entries, `a` or `b` contains a non-finite value, or a station
/// interval is not strictly increasing, this still returns `COPP_STATUS_OK` and
/// writes `NaN` to all three outputs.
///
/// # Safety
/// `constraints` must be a live handle. `a.data` and `b.data` must be valid
/// for `a.len` and `b.len` reads when non-empty. Every output pointer must be
/// valid for one `double` write.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn copp_constraints_exceed_topp3(
    constraints: *const CoppConstraints,
    idx_s_start: usize,
    a: CoppSliceF64,
    b: CoppSliceF64,
    num_stationary_start: usize,
    num_stationary_end: usize,
    out_exceed_1order: *mut f64,
    out_exceed_2order: *mut f64,
    out_exceed_3order: *mut f64,
) -> CoppStatus {
    guarded(|| {
        let outs = [
            checked_out_ptr(out_exceed_1order)?,
            checked_out_ptr(out_exceed_2order)?,
            checked_out_ptr(out_exceed_3order)?,
        ];
        check_distinct_outs(&outs)?;
        // SAFETY: The C ABI contract covers the input slices.
        let (a, b) = unsafe { (a.as_slice()?, b.as_slice()?) };
        // SAFETY: The C ABI contract requires `constraints` to be a live handle.
        let (first, second, third) = unsafe { CoppConstraints::read(constraints)? }.exceed_topp3(
            idx_s_start,
            a,
            b,
            (num_stationary_start, num_stationary_end),
        );
        // SAFETY: Each output was checked for null, alignment, and aliasing.
        unsafe {
            outs[0].as_ptr().write(first);
            outs[1].as_ptr().write(second);
            outs[2].as_ptr().write(third);
        }
        Ok(CoppStatus::Ok)
    })
}

// Write one value read from the coefficients of `coefficients` to `out`.
fn torque_value<T>(
    coefficients: *const CoppTorqueCoefficients,
    out: *mut T,
    read: impl FnOnce(&TorqueCoefficients) -> T,
) -> CoppStatus {
    guarded(|| {
        let out = checked_out_ptr(out)?;
        // SAFETY: The C ABI contract requires `coefficients` to be a live handle.
        let value = read(&*unsafe { CoppTorqueCoefficients::read(coefficients)? });
        // SAFETY: `out` was validated by `checked_out_ptr`.
        unsafe { out.as_ptr().write(value) };
        Ok(CoppStatus::Ok)
    })
}

/// Create torque coefficients from matrices, for the stations
/// `[idx_s_start, idx_s_start + N)`.
///
/// At station `k` the joint torque is affine in `a[k] = dot{s}_k^2` and
/// `b[k] = ddot{s}_k`: `tau[k] = A[k] * a[k] + B[k] * b[k] + G[k]`. The
/// matrices `a`, `b`, and `g` are `dim x N`, and their column `j` holds
/// `A[k]`, `B[k]`, and `G[k]` of the station `k = idx_s_start + j`. The three
/// must share one shape with at least one row, and every value must be finite.
/// The values are copied.
///
/// A COPP problem that has a path instance computes the coefficients from the
/// robot dynamics. When a problem reads the constraint rows alone and an
/// objective uses torque, set a handle as `torque_coefficients` of the
/// problem: the one `copp_path_instance_torque_coefficients` returns, or, for
/// a problem whose stations come from several path instances, one created here
/// from the joined matrices of the instances.
///
/// On success, `*out_coefficients` receives a non-null handle that must be
/// released with `copp_torque_coefficients_free`.
///
/// # Safety
/// Non-empty views must point to valid `double` arrays for their declared
/// layouts. `out_coefficients` must be valid for one `CoppTorqueCoefficients*`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_torque_coefficients_create(
    idx_s_start: usize,
    a: CoppMatrixViewF64,
    b: CoppMatrixViewF64,
    g: CoppMatrixViewF64,
    out_coefficients: *mut *mut CoppTorqueCoefficients,
) -> CoppStatus {
    guarded(|| {
        let out_coefficients = handle_out(out_coefficients)?;
        // SAFETY: The C ABI contract covers the matrix views.
        let (a, b, g) = unsafe { (a.to_dmatrix()?, b.to_dmatrix()?, g.to_dmatrix()?) };
        let coefficients = TorqueCoefficients::new(idx_s_start, a, b, g).map_err(status_of)?;
        // SAFETY: `out_coefficients` was validated by `handle_out`.
        unsafe {
            out_coefficients
                .as_ptr()
                .write(TorqueCell::into_handle(coefficients));
        }
        Ok(CoppStatus::Ok)
    })
}

/// Return the station id of the first column of torque coefficients.
///
/// # Safety
/// `coefficients` must be a live handle. `out_idx_s_start` must be valid for
/// one `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_torque_coefficients_idx_s_start(
    coefficients: *const CoppTorqueCoefficients,
    out_idx_s_start: *mut usize,
) -> CoppStatus {
    torque_value(coefficients, out_idx_s_start, |c| c.idx_s_start())
}

/// Return the number of stations that torque coefficients cover.
///
/// # Safety
/// `coefficients` must be a live handle. `out_len` must be valid for one
/// `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_torque_coefficients_len(
    coefficients: *const CoppTorqueCoefficients,
    out_len: *mut usize,
) -> CoppStatus {
    torque_value(coefficients, out_len, |c| c.len())
}

/// Report whether torque coefficients cover no station.
///
/// # Safety
/// `coefficients` must be a live handle. `out_is_empty` must be valid for one
/// `bool` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_torque_coefficients_is_empty(
    coefficients: *const CoppTorqueCoefficients,
    out_is_empty: *mut bool,
) -> CoppStatus {
    torque_value(coefficients, out_is_empty, |c| c.is_empty())
}

/// Return the number of joints of torque coefficients, the row count of each
/// matrix.
///
/// # Safety
/// `coefficients` must be a live handle. `out_dim` must be valid for one
/// `size_t` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_torque_coefficients_dim(
    coefficients: *const CoppTorqueCoefficients,
    out_dim: *mut usize,
) -> CoppStatus {
    torque_value(coefficients, out_dim, |c| c.dim())
}

/// Export the matrices of torque coefficients.
///
/// The three outputs receive `dim x len` column-major matrices: the
/// coefficients of `a`, the coefficients of `b`, and the constant terms, with
/// one column per station. For example, join the matrices of several path
/// instances and pass them to `copp_torque_coefficients_create`. Every output
/// must be released with `copp_matrix_f64_free`.
///
/// # Safety
/// `coefficients` must be a live handle. Every output pointer must be valid
/// for one `CoppMatrixF64` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_torque_coefficients_matrices(
    coefficients: *const CoppTorqueCoefficients,
    out_a: *mut CoppMatrixF64,
    out_b: *mut CoppMatrixF64,
    out_g: *mut CoppMatrixF64,
) -> CoppStatus {
    guarded(|| {
        let outs = [
            CoppMatrixF64::out_ptr(out_a)?,
            CoppMatrixF64::out_ptr(out_b)?,
            CoppMatrixF64::out_ptr(out_g)?,
        ];
        check_distinct_outs(&outs)?;
        for out in outs {
            // SAFETY: Output pointers were checked for null, alignment, and aliasing.
            unsafe { CoppMatrixF64::write_empty_to(out) };
        }
        // SAFETY: The C ABI contract requires `coefficients` to be a live handle.
        let coefficients = unsafe { CoppTorqueCoefficients::read(coefficients)? };
        let (rows, cols) = (coefficients.dim(), coefficients.len());
        let copies = [
            copied(coefficients.a().as_slice(), "a")?,
            copied(coefficients.b().as_slice(), "b")?,
            copied(coefficients.g().as_slice(), "g")?,
        ];
        for (out, values) in outs.into_iter().zip(copies) {
            let matrix = CoppMatrixF64::from_vec(rows, cols, values)?;
            // SAFETY: Same checked output locations as above.
            unsafe { out.as_ptr().write(matrix) };
        }
        Ok(CoppStatus::Ok)
    })
}

/// Release a torque coefficients handle.
///
/// Passing null is allowed and has no effect.
///
/// # Safety
/// `coefficients` must either be null or a live handle that has not already
/// been released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn copp_torque_coefficients_free(coefficients: *mut CoppTorqueCoefficients) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The C ABI contract requires `coefficients` to be null or live.
        unsafe { TorqueCell::free(coefficients, "CoppTorqueCoefficients") };
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::c::path::{
        copp_path_default_options, copp_path_free, copp_path_from_waypoints,
    };
    use crate::ffi::c::{CoppMatrixLayout, CoppPathOptions};
    use std::cell::Cell;

    const NUM_POINTS: usize = 5;

    fn slice(values: &[f64]) -> CoppSliceF64 {
        CoppSliceF64 {
            data: values.as_ptr(),
            len: values.len(),
        }
    }

    fn view(values: &[f64], rows: usize) -> CoppMatrixViewF64 {
        CoppMatrixViewF64 {
            data: values.as_ptr(),
            rows,
            cols: values.len() / rows,
            layout: CoppMatrixLayout::ColumnMajor,
            leading_dim: rows,
        }
    }

    // A view of a matrix that COPP returned.
    fn view_of(matrix: &CoppMatrixF64) -> CoppMatrixViewF64 {
        CoppMatrixViewF64 {
            data: matrix.data,
            rows: matrix.rows,
            cols: matrix.cols,
            layout: CoppMatrixLayout::ColumnMajor,
            leading_dim: matrix.rows,
        }
    }

    fn values_of(matrix: &CoppMatrixF64) -> Vec<f64> {
        unsafe { std::slice::from_raw_parts(matrix.data, matrix.rows * matrix.cols) }.to_vec()
    }

    fn none() -> CoppBound {
        CoppBound {
            kind: CoppBoundKind::None,
            value: 0.0,
            values: slice(&[]),
            breaks: slice(&[]),
            function: None,
            user_data: ptr::null_mut(),
            matrix: CoppMatrixViewF64::empty(),
        }
    }

    fn constant(value: f64) -> CoppBound {
        CoppBound {
            kind: CoppBoundKind::Constant,
            value,
            ..none()
        }
    }

    fn symmetric(limit: f64) -> CoppSignedBound {
        CoppSignedBound {
            max: constant(limit),
            min: constant(-limit),
        }
    }

    fn no_limits() -> CoppKinematicLimits {
        CoppKinematicLimits::unset()
    }

    fn velocity(limit: f64) -> CoppKinematicLimits {
        CoppKinematicLimits {
            component_velocity: symmetric(limit),
            ..no_limits()
        }
    }

    fn torque(limit: f64) -> CoppTorqueLimits {
        CoppTorqueLimits {
            torque: symmetric(limit),
        }
    }

    fn robot(dim: usize) -> *mut CoppRobot {
        let mut robot = ptr::null_mut();
        let status = unsafe { copp_robot_create(dim, None, ptr::null_mut(), &mut robot) };
        assert_eq!(status, CoppStatus::Ok);
        robot
    }

    // A robot whose torques are its accelerations.
    fn point_masses(dim: usize) -> *mut CoppRobot {
        let mut robot = ptr::null_mut();
        let status = unsafe {
            copp_robot_create(
                dim,
                Some(copp_point_mass_dynamics),
                ptr::null_mut(),
                &mut robot,
            )
        };
        assert_eq!(status, CoppStatus::Ok);
        robot
    }

    fn config(robot: *const CoppRobot) -> CoppSpace {
        let mut space = CoppSpace {
            robot: 0,
            index: 0,
            components: 0,
        };
        let status = unsafe { copp_robot_config(robot, &mut space) };
        assert_eq!(status, CoppStatus::Ok);
        space
    }

    fn limit_set(robot: *const CoppRobot) -> *mut CoppLimitSet {
        let mut limits = ptr::null_mut();
        let status = unsafe { copp_limit_set_create(robot, &mut limits) };
        assert_eq!(status, CoppStatus::Ok);
        limits
    }

    // A limit set with `kinematic` on the joints of `robot`.
    fn limit_set_with(
        robot: *const CoppRobot,
        kinematic: &CoppKinematicLimits,
    ) -> *mut CoppLimitSet {
        let limits = limit_set(robot);
        let status = unsafe { copp_limit_set_add_kinematic(limits, config(robot), kinematic) };
        assert_eq!(
            status,
            CoppStatus::Ok,
            "{:?}",
            current_last_error_message_lossy()
        );
        limits
    }

    // One-axis line `q = s` sampled on `s`.
    fn track_line(robot: *const CoppRobot, s: &[f64]) -> *mut CoppPathInstance {
        let ones = vec![1.0; s.len()];
        let zeros = vec![0.0; s.len()];
        let mut instance = ptr::null_mut();
        let status = unsafe {
            copp_robot_track_derivatives(
                robot,
                config(robot),
                view(s, 1),
                view(&ones, 1),
                view(&zeros, 1),
                view(&zeros, 1),
                slice(s),
                &mut instance,
            )
        };
        assert_eq!(
            status,
            CoppStatus::Ok,
            "{:?}",
            current_last_error_message_lossy()
        );
        instance
    }

    fn grid() -> Vec<f64> {
        (0..NUM_POINTS)
            .map(|k| k as f64 / (NUM_POINTS - 1) as f64)
            .collect()
    }

    fn generate(
        instance: *const CoppPathInstance,
        limits: *const CoppLimitSet,
    ) -> *mut CoppConstraints {
        let mut rows = ptr::null_mut();
        let status =
            unsafe { copp_path_instance_generate_constraints(instance, limits, &mut rows) };
        assert_eq!(
            status,
            CoppStatus::Ok,
            "{:?}",
            current_last_error_message_lossy()
        );
        rows
    }

    fn amax_of(rows: *const CoppConstraints, from: usize, to: usize) -> Vec<f64> {
        let mut out = CoppVecF64::empty();
        let status = unsafe { copp_constraints_amax_vec(rows, from, to, &mut out) };
        assert_eq!(status, CoppStatus::Ok);
        let values = unsafe { std::slice::from_raw_parts(out.data, out.len) }.to_vec();
        out.free();
        values
    }

    /// One-axis rows with `a <= 4`, `|b| <= 2`, and `sqrt(a) * c <= 1`.
    fn raw_constraints() -> *mut CoppConstraints {
        let s = grid();
        let amax = [4.0; NUM_POINTS];
        let acc_a = [0.0; 2 * NUM_POINTS];
        let acc_b: Vec<f64> = (0..NUM_POINTS).flat_map(|_| [1.0, -1.0]).collect();
        let acc_max = [2.0; 2 * NUM_POINTS];
        let zeros = [0.0; NUM_POINTS];
        let jerk_c = [1.0; NUM_POINTS];
        let jerk_max = [1.0; NUM_POINTS];

        let mut rows = ptr::null_mut();
        unsafe {
            assert_eq!(
                copp_constraints_create(NUM_POINTS, &mut rows),
                CoppStatus::Ok
            );
            assert_eq!(copp_constraints_append_s(rows, slice(&s)), CoppStatus::Ok);
            assert_eq!(
                copp_constraints_add_raw_1st(rows, 0, view(&amax, 1)),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_constraints_add_raw_2nd(
                    rows,
                    0,
                    view(&acc_a, 2),
                    view(&acc_b, 2),
                    view(&acc_max, 2)
                ),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_constraints_add_raw_3rd(
                    rows,
                    0,
                    view(&zeros, 1),
                    view(&zeros, 1),
                    view(&jerk_c, 1),
                    view(&zeros, 1),
                    view(&jerk_max, 1)
                ),
                CoppStatus::Ok
            );
        }
        rows
    }

    fn exceed_topp2(rows: *const CoppConstraints, idx_s_start: usize, a: &[f64]) -> (f64, f64) {
        let mut exceed = (f64::NAN, f64::NAN);
        let status = unsafe {
            copp_constraints_exceed_topp2(rows, idx_s_start, slice(a), &mut exceed.0, &mut exceed.1)
        };
        assert_eq!(status, CoppStatus::Ok);
        exceed
    }

    fn exceed_topp3(rows: *const CoppConstraints, a: &[f64], b: &[f64]) -> (f64, f64, f64) {
        let mut exceed = (f64::NAN, f64::NAN, f64::NAN);
        let status = unsafe {
            copp_constraints_exceed_topp3(
                rows,
                0,
                slice(a),
                slice(b),
                0,
                0,
                &mut exceed.0,
                &mut exceed.1,
                &mut exceed.2,
            )
        };
        assert_eq!(status, CoppStatus::Ok);
        exceed
    }

    #[test]
    fn exceed_topp2_reports_feasible_infeasible_and_unavailable_profiles() {
        let rows = raw_constraints();

        // b = (a[k+1] - a[k]) / (2 * 0.25) = +-0.8 stays inside |b| <= 2.
        let (first, second) = exceed_topp2(rows, 0, &[0.0, 0.4, 0.8, 0.4, 0.0]);
        assert!(first <= 0.0 && second <= 0.0, "({first}, {second})");

        // a = 5 exceeds amax = 4, and b = 10 exceeds the acceleration row.
        let (first, second) = exceed_topp2(rows, 0, &[0.0, 5.0, 0.0, 0.0, 0.0]);
        assert_eq!(first, 1.0);
        assert_eq!(second, 8.0);

        let (first, second) = exceed_topp2(rows, NUM_POINTS, &[0.0, 0.0]);
        assert!(first.is_nan() && second.is_nan());

        unsafe { copp_constraints_free(rows) };
    }

    #[test]
    fn exceed_topp3_reports_feasible_infeasible_and_unavailable_profiles() {
        let rows = raw_constraints();

        let (first, second, third) = exceed_topp3(rows, &[1.0; NUM_POINTS], &[0.0; NUM_POINTS]);
        assert!(first <= 0.0 && second <= 0.0 && third <= 0.0);

        // c = +-4 violates sqrt(a) * c <= 1 by 3 while b stays inside |b| <= 2.
        let (first, second, third) =
            exceed_topp3(rows, &[1.0; NUM_POINTS], &[0.0, 1.0, 0.0, 1.0, 0.0]);
        assert!(first <= 0.0 && second <= 0.0);
        assert_eq!(third, 3.0);

        let (first, second, third) = exceed_topp3(rows, &[1.0; NUM_POINTS], &[0.0; 2]);
        assert!(first.is_nan() && second.is_nan() && third.is_nan());

        unsafe { copp_constraints_free(rows) };
    }

    #[test]
    fn exceed_rejects_null_pointers() {
        let rows = raw_constraints();
        let a = [0.0; NUM_POINTS];
        let (mut first, mut second) = (0.0, 0.0);
        unsafe {
            assert_eq!(
                copp_constraints_exceed_topp2(ptr::null(), 0, slice(&a), &mut first, &mut second),
                CoppStatus::NullPointer
            );
            assert_eq!(
                copp_constraints_exceed_topp3(
                    rows,
                    0,
                    slice(&a),
                    slice(&a),
                    0,
                    0,
                    &mut first,
                    &mut second,
                    ptr::null_mut()
                ),
                CoppStatus::NullPointer
            );
            copp_constraints_free(rows);
        }
    }

    #[test]
    fn aliased_outputs_and_misaligned_handles_are_rejected() {
        let rows = raw_constraints();
        let a = [0.0; NUM_POINTS];
        let (mut out, mut other) = (7.0, 7.0);
        let mut count = 7usize;
        unsafe {
            let same: *mut f64 = &mut out;
            assert_eq!(
                copp_constraints_exceed_topp2(rows, 0, slice(&a), same, same),
                CoppStatus::InvalidArgument
            );
            assert_eq!(
                copp_constraints_exceed_topp3(
                    rows,
                    0,
                    slice(&a),
                    slice(&a),
                    0,
                    0,
                    same,
                    &mut other,
                    same
                ),
                CoppStatus::InvalidArgument
            );
            let same: *mut usize = &mut count;
            assert_eq!(
                copp_constraints_constraint_rows(rows, same, same, same),
                CoppStatus::InvalidArgument
            );
            assert_eq!((out, other, count), (7.0, 7.0, 7));

            // A pointer inside the handle is not a handle.
            let inside = rows.wrapping_byte_add(1);
            assert_eq!(
                copp_constraints_len(inside, &mut count),
                CoppStatus::InvalidArgument
            );
            assert_eq!(copp_constraints_clear(inside, 0), CoppStatus::InvalidArgument);
            copp_constraints_free(inside);
            assert_eq!(copp_constraints_len(rows, &mut count), CoppStatus::Ok);
            assert_eq!(count, NUM_POINTS);
            copp_constraints_free(rows);
        }
    }

    #[test]
    fn a_flag_above_one_keeps_the_station_index() {
        let rows = raw_constraints();
        let mut start = usize::MAX;
        unsafe {
            assert_eq!(copp_constraints_pop_front_n(rows, 1), CoppStatus::Ok);
            assert_eq!(copp_constraints_clear(rows, 2), CoppStatus::Ok);
            assert_eq!(
                copp_constraints_idx_s_start(rows, &mut start),
                CoppStatus::Ok
            );
            assert_eq!(start, 1);
            assert_eq!(copp_constraints_clear(rows, 0), CoppStatus::Ok);
            assert_eq!(
                copp_constraints_idx_s_start(rows, &mut start),
                CoppStatus::Ok
            );
            assert_eq!(start, 0);
            copp_constraints_free(rows);
        }
    }

    #[test]
    fn torques_the_callback_does_not_write_are_an_error() {
        unsafe extern "C" fn silent(
            _user_data: *mut c_void,
            _dim: usize,
            _q: *const f64,
            _dq: *const f64,
            _ddq: *const f64,
            _tau: *mut f64,
        ) -> CoppStatus {
            CoppStatus::Ok
        }

        let mut robot = ptr::null_mut();
        let mut rows = ptr::null_mut();
        unsafe {
            assert_eq!(
                copp_robot_create(1, Some(silent), ptr::null_mut(), &mut robot),
                CoppStatus::Ok
            );
            let limits = limit_set(robot);
            assert_eq!(
                copp_limit_set_add_dynamic(limits, &torque(5.0)),
                CoppStatus::Ok
            );
            let instance = track_line(robot, &grid());
            assert_eq!(
                copp_path_instance_generate_constraints(instance, limits, &mut rows),
                CoppStatus::RobotDynamicsError
            );
            assert!(rows.is_null());
            let message = current_last_error_message_lossy().unwrap();
            assert!(message.contains("non-finite tau[0]"), "{message}");
            copp_path_instance_free(instance);
            copp_limit_set_free(limits);
            copp_robot_free(robot);
        }
    }

    #[test]
    fn c_limits_give_the_same_rows_as_rust_limits() {
        // Velocity |dq/dt| <= 2 gives a <= 4 for q' = 1; a piecewise
        // acceleration bound of 3 then 1 gives the rows |b| <= 3 and |b| <= 1,
        // with the stricter value at the interior break.
        let s = grid();
        let breaks = [0.0, 0.5, 1.0];
        let up = [3.0, 1.0];
        let down = [-3.0, -1.0];
        let mut kinematic = velocity(2.0);
        kinematic.component_acceleration = CoppSignedBound {
            max: CoppBound {
                kind: CoppBoundKind::Piecewise,
                values: slice(&up),
                breaks: slice(&breaks),
                ..none()
            },
            min: CoppBound {
                kind: CoppBoundKind::Piecewise,
                values: slice(&down),
                breaks: slice(&breaks),
                ..none()
            },
        };
        let robot = robot(1);
        let limits = limit_set_with(robot, &kinematic);
        let instance = track_line(robot, &s);
        let rows = generate(instance, limits);

        let rust_robot = Robot::new(1).unwrap();
        let joints = rust_robot.config();
        let ones = nalgebra::DMatrix::from_element(1, NUM_POINTS, 1.0);
        let zeros = nalgebra::DMatrix::zeros(1, NUM_POINTS);
        let rust_instance = rust_robot
            .track(
                joints,
                PathDerivatives {
                    q: nalgebra::DMatrix::from_row_slice(1, NUM_POINTS, &s),
                    dq: Some(ones),
                    ddq: Some(zeros.clone()),
                    dddq: Some(zeros),
                },
                &s,
            )
            .unwrap();
        let mut rust_limits = LimitSet::new(&rust_robot);
        rust_limits
            .add_kinematic(
                joints,
                KinematicLimits::new()
                    .with_component_velocity(2.0, -2.0)
                    .with_component_acceleration(
                        Bound::piecewise(&breaks, &up).unwrap(),
                        Bound::piecewise(&breaks, &down).unwrap(),
                    ),
            )
            .unwrap();
        let rust = rust_instance.generate_constraints(&rust_limits).unwrap();

        let c_rows = unsafe { CoppConstraints::read(rows) }.unwrap();
        for k in 0..NUM_POINTS {
            assert_eq!(
                c_rows.get_amax(k).unwrap().to_bits(),
                rust.get_amax(k).unwrap().to_bits()
            );
            let (a, b, max) = c_rows.get_acc_constraints(k).unwrap();
            let (ra, rb, rmax) = rust.get_acc_constraints(k).unwrap();
            assert_eq!((a, b, max), (ra, rb, rmax), "station {k}");
        }
        drop(c_rows);
        assert_eq!(amax_of(rows, 0, NUM_POINTS), vec![4.0; NUM_POINTS]);

        unsafe {
            copp_constraints_free(rows);
            copp_path_instance_free(instance);
            copp_limit_set_free(limits);
            copp_robot_free(robot);
        }
    }

    #[test]
    fn per_station_bound_holds_one_value_per_station() {
        // |dq/dt| <= v_j at station j gives a <= v_j^2 for q' = 1.
        let s = grid();
        let up = [1.0, 2.0, 3.0, 2.0, 1.0];
        let down = up.map(|v| -v);
        let mut kinematic = no_limits();
        kinematic.component_velocity = CoppSignedBound {
            max: CoppBound {
                kind: CoppBoundKind::PerStation,
                matrix: view(&up, 1),
                ..none()
            },
            min: CoppBound {
                kind: CoppBoundKind::PerStation,
                matrix: view(&down, 1),
                ..none()
            },
        };
        let robot = robot(1);
        let limits = limit_set_with(robot, &kinematic);
        let instance = track_line(robot, &s);
        let rows = generate(instance, limits);
        assert_eq!(amax_of(rows, 0, NUM_POINTS), vec![1.0, 4.0, 9.0, 4.0, 1.0]);

        // The bound fits only an instance with one station per column.
        let short = track_line(robot, &s[..3]);
        let mut no_rows = ptr::null_mut();
        unsafe {
            assert_eq!(
                copp_path_instance_generate_constraints(short, limits, &mut no_rows),
                CoppStatus::SolverInvalidInput
            );
            assert!(no_rows.is_null());
            // A matrix with two rows does not fit one joint.
            let two_rows = [1.0; 2 * NUM_POINTS];
            kinematic.component_velocity.max.matrix = view(&two_rows, 2);
            assert_eq!(
                copp_limit_set_add_kinematic(limits, config(robot), &kinematic),
                CoppStatus::SolverInvalidInput
            );
            copp_path_instance_free(short);
            copp_constraints_free(rows);
            copp_path_instance_free(instance);
            copp_limit_set_free(limits);
            copp_robot_free(robot);
        }
    }

    #[test]
    fn a_limit_set_serves_several_paths_and_its_clone_is_independent() {
        let robot = robot(1);
        let joints = config(robot);
        let limits = limit_set_with(robot, &velocity(2.0));
        let (mut empty, mut clone) = (true, ptr::null_mut());
        unsafe {
            assert_eq!(copp_limit_set_is_empty(limits, &mut empty), CoppStatus::Ok);
            assert!(!empty);
            // A stricter limit in the clone only.
            assert_eq!(copp_limit_set_clone(limits, &mut clone), CoppStatus::Ok);
            assert_eq!(
                copp_limit_set_add_kinematic(clone, joints, &velocity(1.0)),
                CoppStatus::Ok
            );

            // The sets and the instances do not need the robot handle.
            let first = track_line(robot, &grid());
            let second = track_line(robot, &[0.0, 0.5, 1.0]);
            copp_robot_free(robot);
            for (instance, limits, amax) in [
                (first, limits, vec![4.0; NUM_POINTS]),
                (second, limits, vec![4.0; 3]),
                (first, clone, vec![1.0; NUM_POINTS]),
            ] {
                let rows = generate(instance, limits);
                assert_eq!(amax_of(rows, 0, amax.len()), amax);
                copp_constraints_free(rows);
            }

            // The rows refer to neither the instance nor the set.
            let rows = generate(first, limits);
            copp_path_instance_free(first);
            copp_path_instance_free(second);
            copp_limit_set_free(limits);
            copp_limit_set_free(clone);
            assert_eq!(amax_of(rows, 0, NUM_POINTS), vec![4.0; NUM_POINTS]);
            copp_constraints_free(rows);
        }
    }

    #[test]
    fn instance_reports_its_stations_and_outlives_the_robot_and_path_handles() {
        let robot = robot(1);
        let joints = config(robot);
        let mut options = std::mem::MaybeUninit::<CoppPathOptions>::uninit();
        // Waypoints on the line `q = s`, which the spline reproduces.
        let waypoints = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
        let mut path = ptr::null_mut();
        let mut instance = ptr::null_mut();
        unsafe {
            assert_eq!(
                copp_path_default_options(0.0, 1.0, options.as_mut_ptr()),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_path_from_waypoints(view(&waypoints, 1), options.assume_init(), &mut path),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_robot_track_path(robot, joints, path, slice(&grid()), &mut instance),
                CoppStatus::Ok
            );
            copp_path_free(path);
            copp_robot_free(robot);

            // The instance still evaluates the shared path.
            let mut q = CoppMatrixF64::empty();
            let mut dq = CoppMatrixF64::empty();
            let mut ddq = CoppMatrixF64::empty();
            let mut dddq = CoppMatrixF64::empty();
            let at = [0.5];
            assert_eq!(
                copp_path_instance_eval(
                    instance,
                    joints,
                    slice(&at),
                    &mut q,
                    &mut dq,
                    &mut ddq,
                    &mut dddq
                ),
                CoppStatus::Ok
            );
            assert_eq!((q.rows, q.cols), (1, 1));
            assert!((*q.data - 0.5).abs() < 1e-12);
            for m in [q, dq, ddq, dddq] {
                m.free();
            }

            let (mut len, mut start, mut dim) = (0, usize::MAX, 0);
            let mut source = CoppSpace {
                robot: 0,
                index: 0,
                components: 0,
            };
            let mut s = CoppVecF64::empty();
            assert_eq!(copp_path_instance_len(instance, &mut len), CoppStatus::Ok);
            assert_eq!(
                copp_path_instance_idx_s_start(instance, &mut start),
                CoppStatus::Ok
            );
            assert_eq!(copp_path_instance_dim(instance, &mut dim), CoppStatus::Ok);
            assert_eq!(
                copp_path_instance_source(instance, &mut source),
                CoppStatus::Ok
            );
            assert_eq!(copp_path_instance_s(instance, &mut s), CoppStatus::Ok);
            assert_eq!((len, start, dim), (NUM_POINTS, 0, 1));
            assert_eq!(source, joints);
            assert_eq!(std::slice::from_raw_parts(s.data, s.len), grid());
            s.free();
            copp_path_instance_free(instance);
        }
    }

    #[test]
    fn setters_leave_the_instance_unchanged_on_error() {
        let robot = robot(1);
        let instance = track_line(robot, &grid());
        let (mut start, mut tol) = (usize::MAX, f64::NAN);
        unsafe {
            assert_eq!(
                copp_path_instance_set_idx_s_start(instance, 7),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_path_instance_set_path_regularity_tol(instance, 0.5),
                CoppStatus::Ok
            );
            // The station ids would exceed the range of `size_t`.
            assert_eq!(
                copp_path_instance_set_idx_s_start(instance, usize::MAX),
                CoppStatus::SolverInvalidInput
            );
            for bad in [-1.0, f64::NAN] {
                assert_eq!(
                    copp_path_instance_set_path_regularity_tol(instance, bad),
                    CoppStatus::SolverInvalidInput
                );
            }
            assert_eq!(
                copp_path_instance_idx_s_start(instance, &mut start),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_path_instance_path_regularity_tol(instance, &mut tol),
                CoppStatus::Ok
            );
            assert_eq!((start, tol), (7, 0.5));
            // The check takes the station ids of the instance.
            assert_eq!(
                copp_path_instance_check_path_regularity(instance, 7, 11, 2, tol),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_path_instance_check_path_regularity(instance, 0, 4, 2, tol),
                CoppStatus::ConstraintOutOfSBounds
            );
            copp_path_instance_free(instance);
            copp_robot_free(robot);
        }
    }

    #[test]
    fn add_limits_adds_batches_and_limits_a_part() {
        let (robot, other) = (robot(1), robot(1));
        let s: Vec<f64> = (0..10).map(|k| k as f64 / 9.0).collect();
        let fast = limit_set_with(robot, &velocity(2.0));
        let slow = limit_set_with(robot, &velocity(1.0));
        let foreign = limit_set_with(other, &velocity(1.0));
        let mut rows = ptr::null_mut();
        unsafe {
            assert_eq!(copp_constraints_create(10, &mut rows), CoppStatus::Ok);
            // Two batches of five stations, each with its own limits.
            for (batch, limits) in [(0..5, fast), (5..10, slow)] {
                let mut next = usize::MAX;
                assert_eq!(copp_constraints_idx_s_end(rows, &mut next), CoppStatus::Ok);
                assert_eq!(next, batch.start);
                let instance = track_line(robot, &s[batch]);
                assert_eq!(
                    copp_path_instance_set_idx_s_start(instance, next),
                    CoppStatus::Ok
                );
                assert_eq!(
                    copp_constraints_add_limits(rows, limits, instance),
                    CoppStatus::Ok
                );
                copp_path_instance_free(instance);
            }
            assert_eq!(amax_of(rows, 0, 10), [vec![4.0; 5], vec![1.0; 5]].concat());

            // A further limit on the stations 2 and 3 only.
            let part = track_line(robot, &s[2..4]);
            assert_eq!(copp_path_instance_set_idx_s_start(part, 2), CoppStatus::Ok);
            assert_eq!(
                copp_constraints_add_limits(rows, slow, part),
                CoppStatus::Ok
            );
            let amax = amax_of(rows, 0, 10);
            assert_eq!(amax[..5], [4.0, 4.0, 1.0, 1.0, 4.0]);

            // Errors leave the rows unchanged: station ids that neither follow
            // the last station nor lie within the stations, stations at other
            // path parameters, and a limit set of another robot.
            assert_eq!(copp_path_instance_set_idx_s_start(part, 20), CoppStatus::Ok);
            assert_eq!(
                copp_constraints_add_limits(rows, slow, part),
                CoppStatus::SolverInvalidInput
            );
            assert_eq!(copp_path_instance_set_idx_s_start(part, 6), CoppStatus::Ok);
            assert_eq!(
                copp_constraints_add_limits(rows, slow, part),
                CoppStatus::SolverInvalidInput
            );
            assert_eq!(copp_path_instance_set_idx_s_start(part, 2), CoppStatus::Ok);
            assert_eq!(
                copp_constraints_add_limits(rows, foreign, part),
                CoppStatus::SolverInvalidInput
            );
            assert_eq!(amax_of(rows, 0, 10), amax);

            copp_path_instance_free(part);
            copp_constraints_free(rows);
            for limits in [fast, slow, foreign] {
                copp_limit_set_free(limits);
            }
            copp_robot_free(robot);
            copp_robot_free(other);
        }
    }

    #[test]
    fn bounds_and_spaces_are_checked_when_a_limit_is_added() {
        let (robot, other) = (robot(1), robot(1));
        let joints = config(robot);
        let limits = limit_set(robot);
        let mut kinematic = no_limits();
        unsafe {
            // One side only.
            kinematic.component_velocity = CoppSignedBound {
                max: constant(1.0),
                min: none(),
            };
            assert_eq!(
                copp_limit_set_add_kinematic(limits, joints, &kinematic),
                CoppStatus::InvalidArgument
            );
            // An unknown kind.
            kinematic.component_velocity = symmetric(1.0);
            kinematic.component_velocity.max.kind = CoppBoundKind(42);
            assert_eq!(
                copp_limit_set_add_kinematic(limits, joints, &kinematic),
                CoppStatus::InvalidArgument
            );
            // A function bound without a function.
            kinematic.component_velocity.max = CoppBound {
                kind: CoppBoundKind::Function,
                ..none()
            };
            assert_eq!(
                copp_limit_set_add_kinematic(limits, joints, &kinematic),
                CoppStatus::NullPointer
            );
            // An upper value that is not positive.
            kinematic.component_velocity = CoppSignedBound {
                max: constant(-1.0),
                min: constant(-2.0),
            };
            assert_eq!(
                copp_limit_set_add_kinematic(limits, joints, &kinematic),
                CoppStatus::ConstraintInvalidSignedBounds
            );
            // Two values for one joint.
            let two = [1.0, 2.0];
            kinematic.component_velocity = symmetric(1.0);
            kinematic.component_velocity.max = CoppBound {
                kind: CoppBoundKind::PerComponent,
                values: slice(&two),
                ..none()
            };
            assert_eq!(
                copp_limit_set_add_kinematic(limits, joints, &kinematic),
                CoppStatus::SolverInvalidInput
            );
            assert_eq!(
                copp_limit_set_add_dynamic(
                    limits,
                    &CoppTorqueLimits {
                        torque: kinematic.component_velocity
                    }
                ),
                CoppStatus::SolverInvalidInput
            );

            // A handle that names no space, a made-up space of this robot, and
            // the space of another robot.
            let kinematic = velocity(1.0);
            let no_space = CoppSpace {
                robot: 0,
                index: 0,
                components: 0,
            };
            let made_up = CoppSpace {
                components: 2,
                ..joints
            };
            for space in [no_space, made_up] {
                assert_eq!(
                    copp_limit_set_add_kinematic(limits, space, &kinematic),
                    CoppStatus::InvalidArgument
                );
            }
            assert_eq!(
                copp_limit_set_add_kinematic(limits, config(other), &kinematic),
                CoppStatus::SolverInvalidInput
            );
            assert_eq!(
                copp_limit_set_add_kinematic(limits, joints, ptr::null()),
                CoppStatus::NullPointer
            );
            assert_eq!(
                copp_limit_set_add_dynamic(limits, ptr::null()),
                CoppStatus::NullPointer
            );

            // No failed call added a limit.
            let mut empty = false;
            assert_eq!(copp_limit_set_is_empty(limits, &mut empty), CoppStatus::Ok);
            assert!(empty);
            copp_limit_set_free(limits);
            copp_robot_free(robot);
            copp_robot_free(other);
        }
    }

    #[test]
    fn function_bound_failure_reports_the_callback_status() {
        unsafe extern "C" fn failing(
            _user_data: *mut c_void,
            _s: f64,
            _out: *mut f64,
            _len: usize,
        ) -> CoppStatus {
            CoppStatus::PathOutOfRangeS
        }
        unsafe extern "C" fn by_s(
            user_data: *mut c_void,
            s: f64,
            out: *mut f64,
            len: usize,
        ) -> CoppStatus {
            let calls = unsafe { &*user_data.cast::<Cell<usize>>() };
            calls.set(calls.get() + 1);
            for i in 0..len {
                unsafe { *out.add(i) = 1.0 + s };
            }
            CoppStatus::Ok
        }

        let robot = robot(1);
        let instance = track_line(robot, &grid());
        let calls = Cell::new(0usize);
        let mut kinematic = no_limits();
        unsafe {
            // A function is called when the limit becomes rows, not when it is
            // added.
            kinematic.component_velocity = CoppSignedBound {
                max: CoppBound {
                    kind: CoppBoundKind::Function,
                    function: Some(by_s),
                    user_data: (&calls as *const Cell<usize>).cast_mut().cast(),
                    ..none()
                },
                min: constant(-1.0),
            };
            let limits = limit_set_with(robot, &kinematic);
            assert_eq!(calls.get(), 0);
            let rows = generate(instance, limits);
            assert_eq!(calls.get(), NUM_POINTS);
            let amax = amax_of(rows, 0, NUM_POINTS);
            assert_eq!(amax[0], 1.0);
            assert_eq!(amax[NUM_POINTS - 1], 4.0);

            kinematic.component_velocity.max = CoppBound {
                kind: CoppBoundKind::Function,
                function: Some(failing),
                ..none()
            };
            let failing_limits = limit_set_with(robot, &kinematic);
            let mut no_rows = ptr::null_mut();
            assert_eq!(
                copp_path_instance_generate_constraints(instance, failing_limits, &mut no_rows),
                CoppStatus::PathOutOfRangeS
            );
            assert!(no_rows.is_null());
            // The failed limits left no rows behind.
            assert_eq!(
                copp_constraints_add_limits(rows, failing_limits, instance),
                CoppStatus::PathOutOfRangeS
            );
            assert_eq!(amax_of(rows, 0, NUM_POINTS), amax);

            copp_constraints_free(rows);
            copp_limit_set_free(limits);
            copp_limit_set_free(failing_limits);
            copp_path_instance_free(instance);
            copp_robot_free(robot);
        }
    }

    #[test]
    fn reentrant_dynamics_callback_cannot_alias_or_free_handles() {
        struct Reentrant {
            instance: *mut CoppPathInstance,
            limits: *mut CoppLimitSet,
            rows: *mut CoppConstraints,
            instance_read: CoppStatus,
            instance_write: CoppStatus,
            limits_write: CoppStatus,
            rows_read: CoppStatus,
            calls: usize,
        }

        unsafe extern "C" fn reentrant(
            user_data: *mut c_void,
            dim: usize,
            _q: *const f64,
            _dq: *const f64,
            ddq: *const f64,
            tau: *mut f64,
        ) -> CoppStatus {
            let ctx = unsafe { &mut *user_data.cast::<Reentrant>() };
            ctx.calls += 1;
            let mut len = 0usize;
            if !ctx.instance.is_null() {
                ctx.instance_read = unsafe { copp_path_instance_len(ctx.instance, &mut len) };
                ctx.instance_write = unsafe { copp_path_instance_set_idx_s_start(ctx.instance, 7) };
                unsafe { copp_path_instance_free(ctx.instance) };
                ctx.limits_write = unsafe { copp_limit_set_add_dynamic(ctx.limits, &torque(1.0)) };
                unsafe { copp_limit_set_free(ctx.limits) };
            }
            if !ctx.rows.is_null() {
                ctx.rows_read = unsafe { copp_constraints_len(ctx.rows, &mut len) };
                unsafe { copp_constraints_free(ctx.rows) };
            }
            for i in 0..dim {
                unsafe { *tau.add(i) = *ddq.add(i) };
            }
            CoppStatus::Ok
        }

        let mut ctx = Reentrant {
            instance: ptr::null_mut(),
            limits: ptr::null_mut(),
            rows: ptr::null_mut(),
            instance_read: CoppStatus::Ok,
            instance_write: CoppStatus::Ok,
            limits_write: CoppStatus::Ok,
            rows_read: CoppStatus::Ok,
            calls: 0,
        };
        let mut robot = ptr::null_mut();
        unsafe {
            assert_eq!(
                copp_robot_create(
                    1,
                    Some(reentrant),
                    (&mut ctx as *mut Reentrant).cast(),
                    &mut robot
                ),
                CoppStatus::Ok
            );
        }
        let limits = limit_set(robot);
        unsafe {
            assert_eq!(
                copp_limit_set_add_dynamic(limits, &torque(5.0)),
                CoppStatus::Ok
            );
        }

        // A torque limit evaluates the dynamics while the instance and the
        // limit set are borrowed: reads nest, a change and a release are
        // refused.
        let instance = track_line(robot, &grid());
        ctx.instance = instance;
        ctx.limits = limits;
        let rows = generate(instance, limits);
        assert!(ctx.calls > 0);
        assert_eq!(ctx.instance_read, CoppStatus::Ok);
        assert_eq!(ctx.instance_write, CoppStatus::InvalidArgument);
        assert_eq!(ctx.limits_write, CoppStatus::InvalidArgument);

        // Further torque limits reuse the torque coefficients that the first
        // ones computed, so the dynamics do not run again.
        let calls = ctx.calls;
        unsafe {
            assert_eq!(
                copp_constraints_add_limits(rows, limits, instance),
                CoppStatus::Ok
            );
        }
        assert_eq!(ctx.calls, calls);

        // Adding the stations of another instance evaluates the dynamics while
        // the rows are borrowed exclusively.
        let s_new = [1.25, 1.5];
        let next = track_line(robot, &s_new);
        ctx.instance = ptr::null_mut();
        ctx.rows = rows;
        unsafe {
            assert_eq!(
                copp_path_instance_set_idx_s_start(next, NUM_POINTS),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_constraints_add_limits(rows, limits, next),
                CoppStatus::Ok
            );
        }
        assert!(ctx.calls > calls);
        assert_eq!(ctx.rows_read, CoppStatus::InvalidArgument);

        // Every handle is still valid after the refused releases.
        let (mut len, mut start, mut empty) = (0usize, usize::MAX, true);
        unsafe {
            assert_eq!(copp_constraints_len(rows, &mut len), CoppStatus::Ok);
            assert_eq!(len, NUM_POINTS + 2);
            assert_eq!(
                copp_path_instance_idx_s_start(instance, &mut start),
                CoppStatus::Ok
            );
            assert_eq!(start, 0);
            assert_eq!(copp_limit_set_is_empty(limits, &mut empty), CoppStatus::Ok);
            assert!(!empty);
            copp_constraints_free(rows);
            copp_path_instance_free(next);
            copp_path_instance_free(instance);
            copp_limit_set_free(limits);
            copp_robot_free(robot);
        }
    }

    #[test]
    fn torque_coefficients_follow_the_dynamics_and_round_trip() {
        // A point mass on the line `q = s` has `tau = b`: A = 0, B = 1, G = 0.
        let robot = point_masses(1);
        let instance = track_line(robot, &grid());
        let mut coefficients = ptr::null_mut();
        let mut again = ptr::null_mut();
        let mut none_out = ptr::null_mut();
        unsafe {
            assert_eq!(
                copp_path_instance_set_idx_s_start(instance, 10),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_path_instance_torque_coefficients(instance, 11, 3, &mut coefficients),
                CoppStatus::Ok
            );
            let (mut start, mut len, mut dim, mut empty) = (0usize, 0usize, 0usize, true);
            assert_eq!(
                copp_torque_coefficients_idx_s_start(coefficients, &mut start),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_torque_coefficients_len(coefficients, &mut len),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_torque_coefficients_dim(coefficients, &mut dim),
                CoppStatus::Ok
            );
            assert_eq!(
                copp_torque_coefficients_is_empty(coefficients, &mut empty),
                CoppStatus::Ok
            );
            assert_eq!((start, len, dim, empty), (11, 3, 1, false));

            let mut a = CoppMatrixF64::empty();
            let mut b = CoppMatrixF64::empty();
            let mut g = CoppMatrixF64::empty();
            assert_eq!(
                copp_torque_coefficients_matrices(coefficients, &mut a, &mut b, &mut g),
                CoppStatus::Ok
            );
            assert_eq!((a.rows, a.cols), (1, 3));
            assert_eq!(values_of(&a), [0.0; 3]);
            assert_eq!(values_of(&b), [1.0; 3]);
            assert_eq!(values_of(&g), [0.0; 3]);

            // The exported matrices give the same coefficients.
            assert_eq!(
                copp_torque_coefficients_create(
                    11,
                    view_of(&a),
                    view_of(&b),
                    view_of(&g),
                    &mut again
                ),
                CoppStatus::Ok
            );
            assert_eq!(
                *CoppTorqueCoefficients::read(again).unwrap(),
                *CoppTorqueCoefficients::read(coefficients).unwrap()
            );

            // Stations outside the instance and matrices of different shapes
            // are errors.
            assert_eq!(
                copp_path_instance_torque_coefficients(instance, 0, 3, &mut none_out),
                CoppStatus::ConstraintOutOfSBounds
            );
            assert!(none_out.is_null());
            let short = [0.0; 2];
            assert_eq!(
                copp_torque_coefficients_create(
                    11,
                    view(&short, 1),
                    view_of(&b),
                    view_of(&g),
                    &mut none_out
                ),
                CoppStatus::SolverInvalidInput
            );
            assert!(none_out.is_null());

            for m in [a, b, g] {
                m.free();
            }
            copp_torque_coefficients_free(again);
            copp_torque_coefficients_free(coefficients);
            copp_path_instance_free(instance);
            copp_robot_free(robot);
        }
    }

    #[test]
    fn point_mass_dynamics_copy_the_acceleration() {
        unsafe extern "C" fn other(
            _: *mut c_void,
            _: usize,
            _: *const f64,
            _: *const f64,
            _: *const f64,
            _: *mut f64,
        ) -> CoppStatus {
            CoppStatus::Ok
        }

        // A robot gets the point masses of the core for this function only.
        assert!(is_point_mass(copp_point_mass_dynamics));
        assert!(!is_point_mass(other));

        // Called as a plain callback, it copies `ddq` into `tau`.
        let call = |dim: usize, ddq: *const f64, tau: *mut f64| unsafe {
            copp_point_mass_dynamics(ptr::null_mut(), dim, ptr::null(), ptr::null(), ddq, tau)
        };
        let ddq = [1.5, -2.0];
        let mut tau = [f64::NAN; 2];
        assert_eq!(call(2, ddq.as_ptr(), tau.as_mut_ptr()), CoppStatus::Ok);
        assert_eq!(tau, ddq);
        assert_eq!(
            call(2, ptr::null(), tau.as_mut_ptr()),
            CoppStatus::NullPointer
        );
        assert_eq!(call(0, ptr::null(), ptr::null_mut()), CoppStatus::Ok);
    }

    #[test]
    fn torques_need_dynamics() {
        let s = grid();
        for (robot, has_dynamics) in [(robot(1), false), (point_masses(1), true)] {
            let instance = track_line(robot, &s);
            let limits = limit_set(robot);
            let mut rows = ptr::null_mut();
            let mut coefficients = ptr::null_mut();
            unsafe {
                assert_eq!(
                    copp_limit_set_add_dynamic(limits, &torque(5.0)),
                    CoppStatus::Ok
                );
                let generated =
                    copp_path_instance_generate_constraints(instance, limits, &mut rows);
                let message = current_last_error_message_lossy().unwrap_or_default();
                let computed =
                    copp_path_instance_torque_coefficients(instance, 0, 3, &mut coefficients);
                if has_dynamics {
                    assert_eq!((generated, computed), (CoppStatus::Ok, CoppStatus::Ok));
                } else {
                    // A robot without dynamics has no joint torques.
                    assert_eq!(generated, CoppStatus::SolverInvalidInput);
                    assert!(
                        message.contains("a torque limit need dynamics"),
                        "{message}"
                    );
                    assert_eq!(computed, CoppStatus::SolverInvalidInput);
                    assert!(rows.is_null() && coefficients.is_null());
                }
                copp_torque_coefficients_free(coefficients);
                copp_constraints_free(rows);
                copp_limit_set_free(limits);
                copp_path_instance_free(instance);
                copp_robot_free(robot);
            }
        }
    }

    #[test]
    fn constraints_capacity_overflow_is_an_argument_error() {
        let mut rows = ptr::null_mut();
        let huge = 1usize << (usize::BITS - 14);
        let status = unsafe { copp_constraints_create(huge, &mut rows) };
        assert_eq!(status, CoppStatus::InvalidArgument);
        assert!(rows.is_null());
    }

    #[test]
    fn robot_dimension_above_the_allocation_limit_is_an_argument_error() {
        let limit = crate::diag::MAX_ALLOC_BYTES;
        let largest = limit / (24 * std::mem::size_of::<f64>());
        let mut robot = ptr::null_mut();
        let status = unsafe { copp_robot_create(largest, None, ptr::null_mut(), &mut robot) };
        assert_eq!(status, CoppStatus::Ok);
        unsafe { copp_robot_free(robot) };

        for dim in [largest + 1, usize::MAX] {
            let mut robot = ptr::null_mut();
            let status = unsafe { copp_robot_create(dim, None, ptr::null_mut(), &mut robot) };
            assert_eq!(status, CoppStatus::InvalidArgument);
            assert!(robot.is_null());
            let message = current_last_error_message_lossy().unwrap();
            assert!(message.contains(&format!("limit of {limit} bytes")));
        }
    }
}
