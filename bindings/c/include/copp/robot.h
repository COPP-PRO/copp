#ifndef COPP_ROBOT_H
#define COPP_ROBOT_H

/**
 * \file robot.h
 * \brief Robot models, limit sets, path instances, and constraint rows.
 * \ingroup copp_robot
 */

#include <stddef.h>
#include <stdint.h>
#include "copp/core.h"
#include "copp/path.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * \addtogroup copp_robot
 * @{
 */

/**
 * Opaque C handle for a robot model.
 *
 * Create with `copp_robot_create` and release exactly once with
 * `copp_robot_free`. C callers must not inspect or allocate this type
 * directly.
 */
typedef struct CoppRobot CoppRobot;

/**
 * Opaque C handle for a limit set: limits in physical terms, for the paths of
 * one robot.
 *
 * Create with `copp_limit_set_create` or `copp_limit_set_clone` and release
 * exactly once with `copp_limit_set_free`. C callers must not inspect or
 * allocate this type directly.
 */
typedef struct CoppLimitSet CoppLimitSet;

/**
 * Opaque C handle for a path instance: a path of a robot on a grid of
 * stations.
 *
 * Create with `copp_robot_track_path` or `copp_robot_track_derivatives` and
 * release exactly once with `copp_path_instance_free`. C callers must not
 * inspect or allocate this type directly.
 */
typedef struct CoppPathInstance CoppPathInstance;

/**
 * Opaque C handle for constraint rows: the inequalities that limits give at
 * each station, or rows written by hand.
 *
 * Create with `copp_path_instance_generate_constraints` or
 * `copp_constraints_create` and release exactly once with
 * `copp_constraints_free`. C callers must not inspect or allocate this type
 * directly.
 */
typedef struct CoppConstraints CoppConstraints;

/**
 * Opaque C handle for torque coefficients on consecutive stations.
 *
 * Create with `copp_path_instance_torque_coefficients` or
 * `copp_torque_coefficients_create` and release exactly once with
 * `copp_torque_coefficients_free`. C callers must not inspect or allocate
 * this type directly.
 */
typedef struct CoppTorqueCoefficients CoppTorqueCoefficients;

/**
 * Handle of a space of a robot.
 *
 * Every robot has the configuration space, returned by `copp_robot_config`:
 * the coordinates the robot drives, such as joints or machine axes, along
 * which the path is planned. Limits name the space they bound, and a path is
 * given in a space.
 *
 * A handle is a small value that C code copies freely. COPP fills its fields;
 * do not change them. A handle is valid only with the robot that created it:
 * using it with another robot is an error. A zero-initialized handle names no
 * space.
 *
 * # Example
 * The example below gets the configuration space of a robot and tracks a path
 * given in it.
 *
 * ```c
 * struct CoppSpace joints = {0};
 * check(copp_robot_config(robot, &joints));
 * check(copp_robot_track_path(
 *     robot, joints, path, (struct CoppSliceF64){s, n}, &instance));
 * ```
 */
typedef struct CoppSpace {
    /**
     * Identifier of the robot, or zero in a handle that names no space.
     */
    uint64_t robot;
    /**
     * Position of the space among the spaces of the robot; the configuration
     * space has position zero.
     */
    size_t index;
    /**
     * Number of components of a velocity in the space.
     */
    size_t components;
} CoppSpace;

/**
 * C callback for inverse dynamics.
 *
 * The callback receives `dim`-element vectors `q`, `dq`, `ddq`, and must write
 * `dim` torque/force values into `tau` before returning `COPP_STATUS_OK`.
 * The `tau` buffer is filled with `NaN` on entry, and an entry that is not
 * finite afterwards is an error, so callbacks must overwrite every entry. On
 * failure, return a non-OK status; outer COPP APIs report it as a robot
 * dynamics error, with the last error message the callback set, if any.
 *
 * The torques must have the form
 * `tau = M(q) ddq + C(q, dq) dq + g(q) + f(q, sgn(dq))`, where `M(q)` is the
 * inertia matrix, `C(q, dq)` the Coriolis and centrifugal matrix with
 * `C(q, k dq) = k C(q, dq)` for any scalar `k`, `g(q)` the gravity term, and
 * `f` the friction, with the sign taken element-wise. The sign function must
 * map zero and near-zero velocities to `0`, for example
 * `fabs(dq[i]) <= 1e-16`.
 *
 * The friction `f` may only be Coulomb friction, or no friction (`f = 0`).
 * Coulomb friction may depend on the joint positions and on the direction of
 * each joint velocity, but not on the size of the velocity, and it is zero
 * for a joint whose velocity is zero. It may be asymmetric: for example
 * `f[i]` is `f_plus[i]`, `-f_minus[i]`, or `0` when `dq[i] > 0`,
 * `dq[i] < 0`, or `dq[i] == 0`, respectively, where the magnitudes
 * `f_plus[i]` and `f_minus[i]` of the two directions may differ and may
 * depend on `q`. Viscous friction, such as `D dq`, and any other friction
 * that changes with the size of the velocity are not supported: the library
 * does not detect them, and torque limits and torque objectives then use
 * wrong torques.
 *
 * `copp_point_mass_dynamics` is such a callback for unit point masses,
 * `tau = ddq`.
 */
typedef CoppStatus (*CoppInverseDynamicsFn)(void *user_data,
                                            size_t dim,
                                            const double *q,
                                            const double *dq,
                                            const double *ddq,
                                            double *tau);

/**
 * Kind of a `CoppBound`: which of its fields hold the values.
 */
#ifdef __cplusplus
enum CoppBoundKind : int32_t {
#else
enum CoppBoundKind {
#endif
    /**
     * No bound. A side of a `CoppSignedBound` left at this kind is unset.
     */
    COPP_BOUND_KIND_NONE = 0,
    /**
     * `value` for every component at every station.
     */
    COPP_BOUND_KIND_CONSTANT = 1,
    /**
     * `values[i]` for component `i` at every station, one value per
     * component.
     */
    COPP_BOUND_KIND_PER_COMPONENT = 2,
    /**
     * A piecewise-constant function of the path parameter, the same for every
     * component, from `breaks` and `values`.
     */
    COPP_BOUND_KIND_PIECEWISE = 3,
    /**
     * The values `function` writes at the path parameter of each station.
     */
    COPP_BOUND_KIND_FUNCTION = 4,
    /**
     * Entry `(i, j)` of `matrix` for component `i` at station `j` of a path
     * instance, one row per component and one column per station.
     */
    COPP_BOUND_KIND_PER_STATION = 5
#ifndef __cplusplus
    ,
    /** \cond INTERNAL */
    COPP_BOUND_KIND__ABI_I32_MIN = (-2147483647 - 1),
    COPP_BOUND_KIND__ABI_I32_MAX = 2147483647
    /** \endcond */
#endif
};
typedef enum CoppBoundKind CoppBoundKind;

/**
 * C callback that computes the values of a bound at one station.
 *
 * COPP calls it with the path parameter `s` of a station and a buffer `out`
 * of `len` entries, one per component, filled with `NaN`. The callback must
 * write every entry before it returns `COPP_STATUS_OK`. An entry left `NaN`
 * makes the call that turns the limit into constraint rows fail. A non-OK
 * status fails that call with the same status and the last error message the
 * callback set, if any.
 */
typedef CoppStatus (*CoppBoundFn)(void *user_data, double s, double *out, size_t len);

/**
 * Values of one bound of a limit, for every component and every station.
 *
 * `kind` selects the fields that hold the values; the other fields are
 * ignored:
 *
 * | `kind` | Fields | Value of component `i` at a station with parameter `s` |
 * |---|---|---|
 * | `COPP_BOUND_KIND_NONE` | none | no bound |
 * | `COPP_BOUND_KIND_CONSTANT` | `value` | `value` |
 * | `COPP_BOUND_KIND_PER_COMPONENT` | `values` | `values[i]` |
 * | `COPP_BOUND_KIND_PIECEWISE` | `breaks`, `values` | `values[j]` for `breaks[j] <= s <= breaks[j + 1]` |
 * | `COPP_BOUND_KIND_FUNCTION` | `function`, `user_data` | entry `i` written by `function` |
 * | `COPP_BOUND_KIND_PER_STATION` | `matrix` | entry `(i, j)` of `matrix` at station `j` of the path instance |
 *
 * Upper values must be positive and lower values negative; an infinite value
 * sets no limit. A piecewise bound has `m + 1 >= 2` finite, strictly
 * increasing `breaks` and `m` `values`. At an interior break both neighboring
 * values hold, so the stricter one applies, and every station must lie in
 * `[breaks[0], breaks[m]]`.
 *
 * A per-station bound is a `k x n` matrix, with `k` the number of components
 * and `n` the number of stations of a path instance. Column `j` holds the
 * values at station `j` of the instance, counted from zero. Such a limit fits
 * only path instances with `n` stations and is an error on any other. To
 * limit a part of a longer path, use a path instance on just these stations;
 * see `copp_constraints_add_limits`.
 *
 * The values at a station are computed when the limit becomes constraint rows
 * there, so one bound serves any number of paths. Slices and matrices are
 * copied when the limit is added. A function bound keeps `function` and
 * `user_data` and calls them whenever the limit becomes constraint rows, so
 * both must remain valid until the limit set that holds the limit, and every
 * limit set cloned from it, is released.
 *
 * The header helpers `copp_bound_constant`, `copp_bound_per_component`,
 * `copp_bound_per_station`, `copp_bound_piecewise`, and `copp_bound_function`
 * fill this struct.
 */
typedef struct CoppBound {
    /**
     * Kind of the bound.
     */
    CoppBoundKind kind;
    /**
     * Value of a constant bound.
     */
    double value;
    /**
     * Values of a per-component or piecewise bound.
     */
    struct CoppSliceF64 values;
    /**
     * Breaks of a piecewise bound.
     */
    struct CoppSliceF64 breaks;
    /**
     * Callback of a function bound.
     */
    CoppBoundFn function;
    /**
     * User data passed to `function`.
     */
    void *user_data;
    /**
     * Values of a per-station bound, one row per component and one column per
     * station.
     */
    struct CoppMatrixViewF64 matrix;
} CoppBound;

/**
 * Two-sided bound `min <= c <= max` of a limit.
 *
 * Set both sides, or leave both at `COPP_BOUND_KIND_NONE` to set no limit;
 * a side without a limit takes an infinite value. The two sides need not be
 * symmetric. The header helpers `copp_signed_bound` and
 * `copp_signed_bound_symmetric` fill this struct.
 */
typedef struct CoppSignedBound {
    /**
     * Upper bound; values must be positive.
     */
    struct CoppBound max;
    /**
     * Lower bound; values must be negative.
     */
    struct CoppBound min;
} CoppSignedBound;

/**
 * Kinematic limits on the motion of a space.
 *
 * In the configuration space, from `copp_robot_config`, the velocity is
 * `dq/dt = q'(s) * ds/dt` and each field bounds every joint `i`:
 *
 * | Field | Bound |
 * |---|---|
 * | `component_velocity` | `min_i <= dq_i/dt <= max_i` |
 * | `component_acceleration` | `min_i <= d^2q_i/dt^2 <= max_i` |
 * | `component_jerk` | `min_i <= d^3q_i/dt^3 <= max_i` |
 *
 * A field whose sides are both `COPP_BOUND_KIND_NONE` sets no limit, so a
 * zero-initialized struct sets none. Start from one,
 * `struct CoppKinematicLimits limits = {0};`, and set the fields you need: a
 * struct declared without an initializer holds arbitrary values in its other
 * fields. The jerk field needs third derivatives of the path. Constraint rows
 * are added in the order velocity, acceleration, jerk.
 *
 * Bound at least the velocity and the acceleration of every joint. Without
 * acceleration or torque limits, the speed jumps between neighboring stations,
 * for example from rest to full speed. When no limit bounds the motion at some
 * station, the solver returns an error.
 */
typedef struct CoppKinematicLimits {
    /**
     * Bounds on the velocity of each component.
     */
    struct CoppSignedBound component_velocity;
    /**
     * Bounds on the acceleration of each component.
     */
    struct CoppSignedBound component_acceleration;
    /**
     * Bounds on the jerk of each component.
     */
    struct CoppSignedBound component_jerk;
} CoppKinematicLimits;

/**
 * Limits on the joint torques of a robot.
 *
 * `torque` bounds `min_i <= tau_i <= max_i` for each joint `i`. The torques
 * come from the inverse dynamics of the robot, so the robot needs them when
 * the limits become constraint rows; `copp_point_mass_dynamics` gives
 * `tau = ddq`. Both sides at `COPP_BOUND_KIND_NONE` set no limit, so a
 * zero-initialized struct sets none.
 */
typedef struct CoppTorqueLimits {
    /**
     * Bounds on the torque of each joint.
     */
    struct CoppSignedBound torque;
} CoppTorqueLimits;

#ifdef __cplusplus
}
#endif

/**
 * Build a bound of kind `COPP_BOUND_KIND_NONE` with every field cleared.
 */
static inline struct CoppBound copp_bound_none(void)
{
    struct CoppBound bound;
    bound.kind = COPP_BOUND_KIND_NONE;
    bound.value = 0.0;
    bound.values.data = NULL;
    bound.values.len = 0;
    bound.breaks.data = NULL;
    bound.breaks.len = 0;
    bound.function = NULL;
    bound.user_data = NULL;
    bound.matrix.data = NULL;
    bound.matrix.rows = 0;
    bound.matrix.cols = 0;
    bound.matrix.layout = COPP_MATRIX_LAYOUT_COLUMN_MAJOR;
    bound.matrix.leading_dim = 0;
    return bound;
}

/**
 * Build a bound with `value` for every component at every station.
 */
static inline struct CoppBound copp_bound_constant(double value)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_CONSTANT;
    bound.value = value;
    return bound;
}

/**
 * Build a bound with `values[i]` for component `i` at every station.
 *
 * `values` holds `len` entries, one per component. COPP copies them when the
 * limit is added.
 */
static inline struct CoppBound copp_bound_per_component(const double *values, size_t len)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_PER_COMPONENT;
    bound.values.data = values;
    bound.values.len = len;
    return bound;
}

/**
 * Build a bound with entry `(i, j)` of `values` for component `i` at station
 * `j` of a path instance.
 *
 * `values` has one row per component and one column per station; see
 * `CoppBound`. COPP copies the matrix when the limit is added.
 */
static inline struct CoppBound copp_bound_per_station(struct CoppMatrixViewF64 values)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_PER_STATION;
    bound.matrix = values;
    return bound;
}

/**
 * Build a piecewise-constant bound of the path parameter.
 *
 * `breaks` holds `num_breaks` strictly increasing values and `values` holds
 * `num_values = num_breaks - 1` values; see `CoppBound`. COPP copies both
 * arrays when the limit is added.
 */
static inline struct CoppBound copp_bound_piecewise(
    const double *breaks,
    size_t num_breaks,
    const double *values,
    size_t num_values)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_PIECEWISE;
    bound.breaks.data = breaks;
    bound.breaks.len = num_breaks;
    bound.values.data = values;
    bound.values.len = num_values;
    return bound;
}

/**
 * Build a bound whose values `function` writes at each station.
 *
 * `function` and `user_data` must remain valid as long as `CoppBound`
 * requires.
 */
static inline struct CoppBound copp_bound_function(CoppBoundFn function, void *user_data)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_FUNCTION;
    bound.function = function;
    bound.user_data = user_data;
    return bound;
}

/**
 * Build the two-sided bound `min <= c <= max`.
 */
static inline struct CoppSignedBound copp_signed_bound(struct CoppBound max, struct CoppBound min)
{
    struct CoppSignedBound bound;
    bound.max = max;
    bound.min = min;
    return bound;
}

/**
 * Build the symmetric bound `-limit <= c <= limit` for every component, with
 * `limit > 0`.
 */
static inline struct CoppSignedBound copp_signed_bound_symmetric(double limit)
{
    return copp_signed_bound(copp_bound_constant(limit), copp_bound_constant(-limit));
}

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Create a robot model with `dim` joints.
 *
 * `inverse_dynamics` gives the joint torques: COPP calls it with
 * `inverse_dynamics_user_data` whenever it needs them, for torque limits and
 * for torque objectives. Pass `copp_point_mass_dynamics` for unit point
 * masses, `tau = ddq`. A null `inverse_dynamics` gives a robot without joint
 * torques: torque limits and torque objectives on its paths return
 * `COPP_STATUS_SOLVER_INVALID_INPUT`. The dynamics are fixed for the life of
 * the robot.
 *
 * The model describes the machine; a path describes where it goes, and a
 * limit set describes how fast it may move. `copp_robot_track_path` and
 * `copp_robot_track_derivatives` put a path on a grid of stations, and
 * `copp_limit_set_create` starts the limits.
 *
 * On success, `*out_robot` receives a non-null handle that must be released
 * with `copp_robot_free`.
 *
 * # Example
 * The example below creates two three-joint robots: one whose torque is the
 * acceleration times the inertia of each joint, given by a callback that
 * reads the inertias from its user data, and one of unit point masses.
 *
 * ```c
 * static enum CoppStatus inertia_dynamics(
 *     void *user_data,
 *     size_t dim,
 *     const double *q,
 *     const double *dq,
 *     const double *ddq,
 *     double *tau)
 * {
 *     const double *inertia = user_data;
 *     for (size_t i = 0; i < dim; ++i) {
 *         tau[i] = inertia[i] * ddq[i];
 *     }
 *     return COPP_STATUS_OK;
 * }
 *
 * double inertia[3] = {2.0, 1.5, 0.5};
 * struct CoppRobot *robot = NULL;
 * struct CoppRobot *point_masses = NULL;
 * check(copp_robot_create(3, inertia_dynamics, inertia, &robot));
 * check(copp_robot_create(3, copp_point_mass_dynamics, NULL, &point_masses));
 * ```
 *
 * \par Safety
 * `out_robot` must be valid for one `CoppRobot*` write. `inverse_dynamics`,
 * when non-null, must not unwind, must write a `dim`-element `tau` vector when
 * returning `COPP_STATUS_OK`, and must be callable from every thread that uses
 * the robot or its path instances. It and `inverse_dynamics_user_data` must
 * remain valid until the robot handle and every path instance of the robot
 * are released.
 */
CoppStatus copp_robot_create(size_t dim,
                             CoppInverseDynamicsFn inverse_dynamics,
                             void *inverse_dynamics_user_data,
                             struct CoppRobot **out_robot);

/**
 * Inverse dynamics of a unit point mass per joint, `tau = ddq`.
 *
 * Torque limits and torque objectives need inverse dynamics. Pass this
 * function as `inverse_dynamics` to `copp_robot_create` when the torque of
 * each joint is its acceleration, for example to bound the accelerations with
 * a torque limit, or to penalize them with a torque objective. It copies the
 * `dim` values of `ddq` into `tau` and reads neither `user_data`, `q`, nor
 * `dq`, so the user data can be null.
 *
 * # Example
 * The example below creates a two-joint robot whose torques are its
 * accelerations.
 *
 * ```c
 * struct CoppRobot *robot = NULL;
 * check(copp_robot_create(2, copp_point_mass_dynamics, NULL, &robot));
 * ```
 *
 * \par Errors
 * Returns `COPP_STATUS_NULL_POINTER` when `dim` is non-zero and `ddq` or
 * `tau` is null, and `COPP_STATUS_INVALID_ARGUMENT` when one of them is not
 * aligned for a `double`.
 *
 * \par Safety
 * When `dim` is non-zero, `ddq` must be valid for `dim` reads and `tau` for
 * `dim` writes.
 */
CoppStatus copp_point_mass_dynamics(void *user_data,
                                    size_t dim,
                                    const double *q,
                                    const double *dq,
                                    const double *ddq,
                                    double *tau);

/**
 * Return the number of joints of a robot.
 *
 * \par Safety
 * `robot` must be a live handle returned by `copp_robot_create`. `out_dim`
 * must be valid for one `size_t` write.
 */
CoppStatus copp_robot_dim(const struct CoppRobot *robot, size_t *out_dim);

/**
 * Return the configuration space of a robot: the coordinates it drives.
 *
 * Pass the handle to the functions that take a space, such as
 * `copp_robot_track_path` and `copp_limit_set_add_kinematic`. Its components
 * are the joints.
 *
 * \par Safety
 * `robot` must be a live handle returned by `copp_robot_create`. `out_space`
 * must be valid for one `CoppSpace` write.
 */
CoppStatus copp_robot_config(const struct CoppRobot *robot, struct CoppSpace *out_space);

/**
 * Create a path instance: the path `path` of a robot on the stations `s`.
 *
 * `path` gives the path in `space`: in the configuration space, from
 * `copp_robot_config`, it gives the joint positions `q(s)`. `s` must be
 * finite, strictly increasing, non-empty, and within the parameter range of
 * the path. COPP evaluates the path at the stations up to second order here,
 * and up to third order when a jerk limit first needs it; jerk limits need a
 * path with third derivatives.
 *
 * The instance holds no limits: `copp_path_instance_generate_constraints`
 * turns a limit set into constraint rows on its stations. It shares the robot
 * and the path, so both handles can be released before the instance. On
 * success, `*out_instance` receives a non-null handle that must be released
 * with `copp_path_instance_free`.
 *
 * # Example
 * The example below tracks a path on `n` stations, turns the limits of a
 * limit set into constraint rows, and describes a TOPP2 problem on both.
 *
 * ```c
 * struct CoppSpace joints = {0};
 * struct CoppPathInstance *instance = NULL;
 * struct CoppConstraints *constraints = NULL;
 * check(copp_robot_config(robot, &joints));
 * check(copp_robot_track_path(
 *     robot, joints, path, (struct CoppSliceF64){s, n}, &instance));
 * check(copp_path_instance_generate_constraints(instance, limits, &constraints));
 * struct Topp2Problem problem = {instance, constraints, 0, n - 1, 0.0, 0.0};
 * ```
 *
 * \par Safety
 * `robot` and `path` must be live handles. `s.data` must be valid for `s.len`
 * reads when non-empty. `out_instance` must be valid for one
 * `CoppPathInstance*` write.
 */
CoppStatus copp_robot_track_path(const struct CoppRobot *robot,
                                 struct CoppSpace space,
                                 const struct CoppPath *path,
                                 struct CoppSliceF64 s,
                                 struct CoppPathInstance **out_instance);

/**
 * Create a path instance from derivatives sampled at the stations `s`.
 *
 * `q`, `dq`, and `ddq` hold the path in `space` and its first two derivatives
 * with respect to `s`, as `dim x N` matrices with one column per station,
 * where `N = s.len`. `dddq` holds the third derivative in the same shape;
 * pass an empty `0 x 0` view when it is not available, and jerk limits are
 * then rejected. Contiguous column-major input is the fast path; other valid
 * layouts are copied once. The values are copied, and the instance evaluates
 * the path only at its stations.
 *
 * Otherwise this matches `copp_robot_track_path`.
 *
 * \par Safety
 * `robot` must be a live handle. Non-empty views must point to valid `double`
 * arrays for their declared layouts, and `s.data` must be valid for `s.len`
 * reads when non-empty. `out_instance` must be valid for one
 * `CoppPathInstance*` write.
 */
CoppStatus copp_robot_track_derivatives(const struct CoppRobot *robot,
                                        struct CoppSpace space,
                                        struct CoppMatrixViewF64 q,
                                        struct CoppMatrixViewF64 dq,
                                        struct CoppMatrixViewF64 ddq,
                                        struct CoppMatrixViewF64 dddq,
                                        struct CoppSliceF64 s,
                                        struct CoppPathInstance **out_instance);

/**
 * Release a robot handle created by `copp_robot_create`.
 *
 * Passing null is allowed and has no effect. Path instances of the robot keep
 * the model alive until they are released.
 *
 * \par Safety
 * `robot` must either be null or a handle returned by `copp_robot_create` that
 * has not already been released.
 */
void copp_robot_free(struct CoppRobot *robot);

/**
 * Create a limit set without limits, for the paths of `robot`.
 *
 * A limit set holds limits in physical terms: how fast a machine, a tool, or
 * a process may move. `copp_limit_set_add_kinematic` bounds the motion in one
 * space of the robot, and `copp_limit_set_add_dynamic` bounds the torque.
 * Limits may overlap: each one gives its own constraint rows, so the stricter
 * limit holds.
 *
 * A set belongs to one robot, but it knows no path and no station, so it
 * serves any number of paths of this robot. It becomes constraint rows on the
 * stations of a path instance in one of two ways:
 *
 * - `copp_path_instance_generate_constraints` creates the constraint rows of
 *   one path;
 * - `copp_constraints_add_limits` adds rows to existing constraint rows, for
 *   new stations after the last one or for stations that are there already.
 *
 * The set does not keep the robot: the robot handle can be released while the
 * set is in use. On success, `*out_limits` receives a non-null handle that
 * must be released with `copp_limit_set_free`.
 *
 * # Example
 * The example below bounds the velocity, the acceleration, and the torque of
 * three joints, and turns the limits into the constraint rows of a path.
 *
 * ```c
 * double vmax[] = {1.0, 1.0, 2.0};
 * double vmin[] = {-1.0, -1.0, -2.0};
 * struct CoppSpace joints = {0};
 * struct CoppKinematicLimits kinematic = {0};
 * struct CoppTorqueLimits torque = {0};
 * struct CoppLimitSet *limits = NULL;
 * struct CoppConstraints *constraints = NULL;
 *
 * check(copp_robot_config(robot, &joints));
 * check(copp_limit_set_create(robot, &limits));
 * kinematic.component_velocity = copp_signed_bound(
 *     copp_bound_per_component(vmax, 3), copp_bound_per_component(vmin, 3));
 * kinematic.component_acceleration = copp_signed_bound_symmetric(4.0);
 * check(copp_limit_set_add_kinematic(limits, joints, &kinematic));
 * torque.torque = copp_signed_bound_symmetric(50.0);
 * check(copp_limit_set_add_dynamic(limits, &torque));
 *
 * check(copp_path_instance_generate_constraints(instance, limits, &constraints));
 * ```
 *
 * \par Safety
 * `robot` must be a live handle returned by `copp_robot_create`. `out_limits`
 * must be valid for one `CoppLimitSet*` write.
 */
CoppStatus copp_limit_set_create(const struct CoppRobot *robot, struct CoppLimitSet **out_limits);

/**
 * Add kinematic limits on the motion in `space` to a limit set.
 *
 * `space` selects the space whose motion `kinematic` bounds: for the
 * configuration space, from `copp_robot_config`, the components are the
 * joints. See `CoppKinematicLimits` for the fields.
 *
 * Mistakes that need no station are reported here: a space of another robot,
 * a bound with the wrong number of values, an upper value that is not
 * positive, a lower value that is not negative, or `NaN`. The others are
 * reported when the set becomes constraint rows: a piecewise bound that does
 * not cover the stations, a matrix without one column per station, or a wrong
 * value from a function. On error the set is unchanged.
 *
 * \par Safety
 * `limits` must be a live handle. `kinematic` must point to one valid
 * `CoppKinematicLimits` whose non-empty slices and matrix views point to valid
 * `double` arrays for the duration of this call.
 */
CoppStatus copp_limit_set_add_kinematic(struct CoppLimitSet *limits,
                                        struct CoppSpace space,
                                        const struct CoppKinematicLimits *kinematic);

/**
 * Add limits on the joint torques to a limit set.
 *
 * `torque` bounds the torques that the dynamics of the robot give; see
 * `CoppTorqueLimits`. A bound must have one value per joint. As with
 * `copp_limit_set_add_kinematic`, mistakes that need no station are reported
 * here, and on error the set is unchanged.
 *
 * \par Safety
 * `limits` must be a live handle. `torque` must point to one valid
 * `CoppTorqueLimits` whose non-empty slices and matrix views point to valid
 * `double` arrays for the duration of this call.
 */
CoppStatus copp_limit_set_add_dynamic(struct CoppLimitSet *limits,
                                      const struct CoppTorqueLimits *torque);

/**
 * Report whether a limit set has no limits.
 *
 * \par Safety
 * `limits` must be a live handle. `out_is_empty` must be valid for one `bool`
 * write.
 */
CoppStatus copp_limit_set_is_empty(const struct CoppLimitSet *limits, bool *out_is_empty);

/**
 * Create a limit set with the limits of another one.
 *
 * The two sets are independent afterwards: adding a limit to one leaves the
 * other unchanged. For example, keep the limits of the machine in one set, and
 * add the limits of each process to a clone of it. A function bound is shared:
 * its `function` and `user_data` must remain valid until both sets are
 * released.
 *
 * On success, `*out_limits` receives a non-null handle that must be released
 * with `copp_limit_set_free`.
 *
 * \par Safety
 * `limits` must be a live handle. `out_limits` must be valid for one
 * `CoppLimitSet*` write.
 */
CoppStatus copp_limit_set_clone(const struct CoppLimitSet *limits,
                                struct CoppLimitSet **out_limits);

/**
 * Release a limit set handle.
 *
 * Passing null is allowed and has no effect. Constraint rows created from the
 * set are not affected.
 *
 * \par Safety
 * `limits` must either be null or a live handle that has not already been
 * released.
 */
void copp_limit_set_free(struct CoppLimitSet *limits);

/**
 * Number the stations of a path instance from `idx_s_start` on, instead of
 * from zero.
 *
 * Station ids say where the path lies within a longer one, whose constraint
 * rows grow batch by batch: `copp_constraints_add_limits` puts the rows at
 * these ids. For the batch after the last one, pass the value that
 * `copp_constraints_idx_s_end` returns.
 *
 * Call it right after the instance is created. Constraint rows keep the ids
 * they were created with, so renumbering an instance afterwards does not move
 * its rows. On error the instance is unchanged.
 *
 * # Example
 * The example below adds the next batch of stations of a long path to its
 * constraint rows.
 *
 * ```c
 * size_t next = 0;
 * struct CoppPathInstance *batch = NULL;
 * check(copp_constraints_idx_s_end(constraints, &next));
 * check(copp_robot_track_path(
 *     robot, joints, path, (struct CoppSliceF64){s_batch, n_batch}, &batch));
 * check(copp_path_instance_set_idx_s_start(batch, next));
 * check(copp_constraints_add_limits(constraints, limits, batch));
 * ```
 *
 * \par Safety
 * `instance` must be a live handle.
 */
CoppStatus copp_path_instance_set_idx_s_start(struct CoppPathInstance *instance,
                                              size_t idx_s_start);

/**
 * Set the tolerance of the path-regularity check that solver problems run on
 * a path instance.
 *
 * `tol` must be nonnegative; positive infinity disables the check. On error
 * the instance is unchanged.
 *
 * \par Safety
 * `instance` must be a live handle.
 */
CoppStatus copp_path_instance_set_path_regularity_tol(struct CoppPathInstance *instance,
                                                      double tol);

/**
 * Return the tolerance of the path-regularity check that solver problems run
 * on a path instance.
 *
 * \par Safety
 * `instance` must be a live handle. `out_tol` must be valid for one `double`
 * write.
 */
CoppStatus copp_path_instance_path_regularity_tol(const struct CoppPathInstance *instance,
                                                  double *out_tol);

/**
 * Return the number of joints of the robot of a path instance.
 *
 * \par Safety
 * `instance` must be a live handle. `out_dim` must be valid for one `size_t`
 * write.
 */
CoppStatus copp_path_instance_dim(const struct CoppPathInstance *instance, size_t *out_dim);

/**
 * Return the space the path of an instance is given in.
 *
 * \par Safety
 * `instance` must be a live handle. `out_space` must be valid for one
 * `CoppSpace` write.
 */
CoppStatus copp_path_instance_source(const struct CoppPathInstance *instance,
                                     struct CoppSpace *out_space);

/**
 * Return the number of stations of a path instance, at least one.
 *
 * \par Safety
 * `instance` must be a live handle. `out_len` must be valid for one `size_t`
 * write.
 */
CoppStatus copp_path_instance_len(const struct CoppPathInstance *instance, size_t *out_len);

/**
 * Return the station id of the first station of a path instance.
 *
 * It is zero, unless `copp_path_instance_set_idx_s_start` set another one. The
 * stations have the ids `[idx_s_start, idx_s_start + len)`.
 *
 * \par Safety
 * `instance` must be a live handle. `out_idx_s_start` must be valid for one
 * `size_t` write.
 */
CoppStatus copp_path_instance_idx_s_start(const struct CoppPathInstance *instance,
                                          size_t *out_idx_s_start);

/**
 * Export the path parameters of the stations of a path instance, in
 * increasing order.
 *
 * On success, `out_s` owns a COPP-allocated vector that must be released with
 * `copp_vec_f64_free`.
 *
 * \par Safety
 * `instance` must be a live handle. `out_s` must be valid for one `CoppVecF64`
 * write.
 */
CoppStatus copp_path_instance_s(const struct CoppPathInstance *instance, struct CoppVecF64 *out_s);

/**
 * Evaluate the path of an instance at the parameters `s`, in `space`.
 *
 * The four outputs receive `dim x s.len` column-major matrices with the
 * position and its first three derivatives with respect to `s`. For example,
 * after solving, evaluate the configuration space on a time grid to get the
 * commands of every axis. `s` needs no order. A parameter must lie within the
 * source of the instance: within the range of a path, or on a station of
 * sampled derivatives. When the source has no third derivative, `out_dddq`
 * receives an empty matrix. Every output must be released with
 * `copp_matrix_f64_free`.
 *
 * \par Safety
 * `instance` must be a live handle. `s.data` must be valid for `s.len` reads
 * when non-empty. Every output pointer must be valid for one `CoppMatrixF64`
 * write.
 */
CoppStatus copp_path_instance_eval(const struct CoppPathInstance *instance,
                                   struct CoppSpace space,
                                   struct CoppSliceF64 s,
                                   struct CoppMatrixF64 *out_q,
                                   struct CoppMatrixF64 *out_dq,
                                   struct CoppMatrixF64 *out_ddq,
                                   struct CoppMatrixF64 *out_dddq);

/**
 * Check the regularity of the path of an instance over the stations
 * `[idx_s_start, idx_s_final]` for `order` `2` or `3`, with tolerance `tol`.
 *
 * A second-order problem needs a path with a continuous first derivative and
 * a bounded second derivative; a third-order problem also needs a continuous
 * second derivative. The solvers see the derivatives only at the stations, so
 * both requirements are tested interval by interval: the trapezoidal step of
 * the next derivative must reproduce the change across the interval, within
 * `tol` times the derivative scale. The third-order test needs the third
 * derivative, which the instance has once a jerk limit needed it, or when the
 * sampled derivatives include it; otherwise only the second-order test runs.
 *
 * Solver problems that have the path instance run this check by themselves,
 * with the tolerance of `copp_path_instance_path_regularity_tol`. Call it for
 * a problem that reads the constraint rows alone. On failure, the last error
 * message names the interval and the remedy.
 *
 * \par Safety
 * `instance` must be a live handle.
 */
CoppStatus copp_path_instance_check_path_regularity(const struct CoppPathInstance *instance,
                                                    size_t idx_s_start,
                                                    size_t idx_s_final,
                                                    uint8_t order,
                                                    double tol);

/**
 * Compute the torque coefficients of the robot dynamics on the stations
 * `[idx_s_start, idx_s_start + len)` of a path instance.
 *
 * A solver problem that has the path instance takes the coefficients by
 * itself. Call this when a COPP problem reads the constraint rows alone and
 * an objective uses torque, and set the result as `torque_coefficients` of
 * the problem. Coefficients that a torque limit computed are copied from the
 * instance; the others are computed from the robot dynamics.
 *
 * On success, `*out_coefficients` receives a non-null handle that must be
 * released with `copp_torque_coefficients_free`.
 *
 * \par Safety
 * `instance` must be a live handle. `out_coefficients` must be valid for one
 * `CoppTorqueCoefficients*` write.
 */
CoppStatus copp_path_instance_torque_coefficients(const struct CoppPathInstance *instance,
                                                  size_t idx_s_start,
                                                  size_t len,
                                                  struct CoppTorqueCoefficients **out_coefficients);

/**
 * Turn the limits of a limit set into constraint rows on every station of a
 * path instance.
 *
 * The rows carry the station ids of the instance and refer to neither the
 * instance nor the limit set. Give a solver problem both the instance and the
 * rows: it then checks that the path can be time-parameterized, and its
 * objectives may use the torque. From the rows alone, it reads only the rows.
 *
 * To add further limits to the rows, or the stations of the next path, use
 * `copp_constraints_add_limits`, which also lists the errors.
 *
 * On success, `*out_constraints` receives a non-null handle that must be
 * released with `copp_constraints_free`.
 *
 * # Example
 * The example below creates the constraint rows of a path and solves a TOPP2
 * problem on it.
 *
 * ```c
 * struct CoppConstraints *constraints = NULL;
 * struct Topp2RaOptions options;
 * struct CoppVecF64 a = {0};
 *
 * check(copp_path_instance_generate_constraints(instance, limits, &constraints));
 * struct Topp2Problem problem = {instance, constraints, 0, n - 1, 0.0, 0.0};
 * check(topp2_ra_default_options(&options));
 * check(topp2_ra(problem, options, &a));
 * ```
 *
 * \par Safety
 * `instance` and `limits` must be live handles. `out_constraints` must be
 * valid for one `CoppConstraints*` write.
 */
CoppStatus copp_path_instance_generate_constraints(const struct CoppPathInstance *instance,
                                                   const struct CoppLimitSet *limits,
                                                   struct CoppConstraints **out_constraints);

/**
 * Release a path instance handle.
 *
 * Passing null is allowed and has no effect. Constraint rows created on the
 * instance are not affected.
 *
 * \par Safety
 * `instance` must either be null or a live handle that has not already been
 * released.
 */
void copp_path_instance_free(struct CoppPathInstance *instance);

/**
 * Create empty constraint rows with room for `capacity` stations.
 *
 * Add stations with `copp_constraints_append_s` and rows with
 * `copp_constraints_add_raw_*`, or add the stations of a path instance with
 * the rows of a limit set with `copp_constraints_add_limits`. On success,
 * `*out_constraints` receives a non-null handle that must be released with
 * `copp_constraints_free`.
 *
 * # Example
 * The example below writes the rows `a <= 4` and `|b| <= 2` of one coordinate
 * on three stations by hand.
 *
 * ```c
 * double s[] = {0.0, 0.5, 1.0};
 * double amax[] = {4.0, 4.0, 4.0};
 * double acc_a[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
 * double acc_b[] = {1.0, -1.0, 1.0, -1.0, 1.0, -1.0};
 * double acc_max[] = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
 * struct CoppConstraints *rows = NULL;
 * check(copp_constraints_create(3, &rows));
 * check(copp_constraints_append_s(rows, (struct CoppSliceF64){s, 3}));
 * check(copp_constraints_add_raw_1st(rows, 0, COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(amax, 1, 3)));
 * check(copp_constraints_add_raw_2nd(
 *     rows,
 *     0,
 *     COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_a, 2, 3),
 *     COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_b, 2, 3),
 *     COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_max, 2, 3)));
 * ```
 *
 * \par Safety
 * `out_constraints` must be valid for one `CoppConstraints*` write.
 */
CoppStatus copp_constraints_create(size_t capacity, struct CoppConstraints **out_constraints);

/**
 * Append strictly increasing stations to constraint rows.
 *
 * Empty input is a no-op. Non-empty input must be finite, strictly
 * increasing, and start after the last station.
 *
 * \par Safety
 * `constraints` must be a live handle. `s.data` must be valid for `s.len`
 * reads when non-empty.
 */
CoppStatus copp_constraints_append_s(struct CoppConstraints *constraints, struct CoppSliceF64 s);

/**
 * Add first-order rows over existing stations.
 *
 * `amax` is an `R x N` matrix. For each station column, COPP reduces the `R`
 * rows to their minimum and tightens the first-order bound
 * `a <= min_r amax[r, station]` on stations `idx_s .. idx_s + N`. Contiguous
 * column-major input is the fast path; other valid layouts are copied once.
 *
 * \par Safety
 * `constraints` must be a live handle. Non-empty views must point to valid
 * `double` arrays for their declared layouts.
 */
CoppStatus copp_constraints_add_raw_1st(struct CoppConstraints *constraints,
                                        size_t idx_s,
                                        struct CoppMatrixViewF64 amax);

/**
 * Add second-order inequality rows over existing stations.
 *
 * The matrices have the same shape `R x N`. Each row stores one inequality
 * `acc_a * a + acc_b * b <= acc_max` on stations `idx_s .. idx_s + N`;
 * negate a row to write a lower bound. Contiguous column-major input is the
 * fast path; other valid layouts are copied once.
 *
 * \par Safety
 * `constraints` must be a live handle. Non-empty views must point to valid
 * `double` arrays for their declared layouts.
 */
CoppStatus copp_constraints_add_raw_2nd(struct CoppConstraints *constraints,
                                        size_t idx_s,
                                        struct CoppMatrixViewF64 acc_a,
                                        struct CoppMatrixViewF64 acc_b,
                                        struct CoppMatrixViewF64 acc_max);

/**
 * Add third-order nonlinear inequality rows over existing stations.
 *
 * The matrices have the same shape `R x N`. Each row stores one inequality
 * `sqrt(a) * (jerk_a*a + jerk_b*b + jerk_c*c + jerk_d) <= jerk_max` on
 * stations `idx_s .. idx_s + N`; negate a row to write a lower bound.
 * Contiguous column-major input is the fast path; other valid layouts are
 * copied once.
 *
 * \par Safety
 * `constraints` must be a live handle. Non-empty views must point to valid
 * `double` arrays for their declared layouts.
 */
CoppStatus copp_constraints_add_raw_3rd(struct CoppConstraints *constraints,
                                        size_t idx_s,
                                        struct CoppMatrixViewF64 jerk_a,
                                        struct CoppMatrixViewF64 jerk_b,
                                        struct CoppMatrixViewF64 jerk_c,
                                        struct CoppMatrixViewF64 jerk_d,
                                        struct CoppMatrixViewF64 jerk_max);

/**
 * Add the rows of a limit set on the stations of a path instance.
 *
 * The station ids of `instance` choose between two uses:
 *
 * - They start right after the last station: the stations are added, with
 *   their rows. Online planning grows one `CoppConstraints` in this way,
 *   batch by batch, and each batch brings its own limits. Number a batch with
 *   `copp_path_instance_set_idx_s_start` and `copp_constraints_idx_s_end`;
 *   new constraint rows start at station id zero.
 * - They name stations that exist, at the same path parameters: these
 *   stations get more rows, and the stricter limit holds. Use a short path
 *   instance to limit only a part of a path.
 *
 * This fails when the station ids of `instance` do neither, a path parameter
 * of an existing station differs, the parameters of new stations do not
 * increase from the last one, `limits` belongs to another robot, a piecewise
 * bound does not cover the stations, a per-station bound does not have one
 * column per station of `instance`, a bound function gives `NaN` or a value
 * with the wrong sign, a jerk limit meets a path without third derivatives,
 * or the dynamics fail. The constraint rows are then unchanged.
 *
 * # Example
 * The example below grows constraint rows by two batches of 50 stations, each
 * with its own limit set, and then drops the first 30 stations. A problem
 * whose stations come from several batches reads the rows alone.
 *
 * ```c
 * struct CoppConstraints *constraints = NULL;
 * check(copp_constraints_create(100, &constraints));
 * for (size_t k = 0; k < 2; ++k) {
 *     size_t next = 0;
 *     struct CoppPathInstance *batch = NULL;
 *     check(copp_constraints_idx_s_end(constraints, &next));
 *     check(copp_robot_track_path(
 *         robot, joints, path, (struct CoppSliceF64){s + 50 * k, 50}, &batch));
 *     check(copp_path_instance_set_idx_s_start(batch, next));
 *     check(copp_constraints_add_limits(constraints, limits[k], batch));
 *     copp_path_instance_free(batch);
 * }
 * check(copp_constraints_pop_front_n(constraints, 30));
 * struct Topp2Problem problem = {NULL, constraints, 30, 99, 0.0, 0.0};
 * ```
 *
 * \par Safety
 * `constraints`, `limits`, and `instance` must be live handles.
 */
CoppStatus copp_constraints_add_limits(struct CoppConstraints *constraints,
                                       const struct CoppLimitSet *limits,
                                       const struct CoppPathInstance *instance);

/**
 * Remove every station and row.
 *
 * When `keep_idx_s` is non-zero, the next appended station keeps the current
 * global station index; otherwise indices restart at zero.
 *
 * \par Safety
 * `constraints` must be a live handle.
 */
CoppStatus copp_constraints_clear(struct CoppConstraints *constraints, uint8_t keep_idx_s);

/**
 * Remove `n_cols` stations from the front.
 *
 * \par Safety
 * `constraints` must be a live handle.
 */
CoppStatus copp_constraints_pop_front_n(struct CoppConstraints *constraints, size_t n_cols);

/**
 * Remove `n_cols` stations from the back.
 *
 * \par Safety
 * `constraints` must be a live handle.
 */
CoppStatus copp_constraints_pop_back_n(struct CoppConstraints *constraints, size_t n_cols);

/**
 * Remove front stations so the kept window starts at `idx_s_cut` or later.
 *
 * \par Safety
 * `constraints` must be a live handle.
 */
CoppStatus copp_constraints_pop_front_until(struct CoppConstraints *constraints, size_t idx_s_cut);

/**
 * Remove back stations so the kept window ends before `idx_s_cut`.
 *
 * \par Safety
 * `constraints` must be a live handle.
 */
CoppStatus copp_constraints_pop_back_until(struct CoppConstraints *constraints, size_t idx_s_cut);

/**
 * Return the number of stations of constraint rows.
 *
 * \par Safety
 * `constraints` must be a live handle. `out_len` must be valid for one
 * `size_t` write.
 */
CoppStatus copp_constraints_len(const struct CoppConstraints *constraints, size_t *out_len);

/**
 * Report whether constraint rows have no stations.
 *
 * \par Safety
 * `constraints` must be a live handle. `out_is_empty` must be valid for one
 * `bool` write.
 */
CoppStatus copp_constraints_is_empty(const struct CoppConstraints *constraints, bool *out_is_empty);

/**
 * Return the station id of the first station of the constraint rows.
 *
 * The stations are `[idx_s_start, idx_s_end)`.
 *
 * \par Safety
 * `constraints` must be a live handle. `out_idx_s_start` must be valid for
 * one `size_t` write.
 */
CoppStatus copp_constraints_idx_s_start(const struct CoppConstraints *constraints,
                                        size_t *out_idx_s_start);

/**
 * Return the exclusive end of the stations of the constraint rows, in station
 * ids.
 *
 * The stations are `[idx_s_start, idx_s_end)`.
 *
 * \par Safety
 * `constraints` must be a live handle. `out_idx_s_end` must be valid for one
 * `size_t` write.
 */
CoppStatus copp_constraints_idx_s_end(const struct CoppConstraints *constraints,
                                      size_t *out_idx_s_end);

/**
 * Return the allocated row counts of the first-, second-, and third-order
 * constraints of constraint rows.
 *
 * \par Safety
 * `constraints` must be a live handle. Every output pointer must be valid for
 * one `size_t` write.
 */
CoppStatus copp_constraints_constraint_rows(const struct CoppConstraints *constraints,
                                            size_t *out_amax_rows,
                                            size_t *out_acc_rows,
                                            size_t *out_jerk_rows);

/**
 * Read the parameter `s[idx_s]` of one station of constraint rows.
 *
 * \par Safety
 * `constraints` must be a live handle. `out_s` must be valid for one `double`
 * write.
 */
CoppStatus copp_constraints_get_s(const struct CoppConstraints *constraints,
                                  size_t idx_s,
                                  double *out_s);

/**
 * Read the first-order upper bound `amax[idx_s]` of one station of constraint
 * rows.
 *
 * \par Safety
 * `constraints` must be a live handle. `out_amax` must be valid for one
 * `double` write.
 */
CoppStatus copp_constraints_get_amax(const struct CoppConstraints *constraints,
                                     size_t idx_s,
                                     double *out_amax);

/**
 * Export the station parameters of constraint rows over
 * `[idx_s_from, idx_s_to)`.
 *
 * On success, `out_s` owns a COPP-allocated vector that must be released with
 * `copp_vec_f64_free`.
 *
 * \par Safety
 * `constraints` must be a live handle. `out_s` must be valid for one
 * `CoppVecF64` write.
 */
CoppStatus copp_constraints_s_vec(const struct CoppConstraints *constraints,
                                  size_t idx_s_from,
                                  size_t idx_s_to,
                                  struct CoppVecF64 *out_s);

/**
 * Export the first-order upper bounds of constraint rows over
 * `[idx_s_from, idx_s_to)`.
 *
 * On success, `out_amax` owns a COPP-allocated vector that must be released
 * with `copp_vec_f64_free`.
 *
 * \par Safety
 * `constraints` must be a live handle. `out_amax` must be valid for one
 * `CoppVecF64` write.
 */
CoppStatus copp_constraints_amax_vec(const struct CoppConstraints *constraints,
                                     size_t idx_s_from,
                                     size_t idx_s_to,
                                     struct CoppVecF64 *out_amax);

/**
 * Export the second-order rows of constraint rows at one station.
 *
 * On success, the three outputs are `valid_rows x 1` column-major matrices
 * that must each be released with `copp_matrix_f64_free`.
 *
 * \par Safety
 * `constraints` must be a live handle. Every output pointer must be valid for
 * one `CoppMatrixF64` write.
 */
CoppStatus copp_constraints_acc_constraints_at(const struct CoppConstraints *constraints,
                                               size_t idx_s,
                                               struct CoppMatrixF64 *out_acc_a,
                                               struct CoppMatrixF64 *out_acc_b,
                                               struct CoppMatrixF64 *out_acc_max);

/**
 * Export the nonlinear third-order rows of constraint rows at one station.
 *
 * On success, the five outputs are `valid_rows x 1` column-major matrices
 * that must each be released with `copp_matrix_f64_free`.
 *
 * \par Safety
 * `constraints` must be a live handle. Every output pointer must be valid for
 * one `CoppMatrixF64` write.
 */
CoppStatus copp_constraints_jerk_constraints_at(const struct CoppConstraints *constraints,
                                                size_t idx_s,
                                                struct CoppMatrixF64 *out_jerk_a,
                                                struct CoppMatrixF64 *out_jerk_b,
                                                struct CoppMatrixF64 *out_jerk_c,
                                                struct CoppMatrixF64 *out_jerk_d,
                                                struct CoppMatrixF64 *out_jerk_max);

/**
 * Evaluate the maximum TOPP2 constraint violations of a second-order profile
 * on constraint rows.
 *
 * `a` holds `a[k] = dot{s}_k^2` on the stations
 * `[idx_s_start, idx_s_start + a.len)`. The path acceleration of each
 * interval is reconstructed by the TOPP2 relation
 * `b[k] = (a[k+1] - a[k]) / (2 * (s[k+1] - s[k]))`, and the second-order rows
 * of both endpoint stations are checked against that interval's `b`.
 *
 * `*out_exceed_1order` receives the maximum violation of
 * `0 <= a[k] <= amax[k]`, and `*out_exceed_2order` the maximum violation of
 * `acc_a * a + acc_b * b <= acc_max`. Each value is `<= 0` when the profile
 * satisfies that constraint order and positive when it is violated. A solver
 * meets active limits only within its tolerance, so compare the values of a
 * solved profile with a small positive tolerance rather than with `0`.
 *
 * If the station range is not stored or `b` cannot be reconstructed from `a`,
 * this still returns `COPP_STATUS_OK` and writes `NaN` to both outputs.
 *
 * \par Safety
 * `constraints` must be a live handle. `a.data` must be valid for `a.len`
 * reads when non-empty. Every output pointer must be valid for one `double`
 * write.
 */
CoppStatus copp_constraints_exceed_topp2(const struct CoppConstraints *constraints,
                                         size_t idx_s_start,
                                         struct CoppSliceF64 a,
                                         double *out_exceed_1order,
                                         double *out_exceed_2order);

/**
 * Evaluate the maximum TOPP3 constraint violations of a third-order profile
 * on constraint rows.
 *
 * `a` and `b` hold `a[k] = dot{s}_k^2` and `b[k] = ddot{s}_k` on the stations
 * `[idx_s_start, idx_s_start + a.len)`. `num_stationary_start` and
 * `num_stationary_end` are the profile's effective stationary interval counts,
 * as returned in `CoppProfile3rd`.
 *
 * `*out_exceed_1order` receives the maximum violation of
 * `0 <= a[k] <= amax[k]`, `*out_exceed_2order` the maximum violation of
 * `acc_a * a[k] + acc_b * b[k] <= acc_max`, and `*out_exceed_3order` the
 * maximum violation of the original nonlinear rows
 * `sqrt(a) * (jerk_a*a + jerk_b*b + jerk_c*c + jerk_d) <= jerk_max`, not their
 * linearization. Each interval contributes `c = (b[k+1] - b[k]) / (s[k+1] - s[k])`
 * at both of its endpoints; the two stationary blocks are skipped because
 * their constant-jerk model is not a finite difference of `b`. Each value is
 * `<= 0` when the profile satisfies that constraint order and positive when it
 * is violated. A solver meets active limits only within its tolerance, so
 * compare the values of a solved profile with a small positive tolerance rather
 * than with `0`.
 *
 * This certifies the profile that is actually delivered, so call it after any
 * post-processing such as `copp_force_positive_a_3rd`, which rewrites `a` and
 * `b` without knowing about the acceleration and jerk limits.
 *
 * If the station range is not stored, `a` and `b` differ in length or have
 * fewer than two entries, `a` or `b` contains a non-finite value, or a station
 * interval is not strictly increasing, this still returns `COPP_STATUS_OK` and
 * writes `NaN` to all three outputs.
 *
 * \par Safety
 * `constraints` must be a live handle. `a.data` and `b.data` must be valid
 * for `a.len` and `b.len` reads when non-empty. Every output pointer must be
 * valid for one `double` write.
 */
CoppStatus copp_constraints_exceed_topp3(const struct CoppConstraints *constraints,
                                         size_t idx_s_start,
                                         struct CoppSliceF64 a,
                                         struct CoppSliceF64 b,
                                         size_t num_stationary_start,
                                         size_t num_stationary_end,
                                         double *out_exceed_1order,
                                         double *out_exceed_2order,
                                         double *out_exceed_3order);

/**
 * Release a constraint rows handle.
 *
 * Passing null is allowed and has no effect.
 *
 * \par Safety
 * `constraints` must either be null or a live handle that has not already
 * been released.
 */
void copp_constraints_free(struct CoppConstraints *constraints);

/**
 * Create torque coefficients from matrices, for the stations
 * `[idx_s_start, idx_s_start + N)`.
 *
 * At station `k` the joint torque is affine in `a[k] = dot{s}_k^2` and
 * `b[k] = ddot{s}_k`: `tau[k] = A[k] * a[k] + B[k] * b[k] + G[k]`. The
 * matrices `a`, `b`, and `g` are `dim x N`, and their column `j` holds
 * `A[k]`, `B[k]`, and `G[k]` of the station `k = idx_s_start + j`. The three
 * must share one shape with at least one row, and every value must be finite.
 * The values are copied.
 *
 * A COPP problem that has a path instance computes the coefficients from the
 * robot dynamics. When a problem reads the constraint rows alone and an
 * objective uses torque, set a handle as `torque_coefficients` of the
 * problem: the one `copp_path_instance_torque_coefficients` returns, or, for
 * a problem whose stations come from several path instances, one created here
 * from the joined matrices of the instances.
 *
 * On success, `*out_coefficients` receives a non-null handle that must be
 * released with `copp_torque_coefficients_free`.
 *
 * \par Safety
 * Non-empty views must point to valid `double` arrays for their declared
 * layouts. `out_coefficients` must be valid for one `CoppTorqueCoefficients*`
 * write.
 */
CoppStatus copp_torque_coefficients_create(size_t idx_s_start,
                                           struct CoppMatrixViewF64 a,
                                           struct CoppMatrixViewF64 b,
                                           struct CoppMatrixViewF64 g,
                                           struct CoppTorqueCoefficients **out_coefficients);

/**
 * Return the station id of the first column of torque coefficients.
 *
 * \par Safety
 * `coefficients` must be a live handle. `out_idx_s_start` must be valid for
 * one `size_t` write.
 */
CoppStatus copp_torque_coefficients_idx_s_start(const struct CoppTorqueCoefficients *coefficients,
                                                size_t *out_idx_s_start);

/**
 * Return the number of stations that torque coefficients cover.
 *
 * \par Safety
 * `coefficients` must be a live handle. `out_len` must be valid for one
 * `size_t` write.
 */
CoppStatus copp_torque_coefficients_len(const struct CoppTorqueCoefficients *coefficients,
                                        size_t *out_len);

/**
 * Report whether torque coefficients cover no station.
 *
 * \par Safety
 * `coefficients` must be a live handle. `out_is_empty` must be valid for one
 * `bool` write.
 */
CoppStatus copp_torque_coefficients_is_empty(const struct CoppTorqueCoefficients *coefficients,
                                             bool *out_is_empty);

/**
 * Return the number of joints of torque coefficients, the row count of each
 * matrix.
 *
 * \par Safety
 * `coefficients` must be a live handle. `out_dim` must be valid for one
 * `size_t` write.
 */
CoppStatus copp_torque_coefficients_dim(const struct CoppTorqueCoefficients *coefficients,
                                        size_t *out_dim);

/**
 * Export the matrices of torque coefficients.
 *
 * The three outputs receive `dim x len` column-major matrices: the
 * coefficients of `a`, the coefficients of `b`, and the constant terms, with
 * one column per station. For example, join the matrices of several path
 * instances and pass them to `copp_torque_coefficients_create`. Every output
 * must be released with `copp_matrix_f64_free`.
 *
 * \par Safety
 * `coefficients` must be a live handle. Every output pointer must be valid
 * for one `CoppMatrixF64` write.
 */
CoppStatus copp_torque_coefficients_matrices(const struct CoppTorqueCoefficients *coefficients,
                                             struct CoppMatrixF64 *out_a,
                                             struct CoppMatrixF64 *out_b,
                                             struct CoppMatrixF64 *out_g);

/**
 * Release a torque coefficients handle.
 *
 * Passing null is allowed and has no effect.
 *
 * \par Safety
 * `coefficients` must either be null or a live handle that has not already
 * been released.
 */
void copp_torque_coefficients_free(struct CoppTorqueCoefficients *coefficients);

/** @} */

#ifdef __cplusplus
}
#endif

#endif /* COPP_ROBOT_H */
