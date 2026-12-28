#ifndef COPP_FORMULATION_H
#define COPP_FORMULATION_H

/**
 * \file formulation.h
 * \brief TOPP/COPP problem descriptors, objectives, SCP settings, and profile ownership.
 * \ingroup copp_formulation
 */

#include <stddef.h>
#include <stdint.h>
#include "copp/core.h"
#include "copp/robot.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * \addtogroup copp_formulation
 * @{
 */

/**
 * COPP objective descriptor kind shared by second- and third-order solvers.
 */
#ifdef __cplusplus
enum CoppObjectiveKind : int32_t {
#else
enum CoppObjectiveKind {
#endif
    /**
     * Time objective: `weight * integral dt`.
     */
    COPP_OBJECTIVE_KIND_TIME = 0,
    /**
     * Linear objective over solver-specific profile variables.
     *
     * For COPP2, `alpha` is node-based over `a` and `beta` is interval-based
     * over second-order `b`.
     * For COPP3, both `alpha` and `beta` are node-based over third-order
     * `a` and `b`.
     */
    COPP_OBJECTIVE_KIND_LINEAR = 1,
    /**
     * Thermal-energy objective.
     */
    COPP_OBJECTIVE_KIND_THERMAL_ENERGY = 2,
    /**
     * Total-variation torque objective.
     */
    COPP_OBJECTIVE_KIND_TOTAL_VARIATION_TORQUE = 3
#ifndef __cplusplus
    ,
    /** \cond INTERNAL */
    COPP_OBJECTIVE_KIND__ABI_I32_MIN = (-2147483647 - 1),
    COPP_OBJECTIVE_KIND__ABI_I32_MAX = 2147483647
    /** \endcond */
#endif
};
typedef enum CoppObjectiveKind CoppObjectiveKind;

/**
 * Borrowed objective descriptor for COPP solvers.
 *
 * For `Time`, only `weight` is used.
 * For `Linear`, `alpha` and `beta` are interpreted by each solver family:
 * COPP2 uses node-based `alpha` and interval-based `beta`, while COPP3 uses
 * node-based `alpha` and node-based `beta`.
 * For `ThermalEnergy` and `TotalVariationTorque`, `normalize` must have
 * length equal to the robot dimension. Torque objectives need the path
 * instance of the problem or torque coefficients given with the problem.
 * With the path instance alone, the torques come from the inverse dynamics of
 * its robot, which must have them: `copp_point_mass_dynamics` gives
 * `tau = ddq`.
 *
 * # Example
 * The example below combines a time objective with a thermal-energy
 * objective for a three-axis robot.
 *
 * ```c
 * struct CoppSliceF64 empty = {NULL, 0};
 * double normalize[] = {1.0, 1.0, 1.0};
 * struct CoppObjective objectives[2] = {
 *     {COPP_OBJECTIVE_KIND_TIME, 1.0, empty, empty, empty},
 *     {
 *         COPP_OBJECTIVE_KIND_THERMAL_ENERGY,
 *         0.1,
 *         empty,
 *         empty,
 *         (struct CoppSliceF64){normalize, 3},
 *     },
 * };
 * ```
 */
typedef struct CoppObjective {
    /**
     * Objective kind.
     */
    CoppObjectiveKind kind;
    /**
     * Objective weight.
     */
    double weight;
    /**
     * Linear objective coefficient for variable `a`.
     */
    struct CoppSliceF64 alpha;
    /**
     * Linear objective coefficient for variable `b`.
     */
    struct CoppSliceF64 beta;
    /**
     * Torque objective normalization vector.
     */
    struct CoppSliceF64 normalize;
} CoppObjective;

/**
 * Borrowed value descriptor for a COPP2 problem solved from C.
 *
 * This is not an owning handle. The handles, `objectives`, and their slices
 * are borrowed only during the solver call, and the solver does not store
 * those pointers after the call returns.
 *
 * `constraints` holds the constraint rows and is required. `instance` is the
 * path instance behind the rows and may be null. An instance must cover the
 * stations of the problem, with equal station indices at equal path
 * parameters.
 *
 * | `instance` | Path regularity check | Torque coefficients of torque objectives |
 * |---|---|---|
 * | live handle | yes | `torque_coefficients` when set, otherwise from the robot dynamics |
 * | null | no | `torque_coefficients`, which is then required |
 *
 * # Example
 * The example below describes a COPP2 problem over the full station grid of a
 * path instance and borrows an objective array for one solver call.
 *
 * ```c
 * struct Copp2Problem problem = {
 *     instance,
 *     constraints,
 *     0,
 *     n - 1,
 *     0.0,
 *     0.0,
 *     objectives,
 *     2,
 * };
 * ```
 *
 * `torque_coefficients` and the path regularity fields come last, so a
 * positional initializer that omits them, such as the one above, leaves the
 * coefficients null and keeps the tolerance of the path instance.
 */
typedef struct Copp2Problem {
    /**
     * Path instance behind the constraint rows, or null.
     */
    const struct CoppPathInstance *instance;
    /**
     * Constraint rows the problem reads.
     */
    const struct CoppConstraints *constraints;
    /**
     * Closed start station index.
     */
    size_t idx_s_start;
    /**
     * Closed final station index.
     */
    size_t idx_s_final;
    /**
     * Boundary value `a(idx_s_start) = (ds/dt)^2`.
     */
    double a_start;
    /**
     * Boundary value `a(idx_s_final) = (ds/dt)^2`.
     */
    double a_final;
    /**
     * Objective descriptor array.
     */
    const struct CoppObjective *objectives;
    /**
     * Number of objective descriptors.
     */
    size_t num_objectives;
    /**
     * Torque coefficients for torque objectives, or null.
     *
     * When set, torque objectives use these coefficients instead of the robot
     * dynamics. They must cover the stations of the problem. Create them with
     * `copp_path_instance_torque_coefficients` or
     * `copp_torque_coefficients_create`.
     */
    const struct CoppTorqueCoefficients *torque_coefficients;
    /**
     * Whether `path_regularity_tol` replaces the tolerance of the path
     * instance (`0` = false, non-zero = true). Zero, as zero-initialization
     * gives, keeps the tolerance of the instance.
     */
    uint8_t has_path_regularity_tol;
    /**
     * Tolerance of the path regularity check, read only when
     * `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
     * the check. Without a path instance there is no check; with one, a
     * negative or `NaN` value gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
     */
    double path_regularity_tol;
} Copp2Problem;

/**
 * Borrowed value descriptor for a TOPP2 problem solved from C.
 *
 * This is not an owning handle. The handles are borrowed only during TOPP2
 * solver calls such as `topp2_ra` and `copp_reach_set2_*`, and no pointer is
 * stored after the call returns.
 *
 * `constraints` holds the constraint rows and is required. `instance` is the
 * path instance behind the rows and may be null: with it, the solver checks
 * the path regularity on the stations of the problem. The instance must cover
 * those stations, with equal station indices at equal path parameters.
 *
 * # Example
 * The example below describes a TOPP2 problem over the full station grid of a
 * path instance, at rest at both ends.
 *
 * ```c
 * struct Topp2Problem problem = {instance, constraints, 0, n - 1, 0.0, 0.0};
 * ```
 */
typedef struct Topp2Problem {
    /**
     * Path instance behind the constraint rows, or null.
     */
    const struct CoppPathInstance *instance;
    /**
     * Constraint rows the problem reads.
     */
    const struct CoppConstraints *constraints;
    /**
     * Closed start station index.
     */
    size_t idx_s_start;
    /**
     * Closed final station index.
     */
    size_t idx_s_final;
    /**
     * Boundary value `a(idx_s_start) = (ds/dt)^2`.
     */
    double a_start;
    /**
     * Boundary value `a(idx_s_final) = (ds/dt)^2`.
     */
    double a_final;
    /**
     * Whether `path_regularity_tol` replaces the tolerance of the path
     * instance (`0` = false, non-zero = true). Zero, as zero-initialization
     * gives, keeps the tolerance of the instance.
     */
    uint8_t has_path_regularity_tol;
    /**
     * Tolerance of the path regularity check, read only when
     * `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
     * the check. Without a path instance there is no check; with one, a
     * negative or `NaN` value gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
     */
    double path_regularity_tol;
} Topp2Problem;

/**
 * Owned third-order profile returned by TOPP3/COPP3 C ABI solvers.
 *
 * `a[k]` stores `dot{s}_k^2`, `b[k]` stores `ddot{s}_k`, and
 * `num_stationary_*` stores the effective stationary head/tail interval
 * counts returned by the solver. Both vectors are library-owned and must be
 * released together with `copp_profile_3rd_free`.
 *
 * # Example
 * The example below receives a third-order solver profile, reads the first
 * station, and releases the owned buffers.
 *
 * ```c
 * struct CoppProfile3rd profile = {{0}, {0}, 0, 0};
 * check(topp3_socp(problem, options, &profile));
 *
 * double a0 = profile.a.data[0];
 * double b0 = profile.b.data[0];
 * copp_profile_3rd_free(profile);
 * ```
 */
typedef struct CoppProfile3rd {
    /**
     * Node-based profile `a[k] = dot{s}_k^2`.
     */
    struct CoppVecF64 a;
    /**
     * Node-based profile `b[k] = ddot{s}_k`.
     */
    struct CoppVecF64 b;
    /**
     * Effective stationary interval count at the start.
     */
    size_t num_stationary_start;
    /**
     * Effective stationary interval count at the end.
     */
    size_t num_stationary_end;
} CoppProfile3rd;

/**
 * Release a third-order profile returned by COPP.
 *
 * \par Safety
 * `profile` must either be zero-initialized or have been returned by a
 * successful third-order C ABI solver call. Passing arbitrary pointers or
 * modified capacity fields is invalid.
 */
void copp_profile_3rd_free(struct CoppProfile3rd profile);

/**
 * Borrowed value descriptor for a TOPP3 problem solved from C.
 *
 * This is not an owning handle. The handles and every slice are borrowed only
 * during the solver call. Each solver call builds and linearizes its own
 * internal TOPP3 problem and only reads the rows.
 *
 * `constraints` holds the constraint rows and is required. `instance` is the
 * path instance behind the rows and may be null: with it, the solver checks
 * the path regularity on the stations of the problem. The instance must cover
 * those stations, with equal station indices at equal path parameters.
 *
 * # Example
 * The example below builds a TOPP3 descriptor on a path instance, using a seed
 * `a` profile for third-order constraint linearization.
 *
 * ```c
 * struct Topp3Problem problem = {
 *     instance,
 *     constraints,
 *     0,
 *     (struct CoppSliceF64){a_seed.data, a_seed.len},
 *     0.0,
 *     0.0,
 *     0.0,
 *     0.0,
 *     1,
 *     1,
 *     1e-10,
 * };
 * ```
 *
 * `b_linearization`, `amax_substitute`, and the path regularity fields come
 * last, so a positional initializer that omits them, such as the one above,
 * leaves them empty or zero: it selects direct linearization and keeps the
 * first-order bounds of the rows and the tolerance of the path instance.
 * The example below refines around a previously solved third-order `profile`
 * with adaptive linearization.
 *
 * ```c
 * struct Topp3Problem refined = problem;
 * refined.a_linearization = (struct CoppSliceF64){profile.a.data, profile.a.len};
 * refined.b_linearization = (struct CoppSliceF64){profile.b.data, profile.b.len};
 * ```
 */
typedef struct Topp3Problem {
    /**
     * Path instance behind the constraint rows, or null.
     */
    const struct CoppPathInstance *instance;
    /**
     * Constraint rows the problem reads.
     */
    const struct CoppConstraints *constraints;
    /**
     * Start station index. The final index is derived from
     * `a_linearization.len - 1`.
     */
    size_t idx_s_start;
    /**
     * Reference profile `a[k]` used to linearize third-order constraints.
     */
    struct CoppSliceF64 a_linearization;
    /**
     * Boundary value `a(idx_s_start) = dot{s}^2`.
     */
    double a_start;
    /**
     * Boundary value `a(idx_s_final) = dot{s}^2`.
     */
    double a_final;
    /**
     * Boundary value `b(idx_s_start) = ddot{s}`.
     */
    double b_start;
    /**
     * Boundary value `b(idx_s_final) = ddot{s}`.
     */
    double b_final;
    /**
     * User-input stationary upper bound at the start.
     */
    size_t num_stationary_max_start;
    /**
     * User-input stationary upper bound at the end.
     */
    size_t num_stationary_max_end;
    /**
     * Positive lower bound on the squared speed used as a linearization point.
     */
    double a_linearization_floor;
    /**
     * Optional path acceleration `b[k]` paired with `a_linearization`.
     *
     * Leave empty (`data = NULL`, `len = 0`, as zero-initialization does) to
     * linearize every third-order row at station `k` at the same point
     * `max(a_linearization[k], a_linearization_floor)`.
     * When non-empty, each row is instead anchored where that row is nearly
     * active at the feasible state `(a_linearization, b_linearization)`, so a
     * slack row is anchored high and a tight one stays near the state. It must
     * then have the same length as `a_linearization`, otherwise the solver
     * returns `COPP_STATUS_SOLVER_INVALID_INPUT` when it builds the problem,
     * and the two must be the `a` and `b` of one previously solved
     * third-order profile; the `b` of a TOPP2 profile is discretized
     * differently and must not be used.
     *
     * Prefer adaptive mode when `a` varies widely, especially when it
     * approaches zero (about `1e-10`). With finite, distinct upper and lower
     * jerk limits on one axis, adding the two directly linearized rows
     * cancels `b` and `c` and gives the additional bound
     * `a[k] <= 3 * max(a_linearization[k], a_linearization_floor)`. On profiles that
     * stay well away from zero the two modes agree closely, and leaving this
     * field empty is cheaper.
     */
    struct CoppSliceF64 b_linearization;
    /**
     * Optional first-order upper bounds `a[k] <= amax_substitute[k]` that
     * replace the bounds of the rows on the stations of the problem.
     *
     * Leave empty (`data = NULL`, `len = 0`) to keep the bounds of the rows.
     * When non-empty, entry `k` bounds station `idx_s_start + k`, with one
     * entry per station of the problem; a value must not be `NaN` or negative,
     * otherwise the solver returns `COPP_STATUS_SOLVER_INVALID_INPUT` when it
     * builds the problem. A common choice is a TOPP2-RA profile, which
     * tightens the linearized third-order rows. The rows do not change, and
     * `copp_constraints_exceed_topp3` keeps checking the bounds of the rows.
     */
    struct CoppSliceF64 amax_substitute;
    /**
     * Whether `path_regularity_tol` replaces the tolerance of the path
     * instance (`0` = false, non-zero = true). Zero, as zero-initialization
     * gives, keeps the tolerance of the instance.
     */
    uint8_t has_path_regularity_tol;
    /**
     * Tolerance of the path regularity check, read only when
     * `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
     * the check. Without a path instance there is no check; with one, a
     * negative or `NaN` value gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
     */
    double path_regularity_tol;
} Topp3Problem;

/**
 * Borrowed value descriptor for a COPP3 problem solved from C.
 *
 * This extends `Topp3Problem` with borrowed objective descriptors. It is
 * not an owning handle; all pointers are used only during the solver call.
 *
 * `constraints` holds the constraint rows and is required. `instance` is the
 * path instance behind the rows and may be null. An instance must cover the
 * stations of the problem, with equal station indices at equal path
 * parameters.
 *
 * | `instance` | Path regularity check | Torque coefficients of torque objectives |
 * |---|---|---|
 * | live handle | yes | `torque_coefficients` when set, otherwise from the robot dynamics |
 * | null | no | `torque_coefficients`, which is then required |
 *
 * # Example
 * The example below extends a TOPP3 descriptor with borrowed objective
 * descriptors for a COPP3 solver call.
 *
 * ```c
 * struct Copp3Problem problem = {
 *     instance,
 *     constraints,
 *     0,
 *     (struct CoppSliceF64){a_seed.data, a_seed.len},
 *     0.0,
 *     0.0,
 *     0.0,
 *     0.0,
 *     1,
 *     1,
 *     1e-10,
 *     objectives,
 *     num_objectives,
 * };
 * ```
 */
typedef struct Copp3Problem {
    /**
     * Path instance behind the constraint rows, or null.
     */
    const struct CoppPathInstance *instance;
    /**
     * Constraint rows the problem reads.
     */
    const struct CoppConstraints *constraints;
    /**
     * Start station index. The final index is derived from
     * `a_linearization.len - 1`.
     */
    size_t idx_s_start;
    /**
     * Reference profile `a[k]` used to linearize third-order constraints.
     */
    struct CoppSliceF64 a_linearization;
    /**
     * Boundary value `a(idx_s_start) = dot{s}^2`.
     */
    double a_start;
    /**
     * Boundary value `a(idx_s_final) = dot{s}^2`.
     */
    double a_final;
    /**
     * Boundary value `b(idx_s_start) = ddot{s}`.
     */
    double b_start;
    /**
     * Boundary value `b(idx_s_final) = ddot{s}`.
     */
    double b_final;
    /**
     * User-input stationary upper bound at the start.
     */
    size_t num_stationary_max_start;
    /**
     * User-input stationary upper bound at the end.
     */
    size_t num_stationary_max_end;
    /**
     * Positive lower bound on the squared speed used as a linearization point.
     */
    double a_linearization_floor;
    /**
     * Objective descriptor array.
     */
    const struct CoppObjective *objectives;
    /**
     * Number of objective descriptors.
     */
    size_t num_objectives;
    /**
     * Optional path acceleration `b[k]` paired with `a_linearization`.
     *
     * Leave empty (`data = NULL`, `len = 0`, as zero-initialization does) to
     * linearize every third-order row at station `k` at the same point
     * `max(a_linearization[k], a_linearization_floor)`.
     * When non-empty, each row is instead anchored where that row is nearly
     * active at the feasible state `(a_linearization, b_linearization)`, so a
     * slack row is anchored high and a tight one stays near the state. It must
     * then have the same length as `a_linearization`, otherwise the solver
     * returns `COPP_STATUS_SOLVER_INVALID_INPUT` when it builds the problem,
     * and the two must be the `a` and `b` of one previously solved
     * third-order profile; the `b` of a TOPP2 profile is discretized
     * differently and must not be used.
     *
     * Prefer adaptive mode when `a` varies widely, especially when it
     * approaches zero (about `1e-10`). With finite, distinct upper and lower
     * jerk limits on one axis, adding the two directly linearized rows
     * cancels `b` and `c` and gives the additional bound
     * `a[k] <= 3 * max(a_linearization[k], a_linearization_floor)`. On profiles that
     * stay well away from zero the two modes agree closely, and leaving this
     * field empty is cheaper.
     */
    struct CoppSliceF64 b_linearization;
    /**
     * Optional first-order upper bounds `a[k] <= amax_substitute[k]` that
     * replace the bounds of the rows on the stations of the problem.
     *
     * Leave empty (`data = NULL`, `len = 0`) to keep the bounds of the rows.
     * When non-empty, entry `k` bounds station `idx_s_start + k`, with one
     * entry per station of the problem; a value must not be `NaN` or negative,
     * otherwise the solver returns `COPP_STATUS_SOLVER_INVALID_INPUT` when it
     * builds the problem. A common choice is a TOPP2-RA profile, which
     * tightens the linearized third-order rows. The rows do not change, and
     * `copp_constraints_exceed_topp3` keeps checking the bounds of the rows.
     */
    struct CoppSliceF64 amax_substitute;
    /**
     * Torque coefficients for torque objectives, or null.
     *
     * When set, torque objectives use these coefficients instead of the robot
     * dynamics. They must cover the stations of the problem. Create them with
     * `copp_path_instance_torque_coefficients` or
     * `copp_torque_coefficients_create`.
     */
    const struct CoppTorqueCoefficients *torque_coefficients;
    /**
     * Whether `path_regularity_tol` replaces the tolerance of the path
     * instance (`0` = false, non-zero = true). Zero, as zero-initialization
     * gives, keeps the tolerance of the instance.
     */
    uint8_t has_path_regularity_tol;
    /**
     * Tolerance of the path regularity check, read only when
     * `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
     * the check. Without a path instance there is no check; with one, a
     * negative or `NaN` value gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
     */
    double path_regularity_tol;
} Copp3Problem;

/**
 * Settings of the outer loop of sequential convex programming (SCP).
 *
 * Each solve of an SCP solver (`CoppScpSolver`) repeats a third-order
 * solve. The first solve makes the jerk rows linear around a reference
 * profile of `a`, every later solve around the `a` of the solve before it. Fill the settings with
 * `copp_scp_default_options` and change single fields; the defaults do a
 * single third-order solve.
 *
 * The run compares the objective values `old` and `new` of two consecutive
 * solves. They are a hit when
 * `abs(new - old) <= objective_rel_tol * max(abs(old), abs(new))`; a miss
 * sets the number of hits back to zero. The run stops after
 * `max_iterations` solves or after `consecutive_hits` hits in a row. Neither
 * proves that the profile is optimal. Each solve function of
 * `CoppScpSolver` says which objective it compares. The values are checked when a run starts: a zero
 * count, or an `objective_rel_tol` in use that is negative or not finite,
 * gives `COPP_STATUS_SOLVER_INVALID_INPUT`.
 *
 * # Example
 * The example below allows up to five solves and stops after two hits in a
 * row.
 *
 * ```c
 * struct CoppScpOptions options_scp;
 * check(copp_scp_default_options(&options_scp));
 * options_scp.max_iterations = 5;
 * options_scp.consecutive_hits = 2;
 * ```
 */
typedef struct CoppScpOptions {
    /**
     * Largest number of third-order solves, at least one. The TOPP2-RA solve
     * that computes a missing reference does not count. Default `1`.
     */
    size_t max_iterations;
    /**
     * Whether the objective change can stop the run (`0` = false, non-zero =
     * true). With zero, the run does `max_iterations` solves. Default true.
     */
    uint8_t has_objective_rel_tol;
    /**
     * Relative tolerance of the objective change, finite and not negative;
     * `0` asks for equal objective values. Read only when
     * `has_objective_rel_tol` is non-zero. Default `1e-4`.
     */
    double objective_rel_tol;
    /**
     * Number of hits in a row that stops the run, at least one. It has no
     * effect when `has_objective_rel_tol` is zero. Default `1`.
     */
    size_t consecutive_hits;
    /**
     * Whether the reference replaces the first-order upper bounds of the rows
     * on the stations of the problem (`0` = false, non-zero = true). Default
     * false.
     *
     * The reference is the given `a_ref`, or the profile of TOPP2-RA when the
     * problem gives none. Every third-order solve of the run reads it as the
     * upper bounds of `a`; later solves change only the linearization. It
     * replaces the bounds instead of tightening them, so a given `a_ref` must
     * be a suitable upper bound: otherwise it may loosen a speed limit or
     * exclude wanted states. The rows do not change, and the next run sees
     * their own bounds again.
     */
    uint8_t amax_substitute;
} CoppScpOptions;

/**
 * Write the default SCP settings into `out_options`.
 *
 * The defaults do a single third-order solve: `max_iterations = 1`, an
 * objective tolerance of `1e-4` with `consecutive_hits = 1`, and
 * `amax_substitute` off.
 *
 * \par Safety
 * `out_options` must be valid for one `CoppScpOptions` write.
 */
CoppStatus copp_scp_default_options(struct CoppScpOptions *out_options);

/**
 * Why an SCP run stopped. Neither reason proves that the profile is optimal.
 */
#ifdef __cplusplus
enum CoppScpStopReason : int32_t {
#else
enum CoppScpStopReason {
#endif
    /**
     * The run did `max_iterations` third-order solves.
     */
    COPP_SCP_STOP_REASON_ITERATION_LIMIT = 0,
    /**
     * The objective changed less than `objective_rel_tol` allows
     * `consecutive_hits` times in a row.
     */
    COPP_SCP_STOP_REASON_OBJECTIVE_TOLERANCE = 1
#ifndef __cplusplus
    ,
    /** \cond INTERNAL */
    COPP_SCP_STOP_REASON__ABI_I32_MIN = (-2147483647 - 1),
    COPP_SCP_STOP_REASON__ABI_I32_MAX = 2147483647
    /** \endcond */
#endif
};
typedef enum CoppScpStopReason CoppScpStopReason;

/**
 * Result of an SCP run, owned by the caller.
 *
 * When a solve of the run fails, the run returns its status and an empty
 * result; it never returns the profile of an earlier solve instead. Release
 * a result with `copp_scp_result_free`.
 */
typedef struct CoppScpResult {
    /**
     * Profile of the last third-order solve.
     */
    struct CoppProfile3rd profile;
    /**
     * Number of third-order solves, without the TOPP2-RA solve that computes
     * a missing reference.
     */
    size_t iterations;
    /**
     * Why the run stopped.
     */
    CoppScpStopReason stop_reason;
} CoppScpResult;

/**
 * Release an SCP result returned by COPP.
 *
 * \par Safety
 * `result` must either be empty or have been written by a successful call
 * of a `CoppScpSolver` function. Passing arbitrary pointers or modified
 * capacity fields is invalid.
 */
void copp_scp_result_free(struct CoppScpResult result);

/**
 * Borrowed value descriptor of the settings of an SCP solver, which
 * `copp_scp_solver_create` reads.
 *
 * It gives the station interval, the boundary values, the stationary bounds,
 * `a_linearization_floor`, the objectives, the optional reference `a_ref`,
 * and the path regularity fields of the solver, see `CoppScpSolver`. It is
 * not an owning handle: the solver copies the values, and all pointers are
 * used only during `copp_scp_solver_create`.
 *
 * `constraints` holds the constraint rows and is required. `instance` is the
 * path instance behind the rows and may be null; torque objectives need it.
 * The rows and the instance serve only to check the settings: every solve
 * takes its own path instance and constraint rows, and checks the path
 * regularity on the stations of the solver when its instance is not null,
 * with the tolerance of that instance unless `has_path_regularity_tol` is
 * non-zero.
 *
 * # Example
 * The example below describes all `n` stations of a path instance, at rest
 * at both ends, with at most one stationary interval at each end, no
 * reference, and borrowed objective descriptors.
 *
 * ```c
 * struct CoppScpSolverSettings settings = {
 *     instance,
 *     constraints,
 *     0,
 *     n - 1,
 *     {NULL, 0},
 *     0.0,
 *     0.0,
 *     0.0,
 *     0.0,
 *     1,
 *     1,
 *     1e-10,
 *     objectives,
 *     num_objectives,
 * };
 * ```
 *
 * The path regularity fields come last, so a positional initializer that
 * omits them, such as the one above, keeps the tolerance of the path
 * instance.
 */
typedef struct CoppScpSolverSettings {
    /**
     * Path instance behind the constraint rows, or null.
     */
    const struct CoppPathInstance *instance;
    /**
     * Constraint rows that the settings are checked on.
     */
    const struct CoppConstraints *constraints;
    /**
     * Closed start station index.
     */
    size_t idx_s_start;
    /**
     * Closed final station index.
     */
    size_t idx_s_final;
    /**
     * Initial reference of `a = (ds/dt)^2`: one finite value per station,
     * not negative; zeros are allowed. Empty (`data = NULL`, `len = 0`) when
     * there is none: the first solve then computes it with TOPP2-RA. The
     * values are read, never changed.
     */
    struct CoppSliceF64 a_ref;
    /**
     * Boundary value `a(idx_s_start) = (ds/dt)^2`.
     */
    double a_start;
    /**
     * Boundary value `a(idx_s_final) = (ds/dt)^2`.
     */
    double a_final;
    /**
     * Boundary value `b(idx_s_start) = d^2s/dt^2`.
     */
    double b_start;
    /**
     * Boundary value `b(idx_s_final) = d^2s/dt^2`.
     */
    double b_final;
    /**
     * Upper bound of the number of station intervals at rest, `a = b = 0`,
     * next to the start.
     */
    size_t num_stationary_max_start;
    /**
     * Upper bound of the number of station intervals at rest, `a = b = 0`,
     * next to the end.
     */
    size_t num_stationary_max_end;
    /**
     * Positive lower limit of the denominators when the jerk rows are made
     * linear near `a = 0`; `1e-10` is the default of the other bindings.
     */
    double a_linearization_floor;
    /**
     * Objective descriptor array, whose weighted sum every COPP3 solve that
     * brings no objectives of its own minimizes; null with
     * `num_objectives = 0` for time with weight `1`. Values that belong to
     * stations count from `idx_s_start`.
     */
    const struct CoppObjective *objectives;
    /**
     * Number of objective descriptors.
     */
    size_t num_objectives;
    /**
     * Whether `path_regularity_tol` replaces the tolerance of the path
     * instance (`0` = false, non-zero = true). Zero, as zero-initialization
     * gives, keeps the tolerance of the instance.
     */
    uint8_t has_path_regularity_tol;
    /**
     * Tolerance of the path regularity check, read only when
     * `has_path_regularity_tol` is non-zero: not negative, or `INFINITY` to skip
     * the check. A negative or `NaN` value gives
     * `COPP_STATUS_SOLVER_INVALID_INPUT`, also without a path instance.
     */
    double path_regularity_tol;
} CoppScpSolverSettings;

/** @} */

#ifdef __cplusplus
}
#endif

#endif /* COPP_FORMULATION_H */
