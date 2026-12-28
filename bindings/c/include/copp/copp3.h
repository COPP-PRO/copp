#ifndef COPP_COPP3_H
#define COPP_COPP3_H

/**
 * \file copp3.h
 * \brief COPP3-SOCP and SCP solver APIs.
 * \ingroup copp_copp3
 */

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include "copp/core.h"
#include "copp/formulation.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * \addtogroup copp_copp3
 * @{
 */

/**
 * Compact COPP3-SOCP expert result returned to C.
 *
 * `has_profile` is true only when the Clarabel status is accepted by
 * `CoppClarabelOptions`. When true, `profile` owns COPP-allocated `a` and `b`
 * vectors and the whole result must be released with
 * `copp3_socp_result_free`. When false, `profile` is empty and diagnostics
 * still describe the Clarabel run.
 */
typedef struct Copp3SocpResult {
    /**
     * Whether `profile` contains an accepted third-order profile (`0` = false, non-zero = true).
     */
    uint8_t has_profile;
    /**
     * Accepted third-order profile, or an empty profile when
     * `has_profile == 0`.
     */
    struct CoppProfile3rd profile;
    /**
     * Raw Clarabel primal solution vector.
     */
    struct CoppVecF64 x;
    /**
     * Raw Clarabel dual solution vector.
     */
    struct CoppVecF64 z;
    /**
     * Raw Clarabel primal-cone slack vector.
     */
    struct CoppVecF64 s;
    /**
     * Final Clarabel solver status.
     */
    CoppClarabelSolverStatus solver_status;
    /**
     * Primal objective value reported by Clarabel.
     */
    double obj_val;
    /**
     * Dual objective value reported by Clarabel.
     */
    double obj_val_dual;
    /**
     * Clarabel solve time in seconds.
     */
    double solve_time;
    /**
     * Number of interior-point iterations.
     */
    uint32_t iterations;
    /**
     * Primal residual reported by Clarabel.
     */
    double r_prim;
    /**
     * Dual residual reported by Clarabel.
     */
    double r_dual;
    /**
     * Linear solver metadata reported by Clarabel.
     */
    struct CoppClarabelLinearSolverInfo linsolver;
    /**
     * Weighted COPP objective value computed from accepted profile; NaN
     * otherwise.
     */
    double objective_value;
    /**
     * Per-objective unweighted values computed from accepted profile.
     */
    struct CoppVecF64 objective_terms;
} Copp3SocpResult;

/**
 * Solve a COPP3-SOCP problem.
 *
 * This C ABI builds an internal COPP3 problem from the borrowed `Copp3Problem`,
 * forwards `options` to the Clarabel backend, and returns only the accepted
 * third-order profile.
 *
 * Supported objective kinds are `Time`, `Linear`, `ThermalEnergy`, and
 * `TotalVariationTorque`. Torque objectives need `problem.instance` or
 * `problem.torque_coefficients`; with the instance alone they use the
 * inverse dynamics of its robot, and a robot created without them gives
 * `COPP_STATUS_SOLVER_INVALID_INPUT`.
 *
 * On success, `out_profile` owns COPP-allocated `a` and `b` vectors and must
 * be released with `copp_profile_3rd_free`.
 *
 * # Example
 * The example below solves COPP3-SOCP with Clarabel options and releases the
 * accepted third-order profile.
 *
 * ```c
 * struct CoppClarabelOptions options;
 * struct Copp3Problem problem = {
 *     instance, constraints, 0, (struct CoppSliceF64){a_seed.data, a_seed.len},
 *     0.0, 0.0, 0.0, 0.0, 1, 1, 1e-10,
 *     objectives, num_objectives,
 * };
 * struct CoppProfile3rd profile = {{0}, {0}, 0, 0};
 *
 * check(copp_clarabel_default_options(&options));
 * check(copp3_socp(problem, options, &profile));
 * copp_profile_3rd_free(profile);
 * ```
 *
 * \par Safety
 * `problem.constraints` must be a live handle, and `problem.instance` and
 * `problem.torque_coefficients` live handles or null; they must remain valid
 * for the duration of this call.
 * `problem.objectives` must be valid for `problem.num_objectives` reads when
 * non-zero. The inverse-dynamics callback of the robot, if any, must remain
 * valid for this call. The solver builds the internal problem by linearizing
 * the third-order constraints, without modifying the rows.
 * `out_profile` must be valid for one `CoppProfile3rd` write.
 */
CoppStatus copp3_socp(struct Copp3Problem problem,
                      struct CoppClarabelOptions options,
                      struct CoppProfile3rd *out_profile);

/**
 * Solve a COPP3-SOCP problem and always return Clarabel diagnostics.
 *
 * This expert entry follows the advanced-diagnostics convention: true
 * runtime failures still return a non-OK `CoppStatus`, but non-accepted
 * Clarabel statuses are reported inside `out_result` with
 * `has_profile == 0` and the function returns `COPP_STATUS_OK`.
 *
 * Use the same advanced-diagnostics pattern as \ref copp2_socp_expert. The
 * result type is `Copp3SocpResult`, and `has_profile` replaces `has_a`.
 *
 * \par Safety
 * Same safety requirements as `copp3_socp`. `out_result` must be valid for
 * one `Copp3SocpResult` write and must later be released with
 * `copp3_socp_result_free`.
 */
CoppStatus copp3_socp_expert(struct Copp3Problem problem,
                             struct CoppClarabelOptions options,
                             struct Copp3SocpResult *out_result);

/**
 * Release memory owned by a `Copp3SocpResult`.
 *
 * Passing an already-freed result is invalid. Prefer freeing the full result
 * with this function instead of freeing `result.profile` manually.
 */
void copp3_socp_result_free(struct Copp3SocpResult result);

/**
 * Opaque handle of an SCP solver: a third-order solver for a whole station
 * interval that keeps its reference profile and the result of its last
 * successful solve between solves.
 *
 * This is the recommended way to solve a third-order problem. Each solve
 * runs sequential convex programming (SCP) with TOPP3-LP, TOPP3-SOCP, or
 * COPP3-SOCP. Each iteration linearizes the jerk constraints around the
 * reference profile and solves the resulting problem.
 * By default, `copp_scp_default_options` sets `max_iterations` to 1, so each
 * call performs one third-order solve. Increase `CoppScpOptions.max_iterations`
 * to allow further iterations around each new profile.
 *
 * Without `a_ref`, the first call computes the reference with TOPP2-RA
 * and keeps it even if the subsequent third-order solve fails.
 * A solve with a non-zero `update_reference` replaces the
 * reference by the `a` of its profile, so that the next solve starts from
 * it; otherwise the reference stays. Use it to solve the same rows several
 * times, for example with different solvers or objectives, or to continue a
 * run. To solve a single step around a reference of your own, fill a
 * `Topp3Problem` or `Copp3Problem` with it as `a_linearization` instead.
 *
 * The solver holds no handle: every solve takes the path instance and the
 * constraint rows again and reads the rows as they are then. Torque
 * objectives read the coefficients of that path instance. Create a solver
 * with `copp_scp_solver_create`, copy it with `copp_scp_solver_clone`, and
 * release each solver exactly once with `copp_scp_solver_free`.
 */
typedef struct CoppScpSolver CoppScpSolver;

/**
 * Create an SCP solver and check its settings on the current rows.
 *
 * The solver copies the station interval, the boundary values, the
 * stationary bounds, `a_linearization_floor`, the path regularity fields, the
 * objectives with their values, and a non-empty `a_ref` of `settings`; it
 * keeps no pointer. The objectives are those of the COPP3 solves that bring
 * none of their own; with `settings.objectives` null and
 * `settings.num_objectives` zero, these solves minimize time with weight `1`.
 * Torque objectives read the coefficients of the path instance that each
 * solve passes, and each solve checks the path regularity with
 * `settings.path_regularity_tol` when `settings.has_path_regularity_tol` is
 * non-zero, otherwise with the tolerance of that path instance.
 *
 * On success, `*out_solver` receives a non-null handle that must be released
 * with `copp_scp_solver_free`.
 *
 * # Example
 * The example below creates a solver for all `n` stations of a path
 * instance, at rest at both ends, solves with TOPP3-SOCP and keeps its
 * profile as the reference, then refines it with COPP3-SOCP.
 *
 * ```c
 * struct CoppScpSolverSettings settings = {
 *     instance, constraints, 0, n - 1, {NULL, 0}, 0.0, 0.0, 0.0, 0.0, 1, 1, 1e-10,
 *     objectives, num_objectives,
 * };
 * struct CoppScpSolver *solver = NULL;
 * struct CoppClarabelOptions options;
 * struct CoppScpOptions options_scp;
 * struct CoppScpResult fast = {{{0}, {0}, 0, 0}, 0, 0};
 * struct CoppScpResult smooth = {{{0}, {0}, 0, 0}, 0, 0};
 *
 * check(copp_clarabel_default_options(&options));
 * check(copp_scp_default_options(&options_scp));
 * check(copp_scp_solver_create(settings, &solver));
 * check(copp_scp_solver_topp3_socp(solver, instance, constraints, options, options_scp, 1,
 *                                  &fast));
 * options_scp.max_iterations = 5;
 * check(copp_scp_solver_copp3_socp(solver, instance, constraints, NULL, 0, options, options_scp,
 *                                  0, &smooth));
 * copp_scp_result_free(smooth);
 * copp_scp_result_free(fast);
 * copp_scp_solver_free(solver);
 * ```
 *
 * \par Errors
 * Returns `COPP_STATUS_SOLVER_INVALID_INPUT` when the stations are not in
 * the rows, a boundary value or `a_ref` is invalid, `a_linearization_floor`
 * is not positive and finite, `settings.path_regularity_tol` is read and
 * negative or `NaN`, an objective does not fit the interval, or a torque
 * objective has no path instance whose robot has inverse dynamics.
 *
 * \par Safety
 * `settings.constraints` must be a live handle and `settings.instance` a live
 * handle or null; a non-empty `settings.a_ref` must be valid for reads, and
 * a non-null `settings.objectives` for `settings.num_objectives` reads, with
 * the slices of the descriptors. They are read during this call only.
 * `out_solver` must be valid for one pointer write; it is set to null first.
 */
CoppStatus copp_scp_solver_create(struct CoppScpSolverSettings settings,
                                  struct CoppScpSolver **out_solver);

/**
 * Create a solver with the settings, the reference, and the last profile of
 * another one.
 *
 * The two solvers are independent afterwards: a solve of one leaves the
 * other unchanged. On success, `*out_solver` receives a non-null handle that
 * must be released with `copp_scp_solver_free`.
 *
 * \par Safety
 * `solver` must be a live handle. `out_solver` must be valid for one pointer
 * write; it is set to null first.
 */
CoppStatus copp_scp_solver_clone(const struct CoppScpSolver *solver,
                                 struct CoppScpSolver **out_solver);

/**
 * Release an SCP solver. A null handle is ignored.
 *
 * \par Safety
 * `solver` must be null or a live handle, released only once.
 */
void copp_scp_solver_free(struct CoppScpSolver *solver);

/**
 * Solve with TOPP3-LP and keep the result.
 *
 * The first third-order solve of the run makes the jerk rows linear around
 * the reference, every later one around the profile of the solve before it,
 * and `options_scp` says when the run stops. To stop early, the run compares
 * the linear objective of TOPP3-LP, `-sum_k w_k a_k`, of consecutive solves
 * rather than the motion time; the weights `w_k` depend only on the stations
 * and the stationary intervals.
 * Every solve uses `options`. A missing reference is computed with TOPP2-RA
 * and its default options. A non-zero `update_reference` makes the `a` of
 * the profile the reference of the next solve.
 *
 * On success, `out_result` holds the profile of the last third-order solve
 * of the run, the number of third-order solves, and the reason the run
 * stopped; release it with `copp_scp_result_free`. The solver keeps a copy
 * of it.
 *
 * # Example
 * The example below creates a solver for all `n` stations of a path
 * instance, at rest at both ends, and allows up to five third-order solves.
 *
 * ```c
 * struct CoppScpSolverSettings settings = {
 *     instance, constraints, 0, n - 1, {NULL, 0}, 0.0, 0.0, 0.0, 0.0, 1, 1, 1e-10,
 * };
 * struct CoppScpSolver *solver = NULL;
 * struct CoppClarabelOptions options;
 * struct CoppScpOptions options_scp;
 * struct CoppScpResult result = {{{0}, {0}, 0, 0}, 0, 0};
 *
 * check(copp_clarabel_default_options(&options));
 * check(copp_scp_default_options(&options_scp));
 * options_scp.max_iterations = 5;
 * check(copp_scp_solver_create(settings, &solver));
 * check(copp_scp_solver_topp3_lp(solver, instance, constraints, options, options_scp, 0,
 *                                &result));
 * copp_scp_result_free(result);
 * copp_scp_solver_free(solver);
 * ```
 *
 * \par Errors
 * Returns an error status when an option is invalid, the rows no longer fit
 * the solver, TOPP2-RA or a third-order solve fails, or `options` does not
 * accept the status of a solve. The solver then keeps the result of its last
 * successful solve, and a reference that TOPP2-RA created.
 *
 * \par Safety
 * `solver` and `constraints` must be live handles and `instance` a live
 * handle or null, the instance and rows of the solve. `out_result` must be
 * valid for one `CoppScpResult` write; it is cleared first.
 */
CoppStatus copp_scp_solver_topp3_lp(struct CoppScpSolver *solver,
                                    const struct CoppPathInstance *instance,
                                    const struct CoppConstraints *constraints,
                                    struct CoppClarabelOptions options,
                                    struct CoppScpOptions options_scp,
                                    uint8_t update_reference,
                                    struct CoppScpResult *out_result);

/**
 * Minimize time with TOPP3-SOCP and keep the result.
 *
 * To stop early, the run compares the discrete motion time
 * `sum_k w_k / sqrt(a_k)` of the stations in motion, not the time that
 * `copp_s_to_t_3rd` reconstructs. The other arguments, the outcome, and the
 * errors work as in `copp_scp_solver_topp3_lp`.
 *
 * \par Safety
 * `solver` and `constraints` must be live handles and `instance` a live
 * handle or null, the instance and rows of the solve. `out_result` must be
 * valid for one `CoppScpResult` write; it is cleared first.
 */
CoppStatus copp_scp_solver_topp3_socp(struct CoppScpSolver *solver,
                                      const struct CoppPathInstance *instance,
                                      const struct CoppConstraints *constraints,
                                      struct CoppClarabelOptions options,
                                      struct CoppScpOptions options_scp,
                                      uint8_t update_reference,
                                      struct CoppScpResult *out_result);

/**
 * Minimize objectives with COPP3-SOCP and keep the result.
 *
 * `objectives` replace the objectives of the solver for this solve only;
 * pass null and `num_objectives` zero to minimize those of the solver. To
 * stop early, the run evaluates the weighted objectives on each profile:
 * time by the discrete quadrature of COPP3-SOCP, the total variation of
 * torque by absolute differences. The other arguments, the outcome, and the
 * errors work as in `copp_scp_solver_topp3_lp`; an objective that does not
 * fit the interval fails as well.
 *
 * \par Safety
 * `solver` and `constraints` must be live handles and `instance` a live
 * handle or null, the instance and rows of the solve. A non-null
 * `objectives` must be valid for `num_objectives` reads, and the slices of
 * the descriptors for reads, during the call. `out_result` must be valid for
 * one `CoppScpResult` write; it is cleared first.
 */
CoppStatus copp_scp_solver_copp3_socp(struct CoppScpSolver *solver,
                                      const struct CoppPathInstance *instance,
                                      const struct CoppConstraints *constraints,
                                      const struct CoppObjective *objectives,
                                      size_t num_objectives,
                                      struct CoppClarabelOptions options,
                                      struct CoppScpOptions options_scp,
                                      uint8_t update_reference,
                                      struct CoppScpResult *out_result);

/**
 * Copy the reference that the next solve starts from.
 *
 * `out_present` tells whether the solver has a reference: it has none
 * before its first solve when `settings.a_ref` was empty. When it has one,
 * `out_a_ref` holds one value per station; release the values with
 * `copp_vec_f64_free`.
 *
 * \par Safety
 * `solver` must be a live handle. `out_present` must be valid for one `bool`
 * write and `out_a_ref` for one `CoppVecF64` write; both are cleared first.
 */
CoppStatus copp_scp_solver_a_ref(const struct CoppScpSolver *solver,
                                 bool *out_present,
                                 struct CoppVecF64 *out_a_ref);

/**
 * Copy the result of the last successful solve.
 *
 * `out_present` tells whether a solve has succeeded; only then does
 * `out_result` hold the result: the profile, the number of third-order
 * solves, and the reason the run stopped. Release it with
 * `copp_scp_result_free`.
 *
 * \par Safety
 * `solver` must be a live handle. `out_present` must be valid for one `bool`
 * write and `out_result` for one `CoppScpResult` write; both are cleared
 * first.
 */
CoppStatus copp_scp_solver_result(const struct CoppScpSolver *solver,
                                  bool *out_present,
                                  struct CoppScpResult *out_result);

/**
 * Copy the profile of the last successful solve.
 *
 * `out_present` tells whether a solve has succeeded; only then does
 * `out_profile` hold the profile. Release it with `copp_profile_3rd_free`.
 *
 * \par Safety
 * `solver` must be a live handle. `out_present` must be valid for one `bool`
 * write and `out_profile` for one `CoppProfile3rd` write; both are cleared
 * first.
 */
CoppStatus copp_scp_solver_profile(const struct CoppScpSolver *solver,
                                   bool *out_present,
                                   struct CoppProfile3rd *out_profile);

/** @} */

#ifdef __cplusplus
}
#endif

#endif /* COPP_COPP3_H */
