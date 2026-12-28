#ifndef COPP_COPP2_H
#define COPP_COPP2_H

/**
 * \file copp2.h
 * \brief COPP2-SOCP solver APIs.
 * \ingroup copp_copp2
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
 * \addtogroup copp_copp2
 * @{
 */

/**
 * Compact COPP2-SOCP expert result returned to C.
 *
 * `has_a` is non-zero only when the Clarabel status is accepted by
 * `CoppClarabelOptions`. When non-zero, `a` owns a COPP-allocated vector and the
 * whole result must be released with `copp2_socp_result_free`. When zero,
 * `a` is empty and diagnostics still describe the Clarabel run.
 */
typedef struct Copp2SocpResult {
    /**
     * Whether `a` contains an accepted `a(s) = (ds/dt)^2` profile (`0` or non-zero).
     */
    uint8_t has_a;
    /**
     * Accepted `a` profile, or an empty vector when `has_a == 0`.
     */
    struct CoppVecF64 a;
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
     * Weighted COPP objective value computed from accepted `a`; NaN otherwise.
     */
    double objective_value;
    /**
     * Per-objective unweighted values computed from accepted `a`.
     */
    struct CoppVecF64 objective_terms;
} Copp2SocpResult;

/**
 * Solve a COPP2-SOCP problem.
 *
 * This C ABI builds an internal COPP2 problem from the borrowed `Copp2Problem`,
 * forwards `options` to the Clarabel backend, and returns only the optimized
 * `a(s) = (ds/dt)^2` profile.
 *
 * Supported objective kinds are `Time`, `Linear`, `ThermalEnergy`, and
 * `TotalVariationTorque`. The torque objectives need `problem.instance` or
 * `problem.torque_coefficients`; with the instance alone they use the
 * inverse dynamics of its robot, and a robot created without them gives
 * `COPP_STATUS_SOLVER_INVALID_INPUT`.
 *
 * On success, `out_a` owns a COPP-allocated vector over the closed station
 * interval and must be released with `copp_vec_f64_free`.
 *
 * # Example
 * The example below solves COPP2-SOCP with Clarabel options and releases the
 * optimized `a(s)` profile.
 *
 * ```c
 * struct CoppClarabelOptions options;
 * struct Copp2Problem problem = {
 *     instance, constraints, 0, n - 1, 0.0, 0.0, objectives, num_objectives,
 * };
 * struct CoppVecF64 a = {0};
 *
 * check(copp_clarabel_default_options(&options));
 * options.allow_almost_solved = true;
 * check(copp2_socp(problem, options, &a));
 * copp_vec_f64_free(a);
 * ```
 *
 * \par Safety
 * `problem.constraints` must be a live handle, and `problem.instance` and
 * `problem.torque_coefficients` live handles or null. The handles must remain
 * valid for the duration of this call and must not be released or modified
 * concurrently during the solve. `problem.objectives`
 * must be valid for `problem.num_objectives` reads when
 * `problem.num_objectives` is non-zero. The inverse-dynamics callback of the
 * robot, if any, must remain valid for this call. `out_a` must be valid for
 * one `CoppVecF64` write.
 */
CoppStatus copp2_socp(struct Copp2Problem problem,
                      struct CoppClarabelOptions options,
                      struct CoppVecF64 *out_a);

/**
 * Solve a COPP2-SOCP problem and always return Clarabel diagnostics.
 *
 * This expert entry follows the advanced-diagnostics convention: true
 * runtime failures still return a non-OK `CoppStatus`, but non-accepted
 * Clarabel statuses are reported inside `out_result` with `has_a == 0`
 * and the function returns `COPP_STATUS_OK`.
 *
 * # Example
 * The example below distinguishes C ABI failures from non-accepted Clarabel
 * solves and then frees all expert buffers.
 *
 * ```c
 * struct Copp2SocpResult result = {0};
 * enum CoppStatus status = copp2_socp_expert(problem, options, &result);
 * if (status != COPP_STATUS_OK) {
 *     fprintf(stderr, "COPP failed: %s\n", copp_last_error_message());
 * } else if (!result.has_a) {
 *     fprintf(stderr,
 *             "Clarabel status=%d iterations=%u r_prim=%.3e r_dual=%.3e\n",
 *             (int)result.solver_status,
 *             result.iterations,
 *             result.r_prim,
 *             result.r_dual);
 * } else {
 *     printf("accepted profile length: %zu\n", result.a.len);
 * }
 * copp2_socp_result_free(result);
 * ```
 *
 * \par Safety
 * Same safety requirements as `copp2_socp`. `out_result` must be valid for
 * one `Copp2SocpResult` write and must later be released with
 * `copp2_socp_result_free`.
 */
CoppStatus copp2_socp_expert(struct Copp2Problem problem,
                             struct CoppClarabelOptions options,
                             struct Copp2SocpResult *out_result);

/**
 * Release memory owned by a `Copp2SocpResult`.
 *
 * Passing an already-freed result is invalid. Prefer freeing the full result
 * with this function instead of freeing `result.a` manually.
 */
void copp2_socp_result_free(struct Copp2SocpResult result);

/** @} */

#ifdef __cplusplus
}
#endif

#endif /* COPP_COPP2_H */
