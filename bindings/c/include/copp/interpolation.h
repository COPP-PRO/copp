#ifndef COPP_INTERPOLATION_H
#define COPP_INTERPOLATION_H

/**
 * \file interpolation.h
 * \brief Second- and third-order interpolation utilities.
 * \ingroup copp_interpolation
 */

#include <stdbool.h>
#include "copp/core.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * \addtogroup copp_interpolation
 * @{
 */

/**
 * Compute TOPP2 segment profile `b` from node profile `a`.
 *
 * On success, `out_b` owns a COPP-allocated vector and must be released with
 * `copp_vec_f64_free`.
 *
 * # Example
 * The example below converts a solved second-order node profile into
 * interval-based `b` values.
 *
 * ```c
 * struct CoppVecF64 b = {0};
 * check(copp_a_to_b_2nd(
 *     (struct CoppSliceF64){s, n},
 *     (struct CoppSliceF64){a.data, a.len},
 *     &b));
 * copp_vec_f64_free(b);
 * ```
 *
 * \par Safety
 * `s.data` and `a.data` must be valid for `len` reads when their lengths are
 * non-zero. `out_b` must be valid for one `CoppVecF64` write.
 */
CoppStatus copp_a_to_b_2nd(struct CoppSliceF64 s, struct CoppSliceF64 a, struct CoppVecF64 *out_b);

/**
 * Compute cumulative TOPP2 time profile `t(s)` from node profile `a(s)`.
 *
 * On success, `*out_t_final` receives the final time and `out_t_s` owns a
 * COPP-allocated vector that must be released with `copp_vec_f64_free`.
 *
 * # Example
 * The example below converts a TOPP2 `a(s)` profile into cumulative time
 * samples and the final duration.
 *
 * ```c
 * double t_final = 0.0;
 * struct CoppVecF64 t_s = {0};
 * check(copp_s_to_t_2nd(
 *     (struct CoppSliceF64){s, n},
 *     (struct CoppSliceF64){a.data, a.len},
 *     0.0,
 *     &t_final,
 *     &t_s));
 * copp_vec_f64_free(t_s);
 * ```
 *
 * \par Safety
 * `s.data` and `a.data` must be valid for `len` reads when their lengths are
 * non-zero. `out_t_final` must be valid for one `double` write and `out_t_s`
 * must be valid for one `CoppVecF64` write. C callers can pass the address of
 * ordinary stack variables; heap allocation is not required for these outputs.
 */
CoppStatus copp_s_to_t_2nd(struct CoppSliceF64 s,
                           struct CoppSliceF64 a,
                           double t0,
                           double *out_t_final,
                           struct CoppVecF64 *out_t_s);

/**
 * Interpolate `s(t)` from TOPP2 profiles using a uniform time grid.
 *
 * On success, `out_s_t` owns a COPP-allocated vector and must be released with
 * `copp_vec_f64_free`.
 *
 * # Example
 * The example below resamples a TOPP2 trajectory on a uniform time grid.
 *
 * ```c
 * struct CoppVecF64 s_t = {0};
 * check(copp_t_to_s_uniform_2nd(
 *     (struct CoppSliceF64){s, n},
 *     (struct CoppSliceF64){a.data, a.len},
 *     (struct CoppSliceF64){t_s.data, t_s.len},
 *     0.0,
 *     1e-3,
 *     true,
 *     &s_t));
 * copp_vec_f64_free(s_t);
 * ```
 *
 * \par Safety
 * `s.data`, `a.data`, and `t_s.data` must be valid for `len` reads when their
 * lengths are non-zero. `out_s_t` must be valid for one `CoppVecF64` write.
 */
CoppStatus copp_t_to_s_uniform_2nd(struct CoppSliceF64 s,
                                   struct CoppSliceF64 a,
                                   struct CoppSliceF64 t_s,
                                   double t0,
                                   double dt,
                                   uint8_t include_final,
                                   struct CoppVecF64 *out_s_t);

/**
 * Interpolate `s(t)` from TOPP2 profiles using caller-provided time samples.
 *
 * On success, `out_s_t` owns a COPP-allocated vector and must be released with
 * `copp_vec_f64_free`.
 *
 * \par Safety
 * `s.data`, `a.data`, `t_s.data`, and `t_sample.data` must be valid for `len`
 * reads when their lengths are non-zero. `out_s_t` must be valid for one
 * `CoppVecF64` write.
 */
CoppStatus copp_t_to_s_non_uniform_2nd(struct CoppSliceF64 s,
                                       struct CoppSliceF64 a,
                                       struct CoppSliceF64 t_s,
                                       struct CoppSliceF64 t_sample,
                                       struct CoppVecF64 *out_s_t);

/**
 * Compute cumulative TOPP3/COPP3 time profile `t(s)` from node profiles
 * `a(s) = dot{s}^2` and `b(s) = ddot{s}`.
 *
 * C callers pass profile parts explicitly: `a` and `b` are node-based arrays
 * with length `s.len`, and `num_stationary_*` are the effective stationary
 * interval counts at the start and end.
 *
 * On success, `*out_t_final` receives the final time and `out_t_s` owns a
 * COPP-allocated vector that must be released with `copp_vec_f64_free`.
 *
 * # Example
 * The example below converts a TOPP3/COPP3 profile into cumulative time
 * samples and the final duration.
 *
 * ```c
 * double t_final = 0.0;
 * struct CoppVecF64 t_s = {0};
 * check(copp_s_to_t_3rd(
 *     (struct CoppSliceF64){s, n},
 *     (struct CoppSliceF64){profile.a.data, profile.a.len},
 *     (struct CoppSliceF64){profile.b.data, profile.b.len},
 *     profile.num_stationary_start,
 *     profile.num_stationary_end,
 *     0.0,
 *     &t_final,
 *     &t_s));
 * copp_vec_f64_free(t_s);
 * ```
 *
 * \par Safety
 * `s.data`, `a.data`, and `b.data` must be valid for reads when their lengths
 * are non-zero. `out_t_final` must be valid for one `double` write and
 * `out_t_s` must be valid for one `CoppVecF64` write.
 */
CoppStatus copp_s_to_t_3rd(struct CoppSliceF64 s,
                           struct CoppSliceF64 a,
                           struct CoppSliceF64 b,
                           size_t num_stationary_start,
                           size_t num_stationary_end,
                           double t0,
                           double *out_t_final,
                           struct CoppVecF64 *out_t_s);

/**
 * Interpolate `s(t)` from TOPP3/COPP3 profiles using a uniform time grid.
 *
 * C callers pass profile parts explicitly. On success, `out_s_t` owns a
 * COPP-allocated vector and must be released with `copp_vec_f64_free`.
 *
 * # Example
 * The example below resamples a third-order profile on a uniform time grid.
 *
 * ```c
 * struct CoppVecF64 s_t = {0};
 * check(copp_t_to_s_uniform_3rd(
 *     (struct CoppSliceF64){s, n},
 *     (struct CoppSliceF64){profile.a.data, profile.a.len},
 *     (struct CoppSliceF64){profile.b.data, profile.b.len},
 *     profile.num_stationary_start,
 *     profile.num_stationary_end,
 *     (struct CoppSliceF64){t_s.data, t_s.len},
 *     0.0,
 *     1e-3,
 *     true,
 *     &s_t));
 * copp_vec_f64_free(s_t);
 * ```
 *
 * \par Safety
 * `s.data`, `a.data`, `b.data`, and `t_s.data` must be valid for reads when
 * their lengths are non-zero. `out_s_t` must be valid for one `CoppVecF64`
 * write.
 */
CoppStatus copp_t_to_s_uniform_3rd(struct CoppSliceF64 s,
                                   struct CoppSliceF64 a,
                                   struct CoppSliceF64 b,
                                   size_t num_stationary_start,
                                   size_t num_stationary_end,
                                   struct CoppSliceF64 t_s,
                                   double t0,
                                   double dt,
                                   uint8_t include_final,
                                   struct CoppVecF64 *out_s_t);

/**
 * Interpolate `s(t)` from TOPP3/COPP3 profiles using caller-provided time
 * samples.
 *
 * C callers pass profile parts explicitly. On success, `out_s_t` owns a
 * COPP-allocated vector and must be released with `copp_vec_f64_free`.
 *
 * \par Safety
 * `s.data`, `a.data`, `b.data`, `t_s.data`, and `t_sample.data` must be valid
 * for reads when their lengths are non-zero. `out_s_t` must be valid for one
 * `CoppVecF64` write.
 */
CoppStatus copp_t_to_s_non_uniform_3rd(struct CoppSliceF64 s,
                                       struct CoppSliceF64 a,
                                       struct CoppSliceF64 b,
                                       size_t num_stationary_start,
                                       size_t num_stationary_end,
                                       struct CoppSliceF64 t_s,
                                       struct CoppSliceF64 t_sample,
                                       struct CoppVecF64 *out_s_t);

/**
 * Attempt local repairs of interpolated `a(s)` in place on a TOPP3/COPP3 profile.
 *
 * `a` and `b` must be mutable node arrays with length `s.len`. On `COPP_STATUS_OK`,
 * `*out_succeed` is true if no attempted local repair reported a failure. The first
 * and last motion intervals are skipped. Check the status from `copp_s_to_t_3rd`
 * even after a true result. On a false result, the buffers may contain partial adjustments.
 *
 * # Example
 * The example below repairs a mutable third-order profile in place before
 * downstream interpolation.
 *
 * ```c
 * bool succeeded = false;
 * check(copp_force_positive_a_3rd(
 *     (struct CoppSliceF64){s, n},
 *     (struct CoppSliceMutF64){profile.a.data, profile.a.len},
 *     (struct CoppSliceMutF64){profile.b.data, profile.b.len},
 *     profile.num_stationary_start,
 *     profile.num_stationary_end,
 *     1e-12,
 *     &succeeded));
 * ```
 *
 * \par Safety
 * `s.data` must be valid for reads when non-empty. `a.data` and `b.data` must
 * be valid for unique mutable access when non-empty and must not alias each
 * other. `out_succeed` must be valid for one `bool` write.
 */
CoppStatus copp_force_positive_a_3rd(struct CoppSliceF64 s,
                                     struct CoppSliceMutF64 a,
                                     struct CoppSliceMutF64 b,
                                     size_t num_stationary_start,
                                     size_t num_stationary_end,
                                     double a_min,
                                     bool *out_succeed);

/** @} */

#ifdef __cplusplus
}
#endif

#endif /* COPP_INTERPOLATION_H */
