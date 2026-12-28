#ifndef COPP_C_EXAMPLE_COMMON_H
#define COPP_C_EXAMPLE_COMMON_H

/*
 * Shared helpers for the C tutorial examples.
 *
 * The repository examples all start from the same deterministic 3-axis
 * Lissajous path:
 *
 *   q0(s) = sin(2*pi*s + 0.0)
 *   q1(s) = sin(3*pi*s + 0.3)
 *   q2(s) = sin(5*pi*s + 0.7)
 *
 * The C API can model the same path without discretization error by creating
 * a callback-backed `CoppPath`. The callbacks below provide q, dq/ds,
 * d2q/ds2, and d3q/ds3 directly. `copp_path_from_parametric` is also available
 * when users prefer writing q(s) with `CoppJet3` helpers and automatic
 * derivative propagation. Keeping this common setup in one header lets each
 * example focus on the solver-specific problem descriptor and options.
 *
 * For ordinary C users this callback path is only one construction option.
 * If your path is tabulated instead of analytic, pass waypoint columns to
 * `copp_path_from_waypoints_interpolating` instead. COPP builds a spline path,
 * and the same `copp_robot_track_path` call used by these examples evaluates
 * its derivatives at the stations.
 *
 * Every example follows the same steps: create a robot model, track the path
 * on the stations to get a path instance, collect the limits in a limit set,
 * make them into constraint rows on the stations of the instance, describe a
 * problem on the instance and the rows, and solve it.
 */

#include <float.h>
#include <math.h>
#include <stdio.h>

#include "copp/copp.h"

enum
{
    EXAMPLE_DIM = 3,
    EXAMPLE_NUM_POINTS = 1001
};

static inline int example_expect_ok(enum CoppStatus status, const char *call)
{
    if (status != COPP_STATUS_OK)
    {
        const char *detail = copp_last_error_message();
        if (detail != NULL && detail[0] != '\0')
        {
            fprintf(stderr, "%s failed (%s): %s\n", call, copp_status_message(status), detail);
        }
        else
        {
            fprintf(stderr, "%s failed: %s\n", call, copp_status_message(status));
        }
        return 1;
    }
    return 0;
}

static inline void example_fill_stations(double *s, size_t n)
{
    for (size_t j = 0; j < n; ++j)
    {
        s[j] = (double)j / (double)(n - 1);
    }
}

static inline void example_eval_lissajous_sample(double s,
                                          double *q,
                                          double *dq,
                                          double *ddq,
                                          double *dddq)
{
    const double pi = 3.14159265358979323846;
    const double freq[EXAMPLE_DIM] = {2.0 * pi, 3.0 * pi, 5.0 * pi};
    const double phase[EXAMPLE_DIM] = {0.0, 0.3, 0.7};

    for (size_t i = 0; i < EXAMPLE_DIM; ++i)
    {
        const double w = freq[i];
        const double x = s * w + phase[i];
        const double sin_x = sin(x);
        const double cos_x = cos(x);
        const double w_sq = w * w;

        q[i] = sin_x;
        dq[i] = cos_x * w;
        ddq[i] = -sin_x * w_sq;
        if (dddq != NULL)
        {
            dddq[i] = (-cos_x * w_sq) * w;
        }
    }
}

static inline enum CoppStatus example_evaluate_path_2nd(void *user_data,
                                                 size_t dim,
                                                 size_t n,
                                                 const double *s,
                                                 double *q,
                                                 double *dq,
                                                 double *ddq)
{
    (void)user_data;
    if (dim != EXAMPLE_DIM)
    {
        return COPP_STATUS_INVALID_ARGUMENT;
    }
    if (n > 0 && (s == NULL || q == NULL || dq == NULL || ddq == NULL))
    {
        return COPP_STATUS_NULL_POINTER;
    }

    for (size_t j = 0; j < n; ++j)
    {
        double q_col[EXAMPLE_DIM];
        double dq_col[EXAMPLE_DIM];
        double ddq_col[EXAMPLE_DIM];
        example_eval_lissajous_sample(s[j], q_col, dq_col, ddq_col, NULL);
        for (size_t i = 0; i < EXAMPLE_DIM; ++i)
        {
            q[i + j * dim] = q_col[i];
            dq[i + j * dim] = dq_col[i];
            ddq[i + j * dim] = ddq_col[i];
        }
    }

    return COPP_STATUS_OK;
}

static inline enum CoppStatus example_evaluate_path_3rd(void *user_data,
                                                 size_t dim,
                                                 size_t n,
                                                 const double *s,
                                                 double *q,
                                                 double *dq,
                                                 double *ddq,
                                                 double *dddq)
{
    (void)user_data;
    if (dim != EXAMPLE_DIM)
    {
        return COPP_STATUS_INVALID_ARGUMENT;
    }
    if (n > 0 && (s == NULL || q == NULL || dq == NULL || ddq == NULL || dddq == NULL))
    {
        return COPP_STATUS_NULL_POINTER;
    }

    for (size_t j = 0; j < n; ++j)
    {
        double q_col[EXAMPLE_DIM];
        double dq_col[EXAMPLE_DIM];
        double ddq_col[EXAMPLE_DIM];
        double dddq_col[EXAMPLE_DIM];
        example_eval_lissajous_sample(s[j], q_col, dq_col, ddq_col, dddq_col);
        for (size_t i = 0; i < EXAMPLE_DIM; ++i)
        {
            q[i + j * dim] = q_col[i];
            dq[i + j * dim] = dq_col[i];
            ddq[i + j * dim] = ddq_col[i];
            dddq[i + j * dim] = dddq_col[i];
        }
    }

    return COPP_STATUS_OK;
}

static inline int example_create_analytic_path_2nd(struct CoppPath **out_path)
{
    *out_path = NULL;
    enum CoppStatus status = copp_path_from_evaluator_2nd(
        EXAMPLE_DIM,
        0.0,
        1.0,
        example_evaluate_path_2nd,
        NULL,
        out_path);
    return example_expect_ok(status, "copp_path_from_evaluator_2nd");
}

static inline int example_create_analytic_path_3rd(struct CoppPath **out_path)
{
    *out_path = NULL;
    enum CoppStatus status = copp_path_from_evaluator_3rd(
        EXAMPLE_DIM,
        0.0,
        1.0,
        example_evaluate_path_2nd,
        example_evaluate_path_3rd,
        NULL,
        out_path);
    return example_expect_ok(status, "copp_path_from_evaluator_3rd");
}

/*
 * Create the example robot: EXAMPLE_DIM joints, a unit point mass each
 * (`tau = ddq`), whose torques the torque objectives of some examples read.
 * The robot is only the model; it holds no limits.
 */
static inline int example_create_robot(struct CoppRobot **out_robot)
{
    *out_robot = NULL;
    enum CoppStatus status =
        copp_robot_create(EXAMPLE_DIM, copp_point_mass_dynamics, NULL, out_robot);
    return example_expect_ok(status, "copp_robot_create");
}

/*
 * Track `path` on the `n` stations `s`: COPP evaluates the path there. The
 * path is given in the configuration space of the robot, whose components are
 * the joints.
 */
static inline int example_track_path(const struct CoppRobot *robot,
                                     const struct CoppPath *path,
                                     const double *s,
                                     size_t n,
                                     struct CoppPathInstance **out_instance)
{
    struct CoppSpace joints;
    enum CoppStatus status = copp_robot_config(robot, &joints);
    if (example_expect_ok(status, "copp_robot_config"))
    {
        return 1;
    }

    status = copp_robot_track_path(
        robot, joints, path, (struct CoppSliceF64){s, n}, out_instance);
    return example_expect_ok(status, "copp_robot_track_path");
}

/*
 * Collect the limits of the examples in a limit set: the velocity and
 * acceleration limits `-1 <= dq_i/dt <= 1` and `-1 <= d^2q_i/dt^2 <= 1` on
 * every joint `i`. With `with_jerk` non-zero, the set also holds the jerk
 * limit `-1 <= d^3q_i/dt^3 <= 1`, which third-order problems need. A limit
 * set knows no path, so the same set serves every path of the robot.
 */
static inline int example_create_limits(const struct CoppRobot *robot,
                                        int with_jerk,
                                        struct CoppLimitSet **out_limits)
{
    *out_limits = NULL;
    struct CoppSpace joints;
    enum CoppStatus status = copp_robot_config(robot, &joints);
    if (example_expect_ok(status, "copp_robot_config"))
    {
        return 1;
    }
    status = copp_limit_set_create(robot, out_limits);
    if (example_expect_ok(status, "copp_limit_set_create"))
    {
        return 1;
    }

    struct CoppKinematicLimits kinematic = {0};
    kinematic.component_velocity = copp_signed_bound_symmetric(1.0);
    kinematic.component_acceleration = copp_signed_bound_symmetric(1.0);
    kinematic.component_jerk = with_jerk ? copp_signed_bound_symmetric(1.0)
                                         : copp_signed_bound(copp_bound_none(), copp_bound_none());
    status = copp_limit_set_add_kinematic(*out_limits, joints, &kinematic);
    if (example_expect_ok(status, "copp_limit_set_add_kinematic"))
    {
        copp_limit_set_free(*out_limits);
        *out_limits = NULL;
        return 1;
    }
    return 0;
}

/*
 * Make the limits of `limits` into constraint rows on the stations of
 * `instance`. The rows refer to no other handle.
 */
static inline int example_generate_constraints(const struct CoppPathInstance *instance,
                                               const struct CoppLimitSet *limits,
                                               struct CoppConstraints **out_constraints)
{
    enum CoppStatus status =
        copp_path_instance_generate_constraints(instance, limits, out_constraints);
    return example_expect_ok(status, "copp_path_instance_generate_constraints");
}

/*
 * Solve TOPP2-RA on all `n` stations of `instance` and `constraints`, from
 * rest to rest. A third-order problem can use the result as its
 * linearization profile and as its `amax_substitute`.
 */
static inline int example_solve_topp2_seed(const struct CoppPathInstance *instance,
                                           const struct CoppConstraints *constraints,
                                           size_t n,
                                           struct CoppVecF64 *out_a)
{
    struct Topp2RaOptions options;
    enum CoppStatus status = topp2_ra_default_options(&options);
    if (example_expect_ok(status, "topp2_ra_default_options"))
    {
        return 1;
    }

    struct Topp2Problem problem = {instance, constraints, 0, n - 1, 0.0, 0.0, 0, 0.0};
    status = topp2_ra(problem, options, out_a);
    if (example_expect_ok(status, "topp2_ra"))
    {
        return 1;
    }
    if (out_a->data == NULL || out_a->len != n)
    {
        fprintf(stderr, "unexpected TOPP2 seed length\n");
        return 1;
    }
    return 0;
}

static inline int example_time_from_second_order(const double *s,
                                          size_t n,
                                          struct CoppVecF64 a,
                                          double *out_t_final,
                                          struct CoppVecF64 *out_t_s)
{
    enum CoppStatus status = copp_s_to_t_2nd(
        (struct CoppSliceF64){s, n},
        (struct CoppSliceF64){a.data, a.len},
        0.0,
        out_t_final,
        out_t_s);
    if (example_expect_ok(status, "copp_s_to_t_2nd"))
    {
        return 1;
    }
    if (!isfinite(*out_t_final) || *out_t_final <= 0.0 || *out_t_final >= DBL_MAX)
    {
        fprintf(stderr, "invalid second-order time profile\n");
        return 1;
    }
    return 0;
}

static inline int example_time_from_third_order(const double *s,
                                         size_t n,
                                         struct CoppProfile3rd profile,
                                         double *out_t_final,
                                         struct CoppVecF64 *out_t_s)
{
    enum CoppStatus status = copp_s_to_t_3rd(
        (struct CoppSliceF64){s, n},
        (struct CoppSliceF64){profile.a.data, profile.a.len},
        (struct CoppSliceF64){profile.b.data, profile.b.len},
        profile.num_stationary_start,
        profile.num_stationary_end,
        0.0,
        out_t_final,
        out_t_s);
    if (example_expect_ok(status, "copp_s_to_t_3rd"))
    {
        return 1;
    }
    if (!isfinite(*out_t_final) || *out_t_final <= 0.0 || *out_t_final >= DBL_MAX)
    {
        fprintf(stderr, "invalid third-order time profile\n");
        return 1;
    }
    return 0;
}

static inline int example_interpolate_second_order(const double *s,
                                            size_t n,
                                            struct CoppVecF64 a,
                                            struct CoppVecF64 t_s,
                                            struct CoppVecF64 *out_s_t)
{
    enum CoppStatus status = copp_t_to_s_uniform_2nd(
        (struct CoppSliceF64){s, n},
        (struct CoppSliceF64){a.data, a.len},
        (struct CoppSliceF64){t_s.data, t_s.len},
        0.0,
        1e-3,
        true,
        out_s_t);
    return example_expect_ok(status, "copp_t_to_s_uniform_2nd");
}

static inline int example_interpolate_third_order(const double *s,
                                           size_t n,
                                           struct CoppProfile3rd profile,
                                           struct CoppVecF64 t_s,
                                           struct CoppVecF64 *out_s_t)
{
    enum CoppStatus status = copp_t_to_s_uniform_3rd(
        (struct CoppSliceF64){s, n},
        (struct CoppSliceF64){profile.a.data, profile.a.len},
        (struct CoppSliceF64){profile.b.data, profile.b.len},
        profile.num_stationary_start,
        profile.num_stationary_end,
        (struct CoppSliceF64){t_s.data, t_s.len},
        0.0,
        1e-3,
        true,
        out_s_t);
    return example_expect_ok(status, "copp_t_to_s_uniform_3rd");
}

/*
 * The name of the reason why an SCP run stopped.
 */
static inline const char *example_scp_stop_reason_name(enum CoppScpStopReason reason)
{
    switch (reason)
    {
    case COPP_SCP_STOP_REASON_ITERATION_LIMIT:
        return "IterationLimit";
    case COPP_SCP_STOP_REASON_OBJECTIVE_TOLERANCE:
        return "ObjectiveTolerance";
    default:
        return "unknown";
    }
}

#endif /* COPP_C_EXAMPLE_COMMON_H */
