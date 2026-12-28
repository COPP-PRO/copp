/**
 * @file test_error_handling.c
 * @brief Smoke test for detailed thread-local C ABI error messages.
 */

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "copp/copp.h"

static int expect_ok(enum CoppStatus status, const char *call)
{
    if (status != COPP_STATUS_OK)
    {
        fprintf(stderr, "%s failed: %s\n", call, copp_status_message(status));
        return 1;
    }
    return 0;
}

static enum CoppStatus noop_unwritten_path_2nd(
    void *user_data,
    size_t dim,
    size_t n,
    const double *s,
    double *q,
    double *dq,
    double *ddq)
{
    (void)user_data;
    (void)dim;
    (void)n;
    (void)s;
    (void)q;
    (void)dq;
    (void)ddq;
    return COPP_STATUS_OK;
}

static enum CoppStatus noop_unwritten_dynamics(
    void *user_data,
    size_t dim,
    const double *q,
    const double *dq,
    const double *ddq,
    double *tau)
{
    (void)user_data;
    (void)dim;
    (void)q;
    (void)dq;
    (void)ddq;
    (void)tau;
    return COPP_STATUS_OK;
}

/* Three stations, the fewest that a problem accepts. */
enum
{
    UNIT_LEN = 3
};

static const double unit_s[UNIT_LEN] = {0.0, 0.5, 1.0};

/*
 * Track the one-joint line q(s) = s at s = 0, s = 0.5, and s = 1, without a
 * third derivative. `joints` is the configuration space of `robot`.
 */
static enum CoppStatus track_unit_line(const struct CoppRobot *robot,
                                       struct CoppSpace joints,
                                       struct CoppPathInstance **out_instance)
{
    static const double q[UNIT_LEN] = {0.0, 0.5, 1.0};
    static const double dq[UNIT_LEN] = {1.0, 1.0, 1.0};
    static const double ddq[UNIT_LEN] = {0.0, 0.0, 0.0};
    const struct CoppMatrixViewF64 no_dddq = {NULL, 0, 0, COPP_MATRIX_LAYOUT_COLUMN_MAJOR, 0};
    return copp_robot_track_derivatives(robot,
                                        joints,
                                        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(q, 1, UNIT_LEN),
                                        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(dq, 1, UNIT_LEN),
                                        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(ddq, 1, UNIT_LEN),
                                        no_dddq,
                                        (struct CoppSliceF64){unit_s, UNIT_LEN},
                                        out_instance);
}

int main(void)
{
    struct CoppRobot *robot = NULL;
    size_t len = 0;
    size_t message_len = 0;
    char buffer[16];

    copp_clear_last_error();
    assert(copp_last_error_code() == COPP_STATUS_OK);
    assert(copp_last_error_message_len() == 0);
    assert(copp_last_error_message()[0] == '\0');

    enum CoppStatus status = copp_path_instance_len(NULL, &len);
    assert(status == COPP_STATUS_NULL_POINTER);
    assert(copp_last_error_code() == COPP_STATUS_NULL_POINTER);
    assert(copp_last_error_message_len() > 0);
    assert(strstr(copp_last_error_message(), "null pointer") != NULL);

    status = copp_last_error_message_copy(buffer, sizeof(buffer), &message_len);
    if (expect_ok(status, "copp_last_error_message_copy"))
    {
        return 1;
    }
    assert(message_len >= strlen(buffer));
    assert(buffer[sizeof(buffer) - 1] == '\0' || strlen(buffer) < sizeof(buffer));
    assert(copp_last_error_code() == COPP_STATUS_NULL_POINTER);

    const unsigned char invalid_utf8[] = {'c', 'a', 'l', 'l', 'b', 'a', 'c', 'k', ':', ' ', 0xff};
    status = copp_set_last_error_message_n(
        COPP_STATUS_INVALID_ARGUMENT,
        (const char *)invalid_utf8,
        sizeof(invalid_utf8));
    if (expect_ok(status, "copp_set_last_error_message_n"))
    {
        return 1;
    }
    assert(copp_last_error_code() == COPP_STATUS_INVALID_ARGUMENT);
    assert(copp_last_error_message_len() > 0);

    status = copp_set_last_error_message(
        COPP_STATUS_ROBOT_DYNAMICS_ERROR,
        "callback detail from C");
    if (expect_ok(status, "copp_set_last_error_message"))
    {
        return 1;
    }
    assert(copp_last_error_code() == COPP_STATUS_ROBOT_DYNAMICS_ERROR);
    assert(strstr(copp_last_error_message(), "callback detail") != NULL);

    status = copp_robot_create(1, NULL, NULL, &robot);
    if (expect_ok(status, "copp_robot_create"))
    {
        return 1;
    }
    assert(copp_last_error_code() == COPP_STATUS_OK);
    assert(copp_last_error_message_len() == 0);

    copp_robot_free(robot);
    robot = NULL;
    assert(copp_last_error_code() == COPP_STATUS_OK);

    /* Huge capacity must fail cleanly without panicking or aborting. */
    const size_t huge_capacity = ((size_t)1 << (sizeof(size_t) * 8 - 14));
    struct CoppConstraints *huge_rows = NULL;
    status = copp_constraints_create(huge_capacity, &huge_rows);
    assert(status == COPP_STATUS_INVALID_ARGUMENT);
    assert(huge_rows == NULL);
    assert(copp_last_error_code() == COPP_STATUS_INVALID_ARGUMENT);

    struct CoppVecF64 huge_profile = {NULL, 0, 0};
    struct CoppSliceF64 empty_slice = {NULL, 0};
    status = copp_clarabel_solution_to_profile_2nd(huge_capacity, empty_slice, &huge_profile);
    assert(status == COPP_STATUS_INVALID_ARGUMENT);
    assert(huge_profile.data == NULL);

    /* Out-of-range integer discriminants must be rejected without Rust enum UB. */
    assert(strcmp(copp_status_message((enum CoppStatus)99999), "unknown status") == 0);
    struct CoppPathOptions bad_path_opts;
    status = copp_path_default_options(0.0, 1.0, &bad_path_opts);
    assert(status == COPP_STATUS_OK);
    bad_path_opts.out_of_range_mode = (enum CoppPathOutOfRangeMode)99;
    const double wp[4] = {0.0, 0.0, 1.0, 1.0};
    struct CoppPath *bad_path = NULL;
    status = copp_path_from_waypoints(
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(wp, 2, 2),
        bad_path_opts,
        &bad_path);
    assert(status == COPP_STATUS_INVALID_ARGUMENT);
    assert(bad_path == NULL);

    /* Space handles that name no space and unknown bound kinds are rejected the same way. */
    {
        struct CoppKinematicLimits bad_limits;
        struct CoppLimitSet *limits = NULL;
        struct CoppSpace joints;
        const struct CoppSpace no_space = {0, 0, 0};
        bool is_empty = false;
        memset(&bad_limits, 0, sizeof(bad_limits));
        status = copp_robot_create(1, NULL, NULL, &robot);
        if (expect_ok(status, "copp_robot_create"))
        {
            return 1;
        }
        if (expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
            expect_ok(copp_limit_set_create(robot, &limits), "copp_limit_set_create"))
        {
            copp_robot_free(robot);
            return 1;
        }

        /* A zero-initialized handle names no space, and a changed one no space of this robot. */
        status = copp_limit_set_add_kinematic(limits, no_space, &bad_limits);
        assert(status == COPP_STATUS_INVALID_ARGUMENT);
        assert(strstr(copp_last_error_message(), "copp_robot_config") != NULL);
        struct CoppSpace made_up = joints;
        made_up.components += 7;
        status = copp_limit_set_add_kinematic(limits, made_up, &bad_limits);
        assert(status == COPP_STATUS_INVALID_ARGUMENT);
        assert(strstr(copp_last_error_message(), "space of this robot") != NULL);

        bad_limits.component_velocity = copp_signed_bound_symmetric(1.0);
        bad_limits.component_velocity.max.kind = (enum CoppBoundKind)99;
        status = copp_limit_set_add_kinematic(limits, joints, &bad_limits);
        assert(status == COPP_STATUS_INVALID_ARGUMENT);
        assert(strstr(copp_last_error_message(), "CoppBoundKind") != NULL);

        /* No rejected call added a limit. */
        status = copp_limit_set_is_empty(limits, &is_empty);
        assert(status == COPP_STATUS_OK);
        assert(is_empty);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        robot = NULL;
    }

    /* Null handles, inputs, and outputs are rejected with COPP_STATUS_NULL_POINTER. */
    {
        struct CoppKinematicLimits no_limits;
        memset(&no_limits, 0, sizeof(no_limits));
        struct CoppLimitSet *limits = NULL;
        struct CoppLimitSet *null_limits = NULL;
        struct CoppPathInstance *null_instance = NULL;
        struct CoppConstraints *null_rows = NULL;
        struct CoppTorqueCoefficients *null_coefficients = NULL;
        struct CoppSpace joints = {0, 0, 0};
        size_t dim = 0;

        status = copp_robot_create(1, NULL, NULL, NULL);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_constraints_create(4, NULL);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_robot_dim(NULL, &dim);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_robot_config(NULL, &joints);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_limit_set_create(NULL, &null_limits);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(null_limits == NULL);
        status = copp_limit_set_add_kinematic(NULL, joints, &no_limits);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_robot_track_path(
            NULL, joints, NULL, (struct CoppSliceF64){unit_s, UNIT_LEN}, &null_instance);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(null_instance == NULL);
        status = track_unit_line(NULL, joints, &null_instance);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(null_instance == NULL);
        status = copp_path_instance_generate_constraints(NULL, NULL, &null_rows);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(null_rows == NULL);
        status = copp_path_instance_torque_coefficients(NULL, 0, 1, &null_coefficients);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(null_coefficients == NULL);
        status = copp_constraints_add_limits(NULL, NULL, NULL);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_constraints_len(NULL, &len);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_constraints_append_s(NULL, (struct CoppSliceF64){unit_s, UNIT_LEN});
        assert(status == COPP_STATUS_NULL_POINTER);

        status = copp_robot_create(1, NULL, NULL, &robot);
        if (expect_ok(status, "copp_robot_create"))
        {
            return 1;
        }
        status = copp_robot_dim(robot, NULL);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_robot_config(robot, NULL);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_limit_set_create(robot, NULL);
        assert(status == COPP_STATUS_NULL_POINTER);
        if (expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
            expect_ok(copp_limit_set_create(robot, &limits), "copp_limit_set_create"))
        {
            copp_robot_free(robot);
            return 1;
        }
        status = copp_limit_set_add_kinematic(limits, joints, NULL);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp_limit_set_add_dynamic(limits, NULL);
        assert(status == COPP_STATUS_NULL_POINTER);
        no_limits.component_velocity =
            copp_signed_bound(copp_bound_function(NULL, NULL), copp_bound_constant(-1.0));
        status = copp_limit_set_add_kinematic(limits, joints, &no_limits);
        assert(status == COPP_STATUS_NULL_POINTER);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        robot = NULL;
    }

    /*
     * A problem reads its rows from `constraints`; `instance` alone is not
     * enough. When both are set, they must describe the same stations.
     */
    {
        const double a_linearization[UNIT_LEN] = {1.0, 1.0, 1.0};
        const double other_s[UNIT_LEN] = {0.0, 0.25, 1.0};
        const double amax[UNIT_LEN] = {1.0, 1.0, 1.0};
        const double acc_a[UNIT_LEN] = {0.0, 0.0, 0.0};
        const double acc_b[UNIT_LEN] = {1.0, 1.0, 1.0};
        const double acc_max[UNIT_LEN] = {1.0, 1.0, 1.0};
        const struct CoppSliceF64 a_lin = {a_linearization, UNIT_LEN};
        const struct CoppSliceF64 none = {NULL, 0};
        const struct CoppObjective time_objective = {
            COPP_OBJECTIVE_KIND_TIME, 1.0, none, none, none};
        struct CoppSpace joints;
        struct CoppPathInstance *instance = NULL;
        struct CoppConstraints *other_rows = NULL;
        struct Topp2RaOptions ra_options;
        struct CoppClarabelOptions clarabel_options;
        struct CoppVecF64 a = {NULL, 0, 0};
        struct CoppProfile3rd profile;
        memset(&profile, 0, sizeof(profile));

        /*
         * `other_rows` holds a <= 1 and b <= 1 on three stations. Its middle
         * station is at s = 0.25, while the path instance has it at s = 0.5.
         */
        if (expect_ok(copp_robot_create(1, NULL, NULL, &robot), "copp_robot_create") ||
            expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
            expect_ok(track_unit_line(robot, joints, &instance), "copp_robot_track_derivatives") ||
            expect_ok(copp_constraints_create(UNIT_LEN, &other_rows), "copp_constraints_create") ||
            expect_ok(copp_constraints_append_s(
                          other_rows, (struct CoppSliceF64){other_s, UNIT_LEN}),
                      "copp_constraints_append_s") ||
            expect_ok(copp_constraints_add_raw_1st(
                          other_rows, 0, COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(amax, 1, UNIT_LEN)),
                      "copp_constraints_add_raw_1st") ||
            expect_ok(copp_constraints_add_raw_2nd(
                          other_rows,
                          0,
                          COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_a, 1, UNIT_LEN),
                          COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_b, 1, UNIT_LEN),
                          COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_max, 1, UNIT_LEN)),
                      "copp_constraints_add_raw_2nd") ||
            expect_ok(topp2_ra_default_options(&ra_options), "topp2_ra_default_options") ||
            expect_ok(copp_clarabel_default_options(&clarabel_options),
                      "copp_clarabel_default_options"))
        {
            return 1;
        }

        const struct Topp2Problem topp2_neither = {NULL, NULL, 0, UNIT_LEN - 1, 0.0, 0.0};
        const struct Topp2Problem topp2_instance = {instance, NULL, 0, UNIT_LEN - 1, 0.0, 0.0};
        const struct Topp2Problem topp2_other = {
            instance, other_rows, 0, UNIT_LEN - 1, 0.0, 0.0};
        status = topp2_ra(topp2_neither, ra_options, &a);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(strstr(copp_last_error_message(), "needs `constraints`") != NULL);
        status = topp2_ra(topp2_instance, ra_options, &a);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(strstr(copp_last_error_message(), "copp_path_instance_generate_constraints") !=
               NULL);
        status = topp2_ra(topp2_other, ra_options, &a);
        assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
        assert(strstr(copp_last_error_message(), "station id 1") != NULL);
        assert(a.data == NULL);

        const struct Copp2Problem copp2_neither = {
            NULL, NULL, 0, UNIT_LEN - 1, 0.0, 0.0, &time_objective, 1};
        const struct Copp2Problem copp2_instance = {
            instance, NULL, 0, UNIT_LEN - 1, 0.0, 0.0, &time_objective, 1};
        status = copp2_socp(copp2_neither, clarabel_options, &a);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp2_socp(copp2_instance, clarabel_options, &a);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(a.data == NULL);

        const struct Topp3Problem topp3_neither = {
            NULL, NULL, 0, a_lin, 0.0, 0.0, 0.0, 0.0, 1, 1, 0.0, none, none};
        const struct Topp3Problem topp3_instance = {
            instance, NULL, 0, a_lin, 0.0, 0.0, 0.0, 0.0, 1, 1, 0.0, none, none};
        status = topp3_lp(topp3_neither, clarabel_options, &profile);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = topp3_lp(topp3_instance, clarabel_options, &profile);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(profile.a.data == NULL);

        const struct Copp3Problem copp3_neither = {
            NULL, NULL, 0, a_lin, 0.0, 0.0, 0.0, 0.0, 1, 1, 0.0, &time_objective, 1, none, none};
        const struct Copp3Problem copp3_instance = {
            instance, NULL, 0, a_lin, 0.0, 0.0, 0.0, 0.0, 1, 1, 0.0,
            &time_objective, 1, none, none};
        status = copp3_socp(copp3_neither, clarabel_options, &profile);
        assert(status == COPP_STATUS_NULL_POINTER);
        status = copp3_socp(copp3_instance, clarabel_options, &profile);
        assert(status == COPP_STATUS_NULL_POINTER);
        assert(profile.a.data == NULL);

        copp_profile_3rd_free(profile);
        copp_vec_f64_free(a);
        copp_constraints_free(other_rows);
        copp_path_instance_free(instance);
        copp_robot_free(robot);
        robot = NULL;
    }

    /* copp_set_last_error_message_n must reject len > isize::MAX without slice UB,
     * and cap long valid buffers at 64 KiB. */
    {
        const char short_msg[] = "short";
        status = copp_set_last_error_message_n(
            COPP_STATUS_INVALID_ARGUMENT,
            short_msg,
            SIZE_MAX);
        assert(status == COPP_STATUS_INVALID_LENGTH);
        assert(copp_last_error_code() == COPP_STATUS_INVALID_LENGTH);

        const size_t over_cap = 70000;
        char *large_msg = (char *)malloc(over_cap);
        assert(large_msg != NULL);
        memset(large_msg, 'A', over_cap);
        status = copp_set_last_error_message_n(
            COPP_STATUS_INVALID_ARGUMENT,
            large_msg,
            over_cap);
        free(large_msg);
        assert(status == COPP_STATUS_OK);
        assert(copp_last_error_code() == COPP_STATUS_INVALID_ARGUMENT);
        assert(copp_last_error_message_len() == 65536);
    }

    /* copp_*_free cleanup must preserve the thread-local LAST_ERROR slot. */
    {
        struct CoppRobot *tmp_robot = NULL;
        struct CoppLimitSet *tmp_limits = NULL;
        struct CoppPathInstance *tmp_instance = NULL;
        struct CoppConstraints *tmp_rows = NULL;
        struct CoppTorqueCoefficients *tmp_coefficients = NULL;
        struct CoppSpace tmp_joints;
        status = copp_robot_create(1, copp_point_mass_dynamics, NULL, &tmp_robot);
        assert(status == COPP_STATUS_OK);
        assert(tmp_robot != NULL);
        status = copp_robot_config(tmp_robot, &tmp_joints);
        assert(status == COPP_STATUS_OK);
        status = copp_limit_set_create(tmp_robot, &tmp_limits);
        assert(status == COPP_STATUS_OK);
        assert(tmp_limits != NULL);
        status = track_unit_line(tmp_robot, tmp_joints, &tmp_instance);
        assert(status == COPP_STATUS_OK);
        assert(tmp_instance != NULL);
        status = copp_constraints_create(4, &tmp_rows);
        assert(status == COPP_STATUS_OK);
        assert(tmp_rows != NULL);
        status = copp_path_instance_torque_coefficients(
            tmp_instance, 0, UNIT_LEN, &tmp_coefficients);
        assert(status == COPP_STATUS_OK);
        assert(tmp_coefficients != NULL);

        status = copp_set_last_error_message(
            COPP_STATUS_SOLVER_INFEASIBLE,
            "preserved across free calls");
        assert(status == COPP_STATUS_OK);

        struct CoppVecF64 empty_vf = {NULL, 0, 0};
        struct CoppVecUsize empty_vu = {NULL, 0, 0};
        struct CoppMatrixF64 empty_mat = {NULL, 0, 0, 0};
        struct CoppProfile3rd empty_prof;
        memset(&empty_prof, 0, sizeof(empty_prof));
        struct CoppSmoothingReport empty_rep;
        memset(&empty_rep, 0, sizeof(empty_rep));

        copp_vec_f64_free(empty_vf);
        copp_vec_usize_free(empty_vu);
        copp_matrix_f64_free(empty_mat);
        copp_profile_3rd_free(empty_prof);
        copp_smoothing_report_free(empty_rep);
        copp_path_free(NULL);
        copp_torque_coefficients_free(tmp_coefficients);
        copp_torque_coefficients_free(NULL);
        copp_path_instance_free(tmp_instance);
        copp_path_instance_free(NULL);
        copp_constraints_free(tmp_rows);
        copp_constraints_free(NULL);
        copp_limit_set_free(tmp_limits);
        copp_limit_set_free(NULL);
        copp_robot_free(tmp_robot);
        copp_robot_free(NULL);

        assert(copp_last_error_code() == COPP_STATUS_SOLVER_INFEASIBLE);
        assert(strcmp(copp_last_error_message(), "preserved across free calls") == 0);
    }

    /* C interpolation InvalidInput errors must retain their Rust detail message. */
    {
        const double s_vals[3] = {0.0, 0.5, 1.0};
        const double a_nan[3] = {1.0, (double)NAN, 1.0};
        double t_final = 0.0;
        struct CoppVecF64 t_s = {NULL, 0, 0};
        status = copp_s_to_t_2nd(
            (struct CoppSliceF64){s_vals, 3},
            (struct CoppSliceF64){a_nan, 3},
            0.0,
            &t_final,
            &t_s);
        assert(status == COPP_STATUS_INVALID_ARGUMENT);
        assert(copp_last_error_code() == COPP_STATUS_INVALID_ARGUMENT);
        assert(strstr(copp_last_error_message(), "NaN") != NULL);
        copp_vec_f64_free(t_s);

        const double a_ok[3] = {1.0, 1.0, 1.0};
        const double t_ok[3] = {0.0, 0.5, 1.0};
        struct CoppVecF64 s_t = {NULL, 0, 0};
        status = copp_t_to_s_uniform_2nd(
            (struct CoppSliceF64){s_vals, 3},
            (struct CoppSliceF64){a_ok, 3},
            (struct CoppSliceF64){t_ok, 3},
            0.0,
            0.0,
            true,
            &s_t);
        assert(status == COPP_STATUS_INVALID_ARGUMENT);
        assert(strcmp(copp_last_error_message(), "invalid argument") != 0);
        assert(strstr(copp_last_error_message(), "dt") != NULL);
        copp_vec_f64_free(s_t);
    }

    /* copp_robot_create must eagerly reject dim == 0. */
    {
        struct CoppRobot *zero_robot = NULL;
        status = copp_robot_create(0, NULL, NULL, &zero_robot);
        assert(status == COPP_STATUS_INVALID_ARGUMENT);
        assert(zero_robot == NULL);
        assert(strstr(copp_last_error_message(), "positive") != NULL);
    }

    /* Unbounded or even spline orders must return PathInvalidOrder without aborting. */
    {
        const size_t bad_orders[] = {0, 2, 4, 22, 23, 100001, 1000000001};
        const size_t n_bad = sizeof(bad_orders) / sizeof(bad_orders[0]);
        for (size_t k = 0; k < n_bad; ++k)
        {
            struct CoppPathOptions opts;
            status = copp_path_default_options(0.0, 1.0, &opts);
            assert(status == COPP_STATUS_OK);
            opts.order = bad_orders[k];
            struct CoppPath *p = NULL;
            status = copp_path_from_waypoints(
                COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(wp, 2, 2),
                opts,
                &p);
            assert(status == COPP_STATUS_PATH_INVALID_ORDER);
            assert(p == NULL);
            assert(strstr(copp_last_error_message(), "odd integer") != NULL);
        }
    }

    /* copp_force_positive_a_3rd must reject overlapping input/output buffers. */
    {
        double shared_buf[4] = {0.0, 0.5, 1.0, 1.5};
        double separate_b[3] = {0.0, 0.0, 0.0};
        double separate_s[3] = {0.0, 0.5, 1.0};
        bool succeeded = false;
        status = copp_force_positive_a_3rd(
            (struct CoppSliceF64){shared_buf, 3},
            (struct CoppSliceMutF64){shared_buf + 1, 3},
            (struct CoppSliceMutF64){separate_b, 3},
            0,
            0,
            1.0e-12,
            &succeeded);
        assert(status == COPP_STATUS_INVALID_ARGUMENT);
        assert(!succeeded);

        status = copp_force_positive_a_3rd(
            (struct CoppSliceF64){separate_s, 3},
            (struct CoppSliceMutF64){shared_buf, 3},
            (struct CoppSliceMutF64){shared_buf + 1, 3},
            0,
            0,
            1.0e-12,
            &succeeded);
        assert(status == COPP_STATUS_INVALID_ARGUMENT);
        assert(!succeeded);
    }

    /* Non-zero uint8_t flags (>1) must act as true without Rust bool UB. */
    {
        const double s_vals[3] = {0.0, 0.5, 1.0};
        const double a_ok[3] = {1.0, 1.0, 1.0};
        const double t_ok[3] = {0.0, 0.5, 1.0};
        struct CoppVecF64 s_t = {NULL, 0, 0};
        status = copp_t_to_s_uniform_2nd(
            (struct CoppSliceF64){s_vals, 3},
            (struct CoppSliceF64){a_ok, 3},
            (struct CoppSliceF64){t_ok, 3},
            0.0,
            0.5,
            2,
            &s_t);
        if (expect_ok(status, "copp_t_to_s_uniform_2nd non-zero u8 flag"))
        {
            return 1;
        }
        assert(s_t.len == 3);
        copp_vec_f64_free(s_t);

        struct CoppConstraints *rows = NULL;
        if (expect_ok(copp_constraints_create(3, &rows), "copp_constraints_create for clear"))
        {
            return 1;
        }
        if (expect_ok(copp_constraints_append_s(rows, (struct CoppSliceF64){s_vals, 3}),
                      "copp_constraints_append_s"))
        {
            copp_constraints_free(rows);
            return 1;
        }
        size_t idx_start = 99;
        size_t idx_end = 99;
        status = copp_constraints_pop_front_n(rows, 1);
        assert(status == COPP_STATUS_OK);
        status = copp_constraints_clear(rows, 2);
        assert(status == COPP_STATUS_OK);
        status = copp_constraints_idx_s_start(rows, &idx_start);
        assert(status == COPP_STATUS_OK);
        status = copp_constraints_idx_s_end(rows, &idx_end);
        assert(status == COPP_STATUS_OK);
        assert(idx_start == 1 && idx_end == 1);
        status = copp_constraints_clear(rows, 0);
        assert(status == COPP_STATUS_OK);
        status = copp_constraints_idx_s_start(rows, &idx_start);
        assert(status == COPP_STATUS_OK);
        assert(idx_start == 0);
        copp_constraints_free(rows);
    }

    /* Two outputs at one address are rejected, and the output keeps its value. */
    {
        size_t same = 7;
        struct CoppConstraints *rows = NULL;
        if (expect_ok(copp_constraints_create(2, &rows), "copp_constraints_create for outputs"))
        {
            return 1;
        }
        status = copp_constraints_constraint_rows(rows, &same, &same, &same);
        assert(status == COPP_STATUS_INVALID_ARGUMENT);
        assert(same == 7);
        copp_constraints_free(rows);
    }

    /* Torques that the dynamics callback does not write are rejected. */
    {
        const struct CoppTorqueLimits torque = {copp_signed_bound_symmetric(1.0)};
        struct CoppSpace joints = {0, 0, 0};
        struct CoppLimitSet *limits = NULL;
        struct CoppPathInstance *instance = NULL;
        struct CoppConstraints *rows = NULL;
        if (expect_ok(copp_robot_create(1, noop_unwritten_dynamics, NULL, &robot),
                      "copp_robot_create with dynamics") ||
            expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
            expect_ok(copp_limit_set_create(robot, &limits), "copp_limit_set_create") ||
            expect_ok(copp_limit_set_add_dynamic(limits, &torque), "copp_limit_set_add_dynamic") ||
            expect_ok(track_unit_line(robot, joints, &instance), "track_unit_line"))
        {
            return 1;
        }
        status = copp_path_instance_generate_constraints(instance, limits, &rows);
        assert(status == COPP_STATUS_ROBOT_DYNAMICS_ERROR);
        assert(rows == NULL);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        robot = NULL;
    }

    /* C path callback that leaves output untouched (NaN prefill) must be rejected. */
    {
        struct CoppPath *cb_path = NULL;
        status = copp_path_from_evaluator_2nd(
            1,
            0.0,
            1.0,
            noop_unwritten_path_2nd,
            NULL,
            &cb_path);
        if (expect_ok(status, "copp_path_from_evaluator_2nd"))
        {
            return 1;
        }
        const double q_s[2] = {0.0, 1.0};
        struct CoppMatrixF64 q = {0};
        struct CoppMatrixF64 dq = {0};
        struct CoppMatrixF64 ddq = {0};
        status = copp_path_evaluate_up_to_2nd(
            cb_path,
            (struct CoppSliceF64){q_s, 2},
            &q,
            &dq,
            &ddq);
        assert(status != COPP_STATUS_OK);
        assert(q.data == NULL && dq.data == NULL && ddq.data == NULL);
        copp_matrix_f64_free(q);
        copp_matrix_f64_free(dq);
        copp_matrix_f64_free(ddq);
        copp_path_free(cb_path);
    }

    return 0;
}
