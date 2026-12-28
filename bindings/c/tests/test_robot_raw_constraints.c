/**
 * @file test_robot_raw_constraints.c
 * @brief Smoke test for robot models, limit sets, path instances, and constraint rows.
 */

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "copp/copp.h"

/*
 * Most checks track the two-joint line q_i(s) = k_i * s. Its derivatives are
 * q_i' = k_i and q_i'' = q_i''' = 0, so the constraint rows of every limit
 * follow by hand. With a = (ds/dt)^2 and b = d^2s/dt^2:
 * - the velocity is dq_i/dt = k_i * ds/dt, so vmin_i <= dq_i/dt <= vmax_i
 *   gives a <= (vmax_i / k_i)^2 for k_i > 0 and a <= (vmin_i / k_i)^2 for
 *   k_i < 0, and the first-order bound of a station is the least of these;
 * - the acceleration is d^2q_i/dt^2 = q_i'' * a + q_i' * b = k_i * b, so
 *   amin_i <= d^2q_i/dt^2 <= amax_i gives the row 0 * a + k_i * b <= amax_i
 *   of each joint, followed by the negated lower row
 *   -0 * a - k_i * b <= -amin_i of each joint.
 */
enum
{
    DIM = 2,
    NUM_STATIONS = 5,
    MAX_STATIONS = 8
};

static const double slope[DIM] = {2.0, -0.5};
static const double stations[NUM_STATIONS] = {0.0, 0.25, 0.5, 0.75, 1.0};

static int expect_ok(enum CoppStatus status, const char *call)
{
    if (status != COPP_STATUS_OK)
    {
        fprintf(stderr,
                "%s failed: %s: %s\n",
                call,
                copp_status_message(status),
                copp_last_error_message());
        return 1;
    }
    return 0;
}

static double matrix_get(const struct CoppMatrixF64 *matrix, size_t row, size_t col)
{
    return matrix->data[row + col * matrix->rows];
}

/* Print the second-order rows `acc_a * a + acc_b * b <= acc_max` of one station. */
static void print_acc_rows(const struct CoppMatrixF64 *acc_a,
                           const struct CoppMatrixF64 *acc_b,
                           const struct CoppMatrixF64 *acc_max)
{
    for (size_t row = 0; row < acc_a->rows; ++row)
    {
        fprintf(stderr,
                "  row %zu: %.17g * a + %.17g * b <= %.17g\n",
                row,
                acc_a->data[row],
                acc_b->data[row],
                acc_max->data[row]);
    }
}

/* Write the line and its derivatives at the parameters `s`, one column per station. */
static void line_derivatives(const double *s,
                             size_t n,
                             double *q,
                             double *dq,
                             double *ddq,
                             double *dddq)
{
    for (size_t j = 0; j < n; ++j)
    {
        for (size_t i = 0; i < DIM; ++i)
        {
            q[i + j * DIM] = slope[i] * s[j];
            dq[i + j * DIM] = slope[i];
            ddq[i + j * DIM] = 0.0;
            dddq[i + j * DIM] = 0.0;
        }
    }
}

static enum CoppStatus line_evaluate_3rd(void *user_data,
                                         size_t dim,
                                         size_t n,
                                         const double *s,
                                         double *q,
                                         double *dq,
                                         double *ddq,
                                         double *dddq)
{
    (void)user_data;
    if (dim != DIM)
    {
        return COPP_STATUS_PATH_DIMENSION_MISMATCH;
    }
    line_derivatives(s, n, q, dq, ddq, dddq);
    return COPP_STATUS_OK;
}

/* The line as a path on [0, 2], with derivatives up to third order. */
static enum CoppStatus create_line_path(struct CoppPath **out_path)
{
    return copp_path_from_evaluator_3rd(DIM, 0.0, 2.0, NULL, line_evaluate_3rd, NULL, out_path);
}

/*
 * Track the line on the stations `s` from sampled derivatives, given in the
 * configuration space of the robot. With `with_dddq` zero, the third
 * derivative is passed as an empty `0 x 0` view.
 */
static enum CoppStatus track_line(const struct CoppRobot *robot,
                                  const double *s,
                                  size_t n,
                                  int with_dddq,
                                  struct CoppPathInstance **out_instance)
{
    const struct CoppMatrixViewF64 no_dddq = {NULL, 0, 0, COPP_MATRIX_LAYOUT_COLUMN_MAJOR, 0};
    double q[DIM * MAX_STATIONS];
    double dq[DIM * MAX_STATIONS];
    double ddq[DIM * MAX_STATIONS];
    double dddq[DIM * MAX_STATIONS];
    struct CoppSpace joints;

    assert(n <= MAX_STATIONS);
    const enum CoppStatus status = copp_robot_config(robot, &joints);
    if (status != COPP_STATUS_OK)
    {
        return status;
    }
    line_derivatives(s, n, q, dq, ddq, dddq);
    return copp_robot_track_derivatives(
        robot,
        joints,
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(q, DIM, n),
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(dq, DIM, n),
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(ddq, DIM, n),
        with_dddq ? COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(dddq, DIM, n) : no_dddq,
        (struct CoppSliceF64){s, n},
        out_instance);
}

/*
 * Create a limit set of `robot` with the limits `kinematic` on its joints. On
 * failure no set is left behind, and the last error message is kept.
 */
static enum CoppStatus create_limits(const struct CoppRobot *robot,
                                     const struct CoppKinematicLimits *kinematic,
                                     struct CoppLimitSet **out_limits)
{
    struct CoppSpace joints;
    enum CoppStatus status = copp_robot_config(robot, &joints);
    if (status == COPP_STATUS_OK)
    {
        status = copp_limit_set_create(robot, out_limits);
    }
    if (status == COPP_STATUS_OK)
    {
        status = copp_limit_set_add_kinematic(*out_limits, joints, kinematic);
        if (status != COPP_STATUS_OK)
        {
            copp_limit_set_free(*out_limits);
            *out_limits = NULL;
        }
    }
    return status;
}

/* Read the first-order bound and the second-order rows of one station. */
static enum CoppStatus read_station(const struct CoppConstraints *rows,
                                    size_t idx_s,
                                    double *out_amax,
                                    struct CoppMatrixF64 *out_acc_a,
                                    struct CoppMatrixF64 *out_acc_b,
                                    struct CoppMatrixF64 *out_acc_max)
{
    enum CoppStatus status = copp_constraints_get_amax(rows, idx_s, out_amax);
    if (status == COPP_STATUS_OK)
    {
        status = copp_constraints_acc_constraints_at(
            rows, idx_s, out_acc_a, out_acc_b, out_acc_max);
    }
    return status;
}

/*
 * Check the rows of the line on the `n` stations from `idx_s` against the
 * velocity and acceleration bounds `vmax`, `vmin`, `amax`, and `amin`, given
 * per station as `DIM x n` column-major arrays; see the top of this file for
 * the rows they give.
 */
static int check_line_rows(const struct CoppConstraints *rows,
                           size_t idx_s,
                           size_t n,
                           const double *vmax,
                           const double *vmin,
                           const double *amax,
                           const double *amin)
{
    for (size_t j = 0; j < n; ++j)
    {
        double expected_amax = INFINITY;
        for (size_t i = 0; i < DIM; ++i)
        {
            const double v = slope[i] > 0.0 ? vmax[i + j * DIM] : vmin[i + j * DIM];
            const double ratio = v / slope[i];
            if (ratio * ratio < expected_amax)
            {
                expected_amax = ratio * ratio;
            }
        }

        double got_amax = NAN;
        struct CoppMatrixF64 acc_a = {NULL, 0, 0, 0};
        struct CoppMatrixF64 acc_b = {NULL, 0, 0, 0};
        struct CoppMatrixF64 acc_max = {NULL, 0, 0, 0};
        const enum CoppStatus status =
            read_station(rows, idx_s + j, &got_amax, &acc_a, &acc_b, &acc_max);
        const size_t num_rows = acc_a.rows;
        int matches = status == COPP_STATUS_OK && got_amax == expected_amax &&
                      num_rows == 2 * DIM && acc_a.cols == 1 && acc_b.rows == num_rows &&
                      acc_max.rows == num_rows;
        for (size_t i = 0; matches && i < DIM; ++i)
        {
            const size_t lower = DIM + i;
            matches = acc_a.data[i] == 0.0 && acc_b.data[i] == slope[i] &&
                      acc_max.data[i] == amax[i + j * DIM] && acc_a.data[lower] == 0.0 &&
                      acc_b.data[lower] == -slope[i] &&
                      acc_max.data[lower] == -amin[i + j * DIM];
        }
        if (!matches)
        {
            fprintf(stderr,
                    "unexpected rows at station %zu (%s): a <= %.17g, expected %.17g; "
                    "%zu acceleration rows, expected %d\n",
                    idx_s + j,
                    copp_status_message(status),
                    got_amax,
                    expected_amax,
                    num_rows,
                    2 * DIM);
            print_acc_rows(&acc_a, &acc_b, &acc_max);
        }
        copp_matrix_f64_free(acc_max);
        copp_matrix_f64_free(acc_b);
        copp_matrix_f64_free(acc_a);
        if (!matches)
        {
            return 1;
        }
    }
    return 0;
}

/*
 * Check the jerk rows of the line on its first NUM_STATIONS stations for
 * -jmax <= d^3q_i/dt^3 <= jmax. With c = db/ds, the jerk is
 * d^3q_i/dt^3 = sqrt(a) * (q_i''' * a + 3 * q_i'' * b + q_i' * c), which is
 * sqrt(a) * k_i * c on the line. Each joint therefore has the row
 * sqrt(a) * (0 * a + 0 * b + k_i * c + 0) <= jmax, followed by the negated
 * lower row sqrt(a) * (-k_i * c) <= jmax of each joint.
 */
static int check_line_jerk_rows(const struct CoppConstraints *rows, double jmax)
{
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        struct CoppMatrixF64 jerk_a = {NULL, 0, 0, 0};
        struct CoppMatrixF64 jerk_b = {NULL, 0, 0, 0};
        struct CoppMatrixF64 jerk_c = {NULL, 0, 0, 0};
        struct CoppMatrixF64 jerk_d = {NULL, 0, 0, 0};
        struct CoppMatrixF64 jerk_max = {NULL, 0, 0, 0};
        const enum CoppStatus status = copp_constraints_jerk_constraints_at(
            rows, j, &jerk_a, &jerk_b, &jerk_c, &jerk_d, &jerk_max);
        const size_t num_rows = jerk_a.rows;
        int matches = status == COPP_STATUS_OK && num_rows == 2 * DIM && jerk_a.cols == 1 &&
                      jerk_b.rows == num_rows && jerk_c.rows == num_rows &&
                      jerk_d.rows == num_rows && jerk_max.rows == num_rows;
        for (size_t row = 0; matches && row < 2 * DIM; ++row)
        {
            const double k = row < DIM ? slope[row] : -slope[row - DIM];
            matches = jerk_a.data[row] == 0.0 && jerk_b.data[row] == 0.0 &&
                      jerk_c.data[row] == k && jerk_d.data[row] == 0.0 &&
                      jerk_max.data[row] == jmax;
        }
        if (!matches)
        {
            fprintf(stderr,
                    "unexpected jerk rows at station %zu (%s): %zu rows, expected %d\n",
                    j,
                    copp_status_message(status),
                    num_rows,
                    2 * DIM);
            for (size_t row = 0; row < num_rows; ++row)
            {
                fprintf(stderr,
                        "  row %zu: sqrt(a) * (%.17g * a + %.17g * b + %.17g * c + %.17g)"
                        " <= %.17g\n",
                        row,
                        jerk_a.data[row],
                        jerk_b.data[row],
                        jerk_c.data[row],
                        jerk_d.data[row],
                        jerk_max.data[row]);
            }
        }
        copp_matrix_f64_free(jerk_max);
        copp_matrix_f64_free(jerk_d);
        copp_matrix_f64_free(jerk_c);
        copp_matrix_f64_free(jerk_b);
        copp_matrix_f64_free(jerk_a);
        if (!matches)
        {
            return 1;
        }
    }
    return 0;
}

/*
 * Evaluate an instance of the line at the `n` parameters `at`, in the space
 * its path is given in, and check the result. `expect_dddq` tells whether the
 * third derivative is available; otherwise `dddq` must come back empty.
 */
static int check_line_eval(const struct CoppPathInstance *instance,
                           const double *at,
                           size_t n,
                           int expect_dddq)
{
    struct CoppMatrixF64 q = {NULL, 0, 0, 0};
    struct CoppMatrixF64 dq = {NULL, 0, 0, 0};
    struct CoppMatrixF64 ddq = {NULL, 0, 0, 0};
    struct CoppMatrixF64 dddq = {NULL, 0, 0, 0};
    struct CoppSpace source;
    enum CoppStatus status = copp_path_instance_source(instance, &source);
    if (status == COPP_STATUS_OK)
    {
        status = copp_path_instance_eval(
            instance, source, (struct CoppSliceF64){at, n}, &q, &dq, &ddq, &dddq);
    }
    int matches = status == COPP_STATUS_OK && q.rows == DIM && q.cols == n &&
                  dq.rows == DIM && dq.cols == n && ddq.rows == DIM && ddq.cols == n;
    if (expect_dddq)
    {
        matches = matches && dddq.rows == DIM && dddq.cols == n;
    }
    else
    {
        matches = matches && dddq.data == NULL && dddq.rows == 0 && dddq.cols == 0;
    }
    for (size_t j = 0; matches && j < n; ++j)
    {
        for (size_t i = 0; matches && i < DIM; ++i)
        {
            matches = fabs(matrix_get(&q, i, j) - slope[i] * at[j]) < 1e-12 &&
                      fabs(matrix_get(&dq, i, j) - slope[i]) < 1e-12 &&
                      fabs(matrix_get(&ddq, i, j)) < 1e-12 &&
                      (!expect_dddq || fabs(matrix_get(&dddq, i, j)) < 1e-12);
        }
    }
    copp_matrix_f64_free(dddq);
    copp_matrix_f64_free(ddq);
    copp_matrix_f64_free(dq);
    copp_matrix_f64_free(q);
    if (!matches)
    {
        fprintf(stderr,
                "unexpected evaluation of %zu parameters (%s): %s\n",
                n,
                copp_status_message(status),
                copp_last_error_message());
        return 1;
    }
    return 0;
}

/* Fill `DIM x n` bound arrays with the same values at every joint and station. */
static void fill_constant(size_t n,
                          double *vmax,
                          double *vmin,
                          double *amax,
                          double *amin,
                          double v_up,
                          double v_down,
                          double a_up,
                          double a_down)
{
    for (size_t k = 0; k < DIM * n; ++k)
    {
        vmax[k] = v_up;
        vmin[k] = v_down;
        amax[k] = a_up;
        amin[k] = a_down;
    }
}

/* Raw rows written by hand on a constraints handle, without a robot. */
static int run_raw_constraints_test(void)
{
    enum
    {
        NUM_POINTS = 21,
        NUM_ACC_ROWS = 2,
        NUM_JERK_ROWS = 1
    };

    double s[NUM_POINTS];
    double amax[NUM_POINTS];
    double acc_a[NUM_ACC_ROWS * NUM_POINTS];
    double acc_b[NUM_ACC_ROWS * NUM_POINTS];
    double acc_max[NUM_ACC_ROWS * NUM_POINTS];
    double jerk_a[NUM_JERK_ROWS * NUM_POINTS];
    double jerk_b[NUM_JERK_ROWS * NUM_POINTS];
    double jerk_c[NUM_JERK_ROWS * NUM_POINTS];
    double jerk_d[NUM_JERK_ROWS * NUM_POINTS];
    double jerk_max[NUM_JERK_ROWS * NUM_POINTS];

    /* a <= 4, |b| <= 2 as the rows b <= 2 and -b <= 2, and an inactive jerk row. */
    for (size_t j = 0; j < NUM_POINTS; ++j)
    {
        s[j] = (double)j / (double)(NUM_POINTS - 1);
        amax[j] = 4.0;

        acc_a[0 + j * NUM_ACC_ROWS] = 0.0;
        acc_a[1 + j * NUM_ACC_ROWS] = 0.0;
        acc_b[0 + j * NUM_ACC_ROWS] = 1.0;
        acc_b[1 + j * NUM_ACC_ROWS] = -1.0;
        acc_max[0 + j * NUM_ACC_ROWS] = 2.0;
        acc_max[1 + j * NUM_ACC_ROWS] = 2.0;

        jerk_a[0 + j * NUM_JERK_ROWS] = 0.0;
        jerk_b[0 + j * NUM_JERK_ROWS] = 0.0;
        jerk_c[0 + j * NUM_JERK_ROWS] = 0.0;
        jerk_d[0 + j * NUM_JERK_ROWS] = 0.0;
        jerk_max[0 + j * NUM_JERK_ROWS] = 100.0;
    }

    struct CoppConstraints *rows = NULL;
    struct CoppVecF64 a = {NULL, 0, 0};
    struct CoppVecF64 t_s = {NULL, 0, 0};
    struct CoppVecF64 s_export = {NULL, 0, 0};
    struct CoppVecF64 amax_export = {NULL, 0, 0};
    struct CoppMatrixF64 acc_a_export = {NULL, 0, 0, 0};
    struct CoppMatrixF64 acc_b_export = {NULL, 0, 0, 0};
    struct CoppMatrixF64 acc_max_export = {NULL, 0, 0, 0};
    struct CoppMatrixF64 jerk_a_export = {NULL, 0, 0, 0};
    struct CoppMatrixF64 jerk_b_export = {NULL, 0, 0, 0};
    struct CoppMatrixF64 jerk_c_export = {NULL, 0, 0, 0};
    struct CoppMatrixF64 jerk_d_export = {NULL, 0, 0, 0};
    struct CoppMatrixF64 jerk_max_export = {NULL, 0, 0, 0};
    struct Topp2RaOptions options;
    size_t len = 0;
    size_t idx_s_start = 1;
    size_t idx_s_end = 0;
    size_t amax_rows = 0;
    size_t acc_rows = 0;
    size_t jerk_rows = 0;
    bool is_empty = true;
    double s0 = NAN;
    double amax0 = NAN;
    double t_final = 0.0;
    double exceed_1order = NAN;
    double exceed_2order = NAN;
    enum CoppStatus status;
    int rc = 1;

    const struct CoppSliceF64 s_slice = {s, NUM_POINTS};
    if (expect_ok(copp_constraints_create(NUM_POINTS, &rows), "copp_constraints_create") ||
        expect_ok(copp_constraints_append_s(rows, s_slice), "copp_constraints_append_s") ||
        expect_ok(copp_constraints_len(rows, &len), "copp_constraints_len") ||
        expect_ok(copp_constraints_is_empty(rows, &is_empty), "copp_constraints_is_empty") ||
        expect_ok(copp_constraints_idx_s_start(rows, &idx_s_start),
                  "copp_constraints_idx_s_start") ||
        expect_ok(copp_constraints_idx_s_end(rows, &idx_s_end), "copp_constraints_idx_s_end") ||
        expect_ok(copp_constraints_get_s(rows, 0, &s0), "copp_constraints_get_s") ||
        expect_ok(copp_constraints_s_vec(rows, 0, NUM_POINTS, &s_export), "copp_constraints_s_vec"))
    {
        goto cleanup;
    }
    if (len != NUM_POINTS || is_empty || idx_s_start != 0 || idx_s_end != NUM_POINTS ||
        s0 != 0.0 || s_export.len != NUM_POINTS)
    {
        fprintf(stderr, "unexpected constraint metadata after append_s\n");
        goto cleanup;
    }

    const struct CoppMatrixViewF64 amax_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(amax, 1, NUM_POINTS);
    if (expect_ok(copp_constraints_add_raw_1st(rows, 0, amax_view),
                  "copp_constraints_add_raw_1st") ||
        expect_ok(copp_constraints_get_amax(rows, 0, &amax0), "copp_constraints_get_amax") ||
        expect_ok(copp_constraints_amax_vec(rows, 0, NUM_POINTS, &amax_export),
                  "copp_constraints_amax_vec"))
    {
        goto cleanup;
    }
    if (amax0 != 4.0 || amax_export.len != NUM_POINTS)
    {
        fprintf(stderr, "unexpected amax export\n");
        goto cleanup;
    }

    const struct CoppMatrixViewF64 acc_a_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_a, NUM_ACC_ROWS, NUM_POINTS);
    const struct CoppMatrixViewF64 acc_b_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_b, NUM_ACC_ROWS, NUM_POINTS);
    const struct CoppMatrixViewF64 acc_max_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(acc_max, NUM_ACC_ROWS, NUM_POINTS);
    if (expect_ok(copp_constraints_add_raw_2nd(rows, 0, acc_a_view, acc_b_view, acc_max_view),
                  "copp_constraints_add_raw_2nd") ||
        expect_ok(copp_constraints_constraint_rows(rows, &amax_rows, &acc_rows, &jerk_rows),
                  "copp_constraints_constraint_rows"))
    {
        goto cleanup;
    }
    if (amax_rows != 1 || acc_rows < NUM_ACC_ROWS)
    {
        fprintf(stderr, "unexpected constraint row capacities\n");
        goto cleanup;
    }
    if (expect_ok(copp_constraints_acc_constraints_at(
                      rows, 0, &acc_a_export, &acc_b_export, &acc_max_export),
                  "copp_constraints_acc_constraints_at"))
    {
        goto cleanup;
    }
    if (acc_a_export.rows != NUM_ACC_ROWS || acc_a_export.cols != 1 ||
        acc_b_export.rows != NUM_ACC_ROWS || acc_max_export.rows != NUM_ACC_ROWS)
    {
        fprintf(stderr, "unexpected exported acceleration constraint shape\n");
        goto cleanup;
    }

    const struct CoppMatrixViewF64 jerk_a_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(jerk_a, NUM_JERK_ROWS, NUM_POINTS);
    const struct CoppMatrixViewF64 jerk_b_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(jerk_b, NUM_JERK_ROWS, NUM_POINTS);
    const struct CoppMatrixViewF64 jerk_c_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(jerk_c, NUM_JERK_ROWS, NUM_POINTS);
    const struct CoppMatrixViewF64 jerk_d_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(jerk_d, NUM_JERK_ROWS, NUM_POINTS);
    const struct CoppMatrixViewF64 jerk_max_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(jerk_max, NUM_JERK_ROWS, NUM_POINTS);
    if (expect_ok(copp_constraints_add_raw_3rd(
                      rows, 0, jerk_a_view, jerk_b_view, jerk_c_view, jerk_d_view, jerk_max_view),
                  "copp_constraints_add_raw_3rd") ||
        expect_ok(copp_constraints_jerk_constraints_at(rows,
                                                       0,
                                                       &jerk_a_export,
                                                       &jerk_b_export,
                                                       &jerk_c_export,
                                                       &jerk_d_export,
                                                       &jerk_max_export),
                  "copp_constraints_jerk_constraints_at"))
    {
        goto cleanup;
    }
    if (jerk_a_export.rows != NUM_JERK_ROWS || jerk_a_export.cols != 1 ||
        jerk_b_export.rows != NUM_JERK_ROWS || jerk_c_export.rows != NUM_JERK_ROWS ||
        jerk_d_export.rows != NUM_JERK_ROWS || jerk_max_export.rows != NUM_JERK_ROWS)
    {
        fprintf(stderr, "unexpected exported jerk constraint shape\n");
        goto cleanup;
    }

    /* A problem on raw rows reads the rows alone: `instance` stays null. */
    const struct Topp2Problem problem = {NULL, rows, 0, NUM_POINTS - 1, 0.0, 0.0};
    if (expect_ok(topp2_ra_default_options(&options), "topp2_ra_default_options") ||
        expect_ok(topp2_ra(problem, options, &a), "topp2_ra"))
    {
        goto cleanup;
    }
    if (a.data == NULL || a.len != NUM_POINTS)
    {
        fprintf(stderr, "unexpected raw-constraint TOPP2-RA profile shape\n");
        goto cleanup;
    }

    const struct CoppSliceF64 a_slice = {a.data, a.len};
    if (expect_ok(copp_s_to_t_2nd(s_slice, a_slice, 0.0, &t_final, &t_s), "copp_s_to_t_2nd"))
    {
        goto cleanup;
    }
    if (!isfinite(t_final) || t_final <= 0.0 || t_final >= DBL_MAX || t_s.len != NUM_POINTS)
    {
        fprintf(stderr, "invalid raw-constraint TOPP2 time profile\n");
        goto cleanup;
    }

    if (expect_ok(copp_constraints_exceed_topp2(rows, 0, a_slice, &exceed_1order, &exceed_2order),
                  "copp_constraints_exceed_topp2"))
    {
        goto cleanup;
    }
    if (!(exceed_1order <= 1e-6) || !(exceed_2order <= 1e-6))
    {
        fprintf(stderr,
                "TOPP2-RA profile exceeds raw constraints: %.17g, %.17g\n",
                exceed_1order,
                exceed_2order);
        goto cleanup;
    }

    /* Tripling `a` exceeds amax = 4 and triples the reconstructed `b`. */
    double a_infeasible[NUM_POINTS];
    for (size_t j = 0; j < NUM_POINTS; ++j)
    {
        a_infeasible[j] = 3.0 * a.data[j];
    }
    if (expect_ok(copp_constraints_exceed_topp2(rows,
                                                0,
                                                (struct CoppSliceF64){a_infeasible, NUM_POINTS},
                                                &exceed_1order,
                                                &exceed_2order),
                  "copp_constraints_exceed_topp2 infeasible"))
    {
        goto cleanup;
    }
    assert(exceed_1order > 0.0);
    assert(exceed_2order > 0.0);

    /* Unavailable station ranges report NaN with an OK status. */
    if (expect_ok(copp_constraints_exceed_topp2(
                      rows, NUM_POINTS, a_slice, &exceed_1order, &exceed_2order),
                  "copp_constraints_exceed_topp2 unavailable range"))
    {
        goto cleanup;
    }
    assert(isnan(exceed_1order) && isnan(exceed_2order));
    status = copp_constraints_exceed_topp2(rows, 0, a_slice, NULL, &exceed_2order);
    assert(status == COPP_STATUS_NULL_POINTER);

    printf("Raw constraint C smoke test passed: t_final=%.17g, a.len=%zu\n", t_final, a.len);

    /* Pop stations from both ends; the kept stations keep their global indices. */
    if (expect_ok(copp_constraints_pop_back_n(rows, 1), "copp_constraints_pop_back_n") ||
        expect_ok(copp_constraints_len(rows, &len), "copp_constraints_len"))
    {
        goto cleanup;
    }
    assert(len == NUM_POINTS - 1);
    if (expect_ok(copp_constraints_pop_front_n(rows, 1), "copp_constraints_pop_front_n") ||
        expect_ok(copp_constraints_pop_front_until(rows, 3), "copp_constraints_pop_front_until") ||
        expect_ok(copp_constraints_pop_back_until(rows, NUM_POINTS - 3),
                  "copp_constraints_pop_back_until") ||
        expect_ok(copp_constraints_idx_s_start(rows, &idx_s_start),
                  "copp_constraints_idx_s_start") ||
        expect_ok(copp_constraints_idx_s_end(rows, &idx_s_end), "copp_constraints_idx_s_end") ||
        expect_ok(copp_constraints_len(rows, &len), "copp_constraints_len") ||
        expect_ok(copp_constraints_get_s(rows, 3, &s0), "copp_constraints_get_s"))
    {
        goto cleanup;
    }
    assert(idx_s_start == 3 && idx_s_end == NUM_POINTS - 3 && len == NUM_POINTS - 6);
    assert(s0 == s[3]);
    if (expect_ok(copp_constraints_clear(rows, 1), "copp_constraints_clear") ||
        expect_ok(copp_constraints_is_empty(rows, &is_empty), "copp_constraints_is_empty"))
    {
        goto cleanup;
    }
    assert(is_empty);
    rc = 0;

cleanup:
    copp_matrix_f64_free(jerk_max_export);
    copp_matrix_f64_free(jerk_d_export);
    copp_matrix_f64_free(jerk_c_export);
    copp_matrix_f64_free(jerk_b_export);
    copp_matrix_f64_free(jerk_a_export);
    copp_matrix_f64_free(acc_max_export);
    copp_matrix_f64_free(acc_b_export);
    copp_matrix_f64_free(acc_a_export);
    copp_vec_f64_free(amax_export);
    copp_vec_f64_free(s_export);
    copp_vec_f64_free(t_s);
    copp_vec_f64_free(a);
    copp_constraints_free(rows);
    return rc;
}

/*
 * Put `kinematic` in a limit set, track the line on the stations, turn the
 * limits into rows, and check the rows. A positive `jmax` also checks the jerk
 * rows of -jmax <= d^3q_i/dt^3 <= jmax.
 */
static int check_bound_kind(const char *name,
                            const struct CoppKinematicLimits *kinematic,
                            const double *vmax,
                            const double *vmin,
                            const double *amax,
                            const double *amin,
                            double jmax)
{
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *rows = NULL;
    int rc = 1;

    if (expect_ok(copp_robot_create(DIM, NULL, NULL, &robot), "copp_robot_create") ||
        expect_ok(create_limits(robot, kinematic, &limits), "copp_limit_set_add_kinematic") ||
        expect_ok(track_line(robot, stations, NUM_STATIONS, 1, &instance),
                  "copp_robot_track_derivatives") ||
        expect_ok(copp_path_instance_generate_constraints(instance, limits, &rows),
                  "copp_path_instance_generate_constraints") ||
        check_line_rows(rows, 0, NUM_STATIONS, vmax, vmin, amax, amin) ||
        (jmax > 0.0 && check_line_jerk_rows(rows, jmax)))
    {
        fprintf(stderr, "%s bound kind failed\n", name);
        goto cleanup;
    }
    rc = 0;

cleanup:
    copp_constraints_free(rows);
    copp_path_instance_free(instance);
    copp_limit_set_free(limits);
    copp_robot_free(robot);
    return rc;
}

/* A function bound: entry i is scale * (1 + s + i) at the parameter s. */
struct BoundFnData
{
    double scale;
    size_t calls;
};

static enum CoppStatus scaled_bound(void *user_data, double s, double *out, size_t len)
{
    struct BoundFnData *data = (struct BoundFnData *)user_data;
    data->calls += 1;
    for (size_t i = 0; i < len; ++i)
    {
        out[i] = data->scale * (1.0 + s + (double)i);
    }
    return COPP_STATUS_OK;
}

/* Each kind of bound gives the rows computed by hand. */
static int run_bound_kind_tests(void)
{
    double vmax[DIM * NUM_STATIONS];
    double vmin[DIM * NUM_STATIONS];
    double amax[DIM * NUM_STATIONS];
    double amin[DIM * NUM_STATIONS];
    struct CoppKinematicLimits kinematic = {0};

    /* Constant: |dq_i/dt| <= 2, -1.5 <= d^2q_i/dt^2 <= 3, and |d^3q_i/dt^3| <= 8. */
    kinematic.component_velocity = copp_signed_bound_symmetric(2.0);
    kinematic.component_acceleration =
        copp_signed_bound(copp_bound_constant(3.0), copp_bound_constant(-1.5));
    kinematic.component_jerk = copp_signed_bound_symmetric(8.0);
    fill_constant(NUM_STATIONS, vmax, vmin, amax, amin, 2.0, -2.0, 3.0, -1.5);
    if (check_bound_kind("constant", &kinematic, vmax, vmin, amax, amin, 8.0))
    {
        return 1;
    }

    /* Per component: vmin_i <= dq_i/dt <= vmax_i and amin_i <= d^2q_i/dt^2 <= amax_i. */
    const double vmax_i[DIM] = {3.0, 4.0};
    const double vmin_i[DIM] = {-4.0, -0.5};
    const double amax_i[DIM] = {1.0, 2.0};
    const double amin_i[DIM] = {-3.0, -0.25};
    kinematic.component_velocity = copp_signed_bound(copp_bound_per_component(vmax_i, DIM),
                                                     copp_bound_per_component(vmin_i, DIM));
    kinematic.component_acceleration = copp_signed_bound(copp_bound_per_component(amax_i, DIM),
                                                         copp_bound_per_component(amin_i, DIM));
    kinematic.component_jerk = copp_signed_bound(copp_bound_none(), copp_bound_none());
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        for (size_t i = 0; i < DIM; ++i)
        {
            vmax[i + j * DIM] = vmax_i[i];
            vmin[i + j * DIM] = vmin_i[i];
            amax[i + j * DIM] = amax_i[i];
            amin[i + j * DIM] = amin_i[i];
        }
    }
    if (check_bound_kind("per-component", &kinematic, vmax, vmin, amax, amin, 0.0))
    {
        return 1;
    }

    /*
     * Per station: column j of a `DIM x NUM_STATIONS` matrix holds the values
     * of station j. With c = i + j, the matrices below give vmax_i = 1 + c,
     * vmin_i = -(0.5 + c), amax_i = 2 + c, and amin_i = -(3 + c) at station j.
     * The arrays that hold them are also the expected values.
     */
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        for (size_t i = 0; i < DIM; ++i)
        {
            const double c = (double)(i + j);
            vmax[i + j * DIM] = 1.0 + c;
            vmin[i + j * DIM] = -(0.5 + c);
            amax[i + j * DIM] = 2.0 + c;
            amin[i + j * DIM] = -(3.0 + c);
        }
    }
    kinematic.component_velocity = copp_signed_bound(
        copp_bound_per_station(COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(vmax, DIM, NUM_STATIONS)),
        copp_bound_per_station(COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(vmin, DIM, NUM_STATIONS)));
    kinematic.component_acceleration = copp_signed_bound(
        copp_bound_per_station(COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(amax, DIM, NUM_STATIONS)),
        copp_bound_per_station(COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(amin, DIM, NUM_STATIONS)));
    if (check_bound_kind("per-station", &kinematic, vmax, vmin, amax, amin, 0.0))
    {
        return 1;
    }

    /*
     * Piecewise in s with the breaks 0, 0.5, 1: the first value holds on
     * [0, 0.5] and the second on [0.5, 1]. Both hold at the interior break
     * s = 0.5, so the stricter one applies there: the smaller upper value and
     * the larger lower value. The values at the stations s = 0, 0.25, 0.5,
     * 0.75, 1 are written out by hand.
     */
    const double breaks[3] = {0.0, 0.5, 1.0};
    const double v_up[2] = {3.0, 1.0};
    const double v_down[2] = {-3.0, -1.0};
    const double a_up[2] = {4.0, 2.0};
    const double a_down[2] = {-2.0, -4.0};
    const double v_up_at[NUM_STATIONS] = {3.0, 3.0, 1.0, 1.0, 1.0};
    const double v_down_at[NUM_STATIONS] = {-3.0, -3.0, -1.0, -1.0, -1.0};
    const double a_up_at[NUM_STATIONS] = {4.0, 4.0, 2.0, 2.0, 2.0};
    const double a_down_at[NUM_STATIONS] = {-2.0, -2.0, -2.0, -4.0, -4.0};
    kinematic.component_velocity = copp_signed_bound(copp_bound_piecewise(breaks, 3, v_up, 2),
                                                     copp_bound_piecewise(breaks, 3, v_down, 2));
    kinematic.component_acceleration =
        copp_signed_bound(copp_bound_piecewise(breaks, 3, a_up, 2),
                          copp_bound_piecewise(breaks, 3, a_down, 2));
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        for (size_t i = 0; i < DIM; ++i)
        {
            vmax[i + j * DIM] = v_up_at[j];
            vmin[i + j * DIM] = v_down_at[j];
            amax[i + j * DIM] = a_up_at[j];
            amin[i + j * DIM] = a_down_at[j];
        }
    }
    if (check_bound_kind("piecewise", &kinematic, vmax, vmin, amax, amin, 0.0))
    {
        return 1;
    }

    /*
     * Function: the callbacks give vmax_i = 1 + s + i, vmin_i = -vmax_i,
     * amax_i = 2 * (1 + s + i), and amin_i = -amax_i at each station.
     */
    struct BoundFnData v_up_fn = {1.0, 0};
    struct BoundFnData v_down_fn = {-1.0, 0};
    struct BoundFnData a_up_fn = {2.0, 0};
    struct BoundFnData a_down_fn = {-2.0, 0};
    kinematic.component_velocity = copp_signed_bound(copp_bound_function(scaled_bound, &v_up_fn),
                                                     copp_bound_function(scaled_bound, &v_down_fn));
    kinematic.component_acceleration =
        copp_signed_bound(copp_bound_function(scaled_bound, &a_up_fn),
                          copp_bound_function(scaled_bound, &a_down_fn));
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        for (size_t i = 0; i < DIM; ++i)
        {
            vmax[i + j * DIM] = 1.0 + stations[j] + (double)i;
            vmin[i + j * DIM] = -vmax[i + j * DIM];
            amax[i + j * DIM] = 2.0 * (1.0 + stations[j] + (double)i);
            amin[i + j * DIM] = -amax[i + j * DIM];
        }
    }
    if (check_bound_kind("function", &kinematic, vmax, vmin, amax, amin, 0.0))
    {
        return 1;
    }
    /* Turning the limits into rows calls each callback once per station. */
    assert(v_up_fn.calls == NUM_STATIONS && v_down_fn.calls == NUM_STATIONS);
    assert(a_up_fn.calls == NUM_STATIONS && a_down_fn.calls == NUM_STATIONS);
    return 0;
}

/* A limit set knows no path: it serves every path of its robot. A clone of it is independent. */
static int run_limit_set_test(void)
{
    const double coarse[3] = {0.0, 0.5, 1.0};
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppLimitSet *stricter = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppPathInstance *coarse_instance = NULL;
    struct CoppConstraints *rows = NULL;
    struct CoppConstraints *coarse_rows = NULL;
    struct CoppConstraints *stricter_rows = NULL;
    struct CoppKinematicLimits kinematic = {0};
    struct CoppSpace joints;
    size_t dim = 0;
    size_t coarse_len = 0;
    bool is_empty = false;
    double amax0 = NAN;
    double coarse_amax = NAN;
    double stricter_amax = NAN;
    int rc = 1;

    if (expect_ok(copp_robot_create(DIM, NULL, NULL, &robot), "copp_robot_create") ||
        expect_ok(copp_robot_dim(robot, &dim), "copp_robot_dim") ||
        expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
        expect_ok(copp_limit_set_create(robot, &limits), "copp_limit_set_create") ||
        expect_ok(copp_limit_set_is_empty(limits, &is_empty), "copp_limit_set_is_empty"))
    {
        goto cleanup;
    }
    assert(dim == DIM && joints.components == DIM);
    assert(is_empty);

    /* |dq_i/dt| <= 2 gives a <= (2 / 2)^2 = 1 for joint 0 and a <= (2 / 0.5)^2 = 16 for joint 1. */
    kinematic.component_velocity = copp_signed_bound_symmetric(2.0);
    if (expect_ok(copp_limit_set_add_kinematic(limits, joints, &kinematic),
                  "copp_limit_set_add_kinematic") ||
        expect_ok(copp_limit_set_is_empty(limits, &is_empty), "copp_limit_set_is_empty"))
    {
        goto cleanup;
    }
    assert(!is_empty);

    /* Only the clone also keeps |dq_i/dt| <= 1, which gives a <= (1 / 2)^2 = 0.25 for joint 0. */
    kinematic.component_velocity = copp_signed_bound_symmetric(1.0);
    if (expect_ok(copp_limit_set_clone(limits, &stricter), "copp_limit_set_clone") ||
        expect_ok(copp_limit_set_add_kinematic(stricter, joints, &kinematic),
                  "copp_limit_set_add_kinematic on the clone"))
    {
        goto cleanup;
    }

    /* Once the paths are tracked, the sets and the path instances need no robot handle. */
    if (expect_ok(track_line(robot, stations, NUM_STATIONS, 1, &instance),
                  "copp_robot_track_derivatives") ||
        expect_ok(track_line(robot, coarse, 3, 1, &coarse_instance),
                  "copp_robot_track_derivatives on the coarse stations"))
    {
        goto cleanup;
    }
    copp_robot_free(robot);
    robot = NULL;
    if (expect_ok(copp_path_instance_generate_constraints(instance, limits, &rows),
                  "copp_path_instance_generate_constraints") ||
        expect_ok(copp_path_instance_generate_constraints(coarse_instance, limits, &coarse_rows),
                  "copp_path_instance_generate_constraints on the coarse stations") ||
        expect_ok(copp_path_instance_generate_constraints(instance, stricter, &stricter_rows),
                  "copp_path_instance_generate_constraints with the clone") ||
        expect_ok(copp_constraints_len(coarse_rows, &coarse_len), "copp_constraints_len") ||
        expect_ok(copp_constraints_get_amax(rows, 0, &amax0), "copp_constraints_get_amax") ||
        expect_ok(copp_constraints_get_amax(coarse_rows, 2, &coarse_amax),
                  "copp_constraints_get_amax on the coarse stations") ||
        expect_ok(copp_constraints_get_amax(stricter_rows, 0, &stricter_amax),
                  "copp_constraints_get_amax with the clone"))
    {
        goto cleanup;
    }
    assert(coarse_len == 3);
    assert(amax0 == 1.0 && coarse_amax == 1.0 && stricter_amax == 0.25);

    /* The rows refer to neither the path instances nor the limit sets. */
    copp_path_instance_free(coarse_instance);
    coarse_instance = NULL;
    copp_path_instance_free(instance);
    instance = NULL;
    copp_limit_set_free(stricter);
    stricter = NULL;
    copp_limit_set_free(limits);
    limits = NULL;
    amax0 = NAN;
    if (expect_ok(copp_constraints_get_amax(rows, NUM_STATIONS - 1, &amax0),
                  "copp_constraints_get_amax after the releases"))
    {
        goto cleanup;
    }
    assert(amax0 == 1.0);
    rc = 0;

cleanup:
    copp_constraints_free(stricter_rows);
    copp_constraints_free(coarse_rows);
    copp_constraints_free(rows);
    copp_path_instance_free(coarse_instance);
    copp_path_instance_free(instance);
    copp_limit_set_free(stricter);
    copp_limit_set_free(limits);
    copp_robot_free(robot);
    return rc;
}

/* A space handle and a limit set are valid only with the robot they come from. */
static int run_other_robot_test(void)
{
    struct CoppRobot *robot = NULL;
    struct CoppRobot *other = NULL;
    struct CoppPath *path = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppPathInstance *other_instance = NULL;
    struct CoppConstraints *rows = NULL;
    struct CoppKinematicLimits kinematic = {0};
    struct CoppSpace joints;
    struct CoppSpace other_joints;
    bool is_empty = false;
    enum CoppStatus status;
    int rc = 1;

    /* Both robots have two joints, and the limit is |dq_i/dt| <= 2. */
    kinematic.component_velocity = copp_signed_bound_symmetric(2.0);
    if (expect_ok(copp_robot_create(DIM, NULL, NULL, &robot), "copp_robot_create") ||
        expect_ok(copp_robot_create(DIM, NULL, NULL, &other), "copp_robot_create other") ||
        expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
        expect_ok(copp_robot_config(other, &other_joints), "copp_robot_config other") ||
        expect_ok(copp_limit_set_create(robot, &limits), "copp_limit_set_create") ||
        expect_ok(create_line_path(&path), "copp_path_from_evaluator_3rd") ||
        expect_ok(track_line(other, stations, NUM_STATIONS, 1, &other_instance),
                  "copp_robot_track_derivatives other"))
    {
        goto cleanup;
    }

    /* The space of the other robot is no space of this one: no limit and no path in it. */
    status = copp_limit_set_add_kinematic(limits, other_joints, &kinematic);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    if (expect_ok(copp_limit_set_is_empty(limits, &is_empty), "copp_limit_set_is_empty"))
    {
        goto cleanup;
    }
    assert(is_empty);
    status = copp_robot_track_path(
        robot, other_joints, path, (struct CoppSliceF64){stations, NUM_STATIONS}, &instance);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    assert(instance == NULL);

    /* The limits of this robot give no rows on a path of the other one. */
    if (expect_ok(copp_limit_set_add_kinematic(limits, joints, &kinematic),
                  "copp_limit_set_add_kinematic"))
    {
        goto cleanup;
    }
    status = copp_path_instance_generate_constraints(other_instance, limits, &rows);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    assert(rows == NULL);
    rc = 0;

cleanup:
    copp_constraints_free(rows);
    copp_path_instance_free(other_instance);
    copp_path_instance_free(instance);
    copp_limit_set_free(limits);
    copp_path_free(path);
    copp_robot_free(other);
    copp_robot_free(robot);
    return rc;
}

/*
 * A path instance shares its robot and its path, so both handles may be
 * released first. A problem reads the instance with its rows, or the rows
 * alone.
 */
static int run_instance_lifetime_test(void)
{
    const double at[2] = {0.5, 1.5};
    double vmax[DIM * NUM_STATIONS];
    double vmin[DIM * NUM_STATIONS];
    double amax[DIM * NUM_STATIONS];
    double amin[DIM * NUM_STATIONS];
    struct CoppRobot *robot = NULL;
    struct CoppPath *path = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *rows = NULL;
    struct CoppVecF64 s_export = {NULL, 0, 0};
    struct CoppVecF64 a = {NULL, 0, 0};
    struct CoppVecF64 a_rows = {NULL, 0, 0};
    struct CoppKinematicLimits kinematic = {0};
    struct CoppSpace joints;
    struct CoppSpace source = {0, 0, 0};
    struct Topp2RaOptions options;
    size_t len = 0;
    size_t dim = 0;
    size_t idx_s_start = 1;
    double exceed_1order = NAN;
    double exceed_2order = NAN;
    int rc = 1;

    /* |dq_i/dt| <= 2 and |d^2q_i/dt^2| <= 4. */
    kinematic.component_velocity = copp_signed_bound_symmetric(2.0);
    kinematic.component_acceleration = copp_signed_bound_symmetric(4.0);
    fill_constant(NUM_STATIONS, vmax, vmin, amax, amin, 2.0, -2.0, 4.0, -4.0);
    if (expect_ok(copp_robot_create(DIM, NULL, NULL, &robot), "copp_robot_create") ||
        expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
        expect_ok(create_limits(robot, &kinematic, &limits), "copp_limit_set_add_kinematic") ||
        expect_ok(create_line_path(&path), "copp_path_from_evaluator_3rd") ||
        expect_ok(copp_robot_track_path(robot,
                                        joints,
                                        path,
                                        (struct CoppSliceF64){stations, NUM_STATIONS},
                                        &instance),
                  "copp_robot_track_path"))
    {
        goto cleanup;
    }
    copp_path_free(path);
    path = NULL;
    copp_robot_free(robot);
    robot = NULL;

    /* The instance reports the size of its robot, the space of its path, and its stations. */
    if (expect_ok(copp_path_instance_len(instance, &len), "copp_path_instance_len") ||
        expect_ok(copp_path_instance_dim(instance, &dim), "copp_path_instance_dim") ||
        expect_ok(copp_path_instance_idx_s_start(instance, &idx_s_start),
                  "copp_path_instance_idx_s_start") ||
        expect_ok(copp_path_instance_source(instance, &source), "copp_path_instance_source") ||
        expect_ok(copp_path_instance_s(instance, &s_export), "copp_path_instance_s"))
    {
        goto cleanup;
    }
    assert(len == NUM_STATIONS && dim == DIM && idx_s_start == 0);
    assert(source.robot == joints.robot && source.index == joints.index &&
           source.components == joints.components);
    assert(s_export.len == NUM_STATIONS);
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        assert(s_export.data[j] == stations[j]);
    }

    /*
     * The limits become rows, and the shared path still evaluates anywhere in
     * its range [0, 2], also past the last station, with its third derivative.
     */
    if (expect_ok(copp_path_instance_generate_constraints(instance, limits, &rows),
                  "copp_path_instance_generate_constraints") ||
        check_line_rows(rows, 0, NUM_STATIONS, vmax, vmin, amax, amin) ||
        check_line_eval(instance, at, 2, 1))
    {
        goto cleanup;
    }

    const struct Topp2Problem problem = {instance, rows, 0, NUM_STATIONS - 1, 0.0, 0.0};
    if (expect_ok(topp2_ra_default_options(&options), "topp2_ra_default_options") ||
        expect_ok(topp2_ra(problem, options, &a), "topp2_ra") ||
        expect_ok(copp_constraints_exceed_topp2(rows,
                                                0,
                                                (struct CoppSliceF64){a.data, a.len},
                                                &exceed_1order,
                                                &exceed_2order),
                  "copp_constraints_exceed_topp2"))
    {
        goto cleanup;
    }
    assert(a.len == NUM_STATIONS);
    assert(exceed_1order <= 1e-9 && exceed_2order <= 1e-9);

    /* The rows refer to no other handle, and alone they give the same profile. */
    copp_path_instance_free(instance);
    instance = NULL;
    copp_limit_set_free(limits);
    limits = NULL;
    const struct Topp2Problem on_rows = {NULL, rows, 0, NUM_STATIONS - 1, 0.0, 0.0};
    if (expect_ok(topp2_ra(on_rows, options, &a_rows), "topp2_ra on the rows alone"))
    {
        goto cleanup;
    }
    assert(a_rows.len == a.len);
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        assert(a_rows.data[j] == a.data[j]);
    }
    rc = 0;

cleanup:
    copp_vec_f64_free(a_rows);
    copp_vec_f64_free(a);
    copp_vec_f64_free(s_export);
    copp_constraints_free(rows);
    copp_path_instance_free(instance);
    copp_limit_set_free(limits);
    copp_robot_free(robot);
    copp_path_free(path);
    return rc;
}

/* The station ids and the regularity tolerance of a path instance are set in place. */
static int run_instance_setters_test(void)
{
    struct CoppRobot *robot = NULL;
    struct CoppPathInstance *instance = NULL;
    size_t idx_s_start = 0;
    double default_tol = NAN;
    double tol = NAN;
    enum CoppStatus status;
    int rc = 1;

    if (expect_ok(copp_robot_create(DIM, NULL, NULL, &robot), "copp_robot_create") ||
        expect_ok(track_line(robot, stations, NUM_STATIONS, 1, &instance),
                  "copp_robot_track_derivatives") ||
        expect_ok(copp_path_instance_path_regularity_tol(instance, &default_tol),
                  "copp_path_instance_path_regularity_tol") ||
        expect_ok(copp_path_instance_set_idx_s_start(instance, 7),
                  "copp_path_instance_set_idx_s_start") ||
        expect_ok(copp_path_instance_set_path_regularity_tol(instance, 0.5),
                  "copp_path_instance_set_path_regularity_tol"))
    {
        goto cleanup;
    }
    assert(default_tol == 0.2);

    /*
     * A refused value leaves the instance unchanged: station ids past the
     * range of `size_t`, and a negative or NaN tolerance.
     */
    status = copp_path_instance_set_idx_s_start(instance, SIZE_MAX);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    status = copp_path_instance_set_path_regularity_tol(instance, -1.0);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    status = copp_path_instance_set_path_regularity_tol(instance, NAN);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    if (expect_ok(copp_path_instance_idx_s_start(instance, &idx_s_start),
                  "copp_path_instance_idx_s_start") ||
        expect_ok(copp_path_instance_path_regularity_tol(instance, &tol),
                  "copp_path_instance_path_regularity_tol"))
    {
        goto cleanup;
    }
    assert(idx_s_start == 7 && tol == 0.5);

    /*
     * The line is regular for second- and third-order problems. The check
     * takes the station ids of the instance, here 7 to 11.
     */
    status = copp_path_instance_check_path_regularity(instance, 7, 11, 2, tol);
    assert(status == COPP_STATUS_OK);
    status = copp_path_instance_check_path_regularity(instance, 7, 11, 3, tol);
    assert(status == COPP_STATUS_OK);
    status = copp_path_instance_check_path_regularity(instance, 0, 4, 2, tol);
    assert(status == COPP_STATUS_CONSTRAINT_OUT_OF_S_BOUNDS);
    rc = 0;

cleanup:
    copp_path_instance_free(instance);
    copp_robot_free(robot);
    return rc;
}

/* Limits that fail leave the constraint rows and the limit set unchanged. */
static int run_atomic_limit_test(void)
{
    const double vmax_i[DIM] = {3.0, 4.0};
    const double vmin_i[DIM] = {-4.0, -0.5};
    const double short_breaks[2] = {0.0, 0.5};
    const double up[1] = {1.0};
    const double down[1] = {-1.0};
    double vmax[DIM * NUM_STATIONS];
    double vmin[DIM * NUM_STATIONS];
    double amax[DIM * NUM_STATIONS];
    double amin[DIM * NUM_STATIONS];
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppLimitSet *short_limits = NULL;
    struct CoppLimitSet *empty_limits = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *rows = NULL;
    struct CoppConstraints *no_rows = NULL;
    struct CoppKinematicLimits kinematic = {0};
    struct CoppSpace joints;
    bool is_empty = false;
    enum CoppStatus status;
    int rc = 1;

    /* vmin_i <= dq_i/dt <= vmax_i per joint and -1.5 <= d^2q_i/dt^2 <= 3. */
    kinematic.component_velocity = copp_signed_bound(copp_bound_per_component(vmax_i, DIM),
                                                     copp_bound_per_component(vmin_i, DIM));
    kinematic.component_acceleration =
        copp_signed_bound(copp_bound_constant(3.0), copp_bound_constant(-1.5));
    fill_constant(NUM_STATIONS, vmax, vmin, amax, amin, 0.0, 0.0, 3.0, -1.5);
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        for (size_t i = 0; i < DIM; ++i)
        {
            vmax[i + j * DIM] = vmax_i[i];
            vmin[i + j * DIM] = vmin_i[i];
        }
    }
    if (expect_ok(copp_robot_create(DIM, NULL, NULL, &robot), "copp_robot_create") ||
        expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
        expect_ok(create_limits(robot, &kinematic, &limits), "copp_limit_set_add_kinematic") ||
        expect_ok(track_line(robot, stations, NUM_STATIONS, 1, &instance),
                  "copp_robot_track_derivatives") ||
        expect_ok(copp_path_instance_generate_constraints(instance, limits, &rows),
                  "copp_path_instance_generate_constraints") ||
        check_line_rows(rows, 0, NUM_STATIONS, vmax, vmin, amax, amin))
    {
        goto cleanup;
    }

    /*
     * The velocity bound |dq_i/dt| <= 1 is valid, but the acceleration bound
     * covers only s in [0, 0.5] while the stations reach s = 1. The limit set
     * accepts both, because it knows no station. On the stations of the
     * instance, the set fails as a whole and adds no row.
     */
    kinematic.component_velocity = copp_signed_bound_symmetric(1.0);
    kinematic.component_acceleration =
        copp_signed_bound(copp_bound_piecewise(short_breaks, 2, up, 1),
                          copp_bound_piecewise(short_breaks, 2, down, 1));
    if (expect_ok(create_limits(robot, &kinematic, &short_limits),
                  "copp_limit_set_add_kinematic with a short piecewise bound"))
    {
        goto cleanup;
    }
    status = copp_constraints_add_limits(rows, short_limits, instance);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    status = copp_path_instance_generate_constraints(instance, short_limits, &no_rows);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    assert(no_rows == NULL);
    if (check_line_rows(rows, 0, NUM_STATIONS, vmax, vmin, amax, amin))
    {
        goto cleanup;
    }

    /*
     * A mistake that needs no station is reported when the limit is added. The
     * acceleration bound |d^2q_i/dt^2| <= 1 is valid, but the upper velocity
     * value -1 is not positive, so the call adds neither and the set stays
     * empty.
     */
    kinematic.component_velocity =
        copp_signed_bound(copp_bound_constant(-1.0), copp_bound_constant(-2.0));
    kinematic.component_acceleration = copp_signed_bound_symmetric(1.0);
    if (expect_ok(copp_limit_set_create(robot, &empty_limits), "copp_limit_set_create"))
    {
        goto cleanup;
    }
    status = copp_limit_set_add_kinematic(empty_limits, joints, &kinematic);
    assert(status == COPP_STATUS_CONSTRAINT_INVALID_SIGNED_BOUNDS);
    if (expect_ok(copp_limit_set_is_empty(empty_limits, &is_empty), "copp_limit_set_is_empty"))
    {
        goto cleanup;
    }
    assert(is_empty);
    rc = 0;

cleanup:
    copp_constraints_free(no_rows);
    copp_constraints_free(rows);
    copp_path_instance_free(instance);
    copp_limit_set_free(empty_limits);
    copp_limit_set_free(short_limits);
    copp_limit_set_free(limits);
    copp_robot_free(robot);
    return rc;
}

/*
 * Constraint rows grow batch by batch, each batch from its own path instance
 * and limit set, and a short path instance limits a part of the stations.
 */
static int run_batches_test(void)
{
    enum
    {
        NUM_ALL = 7
    };
    const double s_first[3] = {0.0, 0.25, 0.5};
    const double s_path[2] = {0.75, 1.0};
    const double s_sampled[2] = {1.25, 1.5};
    const double s_part[2] = {0.25, 0.5};
    const double s_all[NUM_ALL] = {0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5};
    /* The velocity limit |dq_i/dt| <= v_limit[j] of station j, from the limit set of its batch. */
    double v_limit[NUM_ALL] = {2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0};
    /* Per-station values for the two stations of `part`: |dq_i/dt| <= 0.5, then 0.25. */
    const double part_up[DIM * 2] = {0.5, 0.5, 0.25, 0.25};
    const double part_down[DIM * 2] = {-0.5, -0.5, -0.25, -0.25};
    double vmax[DIM * NUM_ALL];
    double vmin[DIM * NUM_ALL];
    double amax[DIM * NUM_ALL];
    double amin[DIM * NUM_ALL];
    struct CoppRobot *robot = NULL;
    struct CoppPath *path = NULL;
    struct CoppLimitSet *fast = NULL;
    struct CoppLimitSet *slow = NULL;
    struct CoppLimitSet *part_limits = NULL;
    struct CoppPathInstance *first = NULL;
    struct CoppPathInstance *second = NULL;
    struct CoppPathInstance *sampled = NULL;
    struct CoppPathInstance *part = NULL;
    struct CoppConstraints *rows = NULL;
    struct CoppVecF64 s_export = {NULL, 0, 0};
    struct CoppVecF64 a = {NULL, 0, 0};
    struct CoppKinematicLimits kinematic = {0};
    struct CoppSpace joints;
    struct Topp2RaOptions options;
    size_t len = 0;
    size_t idx_s_start = 0;
    size_t idx_s_end = 1;
    double s2 = NAN;
    double exceed_1order = NAN;
    double exceed_2order = NAN;
    enum CoppStatus status;
    int rc = 1;

    /*
     * `fast` keeps |dq_i/dt| <= 2 and `slow` keeps |dq_i/dt| <= 1; both keep
     * -1.5 <= d^2q_i/dt^2 <= 3. `part_limits` bounds the velocity alone.
     */
    kinematic.component_acceleration =
        copp_signed_bound(copp_bound_constant(3.0), copp_bound_constant(-1.5));
    kinematic.component_velocity = copp_signed_bound_symmetric(2.0);
    if (expect_ok(copp_robot_create(DIM, NULL, NULL, &robot), "copp_robot_create") ||
        expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
        expect_ok(create_limits(robot, &kinematic, &fast), "copp_limit_set_add_kinematic fast"))
    {
        goto cleanup;
    }
    kinematic.component_velocity = copp_signed_bound_symmetric(1.0);
    if (expect_ok(create_limits(robot, &kinematic, &slow), "copp_limit_set_add_kinematic slow"))
    {
        goto cleanup;
    }
    kinematic.component_acceleration = copp_signed_bound(copp_bound_none(), copp_bound_none());
    kinematic.component_velocity = copp_signed_bound(
        copp_bound_per_station(COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(part_up, DIM, 2)),
        copp_bound_per_station(COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(part_down, DIM, 2)));
    if (expect_ok(create_limits(robot, &kinematic, &part_limits),
                  "copp_limit_set_add_kinematic part"))
    {
        goto cleanup;
    }

    /*
     * Three batches: three stations of the path with `fast`, two more of the
     * same path with `slow`, and two from sampled derivatives without a third
     * derivative with `fast`. Each batch is numbered from the end of the rows.
     */
    if (expect_ok(copp_constraints_create(NUM_ALL, &rows), "copp_constraints_create") ||
        expect_ok(create_line_path(&path), "copp_path_from_evaluator_3rd") ||
        expect_ok(copp_robot_track_path(
                      robot, joints, path, (struct CoppSliceF64){s_first, 3}, &first),
                  "copp_robot_track_path first") ||
        expect_ok(copp_constraints_idx_s_end(rows, &idx_s_end), "copp_constraints_idx_s_end"))
    {
        goto cleanup;
    }
    assert(idx_s_end == 0);
    if (expect_ok(copp_constraints_add_limits(rows, fast, first),
                  "copp_constraints_add_limits first") ||
        expect_ok(copp_constraints_idx_s_end(rows, &idx_s_end), "copp_constraints_idx_s_end") ||
        expect_ok(copp_robot_track_path(
                      robot, joints, path, (struct CoppSliceF64){s_path, 2}, &second),
                  "copp_robot_track_path second") ||
        expect_ok(copp_path_instance_set_idx_s_start(second, idx_s_end),
                  "copp_path_instance_set_idx_s_start second"))
    {
        goto cleanup;
    }
    assert(idx_s_end == 3);
    if (expect_ok(copp_constraints_add_limits(rows, slow, second),
                  "copp_constraints_add_limits second") ||
        expect_ok(copp_constraints_idx_s_end(rows, &idx_s_end), "copp_constraints_idx_s_end") ||
        expect_ok(track_line(robot, s_sampled, 2, 0, &sampled), "copp_robot_track_derivatives") ||
        expect_ok(copp_path_instance_set_idx_s_start(sampled, idx_s_end),
                  "copp_path_instance_set_idx_s_start sampled"))
    {
        goto cleanup;
    }
    assert(idx_s_end == 5);
    if (expect_ok(copp_constraints_add_limits(rows, fast, sampled),
                  "copp_constraints_add_limits sampled") ||
        expect_ok(copp_constraints_len(rows, &len), "copp_constraints_len") ||
        expect_ok(copp_constraints_s_vec(rows, 0, NUM_ALL, &s_export), "copp_constraints_s_vec"))
    {
        goto cleanup;
    }
    assert(len == NUM_ALL && s_export.len == NUM_ALL);
    for (size_t j = 0; j < NUM_ALL; ++j)
    {
        assert(s_export.data[j] == s_all[j]);
    }
    fill_constant(NUM_ALL, vmax, vmin, amax, amin, 0.0, 0.0, 3.0, -1.5);
    for (size_t j = 0; j < NUM_ALL; ++j)
    {
        for (size_t i = 0; i < DIM; ++i)
        {
            vmax[i + j * DIM] = v_limit[j];
            vmin[i + j * DIM] = -v_limit[j];
        }
    }
    if (check_line_rows(rows, 0, NUM_ALL, vmax, vmin, amax, amin))
    {
        goto cleanup;
    }

    /*
     * `part` holds the stations s = 0.25 and s = 0.5, which have the ids 1 and
     * 2 in the rows. With other ids it is refused, and the rows stay unchanged.
     */
    if (expect_ok(copp_robot_track_path(
                      robot, joints, path, (struct CoppSliceF64){s_part, 2}, &part),
                  "copp_robot_track_path part"))
    {
        goto cleanup;
    }
    /* The ids 20 and 21 neither follow the last station nor exist. */
    status = copp_path_instance_set_idx_s_start(part, 20);
    assert(status == COPP_STATUS_OK);
    status = copp_constraints_add_limits(rows, part_limits, part);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    /* The ids 3 and 4 exist, at other path parameters. */
    status = copp_path_instance_set_idx_s_start(part, 3);
    assert(status == COPP_STATUS_OK);
    status = copp_constraints_add_limits(rows, part_limits, part);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    /* The ids 7 and 8 follow the last station, but s = 0.25 does not increase from s = 1.5. */
    status = copp_path_instance_set_idx_s_start(part, NUM_ALL);
    assert(status == COPP_STATUS_OK);
    status = copp_constraints_add_limits(rows, part_limits, part);
    assert(status == COPP_STATUS_CONSTRAINT_NON_INCREASING_S);
    /* A per-station bound with two columns does not fit the three stations of `first`. */
    status = copp_constraints_add_limits(rows, part_limits, first);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    if (expect_ok(copp_constraints_len(rows, &len), "copp_constraints_len") ||
        check_line_rows(rows, 0, NUM_ALL, vmax, vmin, amax, amin))
    {
        goto cleanup;
    }
    assert(len == NUM_ALL);

    /*
     * With the ids 1 and 2, `part` names stations that exist: they get the
     * rows of `part_limits` as well, and the stricter velocity limit holds.
     */
    v_limit[1] = 0.5;
    v_limit[2] = 0.25;
    for (size_t j = 1; j <= 2; ++j)
    {
        for (size_t i = 0; i < DIM; ++i)
        {
            vmax[i + j * DIM] = v_limit[j];
            vmin[i + j * DIM] = -v_limit[j];
        }
    }
    if (expect_ok(copp_path_instance_set_idx_s_start(part, 1),
                  "copp_path_instance_set_idx_s_start part") ||
        expect_ok(copp_constraints_add_limits(rows, part_limits, part),
                  "copp_constraints_add_limits part") ||
        expect_ok(copp_constraints_len(rows, &len), "copp_constraints_len") ||
        check_line_rows(rows, 0, NUM_ALL, vmax, vmin, amax, amin))
    {
        goto cleanup;
    }
    assert(len == NUM_ALL);

    /* Dropping the first two stations keeps the global indices of the others. */
    if (expect_ok(copp_constraints_pop_front_n(rows, 2), "copp_constraints_pop_front_n") ||
        expect_ok(copp_constraints_len(rows, &len), "copp_constraints_len") ||
        expect_ok(copp_constraints_idx_s_start(rows, &idx_s_start),
                  "copp_constraints_idx_s_start") ||
        expect_ok(copp_constraints_idx_s_end(rows, &idx_s_end), "copp_constraints_idx_s_end") ||
        expect_ok(copp_constraints_get_s(rows, 2, &s2), "copp_constraints_get_s"))
    {
        goto cleanup;
    }
    assert(len == NUM_ALL - 2 && idx_s_start == 2 && idx_s_end == NUM_ALL && s2 == 0.5);
    if (check_line_rows(
            rows, 2, NUM_ALL - 2, vmax + 2 * DIM, vmin + 2 * DIM, amax + 2 * DIM, amin + 2 * DIM))
    {
        goto cleanup;
    }

    /* A problem whose stations come from several batches reads the rows alone. */
    const struct Topp2Problem problem = {NULL, rows, 2, NUM_ALL - 1, 0.0, 0.0};
    if (expect_ok(topp2_ra_default_options(&options), "topp2_ra_default_options") ||
        expect_ok(topp2_ra(problem, options, &a), "topp2_ra on the batches") ||
        expect_ok(copp_constraints_exceed_topp2(rows,
                                                2,
                                                (struct CoppSliceF64){a.data, a.len},
                                                &exceed_1order,
                                                &exceed_2order),
                  "copp_constraints_exceed_topp2"))
    {
        goto cleanup;
    }
    assert(a.len == NUM_ALL - 2);
    assert(exceed_1order <= 1e-9 && exceed_2order <= 1e-9);
    rc = 0;

cleanup:
    copp_vec_f64_free(a);
    copp_vec_f64_free(s_export);
    copp_constraints_free(rows);
    copp_path_instance_free(part);
    copp_path_instance_free(sampled);
    copp_path_instance_free(second);
    copp_path_instance_free(first);
    copp_limit_set_free(part_limits);
    copp_limit_set_free(slow);
    copp_limit_set_free(fast);
    copp_path_free(path);
    copp_robot_free(robot);
    return rc;
}

/* An instance tracked from derivatives without a third derivative. */
static int run_eval_without_third_derivative_test(void)
{
    const double at_stations[2] = {0.25, 0.75};
    const double between[1] = {0.3};
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *jerk_limits = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *rows = NULL;
    struct CoppMatrixF64 q = {NULL, 0, 0, 0};
    struct CoppMatrixF64 dq = {NULL, 0, 0, 0};
    struct CoppMatrixF64 ddq = {NULL, 0, 0, 0};
    struct CoppMatrixF64 dddq = {NULL, 0, 0, 0};
    struct CoppKinematicLimits kinematic = {0};
    struct CoppSpace joints;
    enum CoppStatus status;
    int rc = 1;

    if (expect_ok(copp_robot_create(DIM, NULL, NULL, &robot), "copp_robot_create") ||
        expect_ok(copp_robot_config(robot, &joints), "copp_robot_config") ||
        expect_ok(track_line(robot, stations, NUM_STATIONS, 0, &instance),
                  "copp_robot_track_derivatives") ||
        check_line_eval(instance, at_stations, 2, 0))
    {
        goto cleanup;
    }

    /* Sampled derivatives are known only at their stations. */
    status = copp_path_instance_eval(
        instance, joints, (struct CoppSliceF64){between, 1}, &q, &dq, &ddq, &dddq);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    assert(q.data == NULL && dq.data == NULL && ddq.data == NULL && dddq.data == NULL);

    /*
     * The limit set knows no path, so it accepts the jerk limit
     * |d^3q_i/dt^3| <= 1. The limit is refused on this path, which has no
     * third derivative.
     */
    kinematic.component_jerk = copp_signed_bound_symmetric(1.0);
    if (expect_ok(create_limits(robot, &kinematic, &jerk_limits),
                  "copp_limit_set_add_kinematic jerk"))
    {
        goto cleanup;
    }
    status = copp_path_instance_generate_constraints(instance, jerk_limits, &rows);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    assert(rows == NULL);
    rc = 0;

cleanup:
    copp_matrix_f64_free(dddq);
    copp_matrix_f64_free(ddq);
    copp_matrix_f64_free(dq);
    copp_matrix_f64_free(q);
    copp_constraints_free(rows);
    copp_path_instance_free(instance);
    copp_limit_set_free(jerk_limits);
    copp_robot_free(robot);
    return rc;
}

static enum CoppStatus failing_bound(void *user_data, double s, double *out, size_t len)
{
    (void)user_data;
    (void)s;
    (void)out;
    (void)len;
    copp_set_last_error_message(COPP_STATUS_PATH_OUT_OF_RANGE_S, "bound table does not cover s");
    return COPP_STATUS_PATH_OUT_OF_RANGE_S;
}

/*
 * A failing bound callback fails the call that turns the limit into rows, with
 * its status and message.
 */
static int run_bound_callback_failure_test(void)
{
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *rows = NULL;
    struct CoppKinematicLimits kinematic = {0};
    enum CoppStatus status;
    int rc = 1;

    /*
     * The callback gives the upper side of dq_i/dt <= vmax_i; the lower side is
     * -1 <= dq_i/dt. Adding the limit and tracking the path do not call it.
     */
    kinematic.component_velocity = copp_signed_bound(copp_bound_function(failing_bound, NULL),
                                                     copp_bound_constant(-1.0));
    if (expect_ok(copp_robot_create(DIM, NULL, NULL, &robot), "copp_robot_create") ||
        expect_ok(create_limits(robot, &kinematic, &limits), "copp_limit_set_add_kinematic") ||
        expect_ok(track_line(robot, stations, NUM_STATIONS, 1, &instance),
                  "copp_robot_track_derivatives"))
    {
        goto cleanup;
    }

    status = copp_path_instance_generate_constraints(instance, limits, &rows);
    assert(status == COPP_STATUS_PATH_OUT_OF_RANGE_S);
    assert(rows == NULL);
    assert(copp_last_error_code() == COPP_STATUS_PATH_OUT_OF_RANGE_S);
    assert(strstr(copp_last_error_message(), "bound table does not cover s") != NULL);
    rc = 0;

cleanup:
    copp_constraints_free(rows);
    copp_path_instance_free(instance);
    copp_limit_set_free(limits);
    copp_robot_free(robot);
    return rc;
}

/* Inverse dynamics tau_i = m_i * d^2q_i/dt^2 + g_i, with a constant offset g_i such as gravity. */
struct AffineDynamics
{
    double mass[DIM];
    double offset[DIM];
    size_t calls;
};

static enum CoppStatus affine_inverse_dynamics(void *user_data,
                                               size_t dim,
                                               const double *q,
                                               const double *dq,
                                               const double *ddq,
                                               double *tau)
{
    struct AffineDynamics *dynamics = (struct AffineDynamics *)user_data;
    (void)q;
    (void)dq;
    dynamics->calls += 1;
    for (size_t i = 0; i < dim; ++i)
    {
        tau[i] = dynamics->mass[i] * ddq[i] + dynamics->offset[i];
    }
    return COPP_STATUS_OK;
}

/*
 * Check the torque rows of the line from row `first_row` of every station for
 * -limit <= tau_i <= limit. On the line, d^2q_i/dt^2 = k_i * b, so
 * tau_i = m_i * k_i * b + g_i. The bound gives the row
 * 0 * a + m_i * k_i * b <= limit - g_i of each joint, followed by the negated
 * lower row -0 * a - m_i * k_i * b <= limit + g_i of each joint.
 */
static int check_torque_rows(const struct CoppConstraints *rows,
                             const struct AffineDynamics *dynamics,
                             size_t first_row,
                             size_t num_rows,
                             double limit)
{
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        struct CoppMatrixF64 acc_a = {NULL, 0, 0, 0};
        struct CoppMatrixF64 acc_b = {NULL, 0, 0, 0};
        struct CoppMatrixF64 acc_max = {NULL, 0, 0, 0};
        const enum CoppStatus status =
            copp_constraints_acc_constraints_at(rows, j, &acc_a, &acc_b, &acc_max);
        const size_t got_rows = acc_a.rows;
        int matches = status == COPP_STATUS_OK && got_rows == num_rows &&
                      first_row + 2 * DIM <= got_rows;
        for (size_t i = 0; matches && i < DIM; ++i)
        {
            const size_t upper = first_row + i;
            const size_t lower = first_row + DIM + i;
            const double coefficient = dynamics->mass[i] * slope[i];
            matches = acc_a.data[upper] == 0.0 && acc_b.data[upper] == coefficient &&
                      acc_max.data[upper] == limit - dynamics->offset[i] &&
                      acc_a.data[lower] == 0.0 && acc_b.data[lower] == -coefficient &&
                      acc_max.data[lower] == limit + dynamics->offset[i];
        }
        if (!matches)
        {
            fprintf(stderr,
                    "unexpected torque rows from row %zu at station %zu (%s): "
                    "%zu rows, expected %zu\n",
                    first_row,
                    j,
                    copp_status_message(status),
                    got_rows,
                    num_rows);
            print_acc_rows(&acc_a, &acc_b, &acc_max);
        }
        copp_matrix_f64_free(acc_max);
        copp_matrix_f64_free(acc_b);
        copp_matrix_f64_free(acc_a);
        if (!matches)
        {
            return 1;
        }
    }
    return 0;
}

/* Torque limits and torque coefficients use the inverse dynamics of the robot. */
static int run_torque_limit_test(void)
{
    struct AffineDynamics dynamics = {{2.0, 0.5}, {1.0, -0.25}, 0};
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppLimitSet *tighter = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *rows = NULL;
    struct CoppTorqueCoefficients *coefficients = NULL;
    struct CoppTorqueCoefficients *copy = NULL;
    struct CoppTorqueCoefficients *no_coefficients = NULL;
    struct CoppMatrixF64 tau_a = {NULL, 0, 0, 0};
    struct CoppMatrixF64 tau_b = {NULL, 0, 0, 0};
    struct CoppMatrixF64 tau_g = {NULL, 0, 0, 0};
    struct CoppTorqueLimits torque = {0};
    size_t calls_for_limits = 0;
    size_t idx_s_start = 1;
    size_t len = 0;
    size_t copy_len = 0;
    size_t dim = 0;
    bool is_empty = true;
    enum CoppStatus status;
    int rc = 1;

    /* The first set keeps |tau_i| <= 5 and the second one |tau_i| <= 3. */
    torque.torque = copp_signed_bound_symmetric(5.0);
    if (expect_ok(copp_robot_create(DIM, affine_inverse_dynamics, &dynamics, &robot),
                  "copp_robot_create") ||
        expect_ok(copp_limit_set_create(robot, &limits), "copp_limit_set_create") ||
        expect_ok(copp_limit_set_add_dynamic(limits, &torque), "copp_limit_set_add_dynamic") ||
        expect_ok(copp_limit_set_create(robot, &tighter), "copp_limit_set_create tighter"))
    {
        goto cleanup;
    }
    torque.torque = copp_signed_bound_symmetric(3.0);
    if (expect_ok(copp_limit_set_add_dynamic(tighter, &torque),
                  "copp_limit_set_add_dynamic tighter") ||
        expect_ok(track_line(robot, stations, NUM_STATIONS, 1, &instance),
                  "copp_robot_track_derivatives"))
    {
        goto cleanup;
    }
    /* Neither the limits nor the tracked path called the dynamics; the rows do. */
    assert(dynamics.calls == 0);
    if (expect_ok(copp_path_instance_generate_constraints(instance, limits, &rows),
                  "copp_path_instance_generate_constraints"))
    {
        goto cleanup;
    }
    assert(dynamics.calls > 0);
    calls_for_limits = dynamics.calls;
    if (check_torque_rows(rows, &dynamics, 0, 2 * DIM, 5.0))
    {
        goto cleanup;
    }

    /* On the same stations, the rows of the second set follow those of the first. */
    if (expect_ok(copp_constraints_add_limits(rows, tighter, instance),
                  "copp_constraints_add_limits tighter") ||
        check_torque_rows(rows, &dynamics, 0, 4 * DIM, 5.0) ||
        check_torque_rows(rows, &dynamics, 2 * DIM, 4 * DIM, 3.0))
    {
        goto cleanup;
    }

    /*
     * The torque coefficients of a station give tau_i = A_i * a + B_i * b + G_i.
     * On the line, tau_i = m_i * k_i * b + g_i, so A_i = 0, B_i = m_i * k_i, and
     * G_i = g_i at every station.
     */
    if (expect_ok(copp_path_instance_torque_coefficients(
                      instance, 0, NUM_STATIONS, &coefficients),
                  "copp_path_instance_torque_coefficients") ||
        expect_ok(copp_torque_coefficients_idx_s_start(coefficients, &idx_s_start),
                  "copp_torque_coefficients_idx_s_start") ||
        expect_ok(copp_torque_coefficients_len(coefficients, &len),
                  "copp_torque_coefficients_len") ||
        expect_ok(copp_torque_coefficients_dim(coefficients, &dim),
                  "copp_torque_coefficients_dim") ||
        expect_ok(copp_torque_coefficients_is_empty(coefficients, &is_empty),
                  "copp_torque_coefficients_is_empty") ||
        expect_ok(copp_torque_coefficients_matrices(coefficients, &tau_a, &tau_b, &tau_g),
                  "copp_torque_coefficients_matrices"))
    {
        goto cleanup;
    }
    assert(idx_s_start == 0 && len == NUM_STATIONS && dim == DIM && !is_empty);
    assert(tau_a.rows == DIM && tau_a.cols == NUM_STATIONS);
    assert(tau_b.rows == DIM && tau_b.cols == NUM_STATIONS);
    assert(tau_g.rows == DIM && tau_g.cols == NUM_STATIONS);
    for (size_t j = 0; j < NUM_STATIONS; ++j)
    {
        for (size_t i = 0; i < DIM; ++i)
        {
            assert(matrix_get(&tau_a, i, j) == 0.0);
            assert(matrix_get(&tau_b, i, j) == dynamics.mass[i] * slope[i]);
            assert(matrix_get(&tau_g, i, j) == dynamics.offset[i]);
        }
    }
    /* The torque limits computed these coefficients, so the dynamics were not called again. */
    assert(dynamics.calls == calls_for_limits);

    /* The exported matrices give coefficients for the same stations. */
    if (expect_ok(copp_torque_coefficients_create(
                      0,
                      COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(tau_a.data, DIM, NUM_STATIONS),
                      COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(tau_b.data, DIM, NUM_STATIONS),
                      COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(tau_g.data, DIM, NUM_STATIONS),
                      &copy),
                  "copp_torque_coefficients_create") ||
        expect_ok(copp_torque_coefficients_len(copy, &copy_len), "copp_torque_coefficients_len"))
    {
        goto cleanup;
    }
    assert(copy_len == NUM_STATIONS);

    /* Stations outside the instance and matrices of different shapes are refused. */
    status = copp_path_instance_torque_coefficients(instance, 1, NUM_STATIONS, &no_coefficients);
    assert(status == COPP_STATUS_CONSTRAINT_OUT_OF_S_BOUNDS);
    assert(no_coefficients == NULL);
    status = copp_torque_coefficients_create(
        0,
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(tau_a.data, DIM, NUM_STATIONS - 1),
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(tau_b.data, DIM, NUM_STATIONS),
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(tau_g.data, DIM, NUM_STATIONS),
        &no_coefficients);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    assert(no_coefficients == NULL);
    rc = 0;

cleanup:
    copp_matrix_f64_free(tau_g);
    copp_matrix_f64_free(tau_b);
    copp_matrix_f64_free(tau_a);
    copp_torque_coefficients_free(no_coefficients);
    copp_torque_coefficients_free(copy);
    copp_torque_coefficients_free(coefficients);
    copp_constraints_free(rows);
    copp_path_instance_free(instance);
    copp_limit_set_free(tighter);
    copp_limit_set_free(limits);
    copp_robot_free(robot);
    return rc;
}

int main(void)
{
    if (run_raw_constraints_test() || run_bound_kind_tests() || run_limit_set_test() ||
        run_other_robot_test() || run_instance_lifetime_test() || run_instance_setters_test() ||
        run_atomic_limit_test() || run_batches_test() ||
        run_eval_without_third_derivative_test() || run_bound_callback_failure_test() ||
        run_torque_limit_test())
    {
        return 1;
    }

    printf("Robot, limit set, path instance, and constraint row C smoke test passed\n");
    return 0;
}
