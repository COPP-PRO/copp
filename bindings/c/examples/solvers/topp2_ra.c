#include "../example_common.h"

int main(void)
{
    /*
     * 1) Deterministic 3-axis Lissajous path q(s), s in [0, 1].
     *
     * This example uses a callback path equivalent to the native parametric
     * path example, so the analytic q, dq, and ddq values are the same.
     */
    double s[EXAMPLE_NUM_POINTS];
    struct CoppPath *path = NULL;
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *constraints = NULL;
    struct CoppVecF64 a_ra = {NULL, 0, 0};
    struct CoppVecF64 t_s = {NULL, 0, 0};
    struct CoppVecF64 s_t = {NULL, 0, 0};
    int rc = 1;

    example_fill_stations(s, EXAMPLE_NUM_POINTS);
    if (example_create_analytic_path_2nd(&path))
    {
        goto cleanup;
    }

    /*
     * 2) Create a 3-joint robot and track the path on the stations. The path
     * instance holds the path derivatives at every station.
     */
    if (example_create_robot(&robot) ||
        example_track_path(robot, path, s, EXAMPLE_NUM_POINTS, &instance))
    {
        goto cleanup;
    }

    /*
     * 3) Collect the limits in a limit set: the velocity and acceleration of
     * every joint stay within [-1, 1]. On the stations of the path instance
     * the limits become constraint rows.
     */
    if (example_create_limits(robot, 0, &limits) ||
        example_generate_constraints(instance, limits, &constraints))
    {
        goto cleanup;
    }

    /*
     * 4) Solve TOPP2-RA with boundary values a(0) = 0 and a(1) = 0. The
     * problem borrows the path instance and the constraint rows.
     * The output profile stores a[k] = (ds/dt)^2 at each station.
     */
    if (example_solve_topp2_seed(instance, constraints, EXAMPLE_NUM_POINTS, &a_ra))
    {
        goto cleanup;
    }

    /*
     * 5) Post-process TOPP2-RA results: a(s) -> t(s) -> s(t).
     * `t_s[k]` is the time when station s[k] is reached. `s_t` uses a
     * uniform time grid with dt = 1e-3 s, which is useful for plotting and
     * downstream control.
     */
    double t_final = 0.0;
    if (example_time_from_second_order(s, EXAMPLE_NUM_POINTS, a_ra, &t_final, &t_s) ||
        example_interpolate_second_order(s, EXAMPLE_NUM_POINTS, a_ra, t_s, &s_t))
    {
        goto cleanup;
    }

    /*
     * 6) Print the tutorial summary.
     */
    printf("TOPP2-RA done.\n");
    printf("dim = %d, N = %d\n", EXAMPLE_DIM, EXAMPLE_NUM_POINTS);
    printf("t_final = %.6f s\n", t_final);
    printf("a_profile.len() = %zu\n", a_ra.len);
    printf("s(t) samples = %zu\n", s_t.len);
    rc = 0;

cleanup:
    copp_vec_f64_free(s_t);
    copp_vec_f64_free(t_s);
    copp_vec_f64_free(a_ra);
    copp_constraints_free(constraints);
    copp_path_instance_free(instance);
    copp_limit_set_free(limits);
    copp_robot_free(robot);
    copp_path_free(path);
    return rc;
}
