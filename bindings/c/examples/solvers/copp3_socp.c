#include "../example_common.h"

/*
 * Tutorial example: plan a Lissajous path with COPP3-SOCP so that the
 * velocity, acceleration, and jerk of every joint stay within [-1, 1], trading
 * motion time against thermal energy.
 *
 * TOPP3 works with the node profile `a = (ds/dt)^2` and `b = d^2s/dt^2`. The
 * jerk rows are linear only around a reference profile `a_ref`. The SCP
 * solver (`CoppScpSolver`) computes that reference with TOPP2-RA and can repeat
 * the solve around its own result.
 */
int main(void)
{
    /*
     * 1) Deterministic 3-axis Lissajous path q(s), s in [0, 1].
     */
    double s[EXAMPLE_NUM_POINTS];
    double normalize[EXAMPLE_DIM] = {1.0, 1.0, 1.0};
    struct CoppPath *path = NULL;
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *constraints = NULL;
    struct CoppScpResult result = {
        {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0}, 0, COPP_SCP_STOP_REASON_ITERATION_LIMIT};
    struct CoppScpSolver *solver = NULL;
    struct CoppVecF64 t_s = {NULL, 0, 0};
    struct CoppVecF64 s_t = {NULL, 0, 0};
    int rc = 1;

    example_fill_stations(s, EXAMPLE_NUM_POINTS);
    if (example_create_analytic_path_3rd(&path))
    {
        goto cleanup;
    }

    /*
     * 2) Create a 3-joint robot, a unit point mass per joint, and track the
     * path on the stations. The path instance holds the path derivatives at
     * every station.
     */
    if (example_create_robot(&robot) ||
        example_track_path(robot, path, s, EXAMPLE_NUM_POINTS, &instance))
    {
        goto cleanup;
    }

    /*
     * 3) Collect the limits in a limit set: the velocity, acceleration, and
     * jerk of every joint stay within [-1, 1]. On the stations of the path
     * instance the limits become constraint rows.
     */
    if (example_create_limits(robot, 1, &limits) ||
        example_generate_constraints(instance, limits, &constraints))
    {
        goto cleanup;
    }

    /*
     * 4) Configure the SOCP solver and the outer SCP loop. With the thermal
     * energy, the cone problem is ill-conditioned near its optimum, and
     * Clarabel can stall before its default tolerances of 1e-8. Tolerances of
     * 1e-6 avoid this and change t_final by about 1e-6 s.
     */
    struct CoppClarabelOptions options_socp;
    enum CoppStatus status = copp_clarabel_default_options(&options_socp);
    if (example_expect_ok(status, "copp_clarabel_default_options"))
    {
        goto cleanup;
    }
    options_socp.allow_almost_solved = true;
    options_socp.allow_insufficient_progress = true;
    options_socp.clarabel_settings.tol_gap_abs = 1e-6;
    options_socp.clarabel_settings.tol_gap_rel = 1e-6;
    options_socp.clarabel_settings.tol_feas = 1e-6;

    /*
     * The objective is 1.0 * time + 0.1 * thermal energy. Torque objectives
     * take the torque from the path instance of the problem, with the dynamics
     * of its robot: the point masses of step 2, `tau = ddq`. A real robot
     * passes its own inverse-dynamics callback to `copp_robot_create`.
     */
    struct CoppSliceF64 empty = {NULL, 0};
    struct CoppSliceF64 normalize_slice = {normalize, EXAMPLE_DIM};
    struct CoppObjective objectives[2] = {
        {COPP_OBJECTIVE_KIND_TIME, 1.0, empty, empty, empty},
        {COPP_OBJECTIVE_KIND_THERMAL_ENERGY, 0.1, empty, empty, normalize_slice},
    };

    /*
     * The default is one third-order solve after the TOPP2-RA reference; set
     * `max_iterations = 5` to refine the profile. `amax_substitute` makes the
     * TOPP2-RA reference a fixed upper bound of a(s): only the problem's own
     * copy of the bounds changes, the rows do not. Leave it at 0 to keep the
     * bounds of the rows.
     */
    struct CoppScpOptions options_scp;
    status = copp_scp_default_options(&options_scp);
    if (example_expect_ok(status, "copp_scp_default_options"))
    {
        goto cleanup;
    }
    options_scp.amax_substitute = 1;

    /*
     * 5) Solve COPP3-SOCP with the SCP solver. The closed interval [0, N - 1]
     * holds all N stations. Both ends have a = b = 0, with at most one
     * stationary interval at each end. Without a reference (an empty
     * `a_ref`), the first solve computes the TOPP2-RA reference.
     */
    struct CoppScpSolverSettings settings = {
        instance,
        constraints,
        0,
        EXAMPLE_NUM_POINTS - 1,
        (struct CoppSliceF64){NULL, 0},
        0.0,
        0.0,
        0.0,
        0.0,
        1,
        1,
        1e-10,
        objectives,
        2,
        0,
        0.0,
    };
    status = copp_scp_solver_create(settings, &solver);
    if (example_expect_ok(status, "copp_scp_solver_create"))
    {
        goto cleanup;
    }
    /*
     * NULL objectives use those of the solver; given objectives replace them
     * for this call. A nonzero `update_reference` would make this profile the
     * next reference.
     */
    status = copp_scp_solver_copp3_socp(solver, instance, constraints, NULL, 0, options_socp,
                                        options_scp, 0, &result);
    if (example_expect_ok(status, "copp_scp_solver_copp3_socp"))
    {
        goto cleanup;
    }

    /*
     * 6) Post-process the profile: (profile, s) -> t(s) -> s(t). `t_final` is
     * the traversal time, and `t_s[i]` the time at which s_i is reached.
     */
    double t_final = 0.0;
    if (example_time_from_third_order(s, EXAMPLE_NUM_POINTS, result.profile, &t_final, &t_s) ||
        example_interpolate_third_order(s, EXAMPLE_NUM_POINTS, result.profile, t_s, &s_t))
    {
        goto cleanup;
    }

    /*
     * 7) Report the trajectory and the outcome of the outer loop.
     */
    printf("COPP3-SOCP done.\n");
    printf("dim = %d, N = %d\n", EXAMPLE_DIM, EXAMPLE_NUM_POINTS);
    printf("iterations = %zu, stop_reason = %s\n", result.iterations,
           example_scp_stop_reason_name(result.stop_reason));
    printf("t_final = %.6f s\n", t_final);
    printf("a_profile.len() = %zu\n", result.profile.a.len);
    printf("b_profile.len() = %zu\n", result.profile.b.len);
    printf("s(t) samples = %zu\n", s_t.len);
    rc = 0;

cleanup:
    copp_vec_f64_free(s_t);
    copp_vec_f64_free(t_s);
    copp_scp_result_free(result);
    copp_scp_solver_free(solver);
    copp_constraints_free(constraints);
    copp_path_instance_free(instance);
    copp_limit_set_free(limits);
    copp_robot_free(robot);
    copp_path_free(path);
    return rc;
}
