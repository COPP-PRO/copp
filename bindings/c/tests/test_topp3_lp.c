/**
 * @file test_topp3_lp.c
 * @brief End-to-end smoke test for TOPP3-LP and Clarabel profile helpers.
 */

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "copp/copp.h"

static int expect_ok(enum CoppStatus status, const char *call)
{
    if (status != COPP_STATUS_OK)
    {
        fprintf(stderr,
                "%s failed: %s (%s)\n",
                call,
                copp_status_message(status),
                copp_last_error_message());
        return 1;
    }
    return 0;
}

/*
 * Solve `problem`, whose `amax_substitute` is invalid, and report a failure
 * unless TOPP3-LP rejects it with `COPP_STATUS_SOLVER_INVALID_INPUT` and
 * leaves the profile empty.
 */
static int expect_invalid_substitute(struct Topp3Problem problem,
                                     struct CoppClarabelOptions options,
                                     const char *what)
{
    struct CoppProfile3rd rejected = {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0};
    enum CoppStatus status = topp3_lp(problem, options, &rejected);
    int failed = 0;
    if (status != COPP_STATUS_SOLVER_INVALID_INPUT)
    {
        fprintf(stderr,
                "topp3_lp with %s returned %s (%s), expected %s\n",
                what,
                copp_status_message(status),
                copp_last_error_message(),
                copp_status_message(COPP_STATUS_SOLVER_INVALID_INPUT));
        failed = 1;
    }
    if (rejected.a.data != NULL || rejected.b.data != NULL)
    {
        fprintf(stderr, "topp3_lp with %s returned a profile\n", what);
        failed = 1;
    }
    copp_profile_3rd_free(rejected);
    return failed;
}

int main(void)
{
    enum
    {
        DIM = 3,
        NUM_WAYPOINTS = 8,
        NUM_POINTS = 51
    };
    const double pi = 3.14159265358979323846;

    double waypoints[DIM * NUM_WAYPOINTS];
    for (size_t j = 0; j < NUM_WAYPOINTS; ++j)
    {
        const double s_waypoint = (double)j / (double)(NUM_WAYPOINTS - 1);
        waypoints[0 + j * DIM] = 0.15 * sin(2.0 * pi * s_waypoint);
        waypoints[1 + j * DIM] = 0.12 * cos(1.5 * pi * s_waypoint);
        waypoints[2 + j * DIM] = 0.08 * s_waypoint * (1.0 - s_waypoint);
    }

    double s[NUM_POINTS];
    for (size_t j = 0; j < NUM_POINTS; ++j)
    {
        s[j] = (double)j / (double)(NUM_POINTS - 1);
    }

    double vel_max[DIM] = {10.0, 10.0, 10.0};
    double vel_min[DIM] = {-10.0, -10.0, -10.0};
    double acc_max[DIM] = {50.0, 50.0, 50.0};
    double acc_min[DIM] = {-50.0, -50.0, -50.0};
    double jerk_max[DIM] = {500.0, 500.0, 500.0};
    double jerk_min[DIM] = {-500.0, -500.0, -500.0};

    struct CoppPath *path = NULL;
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *limits = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *constraints = NULL;
    struct CoppSpace joints;
    struct CoppVecF64 a_seed = {NULL, 0, 0};
    struct CoppVecF64 t_s = {NULL, 0, 0};
    struct CoppProfile3rd profile = {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0};
    struct CoppProfile3rd helper_profile = {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0};
    struct Copp3SocpResult expert_result;
    struct CoppPathOptions path_options;
    struct CoppKinematicLimits kinematic = {0};
    struct Topp2RaOptions ra_options;
    struct CoppClarabelOptions lp_options;
    memset(&expert_result, 0, sizeof(expert_result));

    struct CoppMatrixViewF64 waypoints_view =
        COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(waypoints, DIM, NUM_WAYPOINTS);
    enum CoppStatus status = copp_path_default_options(0.0, 1.0, &path_options);
    if (expect_ok(status, "copp_path_default_options"))
    {
        return 1;
    }
    status = copp_path_from_waypoints(waypoints_view, path_options, &path);
    if (expect_ok(status, "copp_path_from_waypoints"))
    {
        return 1;
    }

    status = copp_robot_create(DIM, NULL, NULL, &robot);
    if (expect_ok(status, "copp_robot_create"))
    {
        copp_path_free(path);
        return 1;
    }

    status = copp_robot_config(robot, &joints);
    if (expect_ok(status, "copp_robot_config"))
    {
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    status = copp_limit_set_create(robot, &limits);
    if (expect_ok(status, "copp_limit_set_create"))
    {
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }

    /*
     * Every joint i keeps vel_min[i] <= dq_i/dt <= vel_max[i],
     * acc_min[i] <= d^2q_i/dt^2 <= acc_max[i], and
     * jerk_min[i] <= d^3q_i/dt^3 <= jerk_max[i] at every station.
     */
    kinematic.component_velocity = copp_signed_bound(
        copp_bound_per_component(vel_max, DIM),
        copp_bound_per_component(vel_min, DIM));
    kinematic.component_acceleration = copp_signed_bound(
        copp_bound_per_component(acc_max, DIM),
        copp_bound_per_component(acc_min, DIM));
    kinematic.component_jerk = copp_signed_bound(
        copp_bound_per_component(jerk_max, DIM),
        copp_bound_per_component(jerk_min, DIM));
    status = copp_limit_set_add_kinematic(limits, joints, &kinematic);
    if (expect_ok(status, "copp_limit_set_add_kinematic"))
    {
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }

    struct CoppSliceF64 s_slice = {s, NUM_POINTS};
    status = copp_robot_track_path(robot, joints, path, s_slice, &instance);
    if (expect_ok(status, "copp_robot_track_path"))
    {
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    status = copp_path_instance_generate_constraints(instance, limits, &constraints);
    if (expect_ok(status, "copp_path_instance_generate_constraints"))
    {
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }

    status = topp2_ra_default_options(&ra_options);
    if (expect_ok(status, "topp2_ra_default_options"))
    {
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    struct Topp2Problem topp2_problem = {instance, constraints, 0, NUM_POINTS - 1, 0.0, 0.0};
    status = topp2_ra(topp2_problem, ra_options, &a_seed);
    if (expect_ok(status, "topp2_ra"))
    {
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    assert(a_seed.data != NULL);
    assert(a_seed.len == NUM_POINTS);

    status = copp_clarabel_default_options(&lp_options);
    if (expect_ok(status, "copp_clarabel_default_options"))
    {
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    lp_options.clarabel_settings.max_iter = 400;

    struct Topp3Problem problem = {
        instance,
        constraints,
        0,
        (struct CoppSliceF64){a_seed.data, a_seed.len},
        0.0,
        0.0,
        0.0,
        0.0,
        1,
        1,
        1e-10,
        (struct CoppSliceF64){NULL, 0},
    };
    status = topp3_lp(problem, lp_options, &profile);
    if (expect_ok(status, "topp3_lp"))
    {
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    assert(profile.a.data != NULL);
    assert(profile.b.data != NULL);
    assert(profile.a.len == NUM_POINTS);
    assert(profile.b.len == NUM_POINTS);

    double t_final = 0.0;
    status = copp_s_to_t_3rd(
        s_slice,
        (struct CoppSliceF64){profile.a.data, profile.a.len},
        (struct CoppSliceF64){profile.b.data, profile.b.len},
        profile.num_stationary_start,
        profile.num_stationary_end,
        0.0,
        &t_final,
        &t_s);
    if (expect_ok(status, "copp_s_to_t_3rd"))
    {
        copp_profile_3rd_free(profile);
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    assert(isfinite(t_final));
    assert(t_final > 0.0);
    assert(t_final < DBL_MAX);
    assert(t_s.len == NUM_POINTS);

    status = topp3_lp_expert(problem, lp_options, &expert_result);
    if (expect_ok(status, "topp3_lp_expert"))
    {
        copp_vec_f64_free(t_s);
        copp_profile_3rd_free(profile);
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    assert(expert_result.has_profile);
    assert(expert_result.profile.a.len == NUM_POINTS);
    assert(expert_result.profile.b.len == NUM_POINTS);
    assert(expert_result.x.data != NULL);

    status = copp_clarabel_solution_to_profile_3rd(
        s_slice,
        (struct CoppSliceF64){expert_result.x.data, expert_result.x.len},
        expert_result.profile.num_stationary_start,
        expert_result.profile.num_stationary_end,
        &helper_profile);
    if (expect_ok(status, "copp_clarabel_solution_to_profile_3rd"))
    {
        copp3_socp_result_free(expert_result);
        copp_vec_f64_free(t_s);
        copp_profile_3rd_free(profile);
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    assert(helper_profile.a.len == NUM_POINTS);
    assert(helper_profile.b.len == NUM_POINTS);

    /*
     * Adaptive linearization: re-solve around the accepted profile by pairing
     * its `a` with its `b`.  An empty `b_linearization` keeps the direct mode
     * used by the first solve.
     */
    struct CoppProfile3rd adaptive = {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0};
    struct CoppProfile3rd rejected = {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0};
    struct Topp3Problem adaptive_problem = problem;
    adaptive_problem.a_linearization = (struct CoppSliceF64){profile.a.data, profile.a.len};
    adaptive_problem.b_linearization = (struct CoppSliceF64){profile.b.data, profile.b.len};
    status = topp3_lp(adaptive_problem, lp_options, &adaptive);
    if (expect_ok(status, "topp3_lp adaptive re-linearization"))
    {
        copp_profile_3rd_free(helper_profile);
        copp3_socp_result_free(expert_result);
        copp_vec_f64_free(t_s);
        copp_profile_3rd_free(profile);
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    assert(adaptive.a.len == NUM_POINTS);
    assert(adaptive.b.len == NUM_POINTS);

    /* A `b_linearization` shorter than `a_linearization` is rejected. */
    adaptive_problem.b_linearization.len = profile.b.len - 1;
    status = topp3_lp(adaptive_problem, lp_options, &rejected);
    assert(status == COPP_STATUS_SOLVER_INVALID_INPUT);
    assert(rejected.a.data == NULL);

    /* The accepted profile must stay inside the constraint rows. */
    double exceed_1order = NAN;
    double exceed_2order = NAN;
    double exceed_3order = NAN;
    status = copp_constraints_exceed_topp3(
        constraints,
        problem.idx_s_start,
        (struct CoppSliceF64){adaptive.a.data, adaptive.a.len},
        (struct CoppSliceF64){adaptive.b.data, adaptive.b.len},
        adaptive.num_stationary_start,
        adaptive.num_stationary_end,
        &exceed_1order,
        &exceed_2order,
        &exceed_3order);
    if (expect_ok(status, "copp_constraints_exceed_topp3"))
    {
        copp_profile_3rd_free(adaptive);
        copp_profile_3rd_free(helper_profile);
        copp3_socp_result_free(expert_result);
        copp_vec_f64_free(t_s);
        copp_profile_3rd_free(profile);
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    printf("TOPP3-LP adaptive profile exceed: %.3e, %.3e, %.3e\n",
           exceed_1order,
           exceed_2order,
           exceed_3order);
    assert(exceed_1order <= 1e-6);
    assert(exceed_2order <= 1e-6);
    assert(exceed_3order <= 1e-6);

    /* Profiles of different lengths report NaN with an OK status. */
    status = copp_constraints_exceed_topp3(
        constraints,
        problem.idx_s_start,
        (struct CoppSliceF64){adaptive.a.data, adaptive.a.len},
        (struct CoppSliceF64){adaptive.b.data, adaptive.b.len - 1},
        adaptive.num_stationary_start,
        adaptive.num_stationary_end,
        &exceed_1order,
        &exceed_2order,
        &exceed_3order);
    if (expect_ok(status, "copp_constraints_exceed_topp3 mismatched lengths"))
    {
        copp_profile_3rd_free(adaptive);
        copp_profile_3rd_free(helper_profile);
        copp3_socp_result_free(expert_result);
        copp_vec_f64_free(t_s);
        copp_profile_3rd_free(profile);
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    assert(isnan(exceed_1order) && isnan(exceed_2order) && isnan(exceed_3order));

    /*
     * `amax_substitute` replaces the first-order bound of the rows on the
     * stations of the problem by a[k] <= amax_substitute[k]. Half the TOPP2-RA
     * profile is below the first profile at some station, so the bound is
     * active, and the solved profile must keep it.
     */
    double amax_half[NUM_POINTS];
    int half_is_active = 0;
    for (size_t k = 0; k < NUM_POINTS; ++k)
    {
        amax_half[k] = 0.5 * a_seed.data[k];
        if (profile.a.data[k] > amax_half[k])
        {
            half_is_active = 1;
        }
    }
    assert(half_is_active);
    struct CoppProfile3rd substituted = {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0};
    struct Topp3Problem substituted_problem = problem;
    substituted_problem.amax_substitute = (struct CoppSliceF64){amax_half, NUM_POINTS};
    status = topp3_lp(substituted_problem, lp_options, &substituted);
    if (expect_ok(status, "topp3_lp with amax_substitute"))
    {
        copp_profile_3rd_free(adaptive);
        copp_profile_3rd_free(helper_profile);
        copp3_socp_result_free(expert_result);
        copp_vec_f64_free(t_s);
        copp_profile_3rd_free(profile);
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }
    assert(substituted.a.len == NUM_POINTS);
    for (size_t k = 0; k < NUM_POINTS; ++k)
    {
        assert(substituted.a.data[k] <= amax_half[k] + 1e-6);
    }
    copp_profile_3rd_free(substituted);

    /*
     * An `amax_substitute` needs one value per station of the problem, and each
     * value must satisfy 0 <= amax_substitute[k], so a negative or NaN value is
     * rejected as well.
     */
    double amax_invalid[NUM_POINTS];
    memcpy(amax_invalid, a_seed.data, sizeof(amax_invalid));
    struct Topp3Problem invalid_problem = problem;
    int invalid_substitutes = 0;
    invalid_problem.amax_substitute = (struct CoppSliceF64){a_seed.data, a_seed.len - 1};
    invalid_substitutes +=
        expect_invalid_substitute(invalid_problem, lp_options, "a short amax_substitute");
    amax_invalid[NUM_POINTS / 2] = -1.0;
    invalid_problem.amax_substitute = (struct CoppSliceF64){amax_invalid, NUM_POINTS};
    invalid_substitutes +=
        expect_invalid_substitute(invalid_problem, lp_options, "a negative amax_substitute value");
    amax_invalid[NUM_POINTS / 2] = NAN;
    invalid_substitutes +=
        expect_invalid_substitute(invalid_problem, lp_options, "a NaN amax_substitute value");
    if (invalid_substitutes != 0)
    {
        copp_profile_3rd_free(rejected);
        copp_profile_3rd_free(adaptive);
        copp_profile_3rd_free(helper_profile);
        copp3_socp_result_free(expert_result);
        copp_vec_f64_free(t_s);
        copp_profile_3rd_free(profile);
        copp_vec_f64_free(a_seed);
        copp_constraints_free(constraints);
        copp_path_instance_free(instance);
        copp_limit_set_free(limits);
        copp_robot_free(robot);
        copp_path_free(path);
        return 1;
    }

    printf("TOPP3-LP C smoke test passed: t_final=%.17g, len=%zu\n",
           t_final,
           profile.a.len);

    copp_profile_3rd_free(rejected);
    copp_profile_3rd_free(adaptive);
    copp_profile_3rd_free(helper_profile);
    copp3_socp_result_free(expert_result);
    copp_vec_f64_free(t_s);
    copp_profile_3rd_free(profile);
    copp_vec_f64_free(a_seed);
    copp_constraints_free(constraints);
    copp_path_instance_free(instance);
    copp_limit_set_free(limits);
    copp_robot_free(robot);
    copp_path_free(path);
    return 0;
}
