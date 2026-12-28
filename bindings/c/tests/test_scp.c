/**
 * @file test_scp.c
 * @brief Third-order solves by sequential convex programming (SCP).
 *
 * The test runs the SCP solver with TOPP3-LP, TOPP3-SOCP, and COPP3-SOCP on
 * one path. It checks that one solve without a reference equals the plain
 * solve around the TOPP2-RA profile, that the run stops as the settings say,
 * that a given reference can replace the speed bounds, that torque
 * objectives read the path instance, that the solver keeps its reference and
 * its last result, and that wrong calls are reported and leave the outputs
 * empty.
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "copp/copp.h"

enum
{
    STATIONS = 33
};

static const struct CoppSliceF64 EMPTY = {NULL, 0};

static void expect_ok(enum CoppStatus status, const char *call)
{
    if (status != COPP_STATUS_OK)
    {
        const char *message = copp_last_error_message();
        fprintf(stderr, "%s failed (%s): %s\n", call, copp_status_message(status),
                message != NULL ? message : "");
        exit(1);
    }
}

static void expect_status(enum CoppStatus status, enum CoppStatus expected, const char *call)
{
    if (status != expected)
    {
        fprintf(stderr, "%s returned %s, expected %s\n", call, copp_status_message(status),
                copp_status_message(expected));
        exit(1);
    }
}

static void expect(int condition, const char *what)
{
    if (!condition)
    {
        fprintf(stderr, "check failed: %s\n", what);
        exit(1);
    }
}

static int message_has(const char *text)
{
    const char *message = copp_last_error_message();
    return message != NULL && strstr(message, text) != NULL;
}

/* The path `q = s` of a robot with one joint. */
static enum CoppStatus identity(void *user_data, size_t dim, struct CoppJet3 s, struct CoppJet3 *q)
{
    (void)user_data;
    if (dim != 1)
    {
        return COPP_STATUS_INVALID_ARGUMENT;
    }
    q[0] = s;
    return COPP_STATUS_OK;
}

/* A robot with one joint, a unit point mass, on the path `q = s` at the
 * stations `0.125 i`, with `|dq| <= 2`, `|ddq| <= 1`, and `|dddq| <= 2`. */
struct Scene
{
    struct CoppRobot *robot;
    struct CoppPath *path;
    struct CoppLimitSet *limits;
    struct CoppPathInstance *instance;
    struct CoppConstraints *constraints;
    struct Topp2RaOptions options_topp2;
    struct CoppClarabelOptions options;
};

/* The scene with the inverse dynamics `dynamics`, null for none. */
static struct Scene scene_with(CoppInverseDynamicsFn dynamics)
{
    struct Scene scene;
    struct CoppSpace config;
    struct CoppKinematicLimits limits = {0};
    double s[STATIONS];
    memset(&scene, 0, sizeof(scene));
    for (size_t i = 0; i < STATIONS; ++i)
    {
        s[i] = 0.125 * (double)i;
    }
    expect_ok(copp_robot_create(1, dynamics, NULL, &scene.robot), "copp_robot_create");
    expect_ok(copp_robot_config(scene.robot, &config), "copp_robot_config");
    expect_ok(copp_path_from_parametric(1, 0.0, s[STATIONS - 1], identity, NULL, &scene.path),
              "copp_path_from_parametric");
    {
        const struct CoppSliceF64 stations = {s, STATIONS};
        expect_ok(copp_robot_track_path(scene.robot, config, scene.path, stations, &scene.instance),
                  "copp_robot_track_path");
    }
    limits.component_velocity = copp_signed_bound_symmetric(2.0);
    limits.component_acceleration = copp_signed_bound_symmetric(1.0);
    limits.component_jerk = copp_signed_bound_symmetric(2.0);
    expect_ok(copp_limit_set_create(scene.robot, &scene.limits), "copp_limit_set_create");
    expect_ok(copp_limit_set_add_kinematic(scene.limits, config, &limits),
              "copp_limit_set_add_kinematic");
    expect_ok(copp_path_instance_generate_constraints(scene.instance, scene.limits,
                                                      &scene.constraints),
              "copp_path_instance_generate_constraints");
    expect_ok(topp2_ra_default_options(&scene.options_topp2), "topp2_ra_default_options");
    expect_ok(copp_clarabel_default_options(&scene.options), "copp_clarabel_default_options");
    return scene;
}

static struct Scene scene(void)
{
    return scene_with(copp_point_mass_dynamics);
}

static void free_scene(struct Scene *scene)
{
    copp_constraints_free(scene->constraints);
    copp_path_instance_free(scene->instance);
    copp_limit_set_free(scene->limits);
    copp_path_free(scene->path);
    copp_robot_free(scene->robot);
}

/* All stations, at rest at both ends, with the reference `a_ref` and the
 * objectives of the solver. */
static struct CoppScpSolverSettings scp_settings(const struct Scene *scene,
                                                 struct CoppSliceF64 a_ref,
                                                 const struct CoppObjective *objectives,
                                                 size_t num_objectives)
{
    const struct CoppScpSolverSettings settings = {
        scene->instance, scene->constraints, 0, STATIONS - 1, a_ref, 0.0, 0.0, 0.0, 0.0, 1, 1,
        1e-10, objectives, num_objectives};
    return settings;
}

/* The plain third-order problem around `a`, as the first solve of a run builds it. */
static struct Topp3Problem plain_problem(const struct Scene *scene, struct CoppSliceF64 a)
{
    const struct Topp3Problem problem = {
        scene->instance, scene->constraints, 0, a, 0.0, 0.0, 0.0, 0.0, 1, 1, 1e-10, EMPTY, EMPTY};
    return problem;
}

static struct CoppScpOptions scp_options(void)
{
    struct CoppScpOptions options;
    expect_ok(copp_scp_default_options(&options), "copp_scp_default_options");
    return options;
}

/* The TOPP2-RA profile of all stations, at rest at both ends. */
static struct CoppVecF64 seed(const struct Scene *scene)
{
    const struct Topp2Problem second = {scene->instance, scene->constraints, 0, STATIONS - 1, 0.0,
                                        0.0};
    struct CoppVecF64 a = {NULL, 0, 0};
    expect_ok(topp2_ra(second, scene->options_topp2, &a), "topp2_ra");
    expect(a.len == STATIONS, "one TOPP2-RA value per station");
    return a;
}

static int same_values(struct CoppVecF64 x, struct CoppVecF64 y)
{
    return x.len == y.len && (x.len == 0 || memcmp(x.data, y.data, x.len * sizeof(double)) == 0);
}

static int same_profile(struct CoppProfile3rd x, struct CoppProfile3rd y)
{
    return same_values(x.a, y.a) && same_values(x.b, y.b) &&
           x.num_stationary_start == y.num_stationary_start &&
           x.num_stationary_end == y.num_stationary_end;
}

static int same_result(struct CoppScpResult x, struct CoppScpResult y)
{
    return same_profile(x.profile, y.profile) && x.iterations == y.iterations &&
           x.stop_reason == y.stop_reason;
}

static int is_empty(struct CoppScpResult result)
{
    return result.profile.a.data == NULL && result.profile.a.len == 0 &&
           result.profile.b.data == NULL && result.profile.b.len == 0 && result.iterations == 0 &&
           result.stop_reason == COPP_SCP_STOP_REASON_ITERATION_LIMIT;
}

/* A result that a failed call must clear. */
static struct CoppScpResult stale_result(void)
{
    const struct CoppScpResult result = {
        {{NULL, 0, 0}, {NULL, 0, 0}, 3, 4}, 7, COPP_SCP_STOP_REASON_OBJECTIVE_TOLERANCE};
    return result;
}

static struct CoppScpSolver *create(struct CoppScpSolverSettings settings)
{
    struct CoppScpSolver *solver = NULL;
    expect_ok(copp_scp_solver_create(settings, &solver), "copp_scp_solver_create");
    expect(solver != NULL, "a solver");
    return solver;
}

/* The reference of a solver; `present` tells whether it has one. */
static struct CoppVecF64 reference(const struct CoppScpSolver *solver, bool *present)
{
    struct CoppVecF64 a_ref = {NULL, 0, 0};
    *present = true;
    expect_ok(copp_scp_solver_a_ref(solver, present, &a_ref), "copp_scp_solver_a_ref");
    expect(*present || a_ref.len == 0, "no values without a reference");
    return a_ref;
}

/* The last result of a solver; `present` tells whether a solve succeeded. */
static struct CoppScpResult last_result(const struct CoppScpSolver *solver, bool *present)
{
    struct CoppScpResult result = stale_result();
    *present = true;
    expect_ok(copp_scp_solver_result(solver, present, &result), "copp_scp_solver_result");
    expect(*present || is_empty(result), "no result without a solve");
    return result;
}

/* The last profile of a solver; `present` tells whether a solve succeeded. */
static struct CoppProfile3rd last_profile(const struct CoppScpSolver *solver, bool *present)
{
    struct CoppProfile3rd profile = {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0};
    *present = true;
    expect_ok(copp_scp_solver_profile(solver, present, &profile), "copp_scp_solver_profile");
    expect(*present || (profile.a.len == 0 && profile.b.len == 0), "no profile without a solve");
    return profile;
}

static void test_defaults(void)
{
    const struct CoppScpOptions options = scp_options();
    expect(options.max_iterations == 1 && options.has_objective_rel_tol != 0 &&
               options.objective_rel_tol == 1e-4 && options.consecutive_hits == 1 &&
               options.amax_substitute == 0,
           "default SCP settings");
    expect_status(copp_scp_default_options(NULL), COPP_STATUS_NULL_POINTER,
                  "copp_scp_default_options");
}

/* One solve without a reference is the plain solve around the TOPP2-RA
 * profile, which the solver keeps as its reference. */
static void test_one_solve(const struct Scene *scene)
{
    const double normalize[1] = {1.0};
    const struct CoppObjective objectives[2] = {
        {COPP_OBJECTIVE_KIND_TIME, 1.0, {NULL, 0}, {NULL, 0}, {NULL, 0}},
        {COPP_OBJECTIVE_KIND_THERMAL_ENERGY, 0.1, {NULL, 0}, {NULL, 0}, {normalize, 1}},
    };
    struct CoppVecF64 a = seed(scene);
    const struct CoppSliceF64 around = {a.data, a.len};
    const struct Topp3Problem topp = plain_problem(scene, around);
    struct Copp3Problem copp = {0};
    struct CoppProfile3rd plain = {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0};
    struct CoppScpResult result = stale_result();
    struct CoppScpSolver *solver = create(scp_settings(scene, EMPTY, objectives, 2));
    bool present = false;

    {
        struct CoppVecF64 none = reference(solver, &present);
        expect(!present, "no reference before the first solve");
        copp_vec_f64_free(none);
        copp_scp_result_free(last_result(solver, &present));
        expect(!present, "no result before the first solve");
    }
    expect_ok(topp3_lp(topp, scene->options, &plain), "topp3_lp");
    expect_ok(copp_scp_solver_topp3_lp(solver, scene->instance, scene->constraints, scene->options,
                                       scp_options(), 0, &result),
              "copp_scp_solver_topp3_lp");
    expect(same_profile(result.profile, plain) && result.iterations == 1 &&
               result.stop_reason == COPP_SCP_STOP_REASON_ITERATION_LIMIT,
           "one TOPP3-LP solve");
    {
        struct CoppVecF64 kept = reference(solver, &present);
        struct CoppScpResult last = last_result(solver, &present);
        struct CoppProfile3rd profile = last_profile(solver, &present);
        expect(same_values(kept, a), "the solver keeps the TOPP2-RA profile");
        expect(present && same_result(last, result) && same_profile(profile, plain),
               "the solver keeps its result");
        copp_profile_3rd_free(profile);
        copp_scp_result_free(last);
        copp_vec_f64_free(kept);
    }
    copp_scp_result_free(result);
    copp_profile_3rd_free(plain);

    expect_ok(topp3_socp(topp, scene->options, &plain), "topp3_socp");
    result = stale_result();
    expect_ok(copp_scp_solver_topp3_socp(solver, scene->instance, scene->constraints,
                                         scene->options, scp_options(), 0, &result),
              "copp_scp_solver_topp3_socp");
    expect(same_profile(result.profile, plain) && result.iterations == 1,
           "one TOPP3-SOCP solve");
    copp_scp_result_free(result);
    copp_profile_3rd_free(plain);

    copp.instance = topp.instance;
    copp.constraints = topp.constraints;
    copp.a_linearization = around;
    copp.num_stationary_max_start = 1;
    copp.num_stationary_max_end = 1;
    copp.a_linearization_floor = 1e-10;
    copp.objectives = objectives;
    copp.num_objectives = 2;
    expect_ok(copp3_socp(copp, scene->options, &plain), "copp3_socp");
    result = stale_result();
    expect_ok(copp_scp_solver_copp3_socp(solver, scene->instance, scene->constraints, NULL, 0,
                                         scene->options, scp_options(), 0, &result),
              "copp_scp_solver_copp3_socp");
    expect(same_profile(result.profile, plain) && result.iterations == 1,
           "one COPP3-SOCP solve");
    copp_scp_result_free(result);
    copp_profile_3rd_free(plain);
    copp_scp_solver_free(solver);
    copp_vec_f64_free(a);
}

/* The run stops after `max_iterations` solves or when the objective settles. */
static void test_stop_rules(const struct Scene *scene)
{
    struct CoppScpSolver *solver = create(scp_settings(scene, EMPTY, NULL, 0));
    struct CoppScpOptions options = scp_options();
    struct CoppScpResult result = stale_result();

    options.max_iterations = 4;
    options.has_objective_rel_tol = 0;
    expect_ok(copp_scp_solver_topp3_socp(solver, scene->instance, scene->constraints,
                                         scene->options, options, 0, &result),
              "copp_scp_solver_topp3_socp");
    expect(result.iterations == 4 && result.stop_reason == COPP_SCP_STOP_REASON_ITERATION_LIMIT &&
               result.profile.a.len == STATIONS,
           "four solves without a tolerance");
    copp_scp_result_free(result);

    options.max_iterations = 50;
    options.has_objective_rel_tol = 1;
    options.objective_rel_tol = 1e-3;
    options.consecutive_hits = 2;
    result = stale_result();
    expect_ok(copp_scp_solver_topp3_socp(solver, scene->instance, scene->constraints,
                                         scene->options, options, 0, &result),
              "copp_scp_solver_topp3_socp");
    expect(result.stop_reason == COPP_SCP_STOP_REASON_OBJECTIVE_TOLERANCE &&
               result.iterations >= 3 && result.iterations < 50,
           "the objective settles");
    copp_scp_result_free(result);
    copp_scp_solver_free(solver);
}

/* A given reference bounds `a` when it replaces the speed bounds, and stays
 * the reference unless a solve updates it. */
static void test_given_reference(const struct Scene *scene)
{
    struct CoppVecF64 a = seed(scene);
    double values[STATIONS];
    struct CoppScpOptions options = scp_options();
    struct CoppScpResult bounded = stale_result();
    struct CoppScpResult free_run = stale_result();
    struct CoppScpSolver *solver = NULL;
    bool present = false;

    for (size_t i = 0; i < STATIONS; ++i)
    {
        values[i] = 0.5 * a.data[i];
    }
    copp_vec_f64_free(a);
    {
        const struct CoppSliceF64 a_ref = {values, STATIONS};
        solver = create(scp_settings(scene, a_ref, NULL, 0));
    }
    options.amax_substitute = 1;
    expect_ok(copp_scp_solver_topp3_socp(solver, scene->instance, scene->constraints,
                                         scene->options, options, 0, &bounded),
              "copp_scp_solver_topp3_socp");
    options.amax_substitute = 0;
    expect_ok(copp_scp_solver_topp3_socp(solver, scene->instance, scene->constraints,
                                         scene->options, options, 0, &free_run),
              "copp_scp_solver_topp3_socp");
    {
        double above = 0.0;
        for (size_t i = 0; i < STATIONS; ++i)
        {
            const double excess = free_run.profile.a.data[i] - values[i];
            expect(bounded.profile.a.data[i] <= values[i] * (1.0 + 1e-6) + 1e-9,
                   "the reference bounds a");
            above = excess > above ? excess : above;
        }
        expect(above > 0.1, "without the substitute the profile leaves the reference");
    }
    {
        struct CoppVecF64 kept = reference(solver, &present);
        const struct CoppVecF64 given = {values, STATIONS, STATIONS};
        expect(present && same_values(kept, given), "the given reference stays");
        copp_vec_f64_free(kept);
    }
    /* A solve with `update_reference` replaces it by its `a`. */
    copp_scp_result_free(free_run);
    free_run = stale_result();
    expect_ok(copp_scp_solver_topp3_socp(solver, scene->instance, scene->constraints,
                                         scene->options, options, 1, &free_run),
              "copp_scp_solver_topp3_socp");
    {
        struct CoppVecF64 kept = reference(solver, &present);
        expect(present && same_values(kept, free_run.profile.a),
               "the reference follows the profile");
        copp_vec_f64_free(kept);
    }
    copp_scp_result_free(free_run);
    copp_scp_result_free(bounded);
    copp_scp_solver_free(solver);
}

/* Torque objectives need a path instance, and read the path instance of each
 * solve. */
static void test_torque_objectives(const struct Scene *scene)
{
    const double normalize[1] = {1.0};
    const struct CoppObjective objectives[2] = {
        {COPP_OBJECTIVE_KIND_TIME, 1.0, {NULL, 0}, {NULL, 0}, {NULL, 0}},
        {COPP_OBJECTIVE_KIND_THERMAL_ENERGY, 0.1, {NULL, 0}, {NULL, 0}, {normalize, 1}},
    };
    struct CoppScpSolverSettings no_instance = scp_settings(scene, EMPTY, objectives, 2);
    struct CoppScpSolver *solver = (struct CoppScpSolver *)&no_instance;
    struct CoppScpResult result = stale_result();
    struct CoppScpOptions options = scp_options();
    options.max_iterations = 3;

    no_instance.instance = NULL;
    expect_status(copp_scp_solver_create(no_instance, &solver), COPP_STATUS_SOLVER_INVALID_INPUT,
                  "copp_scp_solver_create");
    expect(solver == NULL && message_has("torque"), "torque objectives need a path instance");

    solver = create(scp_settings(scene, EMPTY, objectives, 2));
    expect_ok(copp_scp_solver_copp3_socp(solver, scene->instance, scene->constraints, NULL, 0,
                                         scene->options, options, 0, &result),
              "copp_scp_solver_copp3_socp");
    expect(result.profile.a.len == STATIONS && result.iterations >= 1,
           "torque objectives on the path instance");
    copp_scp_result_free(result);
    result = stale_result();
    expect_status(copp_scp_solver_copp3_socp(solver, NULL, scene->constraints, NULL, 0,
                                             scene->options, options, 0, &result),
                  COPP_STATUS_SOLVER_INVALID_INPUT, "copp_scp_solver_copp3_socp");
    expect(copp_last_error_message_len() > 0 && is_empty(result),
           "torque objectives need the path instance");
    copp_scp_solver_free(solver);

    /* A robot without dynamics has no joint torques. */
    {
        struct Scene plain = scene_with(NULL);
        struct CoppScpSolver *none = (struct CoppScpSolver *)&plain;
        expect_status(copp_scp_solver_create(scp_settings(&plain, EMPTY, objectives, 2), &none),
                      COPP_STATUS_SOLVER_INVALID_INPUT, "copp_scp_solver_create");
        expect(none == NULL && message_has("need dynamics"), "torque objectives need dynamics");
        free_scene(&plain);
    }
}

/* A solve that fails after computing the reference keeps it, and the last
 * result stays. Objectives of one solve replace those of the solver for that
 * solve, and a clone has its own state. */
static void test_solver_state(const struct Scene *scene)
{
    const struct CoppObjective none[1] = {
        {COPP_OBJECTIVE_KIND_TIME, 1.0, {NULL, 0}, {NULL, 0}, {NULL, 0}},
    };
    const struct CoppObjective feasibility[1] = {
        {COPP_OBJECTIVE_KIND_TIME, 0.0, {NULL, 0}, {NULL, 0}, {NULL, 0}},
    };
    struct CoppScpSolver *solver = create(scp_settings(scene, EMPTY, NULL, 0));
    struct CoppScpSolver *copy = NULL;
    struct CoppScpResult result = stale_result();
    struct CoppScpResult fastest = stale_result();
    struct CoppScpResult other = stale_result();
    struct CoppVecF64 a = seed(scene);
    bool present = false;

    /* Objectives given but empty are rejected after the TOPP2-RA solve. */
    expect_status(copp_scp_solver_copp3_socp(solver, scene->instance, scene->constraints, none, 0,
                                             scene->options, scp_options(), 1, &result),
                  COPP_STATUS_SOLVER_INVALID_INPUT, "copp_scp_solver_copp3_socp");
    expect(is_empty(result), "no result after a failure");
    {
        struct CoppVecF64 kept = reference(solver, &present);
        expect(present && same_values(kept, a), "the reference stays after a failure");
        copp_vec_f64_free(kept);
        copp_scp_result_free(last_result(solver, &present));
        expect(!present, "still no result");
    }
    expect_ok(copp_scp_solver_copp3_socp(solver, scene->instance, scene->constraints, NULL, 0,
                                         scene->options, scp_options(), 1, &fastest),
              "copp_scp_solver_copp3_socp");
    result = stale_result();
    expect_status(copp_scp_solver_copp3_socp(solver, scene->instance, scene->constraints, none, 0,
                                             scene->options, scp_options(), 1, &result),
                  COPP_STATUS_SOLVER_INVALID_INPUT, "copp_scp_solver_copp3_socp");
    {
        struct CoppScpResult last = last_result(solver, &present);
        expect(present && same_result(last, fastest), "the last result stays");
        copp_scp_result_free(last);
    }

    expect_ok(copp_scp_solver_clone(solver, &copy), "copp_scp_solver_clone");
    expect_ok(copp_scp_solver_copp3_socp(copy, scene->instance, scene->constraints, feasibility, 1,
                                         scene->options, scp_options(), 1, &other),
              "copp_scp_solver_copp3_socp");
    expect(!same_profile(other.profile, fastest.profile), "a feasibility solve differs");
    {
        struct CoppVecF64 kept = reference(copy, &present);
        struct CoppVecF64 original = reference(solver, &present);
        struct CoppScpResult last = last_result(solver, &present);
        expect(same_values(kept, other.profile.a), "the copy follows its own profile");
        expect(same_values(original, fastest.profile.a) && same_result(last, fastest),
               "the original keeps its state");
        copp_scp_result_free(last);
        copp_vec_f64_free(original);
        copp_vec_f64_free(kept);
    }
    /* Without objectives, the solve minimizes those of the solver again. */
    result = stale_result();
    expect_ok(copp_scp_solver_copp3_socp(copy, scene->instance, scene->constraints, NULL, 0,
                                         scene->options, scp_options(), 0, &result),
              "copp_scp_solver_copp3_socp");
    expect(result.profile.a.len == STATIONS, "a COPP3-SOCP profile");
    copp_scp_result_free(result);
    copp_scp_result_free(other);
    copp_scp_result_free(fastest);
    copp_vec_f64_free(a);
    copp_scp_solver_free(copy);
    copp_scp_solver_free(solver);
}

/* Wrong calls report their status and leave the outputs empty. */
static void test_wrong_calls(const struct Scene *scene)
{
    const double short_reference[STATIONS - 1] = {0.0};
    const struct CoppSliceF64 a_ref = {short_reference, STATIONS - 1};
    const struct CoppScpResult empty = {{{NULL, 0, 0}, {NULL, 0, 0}, 0, 0}, 0,
                                        COPP_SCP_STOP_REASON_ITERATION_LIMIT};
    struct CoppScpSolverSettings settings = scp_settings(scene, EMPTY, NULL, 0);
    struct CoppScpOptions options = scp_options();
    struct CoppScpResult result = stale_result();
    struct CoppVecF64 values = {NULL, 0, 0};
    struct CoppScpSolver *solver = (struct CoppScpSolver *)&values;
    bool present = true;

    settings.idx_s_final = SIZE_MAX;
    expect(copp_scp_solver_create(settings, &solver) != COPP_STATUS_OK,
           "a final station of SIZE_MAX");
    expect(solver == NULL, "no solver for a final station of SIZE_MAX");
    expect_status(copp_scp_solver_create(scp_settings(scene, a_ref, NULL, 0), &solver),
                  COPP_STATUS_SOLVER_INVALID_INPUT, "copp_scp_solver_create");
    settings = scp_settings(scene, EMPTY, NULL, 0);
    settings.has_path_regularity_tol = 1;
    settings.path_regularity_tol = -1.0;
    expect_status(copp_scp_solver_create(settings, &solver), COPP_STATUS_SOLVER_INVALID_INPUT,
                  "copp_scp_solver_create");
    settings = scp_settings(scene, EMPTY, NULL, 0);
    settings.constraints = NULL;
    expect_status(copp_scp_solver_create(settings, &solver), COPP_STATUS_NULL_POINTER,
                  "copp_scp_solver_create");
    expect_status(copp_scp_solver_create(scp_settings(scene, EMPTY, NULL, 0), NULL),
                  COPP_STATUS_NULL_POINTER, "copp_scp_solver_create");

    solver = create(scp_settings(scene, EMPTY, NULL, 0));
    options.max_iterations = 0;
    expect_status(copp_scp_solver_topp3_lp(solver, scene->instance, scene->constraints,
                                           scene->options, options, 0, &result),
                  COPP_STATUS_SOLVER_INVALID_INPUT, "copp_scp_solver_topp3_lp");
    expect(is_empty(result), "no solve allowed");
    copp_vec_f64_free(reference(solver, &present));
    expect(!present, "invalid settings are found before the TOPP2-RA solve");

    result = stale_result();
    options = scp_options();
    options.objective_rel_tol = -1.0;
    expect_status(copp_scp_solver_copp3_socp(solver, scene->instance, scene->constraints, NULL, 0,
                                             scene->options, options, 0, &result),
                  COPP_STATUS_SOLVER_INVALID_INPUT, "copp_scp_solver_copp3_socp");
    expect(is_empty(result), "a negative tolerance");

    result = stale_result();
    expect_status(copp_scp_solver_topp3_socp(solver, scene->instance, NULL, scene->options,
                                             scp_options(), 0, &result),
                  COPP_STATUS_NULL_POINTER, "copp_scp_solver_topp3_socp");
    expect(is_empty(result), "no constraint rows");
    expect_status(copp_scp_solver_topp3_socp(solver, scene->instance, scene->constraints,
                                             scene->options, scp_options(), 0, NULL),
                  COPP_STATUS_NULL_POINTER, "copp_scp_solver_topp3_socp");
    result = stale_result();
    expect_status(copp_scp_solver_topp3_lp(NULL, scene->instance, scene->constraints,
                                           scene->options, scp_options(), 0, &result),
                  COPP_STATUS_NULL_POINTER, "copp_scp_solver_topp3_lp");
    expect(is_empty(result), "no solver");
    present = true;
    expect_status(copp_scp_solver_a_ref(NULL, &present, &values), COPP_STATUS_NULL_POINTER,
                  "copp_scp_solver_a_ref");
    expect(!present && values.len == 0, "outputs cleared");
    expect_status(copp_scp_solver_a_ref(solver, NULL, &values), COPP_STATUS_NULL_POINTER,
                  "copp_scp_solver_a_ref");
    present = true;
    result = stale_result();
    expect_status(copp_scp_solver_result(NULL, &present, &result), COPP_STATUS_NULL_POINTER,
                  "copp_scp_solver_result");
    expect(!present && is_empty(result), "result outputs cleared");
    expect_status(copp_scp_solver_profile(solver, &present, NULL), COPP_STATUS_NULL_POINTER,
                  "copp_scp_solver_profile");
    {
        struct CoppScpSolver *copy = solver;
        expect_status(copp_scp_solver_clone(NULL, &copy), COPP_STATUS_NULL_POINTER,
                      "copp_scp_solver_clone");
        expect(copy == NULL, "no copy of a null solver");
    }
    copp_scp_solver_free(NULL);
    copp_scp_solver_free(solver);

    /* Releasing an empty result has no effect. */
    copp_scp_result_free(empty);
}

int main(void)
{
    struct Scene state = scene();
    test_defaults();
    test_one_solve(&state);
    test_stop_rules(&state);
    test_given_reference(&state);
    test_torque_objectives(&state);
    test_solver_state(&state);
    test_wrong_calls(&state);
    free_scene(&state);
    printf("SCP C test passed\n");
    return 0;
}
