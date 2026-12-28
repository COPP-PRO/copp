/**
 * @file test_headers.c
 * @brief Compile-only smoke test for split COPP C headers.
 */

#include <stddef.h>

#include "copp/core.h"
#include "copp/path.h"
#include "copp/robot.h"
#include "copp/formulation.h"
#include "copp/interpolation.h"
#include "copp/topp2.h"
#include "copp/copp2.h"
#include "copp/topp3.h"
#include "copp/copp3.h"
#include "copp/copp.h"

#if defined(__cplusplus) && __cplusplus >= 201103L
#define COPP_STATIC_ASSERT_ENUM_I32(T) static_assert(sizeof(enum T) == 4 && sizeof(T) == 4, #T " must be 32-bit")
#define COPP_STATIC_ASSERT(cond, name) static_assert(cond, #name)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define COPP_STATIC_ASSERT_ENUM_I32(T) _Static_assert(sizeof(enum T) == 4 && sizeof(T) == 4, #T " must be 32-bit")
#define COPP_STATIC_ASSERT(cond, name) _Static_assert(cond, #name)
#else
#define COPP_STATIC_ASSERT_ENUM_I32(T) typedef char copp_assert_##T[(sizeof(enum T) == 4 && sizeof(T) == 4) ? 1 : -1]
#define COPP_STATIC_ASSERT(cond, name) typedef char copp_assert_##name[(cond) ? 1 : -1]
#endif

COPP_STATIC_ASSERT_ENUM_I32(CoppStatus);
COPP_STATIC_ASSERT_ENUM_I32(CoppVerbosity);
COPP_STATIC_ASSERT_ENUM_I32(CoppMatrixLayout);
COPP_STATIC_ASSERT_ENUM_I32(CoppClarabelDirectSolveMethod);
COPP_STATIC_ASSERT_ENUM_I32(CoppClarabelSolverStatus);
COPP_STATIC_ASSERT_ENUM_I32(CoppPathOutOfRangeMode);
COPP_STATIC_ASSERT_ENUM_I32(CoppPathParametrization);
COPP_STATIC_ASSERT_ENUM_I32(CoppObjectiveKind);
COPP_STATIC_ASSERT_ENUM_I32(CoppScpStopReason);
COPP_STATIC_ASSERT_ENUM_I32(CoppBoundKind);

COPP_STATIC_ASSERT(COPP_BOUND_KIND_NONE == 0 && COPP_BOUND_KIND_CONSTANT == 1 &&
                       COPP_BOUND_KIND_PER_COMPONENT == 2 && COPP_BOUND_KIND_PIECEWISE == 3 &&
                       COPP_BOUND_KIND_FUNCTION == 4 && COPP_BOUND_KIND_PER_STATION == 5,
                   bound_kind_values);
COPP_STATIC_ASSERT(offsetof(struct CoppSpace, robot) == 0 && offsetof(struct CoppSpace, index) == 8,
                   space_layout);

/* Every problem descriptor starts with the path instance and the constraint rows it reads. */
COPP_STATIC_ASSERT(offsetof(struct Topp2Problem, instance) == 0 &&
                       offsetof(struct Topp2Problem, constraints) == sizeof(void *),
                   topp2_problem_rows);
COPP_STATIC_ASSERT(offsetof(struct Copp2Problem, instance) == 0 &&
                       offsetof(struct Copp2Problem, constraints) == sizeof(void *),
                   copp2_problem_rows);
COPP_STATIC_ASSERT(offsetof(struct Topp3Problem, instance) == 0 &&
                       offsetof(struct Topp3Problem, constraints) == sizeof(void *),
                   topp3_problem_rows);
COPP_STATIC_ASSERT(offsetof(struct Copp3Problem, instance) == 0 &&
                       offsetof(struct Copp3Problem, constraints) == sizeof(void *),
                   copp3_problem_rows);
COPP_STATIC_ASSERT(offsetof(struct CoppScpSolverSettings, instance) == 0 &&
                       offsetof(struct CoppScpSolverSettings, constraints) == sizeof(void *),
                   scp_solver_settings_rows);
/* Every problem descriptor, and the settings of an SCP solver, end with the flag of the path
 * regularity tolerance, in a byte, and the tolerance. */
COPP_STATIC_ASSERT(sizeof(((struct Topp2Problem *)0)->has_path_regularity_tol) == 1 &&
                       offsetof(struct Topp2Problem, path_regularity_tol) + sizeof(double) ==
                           sizeof(struct Topp2Problem),
                   topp2_problem_regularity_last);
COPP_STATIC_ASSERT(sizeof(((struct Copp2Problem *)0)->has_path_regularity_tol) == 1 &&
                       offsetof(struct Copp2Problem, path_regularity_tol) + sizeof(double) ==
                           sizeof(struct Copp2Problem),
                   copp2_problem_regularity_last);
COPP_STATIC_ASSERT(sizeof(((struct Topp3Problem *)0)->has_path_regularity_tol) == 1 &&
                       offsetof(struct Topp3Problem, path_regularity_tol) + sizeof(double) ==
                           sizeof(struct Topp3Problem),
                   topp3_problem_regularity_last);
COPP_STATIC_ASSERT(sizeof(((struct Copp3Problem *)0)->has_path_regularity_tol) == 1 &&
                       offsetof(struct Copp3Problem, path_regularity_tol) + sizeof(double) ==
                           sizeof(struct Copp3Problem),
                   copp3_problem_regularity_last);
COPP_STATIC_ASSERT(sizeof(((struct CoppScpSolverSettings *)0)->has_path_regularity_tol) == 1 &&
                       offsetof(struct CoppScpSolverSettings, path_regularity_tol) + sizeof(double) ==
                           sizeof(struct CoppScpSolverSettings),
                   scp_solver_settings_regularity_last);

/* SCP settings hold their flags in bytes; a result starts with its profile. */
COPP_STATIC_ASSERT(COPP_SCP_STOP_REASON_ITERATION_LIMIT == 0 &&
                       COPP_SCP_STOP_REASON_OBJECTIVE_TOLERANCE == 1,
                   scp_stop_reason_values);
COPP_STATIC_ASSERT(sizeof(((struct CoppScpOptions *)0)->has_objective_rel_tol) == 1 &&
                       sizeof(((struct CoppScpOptions *)0)->amax_substitute) == 1 &&
                       offsetof(struct CoppScpOptions, objective_rel_tol) == 2 * sizeof(size_t),
                   scp_options_layout);
COPP_STATIC_ASSERT(offsetof(struct CoppScpResult, profile) == 0 &&
                       offsetof(struct CoppScpResult, iterations) == sizeof(struct CoppProfile3rd),
                   scp_result_layout);

static CoppStatus header_inverse_dynamics(void *user_data,
                                          size_t dim,
                                          const double *q,
                                          const double *dq,
                                          const double *ddq,
                                          double *tau)
{
    (void)user_data;
    (void)q;
    (void)dq;
    for (size_t i = 0; i < dim; ++i)
    {
        tau[i] = ddq[i];
    }
    return COPP_STATUS_OK;
}

static CoppStatus header_bound(void *user_data, double s, double *out, size_t len)
{
    (void)user_data;
    for (size_t i = 0; i < len; ++i)
    {
        out[i] = 1.0 + s;
    }
    return COPP_STATUS_OK;
}

int main(void)
{
    enum CoppStatus status = COPP_STATUS_OK;
    enum CoppVerbosity verbosity = COPP_VERBOSITY_SILENT;
    struct CoppMatrixViewF64 view = COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(NULL, 0, 0);
    struct CoppSliceF64 slice = {NULL, 0};
    struct CoppSliceMutF64 mut_slice = {NULL, 0};
    struct CoppVecF64 vec = {NULL, 0, 0};
    struct CoppVecUsize usize_vec = {NULL, 0, 0};
    struct CoppMatrixF64 matrix = {NULL, 0, 0, 0};
    struct CoppPathOptions path_options = {
        5,
        0.0,
        1.0,
        COPP_PATH_OUT_OF_RANGE_MODE_ERROR,
        COPP_PATH_PARAMETRIZATION_UNIFORM,
        view,
        view,
    };
    struct CoppSliceUsize usize_slice = {NULL, 0};
    struct CoppSmoothingOptions smoothing_options = {
        1e-3,
        slice,
        usize_slice,
        slice,
        20,
        20000,
        COPP_PATH_OUT_OF_RANGE_MODE_ERROR,
    };
    struct CoppSmoothingReport smoothing_report = {{NULL, 0, 0}, 0, 0, 0, 0, 0, {NULL, 0, 0}};
    enum CoppStatus smoothing_status = COPP_STATUS_PATH_SMOOTHING;
    struct CoppRobot *robot = NULL;
    struct CoppLimitSet *limit_set = NULL;
    struct CoppPathInstance *instance = NULL;
    struct CoppConstraints *constraints = NULL;
    struct CoppTorqueCoefficients *torque_coefficients = NULL;
    struct CoppSpace space = {0, 0, 0};
    CoppInverseDynamicsFn inverse_dynamics = header_inverse_dynamics;
    CoppInverseDynamicsFn point_mass_dynamics = copp_point_mass_dynamics;
    CoppBoundFn bound_fn = header_bound;
    enum CoppBoundKind bound_kind = COPP_BOUND_KIND_NONE;
    struct CoppBound bound = {COPP_BOUND_KIND_FUNCTION, 0.0, slice, slice, header_bound, NULL, view};
    struct CoppSignedBound signed_bound = {bound, bound};
    struct CoppKinematicLimits kinematic_limits = {
        signed_bound,
        signed_bound,
        signed_bound,
    };
    struct CoppTorqueLimits torque_limits = {signed_bound};
    const double bound_values[2] = {1.0, 2.0};
    const double bound_breaks[3] = {0.0, 0.5, 1.0};
    struct CoppBound none_bound = copp_bound_none();
    struct CoppBound constant_bound = copp_bound_constant(1.0);
    struct CoppBound per_component_bound = copp_bound_per_component(bound_values, 2);
    struct CoppBound per_station_bound = copp_bound_per_station(view);
    struct CoppBound piecewise_bound = copp_bound_piecewise(bound_breaks, 3, bound_values, 2);
    struct CoppBound function_bound = copp_bound_function(header_bound, NULL);
    struct CoppSignedBound two_sided_bound =
        copp_signed_bound(constant_bound, copp_bound_constant(-1.0));
    struct CoppSignedBound symmetric_bound = copp_signed_bound_symmetric(1.0);
    struct Topp2Problem problem = {NULL, NULL, 0, 0, 0.0, 0.0};
    struct Topp2RaOptions ra_options = {1e-8, 1e-8, 1e-8, COPP_VERBOSITY_SILENT};
    struct CoppReachSet2Result reach_set = {{NULL, 0, 0}, {NULL, 0, 0}};
    struct CoppObjective objective = {
        COPP_OBJECTIVE_KIND_TIME,
        1.0,
        slice,
        slice,
        slice,
    };
    struct Copp2Problem copp2_problem = {NULL, NULL, 0, 0, 0.0, 0.0, &objective, 1, NULL};
    struct CoppProfile3rd profile3 = {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0};
    struct Topp3Problem topp3_problem = {
        NULL,
        NULL,
        0,
        slice,
        0.0,
        0.0,
        0.0,
        0.0,
        1,
        1,
        1e-10,
        slice,
        slice,
    };
    struct Copp3Problem copp3_problem = {
        NULL,
        NULL,
        0,
        slice,
        0.0,
        0.0,
        0.0,
        0.0,
        1,
        1,
        1e-10,
        &objective,
        1,
        slice,
        slice,
        NULL,
    };
    struct CoppScpOptions scp_options = {1, 1, 1e-4, 1, 0};
    enum CoppScpStopReason scp_stop_reason = COPP_SCP_STOP_REASON_OBJECTIVE_TOLERANCE;
    struct CoppScpResult scp_result = {
        {{NULL, 0, 0}, {NULL, 0, 0}, 0, 0}, 0, COPP_SCP_STOP_REASON_ITERATION_LIMIT};
    struct CoppScpSolverSettings scp_settings = {
        NULL, NULL, 0, 1, slice, 0.0, 0.0, 0.0, 0.0, 1, 1, 1e-10, &objective, 1};
    struct CoppScpSolver *scp_handle = NULL;
    enum CoppClarabelSolverStatus solver_status = COPP_CLARABEL_SOLVER_STATUS_UNSOLVED;
    struct CoppClarabelLinearSolverInfo linsolver_info;
    struct CoppClarabelSettings clarabel_settings;
    struct CoppClarabelOptions socp_options;
    struct Copp2SocpResult socp_result;
    struct Copp3SocpResult copp3_socp_result;

    (void)status;
    (void)verbosity;
    (void)slice;
    (void)mut_slice;
    (void)vec;
    (void)usize_vec;
    (void)matrix;
    (void)path_options;
    (void)usize_slice;
    (void)smoothing_options;
    (void)smoothing_report;
    (void)smoothing_status;
    (void)COPP_VERSION_MAJOR;
    (void)COPP_VERSION_MINOR;
    (void)COPP_VERSION_PATCH;
    (void)COPP_VERSION_STRING;
    (void)copp_path_from_waypoints_interpolating;
    (void)copp_path_from_waypoints;
    (void)copp_smoothing_default_options;
    (void)copp_path_from_waypoints_fitting;
    (void)copp_path_smoothing_report;
    (void)copp_smoothing_report_free;
    (void)robot;
    (void)limit_set;
    (void)instance;
    (void)constraints;
    (void)torque_coefficients;
    (void)space;
    (void)inverse_dynamics;
    (void)point_mass_dynamics;
    (void)bound_fn;
    (void)bound_kind;
    (void)kinematic_limits;
    (void)torque_limits;
    (void)none_bound;
    (void)per_component_bound;
    (void)per_station_bound;
    (void)piecewise_bound;
    (void)function_bound;
    (void)two_sided_bound;
    (void)symmetric_bound;
    (void)problem;
    (void)ra_options;
    (void)reach_set;
    (void)copp2_problem;
    (void)profile3;
    (void)topp3_problem;
    (void)copp3_problem;
    (void)scp_options;
    (void)scp_stop_reason;
    (void)scp_result;
    (void)scp_settings;
    (void)scp_handle;
    (void)objective;
    (void)solver_status;
    (void)linsolver_info;
    (void)clarabel_settings;
    (void)socp_options;
    (void)socp_result;
    (void)copp3_socp_result;
    (void)copp_version;
    (void)copp_status_message;
    (void)copp_last_error_code;
    (void)copp_last_error_message;
    (void)copp_last_error_message_len;
    (void)copp_last_error_message_copy;
    (void)copp_clear_last_error;
    (void)copp_set_last_error_message;
    (void)copp_set_last_error_message_n;
    (void)copp_vec_usize_free;
    (void)copp_profile_3rd_free;
    (void)copp_scp_default_options;
    (void)copp_scp_result_free;
    (void)copp_clarabel_default_options;
    (void)copp_clarabel_solution_to_profile_2nd;
    (void)copp_clarabel_solution_to_profile_3rd;
    (void)copp_a_to_b_2nd;
    (void)copp_s_to_t_3rd;
    (void)copp_t_to_s_uniform_3rd;
    (void)copp_t_to_s_non_uniform_3rd;
    (void)copp_force_positive_a_3rd;
    (void)copp_robot_create;
    (void)copp_point_mass_dynamics;
    (void)copp_robot_dim;
    (void)copp_robot_config;
    (void)copp_robot_track_path;
    (void)copp_robot_track_derivatives;
    (void)copp_robot_free;
    (void)copp_limit_set_create;
    (void)copp_limit_set_add_kinematic;
    (void)copp_limit_set_add_dynamic;
    (void)copp_limit_set_is_empty;
    (void)copp_limit_set_clone;
    (void)copp_limit_set_free;
    (void)copp_path_instance_set_idx_s_start;
    (void)copp_path_instance_set_path_regularity_tol;
    (void)copp_path_instance_path_regularity_tol;
    (void)copp_path_instance_dim;
    (void)copp_path_instance_source;
    (void)copp_path_instance_len;
    (void)copp_path_instance_idx_s_start;
    (void)copp_path_instance_s;
    (void)copp_path_instance_eval;
    (void)copp_path_instance_check_path_regularity;
    (void)copp_path_instance_torque_coefficients;
    (void)copp_path_instance_generate_constraints;
    (void)copp_path_instance_free;
    (void)copp_constraints_create;
    (void)copp_constraints_append_s;
    (void)copp_constraints_add_raw_1st;
    (void)copp_constraints_add_raw_2nd;
    (void)copp_constraints_add_raw_3rd;
    (void)copp_constraints_add_limits;
    (void)copp_constraints_clear;
    (void)copp_constraints_pop_front_n;
    (void)copp_constraints_pop_back_n;
    (void)copp_constraints_pop_front_until;
    (void)copp_constraints_pop_back_until;
    (void)copp_constraints_len;
    (void)copp_constraints_is_empty;
    (void)copp_constraints_idx_s_start;
    (void)copp_constraints_idx_s_end;
    (void)copp_constraints_constraint_rows;
    (void)copp_constraints_get_s;
    (void)copp_constraints_get_amax;
    (void)copp_constraints_s_vec;
    (void)copp_constraints_amax_vec;
    (void)copp_constraints_acc_constraints_at;
    (void)copp_constraints_jerk_constraints_at;
    (void)copp_constraints_exceed_topp2;
    (void)copp_constraints_exceed_topp3;
    (void)copp_constraints_free;
    (void)copp_torque_coefficients_create;
    (void)copp_torque_coefficients_idx_s_start;
    (void)copp_torque_coefficients_len;
    (void)copp_torque_coefficients_is_empty;
    (void)copp_torque_coefficients_dim;
    (void)copp_torque_coefficients_matrices;
    (void)copp_torque_coefficients_free;
    (void)topp3_lp;
    (void)topp3_lp_expert;
    (void)topp3_socp;
    (void)topp3_socp_expert;
    (void)copp3_socp;
    (void)copp3_socp_expert;
    (void)copp3_socp_result_free;
    (void)copp_scp_solver_create;
    (void)copp_scp_solver_clone;
    (void)copp_scp_solver_free;
    (void)copp_scp_solver_topp3_lp;
    (void)copp_scp_solver_topp3_socp;
    (void)copp_scp_solver_copp3_socp;
    (void)copp_scp_solver_a_ref;
    (void)copp_scp_solver_result;
    (void)copp_scp_solver_profile;
    return 0;
}
