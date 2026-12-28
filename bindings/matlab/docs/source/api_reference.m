%% API Reference
% This page summarizes the public COPP MATLAB API. It is organized by
% package namespace and is intended as a quick map from a workflow need to the
% corresponding class or function.
%
% The package name is |copp|. All APIs below are public unless explicitly
% marked as diagnostic or advanced. The |internal| package is intentionally
% omitted.
%
% During documentation builds, each public class and function also gets a
% generated reference page under |ref/| using the help comments in the source
% file. Those pages are listed in the generated |helptoc.xml| so MATLAB's Help
% Browser and static website builds can expose per-API documentation.

%% Core package
% * |copp.version| - return the native COPP library version.
% * |copp.Path| - owned native path handle with waypoint, evaluator,
%   symbolic, CasADi, and Jet3-parametric constructors.
% * |copp.Robot| - robot model: joints, inverse dynamics, and its spaces.
% * |copp.PointMass| - inverse dynamics of a unit point mass per joint.
% * |copp.TorqueCoefficients| - joint torque matrices for consecutive stations.
% * |copp.Space| - a space of a robot, such as its configuration space.
% * |copp.LimitSet| - the limits of one robot, for any number of paths.
% * |copp.PathInstance| - a path of a robot on a station grid.
% * |copp.Constraints| - the constraint rows that solver problems read,
%   generated from a limit set or written by hand.
% * |copp.KinematicLimits|, |copp.TorqueLimits|, |copp.Bound|, and
%   |copp.SignedBound| - limit descriptions.
% * |copp.Profile3rd| - MATLAB-owned TOPP3/COPP3 profile containing
%   \(a\), \(b\), and stationary metadata.
% * |copp.Jet3| - scalar third-order automatic-differentiation value used
%   by |Path.from_parametric|.
%
% Diagnostics:
%
% * |copp.diag.Verbosity| - native diagnostic verbosity enumeration.
% * |copp.diag.CoppError|, |copp.diag.is_copp_error|, and
%   |copp.diag.last_error| - MATLAB and native diagnostic helpers.

%% Path
% |copp.Path| constructors:
%
% * |Path.from_line_segment(start, finish, ...)| - exact straight path between two points.
% * |Path.from_polyline_legs(waypoints)| - one straight path per consecutive
%   pair of columns, with cumulative arc length as the parameter.
% * |Path.from_waypoints_interpolating(waypoints, ...)| - spline path through
%   every column of a \(\mathrm{dim} \times n_\mathrm{waypoints}\) matrix;
%   |Path.from_waypoints(waypoints, ...)| is an equivalent alias.
% * |Path.from_waypoints_fitting(waypoints, tolerance=..., ...)| -
%   tolerance-bounded quintic B-spline fit that keeps the end waypoints. The
%   waypoint constructors are currently unstable.
% * |Path.from_evaluator_2nd(evaluator, dim=..., ...)| - callback path with
%   \(q(s)\), \(q'(s)\), and \(q''(s)\).
% * |Path.from_evaluator_3rd(evaluator, dim=..., ...)| - callback path with
%   \(q(s)\) through \(q'''(s)\).
% * |Path.from_parametric(formula, ...)| - pure MATLAB formula differentiated
%   through |Jet3|.
% * |Path.from_symbolic(q_expr, ...)| - Symbolic Math Toolbox formula.
% * |Path.from_casadi(q_expr, ...)| - CasADi SX/MX formula.
%
% Evaluation and lifetime:
%
% * |evaluate_q(s)| returns \(q(s)\).
% * |evaluate_up_to_2nd(s)| returns \(q(s)\), \(q'(s)\), and \(q''(s)\).
% * |evaluate_up_to_3rd(s)| returns \(q(s)\), \(q'(s)\), \(q''(s)\), and \(q'''(s)\).
% * |smoothing_report()| returns the fitting diagnostics of a
%   |from_waypoints_fitting| path, or |[]| for other paths.
% * |release| explicitly releases the native handle; |delete| also releases
%   it during ordinary MATLAB cleanup.

%% Robot, limit sets, path instances, and constraints
% |copp.Robot| is the robot model:
%
% * |Robot(dim)| creates a robot model without joint torques. Torque limits
%   and automatic computation of torque coefficients require inverse dynamics.
%   |Robot(dim, InverseDynamics=PointMass(dim))| gives a unit point mass per
%   joint, |tau = ddq|, and |Robot(dim, InverseDynamics=F)| uses the joint
%   torques |tau = F(q, dq, ddq)|.
% * |config()| returns the configuration space, the joint positions \(q\),
%   as a |copp.Space|.
% * |track(space, path, s)| returns a |PathInstance| for a |Path| or a struct
%   of derivatives on the stations \(s\). The option |idx_s_start| numbers
%   the first station, for a further batch of the same path, and
%   |path_regularity_tol| sets the tolerance of the path-regularity check.
%
% |copp.LimitSet| holds the limits of one robot and serves any number of
% paths:
%
% * |LimitSet(robot)| creates an empty limit set.
% * |add_kinematic(space, limits)| adds |KinematicLimits| on a space, and
%   |add_dynamic(limits)| adds |TorqueLimits|. Both check the values at once.
% * |copy()| returns an independent copy.
%
% |copp.PathInstance| is a tracked path; it does not change:
%
% * |dim|, |len|, |s|, |idx_s_start|, and |source| describe its stations.
% * |generate_constraints(limits)| returns the |Constraints| of a limit set
%   on all its stations.
% * |eval(space, s)| evaluates the path and its first three derivatives.
% * |path_regularity_tol| is the tolerance set by |track|, and
%   |check_path_regularity| checks a range of stations.
%
% |copp.Constraints| holds the constraint rows that the solvers read:
%
% * |add_limits(limits, instance)| adds the rows of another limit set, or of
%   a further batch of stations that starts right after the last one.
% * |append_s(s)| appends strictly increasing stations, and
%   |add_raw_constraint_1st|, |add_raw_constraint_2nd|, and
%   |add_raw_constraint_3rd| add path-domain inequalities written by hand.
% * |pop_front_n|, |pop_back_n|, |pop_front_until|, |pop_back_until|, and
%   |clear| remove stations for reuse or receding-horizon workflows.
%
% Problems take |{instance, constraints}|. You may pass |constraints| alone
% when no objective uses torque or when you supply |torque_coefficients|
% to a problem that accepts them. SCP obtains torques from the instance.
% The |path_regularity_tol| option overrides the instance tolerance for one problem.
%
% Limits:
%
% * |KinematicLimits().with_component_velocity(max, min)|, and likewise
%   |with_component_acceleration| and |with_component_jerk|, bound
%   \(\mathrm{min}_i \le \mathrm{d}^k q_i/\mathrm{d}t^k \le \mathrm{max}_i\)
%   for \(k = 1, 2, 3\).
% * |TorqueLimits().with_torque(max, min)| bounds
%   \(\mathrm{min}_i \le \tau_i \le \mathrm{max}_i\).
% * |Bound(v)|, |Bound.piecewise(breaks, values)|, |Bound.from_function(f)|,
%   and |Bound.per_station(M)| give one side of a limit;
%   |SignedBound(max, min)| and |SignedBound.symmetric(L)| give both sides.
%
% Station queries and constraint audits of |PathInstance| and |Constraints|:
%
% * |len|, |is_empty|, |idx_s_range|, |s_values|, and |amax_values| describe
%   the stored stations.
% * |exceed_topp2(a, ...)| returns the maximum first- and second-order
%   violations of a TOPP2 profile.
% * |exceed_topp3(a, b, ...)| or |exceed_topp3(profile, ...)| returns the
%   maximum first-, second-, and nonlinear third-order violations of a TOPP3
%   profile.

%% Objective descriptors
% Objective descriptors are lightweight MATLAB structs created by factory
% functions in |copp.objective|.
%
% * |time(weight)| - traversal-time objective.
% * |linear(weight, alpha, beta)| - linear profile objective.
% * |thermal_energy(weight, normalize)| - torque-energy style objective.
% * |total_variation_torque(weight, normalize)| - torque total-variation
%   objective for COPP2-SOCP and COPP3-SOCP.
%
% COPP2 linear objectives use \(\alpha\) length \(s_\mathrm{len}\) and \(\beta\) length
% \(s_\mathrm{len}-1\). COPP3 linear objectives use node-based \(\alpha\) and \(\beta\) payloads
% aligned with the third-order profile length. For |thermal_energy| and
% |total_variation_torque|, COPP2 and COPP3 problems use the inverse dynamics
% of a |PathInstance| or explicit |torque_coefficients|. To obtain the latter,
% call |instance.torque_coefficients()| for all stations,
% |instance.torque_coefficients(first, last)| for a closed interval, or
% |copp.TorqueCoefficients(first, A, B, G)| for user-supplied matrices.

%% Clarabel options and diagnostics
% Clarabel-backed solvers share |copp.clarabel.Options| and
% |copp.clarabel.Settings|. Clarabel-backed solver namespaces also re-export
% solver-local aliases such as |copp.solver.copp3_socp.ClarabelOptions|.
%
% * |copp.clarabel.Options| controls native verbosity, accepted solver-status
%   policy, and optional raw Clarabel settings.
% * |copp.clarabel.Settings| exposes advanced numerical settings such as
%   tolerances, iteration limits, time limits, and direct-solver policy.
% * |copp.clarabel.DirectSolveMethod| selects the direct KKT solver method when
%   Clarabel supports that choice.
%
% Normal |solve| functions return an accepted profile or raise. Expert
% |solve_expert| functions return Result objects with solver status, raw
% vectors, residuals, timing, objective value, objective terms, and linear
% solver metadata.

%% Second-order solvers
% TOPP2 and COPP2 operate on the scalar node profile
% \(a = (ds/dt)^2\).
% Solver namespaces that return second-order profiles re-export |s_to_t|,
% |t_to_s|, and |a_to_b| as local aliases for the global interpolation helpers.
%
% * |copp.solver.topp2_ra.Problem|, |Options|, and |solve| - time-optimal
%   reachability-analysis TOPP2.
% * |copp.solver.reach_set2.Problem|, |Options|, |ReachSet|,
%   |backward|, and |bidirectional| - reachable interval construction.
% * |copp.solver.copp2_socp.Problem|, |Options|, |Result|, |solve|, and
%   |solve_expert| - Clarabel/SOCP COPP2.

%% Third-order solvers
% TOPP3 and COPP3 operate on |Profile3rd|, which stores node profiles \(a\) and
% \(b\) plus stationary metadata.
% Solver namespaces that return third-order profiles re-export |Profile3rd|,
% |s_to_t|, and |t_to_s| as local aliases for the global profile/interpolation
% helpers.
%
% * |copp.solver.topp3.Problem| - shared descriptor accepted by TOPP3
%   solvers. For COPP3, construct the chosen solver's |Problem| subclass
%   with the objective descriptors.
% * |copp.solver.topp3_lp.Problem|, |Options|, |Result|, |solve|, and
%   |solve_expert| - Clarabel/LP TOPP3.
% * |copp.solver.topp3_socp.Problem|, |Options|, |Result|, |solve|, and
%   |solve_expert| - Clarabel/SOCP TOPP3.
% * |copp.solver.copp3_socp.Problem|, |Options|, |Result|, |solve|, and
%   |solve_expert| - Clarabel/SOCP COPP3.
%
% * |copp.solver.scp.ScpSolver|, |ScpOptions|, and |ScpResult| -
%   sequential convex programming (SCP) over a whole station interval, the
%   recommended way to solve a third-order problem. Its methods |topp3_lp|,
%   |topp3_socp|, and |copp3_socp| choose the algorithm of each solve.
%
% Third-order Problem classes accept an optional |b_linearization| for
% adaptive linearization around a solved profile.
% Every third-order Problem class also accepts an optional |amax_substitute|,
% which replaces the first-order bounds \(a \le a_\mathrm{max}\) of the problem
% with one value per station.

%% Interpolation
% Interpolation helpers convert solver profiles into time-domain samples.
%
% TOPP2:
%
% * |s_to_t_topp2(s,a, ...)| - cumulative arrival times.
% * |a_to_b_topp2(s,a)| - interval accelerations from node profile \(a\).
% * |t_to_s_topp2_uniform(s,a,t_s,dt, ...)| - uniform time-grid samples.
% * |t_to_s_topp2_samples(s,a,t_s,t_sample)| - explicit time samples.
% * |t_to_s_topp2| - compatibility wrapper around uniform/sample helpers.
%
% TOPP3:
%
% * |s_to_t_topp3(s,profile, ...)| - cumulative arrival times for
%   |Profile3rd|.
% * |t_to_s_topp3_uniform|, |t_to_s_topp3_samples|, and |t_to_s_topp3| -
%   third-order time-to-path sampling helpers.
% * |Profile3rd.force_positive_a(s, ...)| - attempt local repairs of interpolated
%   \(a(s)\) and return the adjusted profile copy and a success flag.

%% Optional dependencies
% The core MATLAB binding does not require Symbolic Math Toolbox or CasADi.
% Only the corresponding path constructors require those packages:
%
% * |Path.from_symbolic| requires Symbolic Math Toolbox.
% * |Path.from_casadi| requires CasADi on the MATLAB path.
%
% |Path.from_parametric| uses the bundled |Jet3| helper and does not require
% an external automatic-differentiation package.

%% See Also
% |copp.Path|, |copp.Robot|, |copp.LimitSet|,
% |copp.PathInstance|, |copp.Constraints|, |copp.Profile3rd|,
% |copp.solver.topp2_ra.solve|, |copp.solver.copp3_socp.solve|,
% |copp.interpolation.s_to_t_topp2|
