%% Path Module
% |copp.Path| represents a geometric path \(q(s)\). Solvers read the
% constraint rows of this path through a |PathInstance|, which |Robot.track|
% creates. A |Path| is useful when the geometry
% is easier to describe as waypoints or formulas than as precomputed arrays
% of \(q\) and its derivatives \(q', q'', q'''\) with respect to \(s\).
%
% MATLAB path matrices are always \(\mathrm{dim} \times N\). Each column is one path sample.
% This is different from Python's common sample-major layout, but matches
% MATLAB column-major arrays and the C ABI's zero-copy convention.
%
% Every evaluation call treats the input \(s\) as a vector with \(N=\mathrm{numel}(s)\).
% \(s\) may be \(1 \times N\) or \(N \times 1\), but |evaluate_q|,
% |evaluate_up_to_2nd|, and |evaluate_up_to_3rd| always return \(\mathrm{dim} \times N\)
% matrices. Callback constructors are stricter: native callbacks receive \(s\)
% as \(1 \times N\) and must return \(\mathrm{dim} \times N\).

%% Choosing a path constructor
% Use the constructor that matches the source of your geometry:
%
% * |Path.from_waypoints_interpolating| for spline paths through every
%   sampled configuration. |Path.from_waypoints| is an equivalent alias.
% * |Path.from_waypoints_fitting| for smooth paths that stay within a
%   tolerance of sampled configurations without passing through interior
%   waypoints.
% * |Path.from_evaluator_2nd| when a batch callback can return \(q, q', q''\).
% * |Path.from_evaluator_3rd| when a batch callback can return
%   \(q, q', q'', q'''\).
% * |Path.from_parametric| for pure MATLAB scalar formulas using |Jet3|
%   automatic differentiation.
% * |Path.from_symbolic| when Symbolic Math Toolbox is available.
% * |Path.from_casadi| when CasADi is available and the formula already lives
%   in SX/MX form.
%
% Evaluator callbacks receive \(s\) as a \(1 \times N\) row vector and must return
% derivative matrices with shape \(\mathrm{dim} \times N\).

%% Waypoint path
% Waypoints are passed as a \(\mathrm{dim} \times n_\mathrm{waypoints}\) matrix. The path object
% owns a native handle through a MATLAB-side registry. Users never see a raw
% pointer.
%
% The derivatives with respect to \(s\) are zero at both ends by default. To
% set them, pass |start_state| and |end_state| as \(\mathrm{dim} \times K\) matrices with
% \(K = (\mathrm{order} - 1)/2\). Column \(j\) stores the \(j\)-th derivative multiplied
% by \(h^j/j!\), where \(h = (s_\mathrm{max} - s_\mathrm{min})/(n_\mathrm{waypoints} - 1)\) is the
% parameter step between adjacent waypoints.

waypoints = [ ...
    0.0, 0.5, 1.0, 1.5, 2.0; ...
    0.0, 1.0, 0.0, -1.0, 0.0];
path_wp = copp.Path.from_waypoints_interpolating( ...
    waypoints, ...
    s_range=[0, 2], ...
    order=3, ...
    out_of_range_mode="clamp");
cleanup_wp = onCleanup(@() path_wp.release());

[q_wp, dq_wp, ddq_wp] = path_wp.evaluate_up_to_2nd([0, 1, 2]);
fprintf("q_wp shape: %d x %d\n", size(q_wp, 1), size(q_wp, 2));
fprintf("Waypoint path dim: %d\n", path_wp.dim);
disp(table([0; 1; 2], q_wp(1,:).', q_wp(2,:).', ...
    'VariableNames', {'s', 'q1', 'q2'}))

%% Tolerance-fitted waypoint path
% |Path.from_waypoints_fitting| joins the waypoint columns into a reference
% polyline and approximates the selected rows with an adaptive quintic
% B-spline with \(C^4\) continuity. Each selected row deviates from the
% polyline by at most its tolerance, in input units, over every whole
% reference interval. The first and last waypoints are kept, but interior
% waypoints are generally not interpolated. |tolerance| is a scalar or one
% value per entry of |axes| (1-based rows, in |axes| order), and |parameters|
% optionally assigns the path parameter of each column.
%
% |smoothing_report| returns the selected axes, the final per-axis error
% bounds, and refinement counters, or |[]| for paths that were not fitted.
% The waypoint constructors are currently unstable: names, signatures, and
% options may change as additional waypoint path-construction algorithms are
% added.

path_fit = copp.Path.from_waypoints_fitting( ...
    waypoints, ...
    tolerance=1.0e-3, ...
    parameters=[0, 0.5, 1.0, 1.5, 2.0]);
cleanup_fit = onCleanup(@() path_fit.release());

report = path_fit.smoothing_report();
fprintf("Fitted path: %d spans after %d refinements\n", ...
    report.segments, report.refinements);
disp(table(report.axes, report.max_errors, ...
    'VariableNames', {'axis', 'max_error'}))

%% Jet3 parametric path
% |Path.from_parametric| is the lightest formula constructor. The callback is
% written as a scalar formula:
%
%   @(s) [sin(s); cos(2*s); s + 0.1*s^2]
%
% During construction and evaluation, \(s\) is a scalar |copp.Jet3| value.
% The returned |Jet3| vector carries value and derivatives through third order.

path_formula = copp.Path.from_parametric( ...
    @(s) [sin(s); cos(2*s); s + 0.1*s^2], ...
    s_range=[0, 1]);
cleanup_formula = onCleanup(@() path_formula.release());

samples = [0, 0.5, 1.0];
[q, dq, ddq, dddq] = path_formula.evaluate_up_to_3rd(samples);
fprintf("Formula evaluation q shape: %d x %d\n", size(q, 1), size(q, 2));
disp(table(samples.', q(1,:).', dq(1,:).', ddq(1,:).', dddq(1,:).', ...
    'VariableNames', {'s', 'q1', 'dq1', 'ddq1', 'dddq1'}))

%% Batch evaluator path
% If the path model already has vectorized analytic derivatives, pass a
% function handle directly. The callback below accepts \(s\) as a row vector and
% returns three \(\mathrm{dim} \times N\) matrices. This callback is batch-only: it must handle
% all \(N\) samples in one call.

eval2 = @(s) deal( ...
    [s; s.^2], ...
    [ones(size(s)); 2*s], ...
    [zeros(size(s)); 2*ones(size(s))]);
path_eval = copp.Path.from_evaluator_2nd(eval2, dim=2, s_range=[0, 1]);
cleanup_eval = onCleanup(@() path_eval.release());

out = path_eval.evaluate_up_to_2nd([0, 0.25, 0.5]);
disp(out.q)

%% Tracking a path with a robot model
% Solvers read the constraint rows that a limit set generates on a
% |PathInstance|, rather than the |Path| itself. The usual workflow is:
%
% # Build a |Path|.
% # Create a |Robot| and a |LimitSet| with its limits.
% # Call |robot.track(robot.config(), path, s)| on a station grid.
% # Call |instance.generate_constraints(limits)| and construct a solver
%   problem on |{instance, constraints}|.

n = 9;
s_grid = linspace(0, 1, n).';
robot = copp.Robot(path_formula.dim);
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(10 * ones(robot.dim, 1), -10 * ones(robot.dim, 1)) ...
    .with_component_acceleration(20 * ones(robot.dim, 1), -20 * ones(robot.dim, 1)) ...
    .with_component_jerk(50 * ones(robot.dim, 1), -50 * ones(robot.dim, 1)));
instance = robot.track(robot.config(), path_formula, s_grid);
constraints = instance.generate_constraints(limits);

fprintf("The path instance has %d stations sampled from the formula path.\n", instance.len);
fprintf("Its constraints cover the stations %d to %d.\n", constraints.idx_s_range);

%% Error and ownership notes
% |Path.release| is optional in ordinary scripts because |delete| releases the
% native handle automatically. It is useful in tests and long sessions.
%
% Callback-backed paths keep the MATLAB callback or evaluator object alive for
% as long as the native path exists. A path instance shares its path, so the
% path can be released before the instance. If a callback throws, the calling
% operation raises that MATLAB exception with its original identifier and
% message; no exception crosses the C ABI boundary.
