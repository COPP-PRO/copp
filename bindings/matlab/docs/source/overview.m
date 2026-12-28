%% COPP for MATLAB
% COPP solves optimal path-parameterization problems. A geometric path is
% written as
%
% $$ q = q(s), \qquad s \in [s_{\min}, s_{\max}], $$
%
% where \(q\) is robot configuration and \(s\) is a scalar path coordinate. The
% solver does not change the geometric path. It computes a time law
%
% $$ s = s(t) $$
%
% so the robot traverses the path while respecting velocity, acceleration,
% torque, jerk, and user-supplied constraints. In short, COPP turns a
% geometry-space path into a feasible and optimized time schedule.
%
% The MATLAB package is named |copp|. Public code should call APIs through
% that package namespace.

%% Solver profiles
% Solvers return compact parameter-speed profiles rather than time-sampled robot
% trajectories. In second-order solvers the main output is \(a\), the squared
% parameter speed at station nodes. Third-order solvers return |copp.Profile3rd|,
% which stores the node profiles needed by the third-order interpolation
% helpers.
%
% Use the interpolation functions to convert solver output into time-domain
% data:
%
% * |copp.interpolation.s_to_t_topp2| converts a TOPP2/COPP2 profile into
%   cumulative arrival times.
% * |copp.interpolation.s_to_t_topp3| converts |copp.Profile3rd| into
%   cumulative arrival times.
% * |t_to_s_*| helpers sample the path position at requested times.

%% TOPP and COPP
% *TOPP* means time-optimal path parameterization. A TOPP solver seeks the
% shortest feasible traversal time under a selected constraint model.
%
% *COPP* means convex-objective path parameterization. COPP solvers keep the
% same path-domain constraints, but optimize convex objective terms such as
% time, linear penalties, thermal energy, or total variation of torque.
%
% The MATLAB binding exposes both second-order and third-order families:
%
% * |solver.topp2_ra| - second-order reachability-analysis TOPP.
% * |solver.reach_set2| - second-order reachable-set construction.
% * |solver.copp2_socp| - second-order Clarabel/SOCP COPP.
% * |solver.topp3_lp| and |solver.topp3_socp| - third-order Clarabel TOPP.
% * |solver.copp3_socp| - third-order COPP.
% * |solver.scp| - sequential convex programming (SCP) over a whole station
%   interval, the recommended way to solve a third-order problem.

%% Package layout
% The MATLAB API mirrors the Rust and Python structure while using MATLAB
% idioms:
%
% * |copp.Path| builds and evaluates \(q(s)\).
% * |copp.Robot| is the robot model: joints and inverse dynamics. Its
%   |track| method pairs the robot with a path on a grid of stations and
%   returns a |copp.PathInstance|.
% * |copp.LimitSet| holds the limits of one robot, such as
%   |copp.KinematicLimits| and |copp.TorqueLimits|, for any number of
%   paths.
% * |copp.Constraints| holds the constraint rows that the solvers read.
%   |PathInstance.generate_constraints| turns a limit set into these rows,
%   and rows can also be written by hand.
% * |copp.objective.*| creates objective descriptors for COPP solvers.
% * |copp.solver.<algorithm>| contains Problem, Options, Result, and solve
%   entry points.
% * |copp.interpolation.*| converts path-domain profiles into time-domain
%   samples.
% * |copp.diag.CoppError| and |copp.diag.last_error| help diagnose failures.
%
% MATLAB public station indices are 1-based. Matrices use MATLAB's natural
% column-major convention: a \(\mathrm{dim} \times N\) matrix stores one station/sample per
% column.
%
% The MATLAB binding is a workflow facade, not a one-to-one C ABI mirror. It
% prioritizes the public |Path|, |Robot|, |PathInstance|, solver, objective,
% and interpolation workflows. Raw native pointers, owned C buffers, status-code plumbing, and
% low-level debug/introspection calls are intentionally hidden unless they make
% a user-facing workflow clearer.

%% Shape glossary
% The binding deliberately uses one convention across all MATLAB entry points:
%
% * \(\mathrm{dim}\) is the robot/path dimension, equal to |robot.dim|,
%   |instance.dim|, or |path.dim|.
% * \(N\) is the number of station or query samples covered by the current call.
% * Path derivative matrices \(q\), \(q'\), \(q''\), and \(q'''\), with derivatives
%   taken with respect to \(s\), are always \(\mathrm{dim} \times N\). Column \(k\)
%   belongs to station/query sample \(k\).
% * Query vectors such as \(s\), \(a\), \(b\), \(t_s\), and \(t_\mathrm{sample}\) may be row or
%   column inputs, but profile and interpolation outputs are returned as
%   double column vectors.
% * Evaluator callbacks receive \(s\) as a \(1 \times N\) row vector and return
%   \(\mathrm{dim} \times N\) derivative matrices.
% * Per-axis limit vectors have length \(\mathrm{dim}\) and hold on every station.
%   Limits that vary along the path use |copp.Bound.piecewise|,
%   |copp.Bound.from_function|, or |copp.Bound.per_station|. Raw
%   constraint matrices are \(R \times N\), where \(R\) is the number of
%   inequality rows per station.
%
% A quick mental check: if a matrix is about robot coordinates, rows are axes
% and columns are stations. If a matrix is about raw inequalities, rows are
% inequality rows and columns are stations.

%% First complete workflow
% This example solves a compact TOPP2-RA problem. The path is \(q(s)=s\), sampled
% on seven stations. The robot starts and ends at rest, with the limits
% \(-1 \le \mathrm{d}q/\mathrm{d}t \le 1\) and
% \(-1 \le \mathrm{d}^2 q/\mathrm{d}t^2 \le 1\). The workflow is: create a
% robot model and a limit set, track the path to get a path instance, generate
% its constraint rows, and solve a problem built on them.

n = 7;
s = linspace(0.0, 1.0, n).';

robot = copp.Robot(1);
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(1, -1) ...
    .with_component_acceleration(1, -1));

% The path and its derivatives with respect to s, as dim x N matrices. Here
% dim=1 and N=n.
derivatives = struct('q', s.', 'dq', ones(1, n), 'ddq', zeros(1, n));
instance = robot.track(robot.config(), derivatives, s);
constraints = instance.generate_constraints(limits);

problem = copp.solver.topp2_ra.Problem( ...
    {instance, constraints}, ...
    idx_s_interval=[1, n], ...
    a_boundary=[0, 0]);
a = copp.solver.topp2_ra.solve(problem);
[t_final, t_s] = copp.interpolation.s_to_t_topp2(s, a);

fprintf("a shape: %d x %d, t_s shape: %d x %d\n", ...
    size(a, 1), size(a, 2), size(t_s, 1), size(t_s, 2));
summary = table(s, a, t_s, 'VariableNames', {'s', 'a', 't_s'});
disp(summary)
fprintf("Final traversal time: %.6f seconds\n", t_final);

%% Reading the rest of the documentation
% A useful learning order is:
%
% # <path.html Path Module> - choose how to represent geometry.
% # <robot_constraints.html Robot and Constraints> - build a robot model and its limits, track paths,
%   and generate station-indexed constraint rows.
% # <solvers_topp2_copp2.html TOPP2 and COPP2 Solvers> - solve the easiest full problems first.
% # <solvers_topp3_copp3.html TOPP3 and COPP3 Solvers> - add jerk-level modeling and reachability.
% # <interpolation.html Interpolation> - turn \(a(s)\) or |Profile3rd| into \(s(t)\).
% # <errors_diagnostics.html Errors and Diagnostics> - understand exceptions, expert solver statuses,
%   and verbosity.
