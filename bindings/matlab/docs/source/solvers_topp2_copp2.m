%% TOPP2 and COPP2 Solvers
% Second-order solvers read the constraint rows of a |copp.PathInstance|
% or a |copp.Constraints| object on a station grid. They return a column vector \(a\)
% sampled on the closed station interval. Convert \(a\) to arrival times with
% |copp.interpolation.s_to_t_topp2|, then sample \(s(t)\) with the
% |t_to_s_topp2_*| helpers when you need playback or plotting data.
%
% Shape summary:
%
% * Station vector \(s\) has length \(N\) and may be row or column input.
% * Path derivative matrices \(q(s)\), \(q'(s)\), and \(q''(s)\) are \(\mathrm{dim} \times N\).
% * TOPP2/COPP2 solver outputs \(a\) are \(s_\mathrm{len} \times 1\) columns.
% * TOPP2 edge accelerations from |a_to_b_topp2| have length \(s_\mathrm{len}-1\).
% * ReachSet2 stores \(a_\mathrm{min}\) and \(a_\mathrm{max}\) as \(s_\mathrm{len} \times 1\) columns.

%% Which second-order solver should I use?
% * |solver.topp2_ra.solve| returns a time-optimal profile using
%   reachability analysis. It is the recommended first solver.
% * |solver.reach_set2.backward| and |bidirectional| expose reachable
%   acceleration intervals directly.
% * |solver.copp2_socp.solve| solves convex-objective second-order problems
%   with Clarabel.
% * |solver.copp2_socp.solve_expert| returns Clarabel diagnostics.

%% Build a shared second-order path instance
% The robot model has one joint with \(-1 \le \mathrm{d}q/\mathrm{d}t \le 1\) and
% \(-1 \le \mathrm{d}^2 q/\mathrm{d}t^2 \le 1\). It tracks the path \(q(s)=s\),
% given by its derivatives with respect to \(s\). The joint is a unit point
% mass, |copp.PointMass(1)|, so its torque is
% \(\tau = \mathrm{d}^2 q/\mathrm{d}t^2\); the thermal-energy objective below
% reads it.

n = 9;
s = linspace(0.0, 1.0, n).';

robot = copp.Robot(1, InverseDynamics=copp.PointMass(1));
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(1, -1) ...
    .with_component_acceleration(1, -1));
instance = robot.track(robot.config(), ...
    struct('q', s.', 'dq', ones(1, n), 'ddq', zeros(1, n)), s);
constraints = instance.generate_constraints(limits);

%% TOPP2-RA

topp_problem = copp.solver.topp2_ra.Problem( ...
    {instance, constraints}, ...
    idx_s_interval=[1, n], ...
    a_boundary=[0, 0]);
a_topp = copp.solver.topp2_ra.solve(topp_problem);
[t_topp, ~] = copp.interpolation.s_to_t_topp2(s, a_topp);

fprintf("TOPP2-RA final time: %.6f seconds\n", t_topp);
fprintf("TOPP2-RA a shape: %d x %d\n", size(a_topp, 1), size(a_topp, 2));

%% ReachSet2
% The backward reach set stores feasible upper/lower \(a\) bounds at every
% station.

reach_problem = copp.solver.reach_set2.Problem( ...
    {instance, constraints}, ...
    idx_s_interval=[1, n], ...
    a_boundary=[0, 0]);
reach = copp.solver.reach_set2.backward(reach_problem);

fprintf("ReachSet2 a_min/a_max shapes: %d x %d / %d x %d\n", ...
    size(reach.a_min, 1), size(reach.a_min, 2), ...
    size(reach.a_max, 1), size(reach.a_max, 2));

disp(table(s, reach.a_min, reach.a_max, ...
    'VariableNames', {'s', 'a_min', 'a_max'}))

%% COPP2-SOCP
% COPP2-SOCP uses objective descriptors. This example combines traversal time
% and a small thermal-energy term.
% The thermal normalize vector has length \(\mathrm{dim}\). This example
% uses |{instance, constraints}| to compute joint torques. With constraints
% alone, pass |torque_coefficients=instance.torque_coefficients()|.
% COPP2 linear objectives, if used, require \(\alpha\) length \(s_\mathrm{len}\) and
% \(\beta\) length \(s_\mathrm{len}-1\).

objectives = {
    copp.objective.time(1.0)
    copp.objective.thermal_energy(0.05, ones(instance.dim, 1))
};
copp_problem = copp.solver.copp2_socp.Problem( ...
    {instance, constraints}, ...
    objectives, ...
    idx_s_interval=[1, n], ...
    a_boundary=[0, 0]);

a_socp = copp.solver.copp2_socp.solve(copp_problem);
result_socp = copp.solver.copp2_socp.solve_expert(copp_problem);
[t_socp, ~] = copp.interpolation.s_to_t_topp2(s, a_socp);

fprintf("COPP2-SOCP final time: %.6f seconds\n", t_socp);
fprintf("COPP2-SOCP expert status: %s, iterations=%d\n", ...
    result_socp.solver_status, result_socp.iterations);

%% Compare profiles

profile_summary = table(s, a_topp, a_socp, ...
    'VariableNames', {'s', 'topp2_ra', 'copp2_socp'});
disp(profile_summary)

%% Indexing and boundary notes
% |idx_s_interval=[1,n]| is a closed MATLAB interval. Boundary values
% |a_boundary=[0,0]| mean rest-to-rest in parameter speed. If the problem
% covers only part of the stored stations, pass the corresponding 1-based
% interval.
