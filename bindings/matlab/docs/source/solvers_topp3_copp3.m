%% TOPP3 and COPP3 Solvers
% Third-order solvers add jerk-level feasibility and return
% |copp.Profile3rd| objects. A |Profile3rd| stores the node profiles and
% stationary-prefix metadata needed by the third-order interpolation helpers.
% User code usually treats it as an opaque solver result: pass it to
% |copp.interpolation.s_to_t_topp3| or inspect its public fields when
% comparing solver output.
%
% Shape summary:
%
% * Station vector \(s\) has length \(N\) and may be row or column input.
% * Path derivative matrices \(q(s)\), \(q'(s)\), \(q''(s)\), and \(q'''(s)\) are \(\mathrm{dim} \times N\).
% * |a_linearization| may be \(1 \times N\) or \(N \times 1\) and is stored as an \(N \times 1\)
%   column inside Problem objects. The optional |b_linearization| and
%   |amax_substitute| follow the same convention and are empty by default.
% * |Profile3rd.a| and |Profile3rd.b| are \(s_\mathrm{len} \times 1\) columns.

%% Which third-order solver should I use?
% * |solver.scp.ScpSolver| is the recommended way to solve a third-order
%   problem. Each method selects a backend and performs one third-order
%   solve by default.
% * |solver.topp3_lp.solve| solves a third-order TOPP linear program through
%   Clarabel.
% * |solver.topp3_socp.solve| solves a third-order TOPP conic formulation.
% * |solver.copp3_socp.solve| optimizes convex objectives through Clarabel.

%% Lazy linearization
% Third-order Problem objects store MATLAB-owned descriptors. They do not
% linearize the third-order constraints during construction. Each |solve| call
% linearizes them around the selected |a_linearization| profile and only reads
% the rows of the |Constraints| object; the linearized rows
% are not stored. Rebuild Problem descriptors after changing the rows or the
% linearization profile.

%% Build a shared third-order path instance
% The robot model has two joints with velocity, acceleration, and jerk limits
% \(-100 \le \mathrm{d}^k q_i/\mathrm{d}t^k \le 100\) for \(k = 1, 2, 3\). It
% tracks the straight line \(q(s) = (s, 2s)\), given by its derivatives with
% respect to \(s\); jerk limits need the third derivative |dddq|. Each joint is
% a unit point mass, |copp.PointMass(2)|, so its torque is
% \(\tau_i = \mathrm{d}^2 q_i/\mathrm{d}t^2\); the thermal-energy objectives
% below read them.

n = 7;
s = linspace(0.0, 1.0, n).';
scales = [1; 2];

robot = copp.Robot(2, InverseDynamics=copp.PointMass(2));
upper = 100.0 * ones(robot.dim, 1);
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(upper, -upper) ...
    .with_component_acceleration(upper, -upper) ...
    .with_component_jerk(upper, -upper));
derivatives = struct( ...
    'q', scales .* s.', ...
    'dq', repmat(scales, 1, n), ...
    'ddq', zeros(2, n), ...
    'dddq', zeros(2, n));
instance = robot.track(robot.config(), derivatives, s);
constraints = instance.generate_constraints(limits);

a_linearization = ones(n, 1);

%% Sequential convex programming
% The jerk rows of a third-order problem are linear only around a reference
% profile. If you omit |a_ref|, the first call to |copp.solver.scp.ScpSolver|
% computes the reference with TOPP2-RA on the same rows and stations.
% Each call performs one third-order solve by default. Increase |max_iterations|
% to allow further solves around each new profile.
% The methods |topp3_lp|, |topp3_socp|, and
% |copp3_socp| choose the algorithm of each call.
%
% The constructor takes the rows, as |{instance, constraints}|, and by name
% the station interval, the boundary values, the objectives of the COPP3
% calls, and an optional reference |a_ref|. By default it plans all stations
% from rest to rest. The solver keeps the reference between calls, so that
% one path can be planned with several algorithms in turn:
%
% * The first call without a reference computes it with TOPP2-RA and keeps
%   it, also when the third-order solve fails afterwards.
% * With |update_reference=true|, the profile of a successful call becomes
%   the new reference. Otherwise the reference stays as it is.
% * |copp3_socp| minimizes the objectives of the solver, or
%   the objectives given to that call only.
% * Each call returns a |copp.solver.scp.ScpResult|: the profile of its
%   last third-order solve, the number of third-order solves, and the rule
%   that stopped the run. The |result| property returns it again later.

scp_solver = copp.solver.scp.ScpSolver({instance, constraints});
fastest = scp_solver.topp3_socp( ...
    options_scp=copp.solver.scp.ScpOptions(max_iterations=5), ...
    update_reference=true);
smooth = scp_solver.copp3_socp(objectives={
    copp.objective.time(1.0)
    copp.objective.thermal_energy(0.1, ones(instance.dim, 1))
});

fprintf("SCP TOPP3-SOCP: %d solves, stop reason %s, max(a)=%.6f\n", ...
    fastest.iterations, fastest.stop_reason, max(fastest.profile.a));
fprintf("SCP COPP3-SOCP: %d solve, max(a)=%.6f\n", ...
    smooth.iterations, max(smooth.profile.a));

%%
% |copp.solver.scp.ScpOptions| sets the outer iteration:
%
% * |max_iterations| (default 1) is the largest number of third-order solves
%   of a run. The default solves once around the reference.
% * |objective_rel_tol| (default \(10^{-4}\)) compares the objective values
%   \(J_\mathrm{old}\) and \(J_\mathrm{new}\) of two consecutive solves.
%   They are a hit when
%   \(\lvert J_\mathrm{new} - J_\mathrm{old} \rvert \le \varepsilon
%   \max(\lvert J_\mathrm{old} \rvert, \lvert J_\mathrm{new} \rvert)\),
%   where \(\varepsilon\) is |objective_rel_tol|. |[]| turns the comparison
%   off.
% * |consecutive_hits| (default 1) hits in a row stop the run with the stop
%   reason |"objective_tolerance"|; otherwise it stops after |max_iterations|
%   solves with |"iteration_limit"|. Neither proves that the profile is
%   optimal.
% * |amax_substitute| (default |false|) reads the initial reference as the
%   first-order upper bounds \(a_k \le a_k^{\max}\) in every solve, like the
%   |amax_substitute| argument of the third-order Problem classes.
%
% Each method compares the objective that its algorithm minimizes; its help
% says which. A failed solve raises an error, and the run never returns the
% profile of an earlier solve instead.
%
% To linearize around a profile of your own and solve a single step, give
% that profile as |a_linearization| to a third-order Problem class, as the
% following sections do.

%% TOPP3-LP and TOPP3-SOCP

lp_problem = copp.solver.topp3_lp.Problem( ...
    {instance, constraints}, ...
    a_linearization, ...
    idx_s_start=1, ...
    a_boundary=[0, 0], ...
    b_boundary=[0, 0], ...
    num_stationary_max=1);
profile_lp = copp.solver.topp3_lp.solve(lp_problem);

socp_problem = copp.solver.topp3_socp.Problem( ...
    {instance, constraints}, ...
    a_linearization, ...
    idx_s_start=1, ...
    a_boundary=[0, 0], ...
    b_boundary=[0, 0], ...
    num_stationary_max=1);
profile_socp = copp.solver.topp3_socp.solve(socp_problem);

fprintf("TOPP3-LP max(a)=%.6f, TOPP3-SOCP max(a)=%.6f\n", ...
    max(profile_lp.a), max(profile_socp.a));
fprintf("TOPP3 profile shapes a/b: %d x %d / %d x %d\n", ...
    size(profile_lp.a, 1), size(profile_lp.a, 2), ...
    size(profile_lp.b, 1), size(profile_lp.b, 2));

%% Adaptive linearization around a solved profile
% By default every third-order row of station \(k\) is linearized at
% \(\max(a_\mathrm{lin}(k), a_\mathrm{floor})\), where |a_linearization(k)|
% gives the reference and |a_linearization_floor| sets the lower bound on
% the anchor. Passing |b_linearization| as well selects adaptive
% linearization: each row is anchored where it is nearly active at the
% feasible state \((a_\mathrm{lin}, b_\mathrm{lin})\), so a slack row is
% anchored high and a tight one stays near the state. Both vectors must have
% the same length and come from one previously solved third-order
% |Profile3rd|; the \(b\) of a TOPP2 profile is discretized differently and
% must not be used.
%
% Prefer this mode when \(a\) spans a wide range, especially near zero.
% For finite, distinct jerk bounds on an axis, direct linearization gives
% \(a(k) \le 3 \max(a_\mathrm{lin}(k), a_\mathrm{floor})\). On
% profiles well away from zero the default direct mode is cheaper and nearly
% identical. Every third-order Problem class accepts |b_linearization|.

refined_problem = copp.solver.topp3_lp.Problem( ...
    {instance, constraints}, ...
    max(profile_lp.a, 0), ...
    idx_s_start=1, ...
    a_boundary=[0, 0], ...
    b_boundary=[0, 0], ...
    num_stationary_max=1, ...
    b_linearization=profile_lp.b);
profile_refined = copp.solver.topp3_lp.solve(refined_problem);

fprintf("Refined TOPP3-LP max(a)=%.6f\n", max(profile_refined.a));

%% Substituting the first-order bounds
% |amax_substitute| replaces the first-order bounds \(a \le a_\mathrm{max}\)
% of the rows on the stations of the problem, one value per station: entry
% \(k\) bounds station |idx_s_start + k - 1|. A common choice is a TOPP2-RA
% profile of the same rows, which tightens the linearized third-order rows.
% Only the problem uses the values: the rows do not change, and
% |exceed_topp3| keeps checking the bounds of the rows. Values must be
% nonnegative; |Inf| leaves a station unbounded. Every third-order Problem
% class accepts |amax_substitute|.

a_topp2 = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem(constraints));
substituted_problem = copp.solver.topp3_lp.Problem( ...
    {instance, constraints}, ...
    a_topp2, ...
    idx_s_start=1, ...
    a_boundary=[0, 0], ...
    b_boundary=[0, 0], ...
    num_stationary_max=1, ...
    amax_substitute=a_topp2);
profile_substituted = copp.solver.topp3_lp.solve(substituted_problem);

fprintf("TOPP3-LP with amax_substitute max(a)=%.6f\n", max(profile_substituted.a));

%% COPP3-SOCP
% COPP3 linear objectives, if used, require both alpha and beta to have length
% s_len. Torque objectives take |{instance, constraints}| or constraints
% with |torque_coefficients|. Each normalize vector has one entry per torque row.

objectives = {
    copp.objective.time(1.0)
    copp.objective.thermal_energy(0.1, ones(instance.dim, 1))
};
copp3_problem = copp.solver.copp3_socp.Problem( ...
    {instance, constraints}, ...
    objectives, ...
    a_linearization, ...
    idx_s_start=1, ...
    a_boundary=[0, 0], ...
    b_boundary=[0, 0], ...
    num_stationary_max=1);
profile_copp3 = copp.solver.copp3_socp.solve(copp3_problem);
result_copp3 = copp.solver.copp3_socp.solve_expert(copp3_problem);

fprintf("COPP3-SOCP status=%s, objective=%.6f\n", ...
    result_copp3.solver_status, result_copp3.objective_value);

%% Positive-a repair and constraint audit
% If rounding makes interpolated \(a(s)\) reach or cross zero inside a motion
% interval, use |Profile3rd.force_positive_a(s)| before time integration.
% Zero parameter speed at a start or end station is valid. The method returns an adjusted
% copy and a logical flag. A |false| flag indicates that an interval could
% not be repaired. Check the copy with |Constraints.exceed_topp3| for the maximum
% first-order, second-order, and original nonlinear third-order violations.
% Values \(\le 0\) are feasible.

[profile_safe, repaired] = profile_socp.force_positive_a(s);
[exceed_1st, exceed_2nd, exceed_3rd] = constraints.exceed_topp3(profile_safe);
fprintf("force_positive_a succeeded=%d, max violations: %.3g / %.3g / %.3g\n", ...
    repaired, exceed_1st, exceed_2nd, exceed_3rd);

%% Interpolate a Profile3rd

[t_final, t_s] = copp.interpolation.s_to_t_topp3(s, profile_socp);
profile_table = table(s, profile_socp.a, profile_socp.b, t_s, ...
    'VariableNames', {'s', 'a', 'b', 't_s'});
disp(head(profile_table))
fprintf("TOPP3-SOCP final traversal time: %.6f seconds\n", t_final);

%% Expert results
% |topp3_lp.solve_expert|, |topp3_socp.solve_expert|, and
% |copp3_socp.solve_expert| return Result objects with raw Clarabel vectors,
% solver status, iteration count, residuals, objective terms, and linear-solver
% metadata. Use them for diagnostics; use normal |solve| functions when you
% only need an accepted |Profile3rd|.
