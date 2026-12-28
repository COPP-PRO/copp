%COPP3_SOCP Third-order convex-objective SOCP example.
%
% This mirrors examples/solvers/copp3_socp.rs: the same N=1001 third-order
% path and limits as TOPP3, and one COPP3-SOCP solve of the objective
% 1.0*time + 0.1*thermal_energy through ScpSolver, which computes its
% reference profile a(s) with TOPP2-RA.

% ExampleCommon is in the folder above this one.
addpath(fileparts(fileparts(mfilename('fullpath'))));
ExampleCommon.setup_path();

% 1) Build the analytic path, the robot model, the limit set with third-order
%    limits, the path instance on the station grid, and its constraint rows.
ctx = ExampleCommon.third_order_context();

% 2) Choose the objective 1.0*time + 0.1*thermal_energy. The thermal energy
%    reads the torques of the robot, here a unit point mass per axis
%    (tau = d2q/dt2). A real robot passes its own inverse dynamics to
%    copp.Robot.
objectives = ExampleCommon.convex_objectives(ctx.dim);

% 3) Configure the backend and the outer SCP iteration. The default is one
%    third-order solve; pass max_iterations=5 for refinement.
%    amax_substitute=true uses the initial TOPP2-RA reference as a fixed upper
%    bound on a(s). Only the solves see this bound; the constraint rows do not
%    change. Pass false, the default, to keep the original bounds.
%    With the thermal energy, the cone problem is ill-conditioned near its
%    optimum, and Clarabel can stall before its default tolerances of 1e-8.
%    Tolerances of 1e-6 avoid this and change t_final by about 1e-6 s.
options = copp.solver.copp3_socp.Options( ...
    allow_almost_solved=true, ...
    tol_gap_abs=1e-6, ...
    tol_gap_rel=1e-6, ...
    tol_feas=1e-6);
options_scp = copp.solver.scp.ScpOptions(amax_substitute=true);

% 4) Solve COPP3-SOCP with ScpSolver on all stations. Both ends have
%    a = b = 0, with at most one stationary interval next to each end. Without
%    a_ref, the first solve computes the reference profile with TOPP2-RA.
solver = copp.solver.scp.ScpSolver( ...
    {ctx.instance, ctx.constraints}, ...
    idx_s_interval=ctx.idx_s_interval, ...
    objectives=objectives, ...
    a_boundary=ctx.a_boundary, ...
    b_boundary=ctx.b_boundary, ...
    num_stationary_max=ctx.num_stationary_max);
% update_reference=true would make this profile the reference of the next
% solve; objectives=... would replace the objectives for this solve only.
result = solver.copp3_socp(options, options_scp=options_scp);

% 5) Post-process the final profile: (a,b) -> t(s) -> uniform s(t).
[t_final, ~, s_t] = ExampleCommon.postprocess_topp3(ctx, result.profile);

% 6) Print a compact summary for command-line / CI usage.
ExampleCommon.print_third_order("COPP3-SOCP", ctx, t_final, result, s_t);
