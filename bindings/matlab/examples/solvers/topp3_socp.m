%TOPP3_SOCP Third-order SOCP path parameterization example.
%
% This mirrors examples/solvers/topp3_socp.rs: N=1001 samples of the 3-axis
% path, velocity/acceleration/jerk limits in [-1,1], and one TOPP3-SOCP solve
% through ScpSolver, which computes its reference profile a(s) with TOPP2-RA.

% ExampleCommon is in the folder above this one.
addpath(fileparts(fileparts(mfilename('fullpath'))));
ExampleCommon.setup_path();

% 1) Build the analytic path, the robot model, the limit set with third-order
%    limits, the path instance on the station grid, and its constraint rows.
ctx = ExampleCommon.third_order_context();

% 2) Configure the backend and the outer SCP iteration. The default is one
%    third-order solve; pass max_iterations=5 for refinement.
%    amax_substitute=true uses the initial TOPP2-RA reference as a fixed upper
%    bound on a(s). Only the solves see this bound; the constraint rows do not
%    change. Pass false, the default, to keep the original bounds.
options = copp.solver.topp3_socp.Options(allow_almost_solved=true);
options_scp = copp.solver.scp.ScpOptions(amax_substitute=true);

% 3) Solve TOPP3-SOCP with ScpSolver on all stations. Both ends have
%    a = b = 0, with at most one stationary interval next to each end. Without
%    a_ref, the first solve computes the reference profile with TOPP2-RA.
solver = copp.solver.scp.ScpSolver( ...
    {ctx.instance, ctx.constraints}, ...
    idx_s_interval=ctx.idx_s_interval, ...
    a_boundary=ctx.a_boundary, ...
    b_boundary=ctx.b_boundary, ...
    num_stationary_max=ctx.num_stationary_max);
% update_reference=true would make this profile the reference of the next solve.
result = solver.topp3_socp(options, options_scp=options_scp);

% 4) Post-process the final profile: (a,b) -> t(s) -> uniform s(t).
[t_final, ~, s_t] = ExampleCommon.postprocess_topp3(ctx, result.profile);

% 5) Print a compact summary for command-line / CI usage.
ExampleCommon.print_third_order("TOPP3-SOCP", ctx, t_final, result, s_t);
