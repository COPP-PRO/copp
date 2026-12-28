classdef test_topp3_lp_socp < matlab.unittest.TestCase
    %TEST_TOPP3_LP_SOCP Public examples for TOPP3-LP/SOCP non-expert usage.
    %
    % These tests intentionally use only public MATLAB APIs. They show the
    % minimum third-order workflow:
    %   1. build a robot model with velocity, acceleration, and jerk limits;
    %   2. track q/dq/ddq/dddq samples, which gives a path instance;
    %   3. construct a TOPP3 problem with an a-linearization profile;
    %   4. solve with either LP or SOCP and post-process the Profile3rd.
    %
    % TOPP3 Problem construction is a pure MATLAB descriptor step. solve()
    % linearizes the third-order constraints around the chosen a_linearization
    % and only reads the native path instance.

    methods (Test)
        function topp3_problem_validation_and_metadata(testCase)
            % Problem stores MATLAB-owned metadata and keeps a reference to the
            % path instance.
            n = 7;
            [instance, constraints, cleaner] = simple_topp3_instance(n);

            problem = copp.solver.topp3_lp.Problem( ...
                {instance, constraints}, ...
                ones(n, 1), ...
                idx_s_start=1, ...
                a_boundary=[0, 0], ...
                b_boundary=[0, 0], ...
                num_stationary_max=[1, 1]);

            testCase.verifyClass(problem, 'copp.solver.topp3_lp.Problem');
            testCase.verifyEqual(problem.s_len, n);
            testCase.verifyEqual(problem.idx_s_interval, [1, n]);
            testCase.verifyEqual(problem.a_linearization, ones(n, 1));
            testCase.verifyEqual(problem.a_boundary, [0, 0]);
            testCase.verifyEqual(problem.b_boundary, [0, 0]);
            testCase.verifyEqual(problem.num_stationary_max, [1, 1]);

            testCase.verifyError( ...
                @() copp.solver.topp3_lp.Problem({instance, constraints}, -ones(n, 1)), ...
                'copp:InvalidArgument');

            % Empty b_linearization (the default) selects direct linearization.
            testCase.verifyEmpty(problem.b_linearization);
            testCase.verifySize(problem.b_linearization, [0, 1]);
            % The native solver rejects a length mismatch at solve time.
            mismatched = copp.solver.topp3_lp.Problem( ...
                {instance, constraints}, ones(n, 1), b_linearization=zeros(n - 1, 1));
            testCase.verifyError( ...
                @() copp.solver.topp3_lp.solve(mismatched), ...
                'copp:SolverError');

            clear cleaner
        end

        function topp3_b_linearization_refines_solved_profile(testCase)
            % Re-solve around a previously solved third-order profile.
            n = 7;
            [instance, constraints, cleaner, s] = simple_topp3_instance(n);

            problem = copp.solver.topp3_lp.Problem( ...
                {instance, constraints}, ones(n, 1), num_stationary_max=1);
            profile = copp.solver.topp3_lp.solve(problem);

            refined_problem = copp.solver.topp3_lp.Problem( ...
                {instance, constraints}, max(profile.a, 0), ...
                num_stationary_max=1, ...
                b_linearization=profile.b.');
            testCase.verifyEqual(refined_problem.b_linearization, profile.b);

            refined_lp = copp.solver.topp3_lp.solve(refined_problem);
            refined_expert = copp.solver.topp3_lp.solve_expert(refined_problem);
            refined_socp = copp.solver.topp3_socp.solve(refined_problem);

            verify_topp3_profile(testCase, refined_lp, n);
            testCase.verifyTrue(refined_expert.has_profile);
            verify_topp3_profile(testCase, refined_expert.profile, n);
            verify_topp3_profile(testCase, refined_socp, n);
            testCase.verifyGreaterThan(copp.interpolation.s_to_t_topp3(s, refined_lp), 0.0);

            clear cleaner
        end

        function topp3_lp_solves_minimal_profile(testCase)
            % TOPP3-LP returns a Profile3rd accepted by interpolation helpers.
            n = 7;
            [instance, constraints, cleaner, s] = simple_topp3_instance(n);

            problem = copp.solver.topp3_lp.Problem( ...
                {instance, constraints}, ...
                ones(n, 1), ...
                idx_s_start=1, ...
                a_boundary=[0, 0], ...
                b_boundary=[0, 0], ...
                num_stationary_max=1);
            options = copp.solver.topp3_lp.Options();

            profile = copp.solver.topp3_lp.solve(problem, options);
            [t_final, t_s] = copp.interpolation.s_to_t_topp3(s, profile);

            verify_topp3_profile(testCase, profile, n);
            testCase.verifyGreaterThan(t_final, 0.0);
            testCase.verifyEqual(t_s(1), 0.0, AbsTol=1.0e-12);
            testCase.verifyEqual(t_s(end), t_final, AbsTol=1.0e-10);

            clear cleaner
        end

        function topp3_lp_expert_returns_diagnostics(testCase)
            % Expert mode exposes raw Clarabel vectors plus accepted profile.
            n = 7;
            [instance, constraints, cleaner] = simple_topp3_instance(n);

            problem = copp.solver.topp3_lp.Problem( ...
                {instance, constraints}, ones(n, 1), ...
                idx_s_start=1, a_boundary=[0, 0], b_boundary=[0, 0], ...
                num_stationary_max=1);

            result = copp.solver.topp3_lp.solve_expert(problem);

            testCase.verifyClass(result, 'copp.solver.topp3_lp.Result');
            testCase.verifyTrue(result.has_profile);
            verify_topp3_profile(testCase, result.profile, n);
            testCase.verifyEqual(result.solver_status, "solved");
            testCase.verifyTrue(isstruct(result.linsolver));
            testCase.verifyTrue(isfield(result.linsolver, 'method'));

            clear cleaner
        end

        function topp3_socp_solves_minimal_profile(testCase)
            % TOPP3-SOCP uses the same descriptor shape and Profile3rd result.
            n = 7;
            [instance, constraints, cleaner, s] = simple_topp3_instance(n);

            problem = copp.solver.topp3_socp.Problem( ...
                {instance, constraints}, ...
                ones(n, 1), ...
                idx_s_start=1, ...
                a_boundary=[0, 0], ...
                b_boundary=[0, 0], ...
                num_stationary_max=1);
            options = copp.solver.topp3_socp.Options();

            profile = copp.solver.topp3_socp.solve(problem, options);
            [t_final, t_s] = copp.interpolation.s_to_t_topp3(s, profile);

            verify_topp3_profile(testCase, profile, n);
            testCase.verifyGreaterThan(t_final, 0.0);
            testCase.verifyEqual(t_s(1), 0.0, AbsTol=1.0e-12);
            testCase.verifyEqual(t_s(end), t_final, AbsTol=1.0e-10);

            clear cleaner
        end

        function topp3_socp_expert_returns_diagnostics(testCase)
            % SOCP expert mode shares the COPP3-style Clarabel result shape.
            n = 7;
            [instance, constraints, cleaner] = simple_topp3_instance(n);

            problem = copp.solver.topp3_socp.Problem( ...
                {instance, constraints}, ones(n, 1), ...
                idx_s_start=1, a_boundary=[0, 0], b_boundary=[0, 0], ...
                num_stationary_max=1);

            result = copp.solver.topp3_socp.solve_expert(problem);

            testCase.verifyClass(result, 'copp.solver.topp3_socp.Result');
            testCase.verifyTrue(result.has_profile);
            verify_topp3_profile(testCase, result.profile, n);
            testCase.verifyEqual(result.solver_status, "solved");
            testCase.verifyTrue(isstruct(result.linsolver));
            testCase.verifyTrue(isfield(result.linsolver, 'method'));

            clear cleaner
        end

        function topp3_amax_substitute_replaces_first_order_bounds(testCase)
            % amax_substitute replaces the bounds a <= amax of the rows on the
            % stations of the problem; the rows themselves do not change.
            n = 7;
            [instance, constraints, cleaner] = simple_topp3_instance(n);
            amax_rows = constraints.amax_values();

            free = copp.solver.topp3_lp.solve(copp.solver.topp3_lp.Problem( ...
                {instance, constraints}, ones(n, 1), num_stationary_max=1));
            testCase.verifySize( ...
                copp.solver.topp3_lp.Problem({instance, constraints}, ones(n, 1)).amax_substitute, [0, 1]);

            cap = 0.5 * max(free.a) * ones(1, n);
            problem = copp.solver.topp3_lp.Problem( ...
                {instance, constraints}, ones(n, 1), num_stationary_max=1, amax_substitute=cap);
            testCase.verifyEqual(problem.amax_substitute, cap.');
            for solve = {@copp.solver.topp3_lp.solve, @copp.solver.topp3_socp.solve}
                profile = solve{1}(problem);
                verify_topp3_profile(testCase, profile, n);
                testCase.verifyLessThanOrEqual(profile.a, cap.' + 1.0e-7);
            end
            testCase.verifyEqual(constraints.amax_values(), amax_rows);

            % Inf leaves a station unbounded; NaN, negative values, and a
            % length other than one value per station are rejected.
            unbounded = copp.solver.topp3_lp.solve(copp.solver.topp3_lp.Problem( ...
                {instance, constraints}, ones(n, 1), num_stationary_max=1, amax_substitute=Inf(n, 1)));
            verify_topp3_profile(testCase, unbounded, n);
            testCase.verifyError( ...
                @() copp.solver.topp3_lp.Problem({instance, constraints}, ones(n, 1), amax_substitute=ones(n - 1, 1)), ...
                'copp:InvalidArgument');
            testCase.verifyError( ...
                @() copp.solver.topp3_lp.Problem({instance, constraints}, ones(n, 1), amax_substitute=-ones(n, 1)), ...
                'copp:InvalidArgument');
            testCase.verifyError( ...
                @() copp.solver.topp3_lp.Problem({instance, constraints}, ones(n, 1), amax_substitute=NaN(n, 1)), ...
                'copp:InvalidArgument');

            clear cleaner
        end
    end
end

function [instance, constraints, cleaner, s] = simple_topp3_instance(n)
%SIMPLE_TOPP3_INSTANCE Track a 2D affine path with
%-100 <= dq_i/dt <= 100, -100 <= d2q_i/dt2 <= 100, and -100 <= d3q_i/dt3 <= 100.
robot = copp.Robot(2);
upper = 100.0 * ones(robot.dim, 1);
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(upper, -upper) ...
    .with_component_acceleration(upper, -upper) ...
    .with_component_jerk(upper, -upper));

s = linspace(0.0, 1.0, n).';
scales = [1; 2];
derivatives = struct( ...
    'q', scales .* s.', ...
    'dq', repmat(scales, 1, n), ...
    'ddq', zeros(2, n), ...
    'dddq', zeros(2, n));
instance = robot.track(robot.config(), derivatives, s);
constraints = instance.generate_constraints(limits);
cleaner = onCleanup(@() instance.release());
end

function verify_topp3_profile(testCase, profile, n)
%VERIFY_TOPP3_PROFILE Check the public Profile3rd result contract.
testCase.verifyClass(profile, 'copp.Profile3rd');
testCase.verifySize(profile.a, [n, 1]);
testCase.verifySize(profile.b, [n, 1]);
testCase.verifyEqual(profile.num_stationary, [1, 1]);
testCase.verifyTrue(all(isfinite(profile.a)));
testCase.verifyTrue(all(isfinite(profile.b)));
testCase.verifyGreaterThanOrEqual(profile.a, -1.0e-8);
testCase.verifyEqual(profile.a(1), 0.0, AbsTol=1.0e-7);
testCase.verifyEqual(profile.a(end), 0.0, AbsTol=1.0e-7);
testCase.verifyEqual(profile.b(1), 0.0, AbsTol=1.0e-7);
testCase.verifyEqual(profile.b(end), 0.0, AbsTol=1.0e-7);
end
