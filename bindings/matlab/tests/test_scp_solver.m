classdef test_scp_solver < matlab.unittest.TestCase
    %TEST_SCP_SOLVER One solve, runs, references, and objectives of ScpSolver.
    %
    % Each solve of the SCP solver makes the jerk rows linear around a
    % reference profile. Without a_ref, the first solve computes the
    % reference with TOPP2-RA. A run of one solve around that reference
    % therefore equals a plain solve of the same problem around the TOPP2-RA
    % profile.

    properties (Constant)
        N = 21
    end

    methods (Test)
        function one_solve_matches_plain_solves(testCase)
            [input, cleaner] = scp_input(testCase.N); %#ok<ASGLU>
            seed = topp2_seed(input, testCase.N);
            solver = copp.solver.scp.ScpSolver(input);
            testCase.verifyEmpty(solver.a_ref);
            testCase.verifyEmpty(solver.result);
            testCase.verifyEmpty(solver.profile);

            result = solver.topp3_socp();
            testCase.verifyClass(result, 'copp.solver.scp.ScpResult');
            testCase.verifyEqual(result.iterations, 1);
            testCase.verifyEqual(string(result.stop_reason), "iteration_limit");
            testCase.verifyEqual(solver.a_ref, seed, AbsTol=1e-12);
            plain = copp.solver.topp3_socp.solve( ...
                copp.solver.topp3.Problem(input, seed), copp.solver.topp3_socp.Options());
            verify_same_profile(testCase, result.profile, plain);

            lp = solver.topp3_lp();
            plain = copp.solver.topp3_lp.solve( ...
                copp.solver.topp3.Problem(input, seed), copp.solver.topp3_lp.Options());
            verify_same_profile(testCase, lp.profile, plain);

            % Without objectives, the solver minimizes time.
            smooth = solver.copp3_socp();
            plain = copp.solver.copp3_socp.solve( ...
                copp.solver.copp3_socp.Problem(input, {copp.objective.time(1.0)}, seed), ...
                copp.solver.copp3_socp.Options());
            verify_same_profile(testCase, smooth.profile, plain);

            % The solver keeps the last result and the TOPP2-RA reference.
            verify_same_profile(testCase, solver.result.profile, smooth.profile);
            verify_same_profile(testCase, solver.profile, smooth.profile);
            testCase.verifyEqual(solver.a_ref, seed, AbsTol=1e-12);
        end

        function objectives_apply_to_one_call(testCase)
            [input, cleaner] = scp_input(testCase.N); %#ok<ASGLU>
            seed = topp2_seed(input, testCase.N);
            mixed = {copp.objective.time(1.0), copp.objective.thermal_energy(0.1, [1; 1])};
            time = {copp.objective.time(1.0)};
            solver = copp.solver.scp.ScpSolver(input, objectives=time, a_ref=seed);

            given = solver.copp3_socp(objectives=mixed);
            plain = copp.solver.copp3_socp.solve( ...
                copp.solver.copp3_socp.Problem(input, mixed, seed), ...
                copp.solver.copp3_socp.Options());
            verify_same_profile(testCase, given.profile, plain);

            own = solver.copp3_socp();
            plain = copp.solver.copp3_socp.solve( ...
                copp.solver.copp3_socp.Problem(input, time, seed), ...
                copp.solver.copp3_socp.Options());
            verify_same_profile(testCase, own.profile, plain);
        end

        function runs_and_references(testCase)
            [input, cleaner] = scp_input(testCase.N); %#ok<ASGLU>
            solver = copp.solver.scp.ScpSolver(input);
            three = copp.solver.scp.ScpOptions(max_iterations=3, objective_rel_tol=[]);

            result = solver.topp3_socp(options_scp=three, update_reference=true);
            testCase.verifyEqual(result.iterations, 3);
            testCase.verifyEqual(string(result.stop_reason), "iteration_limit");
            testCase.verifySize(result.profile.a, [testCase.N, 1]);
            testCase.verifyEqual(solver.a_ref, result.profile.a);

            % Without update_reference, the reference stays.
            other = solver.copp3_socp(options_scp=three);
            testCase.verifyEqual(other.iterations, 3);
            testCase.verifyEqual(solver.a_ref, result.profile.a);
            verify_same_profile(testCase, solver.result.profile, other.profile);

            % A loose tolerance stops the run after two solves.
            loose = copp.solver.scp.ScpOptions(max_iterations=5, objective_rel_tol=1);
            stopped = solver.topp3_socp(options_scp=loose);
            testCase.verifyEqual(stopped.iterations, 2);
            testCase.verifyEqual(string(stopped.stop_reason), "objective_tolerance");
        end

        function interval_and_settings(testCase)
            [input, cleaner] = scp_input(testCase.N); %#ok<ASGLU>
            solver = copp.solver.scp.ScpSolver(input, idx_s_interval=[3, 15]);
            result = solver.topp3_socp();
            testCase.verifySize(result.profile.a, [13, 1]);
            testCase.verifySize(solver.a_ref, [13, 1]);

            testCase.verifyError(@() copp.solver.scp.ScpSolver(input, idx_s_interval=[3, 40]), ...
                ?MException);
            testCase.verifyError(@() copp.solver.scp.ScpSolver(input, a_ref=ones(5, 1)), ...
                ?MException);
            testCase.verifyError(@() copp.solver.scp.ScpOptions(max_iterations=0), ?MException);
        end
    end
end

function [input, cleaner] = scp_input(n)
%SCP_INPUT Track a 2D path with velocity, acceleration, and jerk limits in
% [-2, 2], and return {instance, constraints}. Each joint is a unit point
% mass, tau_i = d2q_i/dt2.
robot = copp.Robot(2, InverseDynamics=copp.PointMass(2));
upper = [2; 2];
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(upper, -upper) ...
    .with_component_acceleration(upper, -upper) ...
    .with_component_jerk(upper, -upper));
path = copp.Path.from_parametric(@(s) [s; 0.3 * sin(2 * s)], s_range=[0, 1]);
s = linspace(0, 1, n).';
instance = robot.track(robot.config(), path, s);
input = {instance, instance.generate_constraints(limits)};
cleaner = onCleanup(@() instance.release());
end

function a = topp2_seed(input, n)
%TOPP2_SEED The TOPP2-RA profile that the first SCP solve computes.
problem = copp.solver.topp2_ra.Problem(input, idx_s_interval=[1, n], a_boundary=[0, 0]);
a = copp.solver.topp2_ra.solve(problem, copp.solver.topp2_ra.Options());
end

function verify_same_profile(testCase, actual, expected)
%VERIFY_SAME_PROFILE Compare two third-order profiles.
testCase.verifyEqual(actual.a, expected.a, AbsTol=1e-9);
testCase.verifyEqual(actual.b, expected.b, AbsTol=1e-9);
testCase.verifyEqual(actual.num_stationary, expected.num_stationary);
end
