classdef test_torque_coefficients < matlab.unittest.TestCase
    %TEST_TORQUE_COEFFICIENTS Explicit torque data and inverse dynamics.

    methods (Test)
        function validates_matrices_and_indices(testCase)
            a = zeros(2, 3);
            b = ones(2, 3);
            c = copp.TorqueCoefficients(uint32(8), single(a), b, -b);
            testCase.verifyEqual([c.idx_s_start, c.dim, c.len], [8, 2, 3]);
            testCase.verifyEqual(c.a, a);
            testCase.verifyEqual(c.b, b);
            testCase.verifyEqual(c.g, -b);
            invalid = 'copp:InvalidArgument';
            testCase.verifyError(@() copp.TorqueCoefficients(0, a, b, a), invalid);
            testCase.verifyError(@() copp.TorqueCoefficients(1, a, b.', a), invalid);
            testCase.verifyError(@() copp.TorqueCoefficients(1, [], [], []), invalid);
            testCase.verifyError(@() copp.TorqueCoefficients(1, a, b, a + NaN), invalid);
            testCase.verifyError(@() copp.TorqueCoefficients(1, a, b, a + 1i), invalid);
        end

        function extracts_global_station_interval(testCase)
            robot = copp.Robot(2, InverseDynamics=@(q, dq, ddq) 2 * ddq + dq.^2 + q);
            [instance, ~, s] = affine_path(robot);
            c = instance.torque_coefficients();
            testCase.verifyEqual([c.idx_s_start, c.dim, c.len], [8, 2, 7]);
            testCase.verifyEqual(c.a, repmat([1; 4], 1, 7), AbsTol=1e-12);
            testCase.verifyEqual(c.b, repmat([2; 4], 1, 7), AbsTol=1e-12);
            testCase.verifyEqual(c.g, [1; 2] * s.', AbsTol=1e-12);
            part = instance.torque_coefficients(9, 11);
            testCase.verifyEqual([part.idx_s_start, part.len], [9, 3]);
            testCase.verifyEqual(part.a, c.a(:, 2:4));
            testCase.verifyEqual(part.b, c.b(:, 2:4));
            testCase.verifyEqual(part.g, c.g(:, 2:4));
            invalid = 'copp:InvalidArgument';
            testCase.verifyError(@() instance.torque_coefficients(7, 9), invalid);
            testCase.verifyError(@() instance.torque_coefficients(9, 15), invalid);
            testCase.verifyError(@() instance.torque_coefficients(10, 9), invalid);
            instance.release();
            testCase.verifyEqual(part.g, [1; 2] * s(2:4).', AbsTol=1e-12);
        end

        function checks_coverage_and_normalization(testCase)
            [instance, constraints] = affine_path(copp.Robot(2, InverseDynamics=copp.PointMass(2)));
            c = instance.torque_coefficients(9, 14);
            thermal = copp.objective.thermal_energy(0.1, [1; 1]);
            tv = copp.objective.total_variation_torque(0.1, 1);
            invalid = 'copp:InvalidArgument';
            testCase.verifyError(@() copp.solver.copp2_socp.Problem(constraints, thermal), invalid);
            testCase.verifyError(@() copp.solver.copp2_socp.Problem( ...
                constraints, thermal, torque_coefficients=c), invalid);
            testCase.verifyError(@() copp.solver.copp3_socp.Problem( ...
                constraints, thermal, ones(7, 1), torque_coefficients=c), invalid);
            testCase.verifyError(@() copp.solver.copp3_socp.Problem( ...
                constraints, tv, ones(6, 1), idx_s_start=9, torque_coefficients=c), invalid);
            testCase.verifyError(@() copp.solver.copp2_socp.Problem( ...
                constraints, thermal, torque_coefficients=c.a), invalid);
            p = copp.solver.copp2_socp.Problem( ...
                constraints, thermal, idx_s_interval=[10, 13], torque_coefficients=c);
            testCase.verifyEqual(p.torque_coefficients, c);
        end

        function solves_with_manual_and_extracted_coefficients(testCase)
            [instance, constraints] = affine_path(copp.Robot(2, InverseDynamics=copp.PointMass(2)));
            objectives = {
                copp.objective.time(1.0)
                copp.objective.thermal_energy(0.1, [1; 1])
            };
            automatic2 = copp.solver.copp2_socp.Problem({instance, constraints}, objectives);
            automatic3 = copp.solver.copp3_socp.Problem({instance, constraints}, objectives, ones(7, 1));
            expected2 = copp.solver.copp2_socp.solve(automatic2);
            expected3 = copp.solver.copp3_socp.solve(automatic3);
            extracted = instance.torque_coefficients();
            instance.release();

            manual = copp.TorqueCoefficients(8, zeros(2, 7), repmat([1; 2], 1, 7), zeros(2, 7));
            p2 = copp.solver.copp2_socp.Problem(constraints, objectives, torque_coefficients=manual);
            actual2 = copp.solver.copp2_socp.solve(p2);
            expert2 = copp.solver.copp2_socp.solve_expert(p2);
            testCase.verifyEqual(actual2, expected2, AbsTol=1e-7);
            testCase.verifyEqual(expert2.a, expected2, AbsTol=1e-7);

            p3 = copp.solver.copp3_socp.Problem( ...
                constraints, objectives, ones(7, 1), torque_coefficients=extracted);
            actual3 = copp.solver.copp3_socp.solve(p3);
            expert3 = copp.solver.copp3_socp.solve_expert(p3);
            testCase.verifyEqual(actual3.a, expected3.a, AbsTol=1e-7);
            testCase.verifyEqual(actual3.b, expected3.b, AbsTol=1e-7);
            testCase.verifyEqual(expert3.profile.a, expected3.a, AbsTol=1e-7);
        end

        function explicit_coefficients_take_precedence(testCase)
            [instance, constraints] = affine_path(copp.Robot(2));
            testCase.verifyError(@() instance.torque_coefficients(), 'copp:SolverError');
            c = copp.TorqueCoefficients(8, zeros(1, 7), ones(1, 7), zeros(1, 7));
            objectives = {copp.objective.time(1), copp.objective.thermal_energy(0.1, 1)};
            p = copp.solver.copp2_socp.Problem( ...
                {instance, constraints}, objectives, torque_coefficients=c);
            testCase.verifyTrue(all(isfinite(copp.solver.copp2_socp.solve(p))));
        end
    end
end

function [instance, constraints, s] = affine_path(robot)
n = 7;
s = linspace(0, 1, n).';
derivatives = struct('q', [1; 2] * s.', 'dq', repmat([1; 2], 1, n), ...
    'ddq', zeros(2, n), 'dddq', zeros(2, n));
instance = robot.track(robot.config(), derivatives, s, idx_s_start=8);
upper = 100 * ones(2, 1);
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(upper, -upper) ...
    .with_component_acceleration(upper, -upper) ...
    .with_component_jerk(upper, -upper));
constraints = instance.generate_constraints(limits);
end
