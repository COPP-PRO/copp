classdef test_topp2_ra < matlab.unittest.TestCase
    %TEST_TOPP2_RA Smoke tests that double as user-facing MATLAB examples.
    %
    % These tests intentionally use only public MATLAB APIs. They document the
    % first supported end-to-end workflow:
    %   1. query the native library version,
    %   2. construct and inspect a waypoint Path,
    %   3. construct a robot model and a limit set with velocity and
    %      acceleration limits,
    %   4. track a path on a grid of stations, which gives a path instance,
    %   5. turn the limits into constraint rows on its stations,
    %   6. solve a TOPP2-RA problem on the path instance and its rows.
    %
    % The examples use MATLAB's public 1-based station indices. The MEX gateway
    % converts those indices to the native 0-based representation.

    methods (Test)
        function version_and_path_metadata(testCase)
            %VERSION_AND_PATH_METADATA documents basic package and Path usage.
            %
            % copp.version() is the cheapest smoke test because it exercises
            % the MEX gateway without allocating native Path/Robot resources.
            value = copp.version();
            testCase.verifyClass(value, 'string');
            testCase.verifyNotEmpty(char(value));

            % Waypoints are dim-by-N. This two-dimensional example has three
            % waypoint columns over the path range s in [0, 1].
            path = copp.Path.from_waypoints( ...
                [0, 1, 2; 0, 1, 0], ...
                s_range=[0, 1]);
            cleaner = onCleanup(@() path.release());

            % Metadata properties query the native path handle through the
            % private MEX registry. Users do not see native pointers.
            testCase.verifyTrue(path.is_valid());
            testCase.verifyEqual(path.dim, 2);
            testCase.verifyEqual(path.s_range, [0, 1], AbsTol=1e-12);

            % Explicit release is optional in normal code, but the test checks
            % the handle lifecycle contract directly.
            clear cleaner
            testCase.verifyFalse(path.is_valid());
        end

        function topp2_ra_solves_minimal_three_point_profile(testCase)
            %TOPP2_RA_SOLVES_MINIMAL_THREE_POINT_PROFILE shows the E2E call.
            %
            % This mirrors the small C++ TOPP2-RA smoke test: a 1D path with
            % three stations, unit velocity and acceleration limits, and
            % rest-to-rest boundary values a(1)=a(3)=0.
            % The limit set holds the limits: here -1 <= dq/dt <= 1 and
            % -1 <= d2q/dt2 <= 1. A scalar bound is the same for every joint
            % and every station.
            robot = copp.Robot(1);
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
                .with_component_velocity(1, -1) ...
                .with_component_acceleration(1, -1));
            testCase.verifyFalse(limits.is_empty);

            % Station grid: a strictly increasing finite vector. Public
            % station ids are 1, 2, and 3. q, dq/ds, and d2q/ds2 are dim-by-N;
            % for q(s)=s in one dimension, q = [0, 0.5, 1], dq = [1, 1, 1],
            % and ddq = [0, 0, 0].
            s = [0; 0.5; 1.0];
            instance = robot.track(robot.config(), ...
                struct('q', [0, 0.5, 1.0], 'dq', [1, 1, 1], 'ddq', [0, 0, 0]), s);
            cleaner = onCleanup(@() instance.release());
            testCase.verifyEqual(instance.len, 3);
            testCase.verifyEqual(instance.idx_s_start, 1);
            testCase.verifyEqual(instance.s, s, AbsTol=0);
            testCase.verifyTrue(isequal(instance.source, robot.config()));

            % generate_constraints turns the limits into rows on every station.
            constraints = instance.generate_constraints(limits);
            testCase.verifyEqual(constraints.idx_s_range, [1, 3]);

            % Problem stores borrowed references to the instance and the rows.
            % idx_s_interval is a closed 1-based MATLAB interval, so [1, 3]
            % covers all stations.
            problem = copp.solver.topp2_ra.Problem( ...
                {instance, constraints}, ...
                idx_s_interval=[1, 3], ...
                a_boundary=[0, 0]);
            options = copp.solver.topp2_ra.Options();

            % solve returns a column vector of a(s) = (ds/dt)^2 values over the
            % closed interval. For this toy case the middle station reaches the
            % unit velocity bound.
            a = copp.solver.topp2_ra.solve(problem, options);

            testCase.verifyEqual(problem.s_len, 3);
            testCase.verifySize(a, [3, 1]);
            testCase.verifyEqual(a(1), 0.0, AbsTol=1e-12);
            testCase.verifyEqual(a(end), 0.0, AbsTol=1e-12);
            testCase.verifyGreaterThanOrEqual(a, -1e-10);
            testCase.verifyTrue(all(isfinite(a)));
            testCase.verifyLessThanOrEqual(a(2), 1.0 + 1e-10);

            % The rows alone give the same profile, without the check of the
            % path regularity.
            a_rows = copp.solver.topp2_ra.solve( ...
                copp.solver.topp2_ra.Problem(constraints), options);
            testCase.verifyEqual(a_rows, a, AbsTol=0);

            % Releasing the instance invalidates existing Problem descriptors
            % that refer to it.
            clear cleaner
            testCase.verifyFalse(instance.is_valid());
            testCase.verifyError( ...
                @() copp.solver.topp2_ra.solve(problem, options), ...
                'copp:InvalidHandle');
        end

        function comparison_tolerances_allow_one_zero_and_require_eps(testCase)
            constructors = {@copp.solver.topp2_ra.Options, @copp.solver.reach_set2.Options};
            for k = 1:numel(constructors)
                make = constructors{k};
                opts = make(a_cmp_abs_tol=0, a_cmp_rel_tol=eps);
                testCase.verifyEqual([opts.a_cmp_abs_tol, opts.a_cmp_rel_tol], [0, eps]);
                testCase.verifyError(@() set_tolerance(opts, 'a_cmp_rel_tol', eps/2), ...
                    'copp:InvalidArgument');

                opts = make(a_cmp_abs_tol=eps, a_cmp_rel_tol=0);
                testCase.verifyEqual([opts.a_cmp_abs_tol, opts.a_cmp_rel_tol], [eps, 0]);
                testCase.verifyError(@() set_tolerance(opts, 'a_cmp_abs_tol', eps/2), ...
                    'copp:InvalidArgument');
                testCase.verifyError(@() make(a_cmp_abs_tol=0, a_cmp_rel_tol=0), ...
                    'copp:InvalidArgument');
                testCase.verifyError(@() make(a_cmp_abs_tol=eps/2, a_cmp_rel_tol=eps/2), ...
                    'copp:InvalidArgument');
            end
        end

        function topp2_ra_options_normalize_verbosity_case_insensitively(testCase)
            opts_upper = copp.solver.topp2_ra.Options(verbosity="SUMMARY");
            testCase.verifyEqual(opts_upper.verbosity, "summary");
            opts_enum = copp.solver.topp2_ra.Options(verbosity=copp.diag.Verbosity.debug);
            testCase.verifyEqual(opts_enum.verbosity, "debug");
            opts_enum.verbosity = 'TRACE';
            testCase.verifyEqual(opts_enum.verbosity, "trace");
            testCase.verifyError( ...
                @() copp.solver.topp2_ra.Options(verbosity="unknown"), ...
                'copp:InvalidArgument');
        end
    end
end

function set_tolerance(opts, name, value)
opts.(name) = value;
end
