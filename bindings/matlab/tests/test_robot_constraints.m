classdef test_robot_constraints < matlab.unittest.TestCase
    %TEST_ROBOT_CONSTRAINTS Robot models, limit sets, path instances, and constraint rows.
    %
    % A copp.LimitSet holds limits, and Robot.track puts a path on a grid
    % of stations as a copp.PathInstance. PathInstance.generate_constraints
    % turns the limits into the copp.Constraints that the solver problems
    % read, and Constraints.add_limits adds further rows or the stations of
    % the next batch. Constraints also holds rows written by hand.

    methods (Test)
        function robot_model_dimension_and_config_space(testCase)
            robot = copp.Robot(2);
            cleaner = onCleanup(@() robot.release());

            testCase.verifyEqual(robot.dim, 2);
            space = robot.config();
            testCase.verifyClass(space, 'copp.Space');
            testCase.verifyEqual(space.components, 2);
            testCase.verifyTrue(isequal(space, robot.config()));
            testCase.verifyTrue(robot.is_valid());
            testCase.verifyError(@() copp.Robot(0), 'MATLAB:validators:mustBePositive');
            for invalid = {1, struct('f', 1), {@(q, dq, ddq) ddq}, "sin"}
                testCase.verifyError( ...
                    @() copp.Robot(2, InverseDynamics=invalid{1}), ...
                    'copp:InvalidArgument');
            end

            % A space handle is valid only with the robot that created it.
            other = copp.Robot(2);
            testCase.verifyFalse(isequal(space, other.config()));
            limits = copp.LimitSet(robot);
            testCase.verifyTrue(limits.is_empty);
            testCase.verifyError( ...
                @() limits.add_kinematic(other.config(), ...
                    copp.KinematicLimits().with_component_velocity(1, -1)), ...
                'copp:SolverError');
            testCase.verifyError( ...
                @() limits.add_kinematic(copp.Space(), ...
                    copp.KinematicLimits().with_component_velocity(1, -1)), ...
                'copp:InvalidArgument');
            testCase.verifyTrue(limits.is_empty);
            testCase.verifyError(@() copp.LimitSet(1), 'copp:InvalidArgument');

            clear cleaner
            testCase.verifyFalse(robot.is_valid());
            testCase.verifyError(@() robot.dim, 'copp:InvalidHandle');
        end

        function generate_constraints_on_every_station(testCase)
            % -1 <= dq_i/dt <= 1 bounds a = (ds/dt)^2 by a * (dq_i/ds)^2 <= 1,
            % so dq/ds = [1; 2] gives a <= 0.25 on every station.
            n = 5;
            [instance, constraints, cleaner, s] = second_order_instance(n, 1);

            testCase.verifyClass(instance, 'copp.PathInstance');
            testCase.verifyEqual(instance.dim, 2);
            testCase.verifyEqual(instance.len, n);
            testCase.verifyEqual(instance.idx_s_start, 1);
            testCase.verifyEqual(instance.s, s);
            testCase.verifyEqual(instance.source.components, 2);

            testCase.verifyClass(constraints, 'copp.Constraints');
            testCase.verifyEqual(constraints.len, n);
            testCase.verifyFalse(constraints.is_empty);
            testCase.verifyEqual(constraints.idx_s_range, [1, n]);
            testCase.verifyEqual(constraints.s_values(), s);
            testCase.verifyEqual(constraints.s_values(2, 3), s(2:3));
            testCase.verifySize(constraints.s_values(3, 2), [0, 1]);
            testCase.verifyEqual(constraints.amax_values(), 0.25 * ones(n, 1), AbsTol=1.0e-12);
            testCase.verifyError(@() constraints.s_values(1, n + 1), 'copp:ConstraintError');

            % A Path source gives the same rows as its sampled derivatives
            % and can be evaluated anywhere in its range.
            robot = copp.Robot(2);
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
                .with_component_velocity(1, -1) ...
                .with_component_acceleration(1, -1));
            path = copp.Path.from_parametric(@(x) [x; 2 * x], s_range=[0, 1], dim=2);
            path_cleaner = onCleanup(@() path.release());
            from_path = robot.track(robot.config(), path, s);
            from_path_rows = from_path.generate_constraints(limits);
            testCase.verifyEqual(from_path_rows.amax_values(), constraints.amax_values(), AbsTol=1.0e-12);

            out = from_path.eval(robot.config(), [0.25, 0.6]);
            testCase.verifyEqual(out.q, [0.25, 0.6; 0.5, 1.2], AbsTol=1.0e-12);
            testCase.verifyEqual(out.dq, repmat([1; 2], 1, 2), AbsTol=1.0e-12);
            [q, dq, ddq, dddq] = from_path.eval(robot.config(), 0.6);
            testCase.verifyEqual(q, [0.6; 1.2], AbsTol=1.0e-12);
            testCase.verifyEqual(dq, [1; 2], AbsTol=1.0e-12);
            testCase.verifyEqual(ddq, zeros(2, 1), AbsTol=1.0e-12);
            testCase.verifySize(dddq, [2, 1]);

            % Sampled derivatives are known only at their stations.
            at_station = instance.eval(instance.source, s(2));
            testCase.verifyEqual(at_station.q, [s(2); 2 * s(2)]);
            testCase.verifyEmpty(at_station.dddq);
            testCase.verifyError(@() instance.eval(instance.source, 0.1), 'copp:SolverError');

            clear path_cleaner cleaner
        end

        function limit_sets_serve_any_number_of_paths(testCase)
            n = 4;
            s = linspace(0.0, 1.0, n).';
            source = struct('q', s.', 'dq', ones(1, n), 'ddq', zeros(1, n));
            robot = copp.Robot(1);
            robot_cleaner = onCleanup(@() robot.release());
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits().with_component_velocity(1, -1));

            % A copy changes independently of the set it was copied from.
            tight = limits.copy();
            tight.add_kinematic(robot.config(), copp.KinematicLimits().with_component_velocity(0.5, -0.5));

            instance = robot.track(robot.config(), source, s);
            constraints = instance.generate_constraints(limits);
            testCase.verifyEqual(constraints.amax_values(), ones(n, 1), AbsTol=1.0e-12);
            tight_rows = instance.generate_constraints(tight);
            testCase.verifyEqual(tight_rows.amax_values(), 0.25 * ones(n, 1), AbsTol=1.0e-12);

            % Limits added on stations that exist tighten the rows: the
            % stricter limit holds, and a short instance limits a part.
            part = robot.track(robot.config(), ...
                struct('q', s(2:3).', 'dq', ones(1, 2), 'ddq', zeros(1, 2)), s(2:3), idx_s_start=2);
            constraints.add_limits(tight, part);
            testCase.verifyEqual(constraints.amax_values(), [1; 0.25; 0.25; 1], AbsTol=1.0e-12);

            % A limit set belongs to one robot.
            other = copp.Robot(1);
            foreign = copp.LimitSet(other);
            foreign.add_kinematic(other.config(), copp.KinematicLimits().with_component_velocity(1, -1));
            testCase.verifyError(@() instance.generate_constraints(foreign), 'copp:SolverError');

            % The robot, the limit set, and the instance can be released
            % before the rows; the instance shares the robot.
            clear robot_cleaner
            testCase.verifyFalse(robot.is_valid());
            limits.release();
            a = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem({instance, constraints}));
            testCase.verifySize(a, [n, 1]);
            instance.release();
            a_rows = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem(constraints));
            testCase.verifyEqual(a_rows, a, AbsTol=0);
        end

        function bound_function_error_keeps_identifier_and_message(testCase)
            n = 4;
            s = linspace(0.0, 1.0, n).';
            source = struct('q', s.', 'dq', ones(1, n), 'ddq', zeros(1, n));
            robot = copp.Robot(1);
            instance = robot.track(robot.config(), source, s);
            cleaner = onCleanup(@() instance.release());
            constraints = instance.generate_constraints(copp.LimitSet(robot));
            testCase.verifyEqual(constraints.amax_values(), Inf(n, 1));

            % A limit set calls a bound function when it becomes rows.
            failing = copp.LimitSet(robot);
            failing.add_kinematic(robot.config(), copp.KinematicLimits().with_component_velocity( ...
                copp.Bound.from_function(@failing_bound), -1));
            try
                constraints.add_limits(failing, instance);
                testCase.verifyFail("A throwing bound function should fail Constraints.add_limits.");
            catch err
                testCase.verifyEqual(string(err.identifier), "test_robot_constraints:BoundFailed");
                testCase.verifyEqual(string(err.message), "bound failed at s = 0");
            end
            testCase.verifyError( ...
                @() instance.generate_constraints(failing), ...
                'test_robot_constraints:BoundFailed');

            % The failed call changes nothing, and later limits still apply.
            testCase.verifyEqual(constraints.amax_values(), Inf(n, 1));
            unit = copp.LimitSet(robot);
            unit.add_kinematic(robot.config(), copp.KinematicLimits().with_component_velocity(1, -1));
            constraints.add_limits(unit, instance);
            testCase.verifyEqual(constraints.amax_values(), ones(n, 1), AbsTol=1.0e-12);

            % NaN is not a bound value; Inf leaves a component unbounded.
            nan_limits = copp.LimitSet(robot);
            nan_limits.add_kinematic(robot.config(), copp.KinematicLimits().with_component_velocity( ...
                copp.Bound.from_function(@(x) NaN), -1));
            testCase.verifyError( ...
                @() constraints.add_limits(nan_limits, instance), ...
                'copp:InvalidArgument');
            inf_limits = copp.LimitSet(robot);
            inf_limits.add_kinematic(robot.config(), copp.KinematicLimits().with_component_velocity( ...
                copp.Bound.from_function(@(x) Inf), -1));
            constraints.add_limits(inf_limits, instance);
            testCase.verifyEqual(constraints.amax_values(), ones(n, 1), AbsTol=1.0e-12);

            % Values are checked when a limit is added.
            testCase.verifyError( ...
                @() unit.add_kinematic(robot.config(), ...
                    copp.KinematicLimits().with_component_velocity(-1, -2)), ...
                'copp:ConstraintError');

            clear cleaner
        end

        function function_and_piecewise_bounds_vary_with_s(testCase)
            % On q(s) = s the velocity bound dq/dt <= vmax(s) gives
            % a <= vmax(s)^2 on each station. The joint is a unit point mass,
            % so the torque limits read -14 <= d2q/dt2 <= 14.
            n = 5;
            s = linspace(0.0, 1.0, n).';
            source = struct('q', s.', 'dq', ones(1, n), 'ddq', zeros(1, n), 'dddq', zeros(1, n));
            v_upper = [2.0; 0.5; 0.5; 0.5; 2.0];

            robot = copp.Robot(1, InverseDynamics=copp.PointMass(1));
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
                .with_component_velocity(copp.Bound.from_function(@(x) interp1(s, v_upper, x)), -10.0) ...
                .with_component_acceleration(copp.Bound.piecewise([0, 0.5, 1], [5, 7]), -5) ...
                .with_component_jerk(copp.SignedBound.symmetric(30)));
            limits.add_dynamic(copp.TorqueLimits().with_torque(14, -14));
            instance = robot.track(robot.config(), source, s);
            cleaner = onCleanup(@() instance.release());
            constraints = instance.generate_constraints(limits);

            testCase.verifyEqual(constraints.amax_values(), v_upper .^ 2, AbsTol=1.0e-12);

            problem = copp.solver.topp2_ra.Problem( ...
                {instance, constraints}, idx_s_interval=[1, n], a_boundary=[0, 0]);
            a_profile = copp.solver.topp2_ra.solve(problem, copp.solver.topp2_ra.Options());
            testCase.verifySize(a_profile, [n, 1]);
            testCase.verifyLessThanOrEqual(a_profile(2:4), 0.25 + 1.0e-8);

            % Bound validation happens in MATLAB before the native call.
            testCase.verifyError(@() copp.Bound.piecewise([0, 1], [1, 2]), 'copp:InvalidArgument');
            testCase.verifyError(@() copp.Bound.piecewise([0, 1, 0.5], [1, 2]), 'copp:InvalidArgument');
            testCase.verifyError(@() copp.Bound(NaN), 'MATLAB:validators:mustBeNonNan');
            testCase.verifyError( ...
                @() copp.KinematicLimits().with_component_velocity(1), ...
                'copp:InvalidArgument');

            clear cleaner
        end

        function per_station_bounds_fit_one_instance(testCase)
            % On q(s) = [s; 2s], the velocity bounds vmax(i, j) give
            % a <= min_i (vmax(i, j) / |dq_i/ds|)^2 at station j; an infinite
            % value leaves its component unbounded there.
            n = 4;
            s = linspace(0.0, 1.0, n).';
            vmax = [1, 2, 3, 4; 8, 2, Inf, 2];
            upper = copp.Bound.per_station(vmax);
            testCase.verifyEqual(upper.kind, "per_station");
            testCase.verifyEqual(upper.matrix, vmax);

            robot = copp.Robot(2);
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
                .with_component_velocity(upper, copp.Bound.per_station(-vmax)));
            path = struct('q', [s.'; 2 * s.'], 'dq', repmat([1; 2], 1, n), 'ddq', zeros(2, n));
            instance = robot.track(robot.config(), path, s);
            cleaner = onCleanup(@() instance.release());
            testCase.verifyEqual(instance.generate_constraints(limits).amax_values(), [1; 1; 9; 1], ...
                AbsTol=1.0e-12);

            % The bounds fit only path instances with n stations.
            s5 = linspace(0.0, 1.0, n + 1).';
            path5 = struct('q', [s5.'; 2 * s5.'], 'dq', repmat([1; 2], 1, n + 1), 'ddq', zeros(2, n + 1));
            longer = robot.track(robot.config(), path5, s5);
            cleaner_longer = onCleanup(@() longer.release());
            testCase.verifyError(@() longer.generate_constraints(limits), 'copp:SolverError');

            % NaN and arrays of more than two dimensions are rejected.
            testCase.verifyError(@() copp.Bound.per_station([1, NaN]), 'MATLAB:validators:mustBeNonNan');
            testCase.verifyError(@() copp.Bound.per_station(ones(2, 2, 2)), 'copp:InvalidArgument');
            clear cleaner cleaner_longer
        end

        function inverse_dynamics_gives_torques_for_torque_limits(testCase)
            % With tau = 2 * d2q/dt2, the torque limits -2 <= tau <= 2 on
            % q(s) = s act like -1 <= d2q/dt2 <= 1.
            n = 5;
            s = linspace(0.0, 1.0, n).';
            source = struct('q', s.', 'dq', ones(1, n), 'ddq', zeros(1, n));

            robot = copp.Robot(1, InverseDynamics=@(q, dq, ddq) 2 * ddq);
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits().with_component_velocity(1, -1));
            limits.add_dynamic(copp.TorqueLimits().with_torque(2, -2));
            with_dynamics = robot.track(robot.config(), source, s);
            cleaner = onCleanup(@() with_dynamics.release());
            dynamic_rows = with_dynamics.generate_constraints(limits);

            reference = copp.Robot(1);
            reference_limits = copp.LimitSet(reference);
            reference_limits.add_kinematic(reference.config(), copp.KinematicLimits() ...
                .with_component_velocity(1, -1) ...
                .with_component_acceleration(1, -1));
            without_dynamics = reference.track(reference.config(), source, s);
            reference_cleaner = onCleanup(@() without_dynamics.release());
            reference_rows = without_dynamics.generate_constraints(reference_limits);

            a_dynamics = copp.solver.topp2_ra.solve( ...
                copp.solver.topp2_ra.Problem({with_dynamics, dynamic_rows}));
            a_reference = copp.solver.topp2_ra.solve( ...
                copp.solver.topp2_ra.Problem({without_dynamics, reference_rows}));
            testCase.verifyEqual(a_dynamics, a_reference, AbsTol=1.0e-9);

            % Tighter torque limits on the same stations add rows.
            tight = copp.LimitSet(robot);
            tight.add_dynamic(copp.TorqueLimits().with_torque(1, -1));
            dynamic_rows.add_limits(tight, with_dynamics);
            a_tight = copp.solver.topp2_ra.solve( ...
                copp.solver.topp2_ra.Problem({with_dynamics, dynamic_rows}));
            testCase.verifyLessThan(max(a_tight), max(a_dynamics));

            clear cleaner reference_cleaner
        end

        function torques_need_dynamics(testCase)
            % A robot created without InverseDynamics has no joint torques:
            % torque limits and torque objectives on its paths raise
            % copp:SolverError. copp.PointMass gives unit point
            % masses, tau = d2q/dt2, as the callback F(q, dq, ddq) = ddq does.
            n = 5;
            s = linspace(0.0, 1.0, n).';
            source = struct('q', s.', 'dq', ones(1, n), 'ddq', zeros(1, n));
            objectives = {copp.objective.time(1.0), copp.objective.thermal_energy(0.1, 1)};
            velocity = copp.KinematicLimits().with_component_velocity(1, -1);
            torque = copp.TorqueLimits().with_torque(1, -1);

            plain = copp.Robot(1);
            plain_limits = copp.LimitSet(plain).add_kinematic(plain.config(), velocity);
            plain_instance = plain.track(plain.config(), source, s);
            plain_cleaner = onCleanup(@() plain_instance.release());
            plain_rows = plain_instance.generate_constraints(plain_limits);
            plain_limits.add_dynamic(torque);
            try
                plain_instance.generate_constraints(plain_limits);
                testCase.verifyFail("Torque limits need the dynamics of the robot.");
            catch err
                testCase.verifyEqual(string(err.identifier), "copp:SolverError");
                testCase.verifyTrue(contains(string(err.message), "need dynamics"));
            end
            testCase.verifyError(@() copp.solver.copp2_socp.solve( ...
                copp.solver.copp2_socp.Problem({plain_instance, plain_rows}, objectives, ...
                    idx_s_interval=[1, n], a_boundary=[0, 0])), ...
                'copp:SolverError');

            % The point masses need no MATLAB code and give the same profile
            % as the callback.
            robots = {copp.Robot(1, InverseDynamics=copp.PointMass(1)), ...
                copp.Robot(1, InverseDynamics=@(q, dq, ddq) ddq)};
            a = cell(1, 2);
            for k = 1:2
                robot = robots{k};
                limits = copp.LimitSet(robot).add_kinematic(robot.config(), velocity);
                limits.add_dynamic(torque);
                instance = robot.track(robot.config(), source, s);
                rows = instance.generate_constraints(limits);
                a{k} = copp.solver.copp2_socp.solve(copp.solver.copp2_socp.Problem( ...
                    {instance, rows}, objectives, idx_s_interval=[1, n], a_boundary=[0, 0]));
                instance.release();
            end
            testCase.verifySize(a{1}, [n, 1]);
            testCase.verifyEqual(a{1}, a{2}, AbsTol=1.0e-9);

            % The point masses must match the joints of the robot.
            testCase.verifyEqual(copp.PointMass(3).dim, 3);
            testCase.verifyError(@() copp.PointMass(0), 'MATLAB:validators:mustBePositive');
            testCase.verifyError( ...
                @() copp.Robot(2, InverseDynamics=copp.PointMass(3)), ...
                'copp:InvalidArgument');
            testCase.verifyError( ...
                @() copp.Robot(1, InverseDynamics="point_mass"), ...
                'copp:InvalidArgument');
            clear plain_cleaner
        end

        function batches_grow_constraints_and_pop_front_drops_stations(testCase)
            % q(s) = s^2 has dq/ds = 2s, so -1 <= dq/dt <= 1 gives
            % a <= 1 / (2s)^2 on each station.
            robot = copp.Robot(1);
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits().with_component_velocity(1, -1));
            path = copp.Path.from_parametric(@(x) x .^ 2, s_range=[0, 2], dim=1);
            path_cleaner = onCleanup(@() path.release());

            first = robot.track(robot.config(), path, [0.5, 1.0]);
            constraints = first.generate_constraints(limits);
            cleaner = onCleanup(@() constraints.release());

            % Each batch numbers its stations after the last stored one.
            second = robot.track(robot.config(), path, [1.25, 1.5], idx_s_start=3);
            testCase.verifyEqual(second.idx_s_start, 3);
            constraints.add_limits(limits, second);
            tail = [1.75, 2.0];
            third = robot.track(robot.config(), ...
                struct('q', tail .^ 2, 'dq', 2 * tail, 'ddq', [2, 2]), tail, idx_s_start=5);
            constraints.add_limits(limits, third);
            s = [0.5; 1.0; 1.25; 1.5; 1.75; 2.0];
            testCase.verifyEqual(constraints.idx_s_range, [1, 6]);
            testCase.verifyEqual(constraints.s_values(), s);
            testCase.verifyEqual(constraints.amax_values(), 1 ./ (2 * s) .^ 2, RelTol=1.0e-12);

            % A batch must start right after the last station, or name
            % stations that exist at the same parameters; on error nothing
            % changes.
            gap = robot.track(robot.config(), path, [1.9, 1.95], idx_s_start=8);
            testCase.verifyError(@() constraints.add_limits(limits, gap), 'copp:SolverError');
            moved = robot.track(robot.config(), path, [1.1, 1.3], idx_s_start=3);
            testCase.verifyError(@() constraints.add_limits(limits, moved), 'copp:SolverError');
            testCase.verifyEqual(constraints.len, 6);

            % pop_front_n keeps the global station indices.
            constraints.pop_front_n(2);
            testCase.verifyEqual(constraints.idx_s_range, [3, 6]);
            testCase.verifyEqual(constraints.s_values(3, 3), 1.25);
            constraints.pop_front_n(10);
            testCase.verifyTrue(constraints.is_empty);
            testCase.verifyEqual(constraints.idx_s_range, [1, 0]);

            clear cleaner path_cleaner
        end

        function path_regularity_tol_and_check_regularity(testCase)
            % dq/ds turns by 90 degrees between the first two stations while
            % d2q/ds2 is zero: the path is not regular there.
            s = [0.0, 0.5, 1.0];
            source = struct( ...
                'q', [0.0, 1.0, 1.0; 0.0, 0.0, 1.0], ...
                'dq', [1.0, 0.0, 0.0; 0.0, 1.0, 1.0], ...
                'ddq', zeros(2, 3));
            robot = copp.Robot(2);
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
                .with_component_velocity(1, -1) ...
                .with_component_acceleration(1, -1));
            instance = robot.track(robot.config(), source, s);
            cleaner = onCleanup(@() instance.release());
            constraints = instance.generate_constraints(limits);

            testCase.verifyEqual(instance.path_regularity_tol, 0.2, AbsTol=1.0e-12);
            loose = robot.track(robot.config(), source, s, path_regularity_tol=0.25);
            testCase.verifyEqual(loose.path_regularity_tol, 0.25, AbsTol=1.0e-12);
            testCase.verifyError( ...
                @() robot.track(robot.config(), source, s, path_regularity_tol=-1), ...
                'copp:InvalidArgument');
            testCase.verifyError( ...
                @() robot.track(robot.config(), source, s, path_regularity_tol=NaN), ...
                'copp:InvalidArgument');

            testCase.verifyError( ...
                @() instance.check_path_regularity(1, 3, order=2, tol=0.1), ...
                'copp:SolverError');
            instance.check_path_regularity(1, 3, order=2, tol=Inf);
            testCase.verifyError(@() instance.check_path_regularity(3, 1), 'copp:InvalidArgument');

            % Problems given the path instance check the regularity when
            % solving; Inf skips the check, and the rows alone have none.
            problem = copp.solver.topp2_ra.Problem({instance, constraints});
            testCase.verifyError(@() copp.solver.topp2_ra.solve(problem), 'copp:SolverError');
            unchecked = robot.track(robot.config(), source, s, path_regularity_tol=Inf);
            testCase.verifyTrue(isinf(unchecked.path_regularity_tol));
            testCase.verifySize(copp.solver.topp2_ra.solve( ...
                copp.solver.topp2_ra.Problem({unchecked, constraints})), [3, 1]);
            testCase.verifySize(copp.solver.topp2_ra.solve( ...
                copp.solver.topp2_ra.Problem(constraints)), [3, 1]);

            testCase.verifyError( ...
                @() copp.Path.from_waypoints([0, 0, 1; 0, 0, 0.5]), ...
                'copp:PathError');

            clear cleaner
        end

        function problem_tolerance_replaces_that_of_the_instance(testCase)
            % A problem checks the path regularity with the tolerance of its
            % path instance unless path_regularity_tol replaces it: Inf skips
            % the check, so the corner path solves.
            [instance, constraints, cleaner] = corner_instance();
            pair = {instance, constraints};
            time = {copp.objective.time(1.0)};

            testCase.verifyEmpty(copp.solver.topp2_ra.Problem(pair).path_regularity_tol);
            testCase.verifyEqual( ...
                copp.solver.topp2_ra.Problem(pair, path_regularity_tol=0.5).path_regularity_tol, 0.5);
            testCase.verifyError( ...
                @() copp.solver.copp2_socp.Problem(pair, time, path_regularity_tol=-1), ...
                'MATLAB:validators:mustBeNonnegative');
            testCase.verifyError( ...
                @() copp.solver.topp3_lp.Problem(pair, ones(5, 1), path_regularity_tol=NaN), ...
                'MATLAB:validators:mustBeNonNan');

            a = copp.solver.topp2_ra.solve( ...
                copp.solver.topp2_ra.Problem(pair, path_regularity_tol=Inf));
            testCase.verifySize(a, [5, 1]);
            solves = {
                @(varargin) copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem(pair, varargin{:}))
                @(varargin) copp.solver.reach_set2.backward(copp.solver.reach_set2.Problem(pair, varargin{:}))
                @(varargin) copp.solver.reach_set2.bidirectional(copp.solver.reach_set2.Problem(pair, varargin{:}))
                @(varargin) copp.solver.copp2_socp.solve(copp.solver.copp2_socp.Problem(pair, time, varargin{:}))
                @(varargin) copp.solver.copp2_socp.solve_expert(copp.solver.copp2_socp.Problem(pair, time, varargin{:}))
                @(varargin) copp.solver.topp3_lp.solve(copp.solver.topp3_lp.Problem(pair, a, varargin{:}))
                @(varargin) copp.solver.topp3_lp.solve_expert(copp.solver.topp3_lp.Problem(pair, a, varargin{:}))
                @(varargin) copp.solver.topp3_socp.solve(copp.solver.topp3_socp.Problem(pair, a, varargin{:}))
                @(varargin) copp.solver.topp3_socp.solve_expert(copp.solver.topp3_socp.Problem(pair, a, varargin{:}))
                @(varargin) copp.solver.copp3_socp.solve(copp.solver.copp3_socp.Problem(pair, time, a, varargin{:}))
                @(varargin) copp.solver.copp3_socp.solve_expert(copp.solver.copp3_socp.Problem(pair, time, a, varargin{:}))
                };
            for k = 1:numel(solves)
                solve = solves{k};
                testCase.verifyError(@() solve(), 'copp:SolverError', sprintf('solve %d', k));
                solve('path_regularity_tol', Inf);
            end

            clear cleaner
        end

        function raw_rows_add_to_generated_rows(testCase)
            n = 5;
            [instance, constraints, cleaner] = second_order_instance(n, 1);
            a_instance = copp.solver.topp2_ra.solve( ...
                copp.solver.topp2_ra.Problem({instance, constraints}));

            % Rows written by hand add to the generated rows: a <= 0.1 on
            % station 3.
            constraints.add_raw_constraint_1st(0.1, start_idx_s=3);
            a_capped = copp.solver.topp2_ra.solve( ...
                copp.solver.topp2_ra.Problem({instance, constraints}));
            testCase.verifyLessThanOrEqual(a_capped(3), 0.1 + 1.0e-12);
            testCase.verifyLessThanOrEqual(a_capped, a_instance + 1.0e-12);

            % A problem input is a Constraints object or a pair.
            testCase.verifyError(@() copp.solver.topp2_ra.Problem(instance), 'copp:InvalidArgument');
            testCase.verifyError( ...
                @() copp.solver.topp2_ra.Problem({constraints, instance}), ...
                'copp:InvalidArgument');

            clear cleaner
        end

        function raw_first_order_vectors_follow_stations(testCase)
            rows = copp.Constraints();
            cleaner = onCleanup(@() rows.release());
            rows.append_s(0:4);

            rows.add_raw_constraint_1st([4; 1; 9], start_idx_s=2);
            testCase.verifyEqual(rows.amax_values(), [Inf; 4; 1; 9; Inf]);
            rows.add_raw_constraint_1st([3, 2, 7], start_idx_s=2);
            testCase.verifyEqual(rows.amax_values(), [Inf; 3; 1; 7; Inf]);
            rows.add_raw_constraint_1st([5, 4, 6; 2, 3, 8], start_idx_s=2);
            testCase.verifyEqual(rows.amax_values(), [Inf; 2; 1; 6; Inf]);
            testCase.verifyError(@() rows.add_raw_constraint_1st([1; 2], start_idx_s=5), ...
                'copp:ConstraintError');
            testCase.verifyEqual(rows.amax_values(), [Inf; 2; 1; 6; Inf]);
            clear cleaner
        end

        function raw_higher_order_vectors_follow_stations(testCase)
            rows = copp.Constraints();
            cleaner = onCleanup(@() rows.release());
            rows.append_s(0:4);
            z = zeros(3, 1);
            rows.add_raw_constraint_2nd([1; 3; 1], z, [2; 2; 2], start_idx_s=2);
            rows.add_raw_constraint_3rd(z, z, z, [1; 4; 1], [2, 2, 2], start_idx_s=2);

            % Only station 3 violates either bound. Exclude station 2 from the check.
            [~, e2, e3] = rows.exceed_topp3(ones(3, 1), z, idx_s_start=3);
            testCase.verifyEqual([e2, e3], [1, 2]);
            clear cleaner
        end

        function constraints_raw_rows_pop_and_clear(testCase)
            n = 6;
            rows = copp.Constraints(n);
            cleaner = onCleanup(@() rows.release());
            testCase.verifyTrue(rows.is_empty);
            testCase.verifyEqual(rows.idx_s_range, [1, 0]);
            testCase.verifySize(rows.s_values(), [0, 1]);

            rows.append_s(linspace(0.0, 1.0, n));
            rows.add_raw_constraint_1st(100 * ones(2, n));
            rows.add_raw_constraint_2nd(zeros(2, n), zeros(2, n), 100 * ones(2, n));
            rows.add_raw_constraint_3rd(zeros(2, n), zeros(2, n), zeros(2, n), zeros(2, n), 100 * ones(2, n));
            testCase.verifyEqual(rows.amax_values(), 100 * ones(n, 1));
            testCase.verifyError( ...
                @() rows.add_raw_constraint_2nd(zeros(2, n), zeros(2, n), ones(1, n)), ...
                'copp:InvalidArgument');
            testCase.verifyError(@() rows.append_s([0.5, 0.6]), 'copp:ConstraintError');

            rows.pop_front_n(1);
            testCase.verifyEqual(rows.len, n - 1);
            testCase.verifyEqual(rows.idx_s_range, [2, n]);
            rows.pop_back_n(2);
            testCase.verifyEqual(rows.idx_s_range, [2, n - 2]);

            % keep_idx_s=true starts the next stations at the current first
            % global index; the default restarts the indices at 1.
            rows.clear(keep_idx_s=true);
            testCase.verifyEqual(rows.len, 0);
            rows.append_s([2.0, 3.0]);
            testCase.verifyEqual(rows.idx_s_range, [2, 3]);
            rows.clear();
            rows.append_s([2.0, 3.0]);
            testCase.verifyEqual(rows.idx_s_range, [1, 2]);

            clear cleaner
        end

        function constraints_sliding_window(testCase)
            n = 6;
            rows = copp.Constraints();
            cleaner = onCleanup(@() rows.release());
            s = linspace(0.0, 1.0, n).';
            rows.append_s(s);
            rows.add_raw_constraint_1st(4.0 * ones(1, n));

            rows.pop_front_until(3);
            testCase.verifyEqual(rows.idx_s_range, [3, 6]);
            testCase.verifyEqual(rows.len, 4);
            rows.pop_back_until(6);
            testCase.verifyEqual(rows.idx_s_range, [3, 5]);
            rows.pop_front_n(1);
            rows.pop_back_n(1);
            testCase.verifyEqual(rows.idx_s_range, [4, 4]);
            testCase.verifyEqual(rows.s_values(4, 4), s(4));
            testCase.verifyEqual(rows.amax_values(4, 4), 4.0);

            % Stations appended after the window continue the global indices.
            rows.append_s([1.2, 1.4]);
            testCase.verifyEqual(rows.idx_s_range, [4, 6]);
            rows.pop_front_until(7);
            testCase.verifyEqual(rows.len, 0);

            clear cleaner
        end

        function exceed_topp2_reports_violations(testCase)
            % Nonpositive values mean feasible; NaN means the range is unavailable.
            n = 5;
            [~, constraints, cleaner] = second_order_instance(n, 100);

            [e1, e2] = constraints.exceed_topp2(0.5 * ones(n, 1));
            testCase.verifyLessThanOrEqual([e1, e2], 0);

            [e1_fast, ~] = constraints.exceed_topp2(1.0e6 * ones(n, 1));
            testCase.verifyGreaterThan(e1_fast, 0);

            [e1_tail, e2_tail] = constraints.exceed_topp2(0.5 * ones(n - 1, 1), idx_s_start=2);
            testCase.verifyLessThanOrEqual([e1_tail, e2_tail], 0);

            [e1_nan, e2_nan] = constraints.exceed_topp2(ones(n, 1), idx_s_start=2);
            testCase.verifyTrue(isnan(e1_nan) && isnan(e2_nan));

            clear cleaner
        end

        function exceed_topp3_accepts_vectors_and_profiles(testCase)
            n = 6;
            [~, constraints, cleaner] = third_order_instance(n);
            a = ones(n, 1);
            b = zeros(n, 1);

            [e1, e2, e3] = constraints.exceed_topp3(a, b);
            testCase.verifyLessThanOrEqual([e1, e2, e3], 0);

            % The jump of b inside the first and last intervals violates the
            % jerk rows unless num_stationary=[1, 1] skips those end blocks.
            b_ends = [0; 1.0e3 * ones(n - 2, 1); 0];
            [~, ~, e3_moving] = constraints.exceed_topp3(a, b_ends);
            [~, ~, e3_stationary] = constraints.exceed_topp3(a, b_ends, num_stationary=[1, 1]);
            testCase.verifyGreaterThan(e3_moving, 0);
            testCase.verifyLessThan(e3_stationary, e3_moving);

            % A Profile3rd supplies a, b, and num_stationary together.
            profile = copp.Profile3rd(a, b_ends, num_stationary=[1, 1]);
            [~, ~, p3] = constraints.exceed_topp3(profile);
            testCase.verifyEqual(p3, e3_stationary);

            [~, ~, e3_fast] = constraints.exceed_topp3(a, 1.0e4 * (1:n).');
            testCase.verifyGreaterThan(e3_fast, 0);

            [n1, n2, n3] = constraints.exceed_topp3(a, zeros(n - 1, 1));
            testCase.verifyTrue(all(isnan([n1, n2, n3])));

            testCase.verifyError(@() constraints.exceed_topp3(profile, b), 'copp:InvalidArgument');
            testCase.verifyError( ...
                @() constraints.exceed_topp3(profile, num_stationary=[0, 0]), ...
                'copp:InvalidArgument');
            testCase.verifyError(@() constraints.exceed_topp3(a), 'copp:InvalidArgument');

            clear cleaner
        end
    end
end

function [instance, constraints, cleaner, s] = second_order_instance(n, limit)
%SECOND_ORDER_INSTANCE Track q(s) = [s; 2s] with -limit <= dq_i/dt <= limit
%and -limit <= d2q_i/dt2 <= limit.
robot = copp.Robot(2);
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(limit, -limit) ...
    .with_component_acceleration(limit, -limit));

s = linspace(0.0, 1.0, n).';
instance = robot.track(robot.config(), ...
    struct('q', [s.'; 2 * s.'], 'dq', repmat([1; 2], 1, n), 'ddq', zeros(2, n)), s);
constraints = instance.generate_constraints(limits);
cleaner = onCleanup(@() instance.release());
end

function [instance, constraints, cleaner] = third_order_instance(n)
%THIRD_ORDER_INSTANCE Track q(s) = [s; s] with -100 <= dq_i/dt <= 100,
%-100 <= d2q_i/dt2 <= 100, and -100 <= d3q_i/dt3 <= 100.
robot = copp.Robot(2);
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(100, -100) ...
    .with_component_acceleration(100, -100) ...
    .with_component_jerk(100, -100));

s = linspace(0.0, 1.0, n).';
instance = robot.track(robot.config(), struct( ...
    'q', [s.'; s.'], 'dq', ones(2, n), 'ddq', zeros(2, n), 'dddq', zeros(2, n)), s);
constraints = instance.generate_constraints(limits);
cleaner = onCleanup(@() instance.release());
end

function value = failing_bound(s)
%FAILING_BOUND Bound function that raises an error with its own identifier.
value = 1; %#ok<NASGU>
error('test_robot_constraints:BoundFailed', 'bound failed at s = %g', s);
end

function [instance, constraints, cleaner] = corner_instance()
%CORNER_INSTANCE Five stations of a path whose direction turns by 90 degrees
%between the second and the third station while d2q/ds2 is zero, with
%-1 <= dq_i/dt <= 1, -2 <= d2q_i/dt2 <= 2, and -50 <= d3q_i/dt3 <= 50. The
%default tolerance of the regularity check rejects the path.
robot = copp.Robot(2);
limits = copp.LimitSet(robot);
limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    .with_component_velocity(1, -1) ...
    .with_component_acceleration(2, -2) ...
    .with_component_jerk(50, -50));
s = [0.0, 0.25, 0.5, 0.75, 1.0];
instance = robot.track(robot.config(), struct( ...
    'q', [0.0, 0.25, 0.5, 0.5, 0.5; 0.0, 0.0, 0.0, 0.25, 0.5], ...
    'dq', [1.0, 1.0, 0.0, 0.0, 0.0; 0.0, 0.0, 1.0, 1.0, 1.0], ...
    'ddq', zeros(2, 5), 'dddq', zeros(2, 5)), s);
constraints = instance.generate_constraints(limits);
cleaner = onCleanup(@() instance.release());
end
