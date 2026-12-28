classdef test_error_handling < matlab.unittest.TestCase
    %TEST_ERROR_HANDLING CoppError facade over MEX-raised MException values.

    methods (Test)
        function copp_error_wraps_native_exception(testCase)
            rows = copp.Constraints(2);
            cleaner = onCleanup(@() rows.release());

            try
                rows.append_s([0.0, 0.0]);
                testCase.verifyFail("append_s should have rejected non-increasing stations.");
            catch err
                wrapped = copp.diag.CoppError.from_exception(err);
                testCase.verifyTrue(copp.diag.is_copp_error(err));
                testCase.verifyTrue(copp.diag.CoppError.is_copp_error(wrapped));
                testCase.verifyEqual(wrapped.identifier, "copp:ConstraintError");
                testCase.verifyEqual(wrapped.category, "ConstraintError");
                testCase.verifyNotEmpty(wrapped.message);

                last = copp.diag.last_error();
                testCase.verifyTrue(isstruct(last));
                testCase.verifyTrue(isfield(last, 'native_status'));
                testCase.verifyTrue(isfield(last, 'status'));
                testCase.verifyTrue(isfield(last, 'detail'));
                testCase.verifyGreaterThan(last.native_status, 0);
                testCase.verifyNotEmpty(char(last.status));
            end

            clear cleaner
        end

        function callback_exception_preserves_percent_backslashes_and_utf8(testCase)
            % MEX throw_error must pass messages via "%s" so sprintf tokens,
            % Windows backslash paths, and UTF-8 text survive verbatim.
            utf8_suffix = char([20013 25991 38169 35823]); % "中文错误"
            expected_path_msg = ['boom %s %d 100% C:\Users\new\tab ', utf8_suffix];
            path = copp.Path.from_evaluator_2nd( ...
                @(s) failing_eval_with_message(s, 'test_error_handling:SpecialChars', expected_path_msg), ...
                dim=1, ...
                s_range=[0, 1]);
            path_cleaner = onCleanup(@() path.release());

            threw = false;
            try
                path.evaluate_up_to_2nd([0.0, 0.5]);
            catch err
                threw = true;
                testCase.verifyEqual(string(err.identifier), "test_error_handling:SpecialChars");
                testCase.verifyEqual(string(err.message), string(expected_path_msg));
            end
            testCase.verifyTrue(threw);
            clear path_cleaner

            expected_dyn_msg = ['torque %d 100% failed at C:\Users\demo\new\tab ', utf8_suffix];
            robot = copp.Robot(1, InverseDynamics= ...
                @(q, dq, ddq) failing_dynamics_with_message(q, dq, ddq, 'test_error_handling:DynSpecialChars', expected_dyn_msg));
            robot_cleaner = onCleanup(@() robot.release());
            limits = copp.LimitSet(robot);
            limits.add_dynamic(copp.TorqueLimits().with_torque(1.0, -1.0));
            instance = robot.track(robot.config(), ...
                struct('q', [0, 0.5, 1.0], 'dq', [1, 1, 1], 'ddq', [0, 0, 0]), [0; 0.5; 1.0]);

            % Turning torque limits into constraint rows evaluates the
            % torques on every station.
            threw_dyn = false;
            try
                instance.generate_constraints(limits);
            catch err
                threw_dyn = true;
                testCase.verifyEqual(string(err.identifier), "test_error_handling:DynSpecialChars");
                testCase.verifyEqual(string(err.message), string(expected_dyn_msg));
            end
            testCase.verifyTrue(threw_dyn);
            clear robot_cleaner
        end

        function caught_reentrant_error_does_not_mask_subsequent_callback_error(testCase)
            % If a callback catches copp:ReentrantHandleAccess and later
            % throws a different error, the outer MEX call must surface the
            % later error rather than the stale reentrant error.
            holder = struct('path', []);
            caught_reentrant = false;

            function [q, dq, ddq] = reentrant_then_throw(~)
                q = []; %#ok<NASGU>
                dq = []; %#ok<NASGU>
                ddq = []; %#ok<NASGU>
                try
                    holder.path.release();
                catch innerErr
                    if string(innerErr.identifier) == "copp:ReentrantHandleAccess"
                        caught_reentrant = true;
                    end
                end
                error('test_error_handling:RealErrorAfterCaughtReentrant', '%s', ...
                    'real error 100% %s C:\Users\new\tab');
            end

            path = copp.Path.from_evaluator_2nd(@reentrant_then_throw, dim=1, s_range=[0, 1]);
            holder.path = path;
            cleaner = onCleanup(@() path.release());

            threw = false;
            try
                path.evaluate_up_to_2nd([0.0, 0.5]);
            catch err
                threw = true;
                testCase.verifyTrue(caught_reentrant);
                testCase.verifyEqual(string(err.identifier), ...
                    "test_error_handling:RealErrorAfterCaughtReentrant");
                testCase.verifyEqual(string(err.message), ...
                    "real error 100% %s C:\Users\new\tab");
            end
            testCase.verifyTrue(threw);

            % An uncaught reentrant release inside a callback must still report
            % copp:ReentrantHandleAccess cleanly.
            holder2 = struct('path', []);
            function [q, dq, ddq] = uncaught_reentrant(~)
                q = []; %#ok<NASGU>
                dq = []; %#ok<NASGU>
                ddq = []; %#ok<NASGU>
                holder2.path.release();
            end

            path2 = copp.Path.from_evaluator_2nd(@uncaught_reentrant, dim=1, s_range=[0, 1]);
            holder2.path = path2;
            cleaner2 = onCleanup(@() path2.release());

            testCase.verifyError( ...
                @() path2.evaluate_up_to_2nd([0.0, 0.5]), ...
                'copp:ReentrantHandleAccess');

            clear cleaner2
            clear cleaner
        end

        function solver_in_a_callback_of_its_rows_is_refused(testCase)
            % A solver that the inverse dynamics start on the same rows would
            % call the inverse dynamics again without end, so it is refused.
            % Queries of the rows call no callback and stay available.
            n = 5;
            instance = [];
            constraints = [];
            rows_in_callback = 0;
            nested_id = "";

            function tau = nested_solve(~, ~, ddq)
                tau = ddq;
                if isempty(constraints) || nested_id ~= ""
                    return
                end
                rows_in_callback = constraints.len;
                try
                    copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem({instance, constraints}));
                    nested_id = "none";
                catch innerErr
                    nested_id = string(innerErr.identifier);
                end
            end

            robot = copp.Robot(1, InverseDynamics=@nested_solve);
            robot_cleaner = onCleanup(@() robot.release());
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
                .with_component_velocity(1, -1) ...
                .with_component_acceleration(1, -1));
            s = linspace(0, 1, n);
            instance = robot.track(robot.config(), ...
                struct('q', s, 'dq', ones(1, n), 'ddq', zeros(1, n)), s);
            constraints = instance.generate_constraints(limits);
            instance_cleaner = onCleanup(@() instance.release());

            % The thermal-energy objective evaluates the joint torques.
            problem = copp.solver.copp2_socp.Problem({instance, constraints}, { ...
                copp.objective.time(1.0)
                copp.objective.thermal_energy(0.1, 1)}, ...
                idx_s_interval=[1, n], a_boundary=[0, 0]);
            a = copp.solver.copp2_socp.solve(problem);
            testCase.verifySize(a, [n, 1]);
            testCase.verifyEqual(nested_id, "copp:ReentrantHandleAccess");
            testCase.verifyEqual(rows_in_callback, n);

            % Outside the callback the same rows solve as usual.
            a_time = copp.solver.topp2_ra.solve(copp.solver.topp2_ra.Problem({instance, constraints}));
            testCase.verifySize(a_time, [n, 1]);

            clear instance_cleaner robot_cleaner
        end

        function last_error_preserved_after_solver_and_eval_errors(testCase)
            % Stack-allocated MEX RAII guards must not wipe TLS last_error on
            % error unwind when their native output structs are still empty.
            robot = copp.Robot(1);
            limits = copp.LimitSet(robot);
            limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
                .with_component_velocity(1.0, -1.0) ...
                .with_component_acceleration(1.0, -1.0));
            instance = robot.track(robot.config(), ...
                struct('q', [0, 0.5, 1.0], 'dq', [1, 1, 1], 'ddq', [0, 0, 0]), [0; 0.5; 1.0]);
            constraints = instance.generate_constraints(limits);
            instance_cleaner = onCleanup(@() instance.release());

            infeasible_problem = copp.solver.topp2_ra.Problem( ...
                {instance, constraints}, idx_s_interval=[1, 3], a_boundary=[100.0, 100.0]);
            threw_solver = false;
            try
                copp.solver.topp2_ra.solve(infeasible_problem, copp.solver.topp2_ra.Options());
            catch
                threw_solver = true;
                last = copp.diag.last_error();
                testCase.verifyGreaterThan(last.native_status, 0);
                testCase.verifyNotEqual(last.status, "ok");
                testCase.verifyGreaterThan(strlength(last.detail), 0);
            end
            testCase.verifyTrue(threw_solver);

            path = copp.Path.from_waypoints([0, 1, 2], s_range=[0, 1]);
            path_cleaner = onCleanup(@() path.release());
            threw_eval = false;
            try
                path.evaluate_up_to_2nd([2.0]);
            catch
                threw_eval = true;
                last_eval = copp.diag.last_error();
                testCase.verifyGreaterThan(last_eval.native_status, 0);
                testCase.verifyNotEqual(last_eval.status, "ok");
                testCase.verifyGreaterThan(strlength(last_eval.detail), 0);
            end
            testCase.verifyTrue(threw_eval);
            clear path_cleaner

            clear instance_cleaner
        end

        function install_copp_validates_sha256_and_rejects_http(testCase)
            % Regression test for install_copp.m SHA-256 regex, corrupt hash
            % rejection, insecure http:// rejection, and path deduplication.
            matlab_root = fileparts(fileparts(mfilename('fullpath')));
            testCase.verifyTrue(isfile(fullfile(matlab_root, 'install_copp.m')));
            original_path = path;
            path_cleaner = onCleanup(@() path(original_path));
            addpath(matlab_root);

            % 1) Reject insecure http:// AssetRoot URLs.
            threw_http = false;
            try
                install_copp(AssetRoot="http://example.com/toolbox");
            catch err
                threw_http = true;
                testCase.verifyEqual(string(err.identifier), "copp:InstallError");
                testCase.verifyTrue(contains(string(err.message), "Insecure HTTP"));
            end
            testCase.verifyTrue(threw_http);

            % 2) Prepare a disposable local directory with a dummy .mltbx file.
            tmp_dir = tempname;
            mkdir(tmp_dir);
            dir_cleaner = onCleanup(@() rmdir(tmp_dir, 's'));

            payload = uint8('copp-sha256-smoke-payload');
            expected_hex = "afe967d23128a535b366f8c59f043bf45809749e856c68875d225a065bb2a942";
            toolbox_path = fullfile(tmp_dir, 'copp-matlab.mltbx');
            sha_path = [toolbox_path, '.sha256'];
            write_bytes(toolbox_path, payload);

            % 2a) Valid "<64-hex>  copp-matlab.mltbx" must pass SHA-256 check
            % and advance into installToolbox (which rejects the non-ZIP dummy
            % payload without modifying installed toolboxes).
            write_text(sha_path, sprintf('%s  copp-matlab.mltbx\n', expected_hex));
            threw_after_valid = false;
            try
                install_copp(AssetRoot=string(tmp_dir));
            catch err
                threw_after_valid = true;
                testCase.verifyNotEqual(string(err.identifier), "copp:InstallError", ...
                    "Valid SHA-256 file must not fail with copp:InstallError: " + string(err.message));
                testCase.verifyFalse(contains(string(err.message), "SHA-256"));
            end
            testCase.verifyTrue(threw_after_valid);

            % 2b) Valid bare 64-hex digest (no trailing filename) must also pass.
            write_text(sha_path, char(expected_hex));
            threw_after_bare = false;
            try
                install_copp(AssetRoot=string(tmp_dir));
            catch err
                threw_after_bare = true;
                testCase.verifyNotEqual(string(err.identifier), "copp:InstallError", ...
                    "Bare valid SHA-256 must not fail with copp:InstallError: " + string(err.message));
            end
            testCase.verifyTrue(threw_after_bare);

            % 2c) Corrupt digest must be rejected with checksum mismatch.
            write_text(sha_path, sprintf('%s  copp-matlab.mltbx\n', repmat('0', 1, 64)));
            threw_mismatch = false;
            try
                install_copp(AssetRoot=string(tmp_dir));
            catch err
                threw_mismatch = true;
                testCase.verifyEqual(string(err.identifier), "copp:InstallError");
                testCase.verifyTrue(contains(string(err.message), "SHA-256 checksum mismatch"));
            end
            testCase.verifyTrue(threw_mismatch);

            % 2d) Malformed checksum file must be rejected.
            write_text(sha_path, 'not-a-valid-sha256  copp-matlab.mltbx');
            threw_format = false;
            try
                install_copp(AssetRoot=string(tmp_dir));
            catch err
                threw_format = true;
                testCase.verifyEqual(string(err.identifier), "copp:InstallError");
                testCase.verifyTrue(contains(string(err.message), "Invalid SHA-256 checksum file format"));
            end
            testCase.verifyTrue(threw_format);

            % 2e) SHA-256 mismatch on the first candidate must abort immediately
            % with copp:InstallError without falling back to subsequent assets.
            write_text(sha_path, sprintf('%s  copp-matlab.mltbx\n', repmat('0', 1, 64)));
            fallback_path = fullfile(tmp_dir, 'copp-matlab-v9.9.9.mltbx');
            fallback_sha = [fallback_path, '.sha256'];
            write_bytes(fallback_path, payload);
            write_text(fallback_sha, sprintf('%s  copp-matlab-v9.9.9.mltbx\n', expected_hex));
            threw_no_fallback = false;
            try
                install_copp(AssetRoot=string(tmp_dir));
            catch err
                threw_no_fallback = true;
                testCase.verifyEqual(string(err.identifier), "copp:InstallError");
                testCase.verifyTrue(contains(string(err.message), "SHA-256 checksum mismatch"));
            end
            testCase.verifyTrue(threw_no_fallback);
            delete(fallback_sha);
            delete(fallback_path);

            % 2f) Pinned Version must not include untagged fallback candidates.
            dry_pinned = install_copp(AssetRoot=string(tmp_dir), Version="v0.3.0", DryRun=true);
            testCase.verifyFalse(any(endsWith(dry_pinned.ToolboxLocations, filesep + "copp-matlab.mltbx")));
            testCase.verifyTrue(any(endsWith(dry_pinned.ToolboxLocations, "copp-matlab-v0.3.0.mltbx")));

            % 3) macOS /tmp vs /private/tmp deduplication in DryRun.
            if ismac && isfolder('/tmp')
                mac_tmp = fullfile('/tmp', ['copp_install_dedup_', char(java.util.UUID.randomUUID())]);
                mkdir(mac_tmp);
                mac_cleaner = onCleanup(@() rmdir(mac_tmp, 's'));
                write_bytes(fullfile(mac_tmp, 'copp-matlab.mltbx'), payload);
                dry_local = install_copp(AssetRoot=string(mac_tmp), DryRun=true);
                testCase.verifyEqual(numel(dry_local.ToolboxLocations), 1);
                clear mac_cleaner
            end


            clear dir_cleaner
            clear path_cleaner
        end
    end
end

function [q, dq, ddq] = failing_eval_with_message(~, id, msg)
q = []; %#ok<NASGU>
dq = []; %#ok<NASGU>
ddq = []; %#ok<NASGU>
error(id, '%s', msg);
end

function tau = failing_dynamics_with_message(~, ~, ~, id, msg)
tau = []; %#ok<NASGU>
error(id, '%s', msg);
end

function write_bytes(path, bytes)
fid = fopen(path, 'wb');
assert(fid >= 0, "Failed to open %s for writing.", path);
cleaner = onCleanup(@() fclose(fid));
fwrite(fid, bytes, 'uint8');
clear cleaner
end

function write_text(path, text)
fid = fopen(path, 'wb');
assert(fid >= 0, "Failed to open %s for writing.", path);
cleaner = onCleanup(@() fclose(fid));
fwrite(fid, unicode2native(char(text), 'UTF-8'), 'uint8');
clear cleaner
end
