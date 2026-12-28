classdef ScpSolver < handle
    %SCPSOLVER Third-order solver for a whole station interval that keeps its reference profile and its last result.
    %
    % This is the recommended way to solve a third-order problem. Each method
    % runs sequential convex programming (SCP) with the solver that it names:
    % it linearizes the third-order constraints around the reference and
    % solves the resulting problem. By default, copp.solver.scp.ScpOptions
    % sets max_iterations to 1, so each call performs one third-order solve.
    % Raise this limit to allow further iterations around each new profile.
    %
    % Without a_ref, the first solve
    % creates the reference with TOPP2-RA and keeps it. A solve with
    % update_reference=true replaces the reference by the a of its profile,
    % so that the next solve starts from it; otherwise the reference stays.
    % Use the solver to solve the same rows several times, for example with
    % different solvers or objectives, or to continue a run.
    %
    % Each solve returns its copp.solver.scp.ScpResult: the profile of
    % its last third-order solve, the number of third-order solves, and the
    % rule that stopped the run; the result property returns it again later.
    % To linearize around a profile of your own and solve a single step, give
    % that profile as a_linearization to copp.solver.topp3.Problem or
    % copp.solver.copp3_socp.Problem instead.
    %
    % The solver keeps its INPUT and reads the rows at every solve: rows
    % changed between solves are used by the next one.
    %
    % Example:
    %   solver = copp.solver.scp.ScpSolver({instance, constraints}, ...
    %       objectives={copp.objective.time(1.0)});
    %   fast = solver.topp3_socp(update_reference=true);
    %   smooth = solver.copp3_socp(options_scp= ...
    %       copp.solver.scp.ScpOptions(max_iterations=5));
    %   profile = smooth.profile;
    %
    % See also copp.solver.scp.ScpOptions, copp.solver.scp.ScpResult

    properties (SetAccess = private)
        %INPUT The constraint rows that the solver reads, as given.
        %
        % A copp.Constraints object, or a cell {instance, constraints}
        % with the copp.PathInstance whose stations the rows describe.
        input

        %IDX_S_INTERVAL Station ids [FIRST, LAST] of the first and the last station, both included.
        idx_s_interval

        %OBJECTIVES The objectives of the COPP3 solves, as a cell of objective descriptors.
        %
        % An empty cell means time with weight 1.
        objectives

        %A_BOUNDARY Values [A_START, A_FINAL] of a at the first and the last station.
        a_boundary

        %B_BOUNDARY Values [B_START, B_FINAL] of b at the first and the last station.
        b_boundary

        %NUM_STATIONARY_MAX Upper bounds [START, FINAL] on the stationary intervals.
        num_stationary_max

        %A_LINEARIZATION_FLOOR Lower limit of the denominators of the third-order linearization.
        a_linearization_floor

        %PATH_REGULARITY_TOL Tolerance of the path regularity check, or [] for that of the path instance.
        path_regularity_tol
    end

    properties (Dependent)
        %RESULT The copp.solver.scp.ScpResult of the last successful solve, or [] before one.
        result

        %PROFILE The copp.Profile3rd of the last successful solve, or [] before one.
        profile

        %A_REF The reference that the next solve starts from, one value of a per station.
        %
        % It is [] before the first solve when no a_ref was given.
        a_ref
    end

    properties (Access = private)
        %NATIVE_ID Registry id for the native CoppScpSolver handle.
        native_id uint64 = uint64(0)
    end

    methods
        function obj = ScpSolver(input, opts)
            %SCPSOLVER Create a solver and check its settings on the current rows.
            %
            % SOLVER = copp.solver.scp.ScpSolver(INPUT) creates a solver for
            % all stations of the rows of INPUT, at rest at both ends. INPUT is
            % a copp.Constraints object, or a cell {instance, constraints}
            % with the copp.PathInstance whose stations the rows describe;
            % torque objectives need the cell.
            %
            % SOLVER = copp.solver.scp.ScpSolver(INPUT, Name=Value) also
            % sets:
            %   - idx_s_interval: station ids [FIRST, LAST] of the first and the
            %     last station, both included; [] (default) takes all stations
            %     of the rows.
            %   - objectives: one objective descriptor of copp.objective, or
            %     a cell of them, for the COPP3 solves; {} (default) means time
            %     with weight 1. Station-indexed values are local to the
            %     interval.
            %   - a_ref: initial reference profile of a = (ds/dt)^2, one finite
            %     nonnegative value per station; [] (default) lets the first
            %     solve create it with TOPP2-RA.
            %   - a_boundary: values of a at the first and the last station;
            %     default [0, 0].
            %   - b_boundary: values of b = d^2s/dt^2 at the first and the last
            %     station; default [0, 0].
            %   - num_stationary_max: number of station intervals next to an
            %     end at rest, a = b = 0, that are modeled with constant
            %     d^3s/dt^3; one integer for both ends or [START, FINAL];
            %     default 1.
            %   - a_linearization_floor: positive lower limit of the
            %     denominators when linearizing near a = 0; default 1e-10.
            %   - path_regularity_tol: tolerance of the path regularity check,
            %     finite and nonnegative, or Inf to skip the check; [] (default)
            %     uses the tolerance of the path instance. Without a path
            %     instance there is no check.
            %
            % This raises an error when the stations are not in the rows, a
            % boundary value or a_ref is invalid, an objective does not fit
            % the interval, the path instance does not match the rows, or the
            % path is not regular.
            arguments
                input = []
                opts.idx_s_interval = []
                opts.objectives = {}
                opts.a_ref {mustBeNumeric, mustBeReal} = []
                opts.a_boundary (1,2) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeNonnegative} = [0, 0]
                opts.b_boundary (1,2) {mustBeNumeric, mustBeReal, mustBeFinite} = [0, 0]
                opts.num_stationary_max = 1
                opts.a_linearization_floor (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBePositive} = 1.0e-10
                opts.path_regularity_tol = []
            end
            if nargin == 0
                % MATLAB calls constructors without arguments to fill object
                % arrays. Such an object owns no native handle.
                return
            end

            [~, constraints] = copp.internal.problem_input(input);
            interval = opts.idx_s_interval;
            if isempty(interval)
                if constraints.len == 0
                    error("copp:InvalidArgument", "The constraints hold no stations.");
                end
                interval = constraints.idx_s_range;
            end
            validateattributes(interval, {'numeric'}, ...
                {'real', 'finite', 'integer', 'positive', 'numel', 2}, 'ScpSolver', 'idx_s_interval');
            interval = reshape(double(interval), 1, 2);
            if interval(2) < interval(1)
                error("copp:InvalidArgument", "idx_s_interval must not end before it starts.");
            end

            num_stationary = double(opts.num_stationary_max);
            validateattributes(num_stationary, {'numeric'}, ...
                {'real', 'finite', 'integer', 'nonnegative', 'vector'}, 'ScpSolver', 'num_stationary_max');
            if isscalar(num_stationary)
                num_stationary = [num_stationary, num_stationary];
            elseif numel(num_stationary) == 2
                num_stationary = reshape(num_stationary, 1, 2);
            else
                error("copp:InvalidArgument", ...
                    "num_stationary_max must be a scalar or a two-element vector.");
            end

            tol = opts.path_regularity_tol;
            if ~isempty(tol) && ~(isnumeric(tol) && isreal(tol) && isscalar(tol) && ~isnan(tol) && tol >= 0)
                error("copp:InvalidArgument", ...
                    "path_regularity_tol must be a nonnegative scalar; Inf skips the check.");
            end

            a_ref = opts.a_ref;
            if ~isempty(a_ref) && ~isvector(a_ref)
                error("copp:InvalidArgument", "a_ref must be empty or a vector.");
            end

            objective_list = opts.objectives;
            if isempty(objective_list)
                objective_list = {};
                args = copp.internal.objective_args({});
            else
                packed = copp.internal.pack_objectives_for_mex(objective_list);
                objective_list = packed.objectives;
                args = copp.internal.objective_args(objective_list);
            end

            obj.native_id = copp.internal.copp_mex('scp_solver_create', ...
                copp.internal.problem_ids(input), ...
                interval(1) - 1, interval(2) - 1, ...
                reshape(double(a_ref), [], 1), ...
                double(opts.a_boundary(1)), double(opts.a_boundary(2)), ...
                double(opts.b_boundary(1)), double(opts.b_boundary(2)), ...
                num_stationary(1), num_stationary(2), ...
                double(opts.a_linearization_floor), ...
                args{:}, ...
                double(tol));
            obj.input = input;
            obj.idx_s_interval = interval;
            obj.objectives = objective_list;
            obj.a_boundary = reshape(double(opts.a_boundary), 1, 2);
            obj.b_boundary = reshape(double(opts.b_boundary), 1, 2);
            obj.num_stationary_max = num_stationary;
            obj.a_linearization_floor = double(opts.a_linearization_floor);
            obj.path_regularity_tol = double(tol);
        end

        function delete(obj)
            %DELETE Release the native solver when the MATLAB object is destroyed.
            obj.release();
        end

        function released = release(obj)
            %RELEASE Release the native solver now.
            %
            % RELEASED = release(SOLVER) returns true when this call released
            % the solver and false when it was released before.
            released = false;
            if obj.native_id ~= uint64(0)
                released = copp.internal.copp_mex('release', obj.native_id);
                obj.native_id = uint64(0);
            end
        end

        function tf = is_valid(obj)
            %IS_VALID True while the native solver is alive.
            if obj.native_id == uint64(0)
                tf = false;
                return
            end
            tf = copp.internal.copp_mex('is_valid', obj.native_id, 'ScpSolver');
        end

        function result = topp3_lp(obj, options, opts)
            %TOPP3_LP Solve with TOPP3-LP and keep the result.
            %
            % RESULT = topp3_lp(SOLVER) does one TOPP3-LP solve with the default
            % options. RESULT = topp3_lp(SOLVER, OPTIONS) uses the
            % copp.clarabel.Options OPTIONS for every third-order solve.
            % RESULT = topp3_lp(..., options_scp=OPTS, update_reference=TF)
            % sets the copp.solver.scp.ScpOptions of the run and whether
            % the a of the profile becomes the reference of the next solve.
            %
            % To decide when to stop, the run compares the LP objective
            % -sum_k w_k a_k of consecutive solves, not the traversal time; the
            % weights w_k depend only on the stations and on the stationary
            % intervals.
            %
            % This raises an error when the rows no longer fit the solver,
            % TOPP2-RA or a third-order solve fails, or the solver ends with a
            % status that OPTIONS does not accept. The solver then keeps its
            % last result, and a reference that TOPP2-RA created.
            arguments
                obj (1,1) copp.solver.scp.ScpSolver
                options (1,1) copp.clarabel.Options = copp.solver.topp3_lp.Options()
                opts.options_scp (1,1) copp.solver.scp.ScpOptions = copp.solver.scp.ScpOptions()
                opts.update_reference (1,1) logical = false
            end
            option_args = options.native_descriptor();
            result = obj.run_scp('scp_solver_topp3_lp', opts, option_args);
        end

        function result = topp3_socp(obj, options, opts)
            %TOPP3_SOCP Minimize time with TOPP3-SOCP and keep the result.
            %
            % RESULT = topp3_socp(SOLVER), topp3_socp(SOLVER, OPTIONS), and
            % topp3_socp(..., options_scp=OPTS, update_reference=TF) work as
            % for topp3_lp.
            %
            % To decide when to stop, the run compares the discrete time
            % objective sum_k w_k / sqrt(a_k) of consecutive solves, over the
            % stations outside the stationary intervals; the weights w_k depend
            % only on the stations.
            %
            % This raises the errors of topp3_lp.
            arguments
                obj (1,1) copp.solver.scp.ScpSolver
                options (1,1) copp.clarabel.Options = copp.solver.topp3_socp.Options()
                opts.options_scp (1,1) copp.solver.scp.ScpOptions = copp.solver.scp.ScpOptions()
                opts.update_reference (1,1) logical = false
            end
            option_args = options.native_descriptor();
            result = obj.run_scp('scp_solver_topp3_socp', opts, option_args);
        end

        function result = copp3_socp(obj, options, opts)
            %COPP3_SOCP Minimize the objectives with COPP3-SOCP and keep the result.
            %
            % RESULT = copp3_socp(SOLVER), copp3_socp(SOLVER, OPTIONS), and
            % copp3_socp(..., options_scp=OPTS, update_reference=TF) work as
            % for topp3_lp. copp3_socp(..., objectives=OBJECTIVES) minimizes
            % OBJECTIVES, in the same forms as at construction, in this solve
            % only; [] (default) uses the objectives of the solver.
            %
            % To decide when to stop, the run evaluates the weighted sum of the
            % objectives on the profile of each solve, and compares
            % consecutive values.
            %
            % This raises the errors of topp3_lp, and an error when an
            % objective is invalid. An error raised by the inverse dynamics is
            % raised unchanged.
            arguments
                obj (1,1) copp.solver.scp.ScpSolver
                options (1,1) copp.clarabel.Options = copp.solver.copp3_socp.Options()
                opts.options_scp (1,1) copp.solver.scp.ScpOptions = copp.solver.scp.ScpOptions()
                opts.update_reference (1,1) logical = false
                opts.objectives = []
            end
            objective_args = copp.internal.objective_args(opts.objectives);
            option_args = options.native_descriptor();
            result = obj.run_scp('scp_solver_copp3_socp', opts, [objective_args, option_args]);
        end

        function value = get.result(obj)
            [present, native] = copp.internal.copp_mex('scp_solver_result', obj.native_id_for_mex());
            if present
                value = copp.solver.scp.ScpResult.from_native(native);
            else
                value = [];
            end
        end

        function value = get.profile(obj)
            outcome = obj.result;
            if isempty(outcome)
                value = [];
            else
                value = outcome.profile;
            end
        end

        function value = get.a_ref(obj)
            [present, values] = copp.internal.copp_mex('scp_solver_a_ref', obj.native_id_for_mex());
            if present
                value = values;
            else
                value = [];
            end
        end
    end

    methods (Hidden)
        function id = native_id_for_mex(obj)
            %NATIVE_ID_FOR_MEX Return the registry id after checking that the solver is alive.
            if obj.native_id == uint64(0) || ~obj.is_valid()
                error("copp:InvalidHandle", "ScpSolver native handle is not valid.");
            end
            id = obj.native_id;
        end
    end

    methods (Access = private)
        function result = run_scp(obj, command, opts, method_args)
            %RUN_SCP Call the MEX gateway for one solve and wrap its result.
            scp_args = opts.options_scp.native_args();
            native = copp.internal.copp_mex(command, obj.native_id_for_mex(), ...
                copp.internal.problem_ids(obj.input), scp_args{:}, ...
                logical(opts.update_reference), method_args{:});
            result = copp.solver.scp.ScpResult.from_native(native);
        end
    end
end
