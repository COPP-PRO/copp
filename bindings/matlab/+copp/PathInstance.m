classdef PathInstance < handle
    %PATHINSTANCE A path of a robot on a grid of stations.
    %
    % copp.Robot/track creates a PathInstance. It holds the path and what
    % follows from the path and the robot: the path parameter s and the id of
    % every station, the derivatives of the path at every station, and the
    % path itself, for eval(). It holds no limits and no constraint rows, and
    % it never changes.
    %
    % generate_constraints() turns a copp.LimitSet into the constraint
    % rows of this path, and Constraints.add_limits adds further rows. Both
    % only read the instance, so one instance serves any number of limit
    % sets.
    %
    % Give a problem the instance and its rows as a pair,
    % {instance, constraints}. The problem then checks that the path is
    % regular enough to be time-parameterized, and takes the joint torques of
    % COPP objectives from the instance.
    %
    % The instance shares the robot and the path, so it keeps working after
    % they are released. For online planning, create one instance per batch
    % of stations, and number them with the idx_s_start option of
    % Robot.track.
    %
    % Indexing convention:
    %   Stations have 1-based global indices: the stations of the instance
    %   are idx_s_start through idx_s_start + len - 1. The MEX gateway
    %   converts to the 0-based indices of the native library.

    properties (Access = private)
        %NATIVE_ID Registry id for the native CoppPathInstance handle.
        %
        % The private MEX registry maps this uint64 id to the native pointer
        % and owns it. A value of uint64(0) means this MATLAB object has no
        % live native resource.
        native_id uint64 = uint64(0)
    end

    properties (Dependent)
        %DIM Number of joints of the robot.
        dim

        %LEN Number of stations.
        len

        %S Path parameters of the stations, as a column vector.
        s

        %IDX_S_START 1-based global id of the first station.
        idx_s_start

        %SOURCE The copp.Space that the path is given in.
        source

        %PATH_REGULARITY_TOL Tolerance of the path-regularity check.
        %
        % A problem given the instance checks the path regularity with this
        % tolerance before solving. Nonnegative; Inf skips the check. Set it
        % with the path_regularity_tol option of Robot.track.
        path_regularity_tol
    end

    methods (Access = private)
        function obj = PathInstance(native_id)
            %PATHINSTANCE Private constructor from an already-created native handle id.
            %
            % Use copp.Robot/track to create a path instance.
            obj.native_id = uint64(native_id);
        end
    end

    methods
        function delete(obj)
            %DELETE Release the native path instance during MATLAB cleanup.
            obj.release();
        end

        function released = release(obj)
            %RELEASE Explicitly release the native path instance.
            %
            % RELEASED = release(OBJ) returns true when this call released a
            % live native handle and false when OBJ was already released.
            % Constraint rows created from the instance stay valid.
            released = false;
            if obj.native_id ~= uint64(0)
                released = copp.internal.copp_mex('release', obj.native_id);
                obj.native_id = uint64(0);
            end
        end

        function tf = is_valid(obj)
            %IS_VALID Return whether this object still owns a live native path instance.
            if obj.native_id == uint64(0)
                tf = false;
                return
            end
            tf = copp.internal.copp_mex('is_valid', obj.native_id, 'PathInstance');
        end

        function value = get.dim(obj)
            %GET.DIM Query the number of joints of the robot.
            value = copp.internal.copp_mex('instance_dim', obj.native_id_for_mex());
        end

        function value = get.len(obj)
            %GET.LEN Query the number of stations.
            value = copp.internal.copp_mex('instance_len', obj.native_id_for_mex());
        end

        function value = get.s(obj)
            %GET.S Query the path parameters of the stations.
            value = copp.internal.copp_mex('instance_s', obj.native_id_for_mex());
        end

        function value = get.idx_s_start(obj)
            %GET.IDX_S_START Query the 1-based global id of the first station.
            value = copp.internal.copp_mex('instance_idx_s_start', obj.native_id_for_mex()) + 1;
        end

        function value = get.source(obj)
            %GET.SOURCE Query the space that the path is given in.
            value = copp.Space.from_native( ...
                copp.internal.copp_mex('instance_source', obj.native_id_for_mex()));
        end

        function value = get.path_regularity_tol(obj)
            %GET.PATH_REGULARITY_TOL Query the tolerance of the path-regularity check.
            value = copp.internal.copp_mex( ...
                'instance_path_regularity_tol', obj.native_id_for_mex());
        end

        function coefficients = torque_coefficients(obj, idx_s_start, idx_s_final)
            %TORQUE_COEFFICIENTS Compute joint torque coefficients from inverse dynamics.
            %
            % C = OBJ.torque_coefficients() returns copp.TorqueCoefficients
            % for all stored stations. C = OBJ.torque_coefficients(FIRST, LAST)
            % uses the closed interval of one-based global station indices
            % from FIRST to LAST. The robot must have inverse dynamics.
            first = obj.idx_s_start;
            count = obj.len;
            if nargin ~= 1
                if nargin ~= 3
                    error("copp:InvalidArgument", "Supply both station indices or neither.");
                end
                validateattributes(idx_s_start, {'numeric'}, ...
                    {'scalar', 'real', 'finite', 'integer', 'positive'}, mfilename, 'idx_s_start');
                validateattributes(idx_s_final, {'numeric'}, ...
                    {'scalar', 'real', 'finite', 'integer', 'positive'}, mfilename, 'idx_s_final');
                start = double(idx_s_start);
                last = double(idx_s_final);
                if start < first || last < start || last - first >= count
                    error("copp:InvalidArgument", "The station interval must lie within this path instance.");
                end
                first = start;
                count = last - start + 1;
            end
            [a, b, g] = copp.internal.copp_mex( ...
                'instance_torque_coefficients', obj.native_id_for_mex(), first - 1, count);
            coefficients = copp.TorqueCoefficients(first, a, b, g);
        end

        function constraints = generate_constraints(obj, limits)
            %GENERATE_CONSTRAINTS Turn limits into constraint rows on every station of this path.
            %
            % CONSTRAINTS = generate_constraints(OBJ, LIMITS) returns a new
            % copp.Constraints with the rows of the copp.LimitSet
            % LIMITS on the stations of OBJ. The rows carry the station ids
            % of the instance and refer to neither the instance nor the
            % limits. Give a problem both the instance and the rows,
            % {OBJ, CONSTRAINTS}: it then checks that the path can be
            % time-parameterized, and its objectives may use the torque.
            % From the Constraints object alone, it reads only the rows.
            %
            % To add further limits to the rows, or the stations of the next
            % path, use Constraints.add_limits, which also lists the errors.
            arguments
                obj (1,1) copp.PathInstance
                limits (1,1) copp.LimitSet
            end

            id = copp.internal.copp_mex( ...
                'instance_generate_constraints', obj.native_id_for_mex(), limits.native_id_for_mex());
            constraints = copp.Constraints.from_native_id(id);
        end

        function varargout = eval(obj, space, s)
            %EVAL Evaluate the path of the instance at the parameters S.
            %
            % OUT = eval(OBJ, SPACE, S) returns a struct with fields q, dq,
            % ddq, and dddq: dim-by-N matrices, N = numel(S), of the position
            % in SPACE and its first three derivatives with respect to s.
            % SPACE must be the configuration space, robot.config().
            % dddq is empty when the path of the instance has no third
            % derivative.
            %
            % [Q, DQ, DDQ, DDDQ] = eval(OBJ, SPACE, S) returns the same
            % matrices as separate outputs.
            %
            % A copp.Path is evaluated anywhere in its range; a struct of
            % derivatives is known only at its stations.
            arguments
                obj (1,1) copp.PathInstance
                space (1,1) copp.Space
                s {mustBeNumeric, mustBeReal, mustBeFinite}
            end

            nargoutchk(0, 4);
            [q, dq, ddq, dddq] = copp.internal.copp_mex( ...
                'instance_eval', obj.native_id_for_mex(), space.native_struct(), double(s));
            if nargout == 0
                return
            elseif nargout == 1
                varargout{1} = struct('q', q, 'dq', dq, 'ddq', ddq, 'dddq', dddq);
            else
                values = {q, dq, ddq, dddq};
                varargout = values(1:nargout);
            end
        end

        function check_path_regularity(obj, idx_s_start, idx_s_final, opts)
            %CHECK_PATH_REGULARITY Check the path regularity over stations [IDX_S_START, IDX_S_FINAL].
            %
            % check_path_regularity(OBJ, IDX_S_START, IDX_S_FINAL) raises an
            % error when the path is not regular on the 1-based global
            % stations IDX_S_START through IDX_S_FINAL, or when one of them
            % is not a station of the instance.
            %
            % Name-value options:
            %   order:
            %       Derivative order of the check, 2 (default) or 3.
            %   tol:
            %       Tolerance. Defaults to OBJ.path_regularity_tol.
            arguments
                obj (1,1) copp.PathInstance
                idx_s_start (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, mustBePositive}
                idx_s_final (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, mustBePositive}
                opts.order (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, mustBePositive} = 2
                opts.tol = []
            end

            if idx_s_final < idx_s_start
                error("copp:InvalidArgument", "idx_s_final must be >= idx_s_start.");
            end
            if isempty(opts.tol)
                tol = obj.path_regularity_tol;
            else
                validateattributes(opts.tol, {'numeric'}, {'real', 'nonnegative', 'scalar', 'nonnan'}, ...
                    'check_path_regularity', 'tol');
                tol = double(opts.tol);
            end
            copp.internal.copp_mex( ...
                'instance_check_path_regularity', ...
                obj.native_id_for_mex(), ...
                double(idx_s_start - 1), ...
                double(idx_s_final - 1), ...
                double(opts.order), ...
                tol);
        end
    end

    methods (Hidden)
        function id = native_id_for_mex(obj)
            %NATIVE_ID_FOR_MEX Return the registry id after validating liveness.
            if obj.native_id == uint64(0) || ~obj.is_valid()
                error("copp:InvalidHandle", "PathInstance native handle is not valid.");
            end
            id = obj.native_id;
        end
    end

    methods (Static, Hidden)
        function obj = from_native_id(native_id)
            %FROM_NATIVE_ID Wrap a MEX-created path-instance registry id.
            obj = copp.PathInstance(native_id);
        end

        function [is_path, args] = source_args(source, caller)
            %SOURCE_ARGS Convert a path or a struct of derivatives to MEX arguments.
            %
            % A copp.Path gives {path_id}. A struct with fields q, dq, and
            % ddq, and optionally dddq, gives {q, dq, ddq, dddq}, with an empty
            % dddq when the field is absent.
            if isa(source, 'copp.Path') && isscalar(source)
                is_path = true;
                args = {source.native_id_for_mex()};
                return
            end
            if ~(isstruct(source) && isscalar(source))
                error("copp:InvalidArgument", ...
                    "%s takes a copp.Path or a struct with fields q, dq, ddq, and optionally dddq.", caller);
            end
            names = fieldnames(source);
            required = {'q'; 'dq'; 'ddq'};
            missing = setdiff(required, names);
            extra = setdiff(names, [required; {'dddq'}]);
            if ~isempty(missing) || ~isempty(extra)
                error("copp:InvalidArgument", ...
                    "%s takes a struct with fields q, dq, ddq, and optionally dddq.", caller);
            end
            dddq = [];
            if isfield(source, 'dddq')
                dddq = source.dddq;
            end
            values = {source.q, source.dq, source.ddq, dddq};
            for k = 1:numel(values)
                if ~(isnumeric(values{k}) && isreal(values{k}))
                    error("copp:InvalidArgument", ...
                        "%s: the path derivatives must be real numeric matrices.", caller);
                end
                values{k} = double(values{k});
            end
            is_path = false;
            args = values;
        end
    end
end
