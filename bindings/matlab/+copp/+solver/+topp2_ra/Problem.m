classdef Problem
    %PROBLEM Borrowed TOPP2-RA problem descriptor.
    %
    % Problem stores a reference to its input, a copp.Constraints object
    % or a cell {instance, constraints} with the copp.PathInstance behind
    % the rows, plus a closed station interval and boundary values for
    % a = (ds/dt)^2. It does not copy the rows: every solve() call reads the
    % current rows, which must still be valid then.
    %
    % Shape convention:
    %   idx_s_interval is a 1-by-2 vector [idx_s_start, idx_s_final].
    %   a_boundary is a 1-by-2 vector [a_start, a_final]. solve() returns an
    %   s_len-by-1 profile column vector.
    %
    % MATLAB indexing:
    %   idx_s_interval is public 1-based and closed: [first, final]. The hidden
    %   native_descriptor() method converts it to the 0-based closed interval
    %   expected by the C ABI Topp2Problem descriptor.

    properties (SetAccess = private)
        %INPUT Constraint rows this problem reads, alone or with their path instance.
        %
        % A copp.Constraints object, or a cell {instance, constraints}
        % with the copp.PathInstance whose stations the rows describe. The
        % solver borrows the native handles only during solve(). With the path
        % instance, solve() also checks the path regularity.
        input

        %IDX_S_INTERVAL Closed 1-based station interval [idx_s_start, idx_s_final].
        %
        % Both endpoints are included. The default interval is the idx_s_range
        % of the constraints, every stored station.
        idx_s_interval

        %A_BOUNDARY Endpoint values [a_start, a_final].
        %
        % a is the squared parameter speed, a = (ds/dt)^2. TOPP2-RA commonly uses
        % [0, 0] for rest-to-rest motion.
        a_boundary

        %PATH_REGULARITY_TOL Tolerance of the path regularity check, or [].
        %
        % [] keeps the tolerance of the path instance in INPUT. A value
        % replaces it for this problem: nonnegative, or Inf to skip the check.
        % Without a path instance there is no check.
        path_regularity_tol

        %S_LEN Number of stations covered by idx_s_interval.
        %
        % This equals idx_s_interval(2) - idx_s_interval(1) + 1 and matches the
        % length of the profile returned by solve().
        s_len
    end

    methods
        function obj = Problem(input, opts)
            %PROBLEM Construct and validate a TOPP2-RA problem descriptor.
            %
            % P = copp.solver.topp2_ra.Problem(INPUT) covers every stored
            % station of INPUT, a copp.Constraints object or a cell
            % {instance, constraints} with the copp.PathInstance behind
            % the rows, and uses a_boundary=[0, 0].
            %
            % P = ...Problem(INPUT, idx_s_interval=[I, J],
            % a_boundary=[A0, AF]) uses a closed 1-based station interval and
            % explicit boundary values. idx_s_interval and a_boundary are both
            % 1-by-2 vectors. Validation is intentionally performed on the
            % MATLAB side for shape, indexing, and finite values before the
            % native solver performs deeper feasibility checks.
            %
            % P = ...Problem(..., path_regularity_tol=TOL) checks the path
            % regularity with TOL instead of the tolerance of the path
            % instance: nonnegative, or Inf to skip the check.
            arguments
                input
                opts.idx_s_interval = []
                opts.a_boundary (1,2) {mustBeNumeric, mustBeReal, mustBeFinite} = [0, 0]
                opts.path_regularity_tol {mustBeNumeric, mustBeReal, mustBeScalarOrEmpty, mustBeNonNan, mustBeNonnegative} = []
            end

            [~, constraints] = copp.internal.problem_input(input);

            r = constraints.idx_s_range;
            if isempty(opts.idx_s_interval)
                idx = r;
            else
                idx = double(opts.idx_s_interval);
            end

            validateattributes(idx, {'numeric'}, ...
                {'real', 'finite', 'integer', 'positive', 'numel', 2}, ...
                'Problem', 'idx_s_interval');
            validateattributes(opts.a_boundary, {'numeric'}, ...
                {'real', 'finite', 'nonnegative', 'numel', 2}, ...
                'Problem', 'a_boundary');

            idx = reshape(idx, 1, 2);
            if idx(2) < idx(1)
                error("copp:InvalidArgument", ...
                    "idx_s_interval must be a closed increasing 1-based interval.");
            end
            if constraints.len == 0 || idx(1) < r(1) || idx(2) > r(2)
                error("copp:InvalidArgument", ...
                    "idx_s_interval exceeds the stored station range.");
            end

            obj.input = input;
            obj.idx_s_interval = idx;
            obj.a_boundary = reshape(double(opts.a_boundary), 1, 2);
            obj.path_regularity_tol = double(opts.path_regularity_tol);
            obj.s_len = idx(2) - idx(1) + 1;
        end
    end

    methods (Hidden)
        function tol = native_path_regularity_tol(obj)
            %NATIVE_PATH_REGULARITY_TOL Last MEX argument of a solve.
            %
            % [] keeps the tolerance of the path instance; a scalar replaces
            % it for this problem.
            tol = double(obj.path_regularity_tol);
        end

        function [ids, idx_s_start, idx_s_final, a_start, a_final] = native_descriptor(obj)
            %NATIVE_DESCRIPTOR Convert this MATLAB descriptor to MEX arguments.
            %
            % Returns:
            %   ids:
            %       uint64 MEX registry ids [instance_id, constraints_id];
            %       instance_id is zero without a path instance.
            %   idx_s_start, idx_s_final:
            %       0-based closed native station interval.
            %   a_start, a_final:
            %       Boundary values forwarded to Topp2Problem.
            ids = copp.internal.problem_ids(obj.input);
            idx_s_start = double(obj.idx_s_interval(1) - 1);
            idx_s_final = double(obj.idx_s_interval(2) - 1);
            a_start = double(obj.a_boundary(1));
            a_final = double(obj.a_boundary(2));
        end
    end
end
