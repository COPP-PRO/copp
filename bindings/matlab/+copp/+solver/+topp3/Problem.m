classdef Problem
    %PROBLEM Shared TOPP3 problem descriptor.
    %
    % This descriptor is shared by solver.topp3_lp, solver.topp3_socp, and
    % COPP3 facades that inherit from it.
    % Solver-specific Problem classes are convenience facades for
    % readability; they are not strict namespace gates. The shared descriptor
    % stores a reference to its input, a copp.Constraints object or a cell
    % {instance, constraints} with the copp.PathInstance behind the rows,
    % an owned a-linearization profile, and boundary/stationary metadata. The
    % constructor only validates and copies MATLAB data; it does not linearize
    % third-order constraints.
    %
    % Shape convention:
    %   a_linearization may be a row or column vector but is stored as an
    %   s_len-by-1 column. The optional b_linearization and amax_substitute
    %   are stored the same way, or as 0-by-1 columns when empty. a_boundary
    %   and b_boundary are 1-by-2 vectors.
    %   num_stationary_max is a scalar or 1-by-2 vector [start, end]. TOPP3 and
    %   COPP3 solve() functions return Profile3rd objects whose a and b fields
    %   are s_len-by-1 double columns.
    %
    % Lazy linearization:
    %   TOPP3-LP/SOCP solve() calls pass this descriptor to the native solver.
    %   The native solver linearizes third-order constraints at solve time and
    %   only reads the rows; the linearized rows are not stored. Reusing the
    %   same rows with a different a_linearization is valid.

    properties (SetAccess = private)
        %INPUT Constraint rows this problem reads, alone or with their path instance.
        %
        % A copp.Constraints object, or a cell {instance, constraints}
        % with the copp.PathInstance whose stations the rows describe.
        % With the path instance, solve() also checks the path regularity.
        input

        %A_LINEARIZATION Owned node profile used for third-order linearization.
        a_linearization

        %IDX_S_START Public 1-based first station covered by this problem.
        idx_s_start

        %IDX_S_FINAL Public 1-based final station covered by this problem.
        idx_s_final

        %IDX_S_INTERVAL Closed 1-based interval [idx_s_start, idx_s_final].
        idx_s_interval

        %A_BOUNDARY Endpoint values [a_start, a_final].
        a_boundary

        %B_BOUNDARY Endpoint values [b_start, b_final].
        b_boundary

        %NUM_STATIONARY_MAX_START Maximum number of stationary intervals at the start.
        num_stationary_max_start

        %NUM_STATIONARY_MAX_END Maximum number of stationary intervals at the end.
        num_stationary_max_end

        %NUM_STATIONARY_MAX Limits on stationary interval counts [start, end].
        num_stationary_max

        %A_LINEARIZATION_FLOOR Native floor used while linearizing a.
        a_linearization_floor

        %B_LINEARIZATION Optional owned b profile paired with a_linearization.
        %
        % A 0-by-1 column selects direct linearization. An s_len-by-1 column
        % selects adaptive linearization around (a_linearization, b_linearization).
        b_linearization

        %AMAX_SUBSTITUTE Optional first-order bounds that replace those of the rows.
        %
        % A 0-by-1 column keeps the bounds a <= amax of the rows. An
        % s_len-by-1 column replaces them on the stations of the problem:
        % a(k) <= amax_substitute(k) on station idx_s_start + k - 1.
        amax_substitute

        %PATH_REGULARITY_TOL Tolerance of the path regularity check, or [].
        %
        % [] keeps the tolerance of the path instance in INPUT. A value
        % replaces it for this problem: nonnegative, or Inf to skip the check.
        % Without a path instance there is no check.
        path_regularity_tol

        %S_LEN Number of stations covered by a_linearization.
        s_len
    end

    methods
        function obj = Problem(input, a_linearization, opts)
            %PROBLEM Construct a shared TOPP3 problem descriptor.
            %
            % P = copp.solver.topp3.Problem(INPUT, A_LINEARIZATION) covers
            % numel(A_LINEARIZATION) stations of INPUT, a copp.Constraints
            % object or a cell {instance, constraints} with the
            % copp.PathInstance behind the rows, from its first stored
            % station, and uses zero a/b endpoint values. A_LINEARIZATION may
            % be 1-by-N or N-by-1 and is stored as an N-by-1 column.
            %
            % Name-value options:
            %   idx_s_start:
            %       Public 1-based first station. Defaults to the first stored
            %       station of the constraints.
            %   a_boundary:
            %       1-by-2 nonnegative endpoint values [a_start, a_final].
            %   b_boundary:
            %       1-by-2 endpoint accelerations [b_start, b_final].
            %   num_stationary_max:
            %       Maximum stationary interval counts. Use one nonnegative
            %       integer for both ends or [start, end] for separate limits.
            %   a_linearization_floor:
            %       Positive finite floor forwarded to the native solver.
            %   b_linearization:
            %       Optional path acceleration profile b(k) paired with
            %       A_LINEARIZATION. Empty (the default) linearizes every
            %       third-order row of station k at the same anchor,
            %       max(a_linearization(k), a_linearization_floor). A
            %       non-empty vector selects adaptive linearization: each row
            %       is anchored where it is nearly active at the feasible state
            %       (a_linearization, b_linearization), so a slack row is
            %       anchored high and a tight one stays near the state. It must
            %       have the same length as A_LINEARIZATION; solving raises
            %       copp:SolverError otherwise. The pair must
            %       be the a and b of one previously solved third-order
            %       Profile3rd; the b of a TOPP2 profile is discretized
            %       differently and must not be used. Prefer this mode when a
            %       spans a wide range, especially near zero. For finite, distinct
            %       jerk bounds on an axis, direct linearization gives
            %       a(k) <= 3*max(a_linearization(k), a_linearization_floor).
            %       On profiles well away from zero the direct mode is cheaper
            %       and nearly identical.
            %   amax_substitute:
            %       Optional first-order upper bounds, one value per station of
            %       the problem. When given, they replace the bounds of the
            %       rows on those stations: a(k) <= amax_substitute(k) on
            %       station idx_s_start + k - 1. A common choice is a TOPP2-RA
            %       profile, which tightens the linearized third-order rows.
            %       The rows do not change, and exceed_topp3 keeps checking
            %       the bounds of the rows. Values must be nonnegative and not
            %       NaN; Inf leaves a station unbounded. Empty (the default)
            %       keeps the bounds of the rows.
            %   path_regularity_tol:
            %       Tolerance of the path regularity check for this problem:
            %       nonnegative, or Inf to skip the check. [] (the default)
            %       keeps the tolerance of the path instance.
            %
            % Example (refine around a previously solved third-order profile):
            %   profile = copp.solver.topp3_lp.solve(problem);
            %   refined = copp.solver.topp3_lp.Problem(problem.input, max(profile.a, 0), ...
            %       idx_s_start=problem.idx_s_start, ...
            %       a_boundary=problem.a_boundary, b_boundary=problem.b_boundary, ...
            %       num_stationary_max=problem.num_stationary_max, ...
            %       b_linearization=profile.b);
            arguments
                input
                a_linearization {mustBeNumeric, mustBeReal, mustBeVector, mustBeFinite}
                opts.idx_s_start = []
                opts.a_boundary (1,2) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeNonnegative} = [0, 0]
                opts.b_boundary (1,2) {mustBeNumeric, mustBeReal, mustBeFinite} = [0, 0]
                opts.num_stationary_max = 1
                opts.a_linearization_floor (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBePositive} = 1.0e-10
                opts.b_linearization {mustBeNumeric, mustBeReal, mustBeFinite} = []
                opts.amax_substitute {mustBeNumeric, mustBeReal} = []
                opts.path_regularity_tol {mustBeNumeric, mustBeReal, mustBeScalarOrEmpty, mustBeNonNan, mustBeNonnegative} = []
            end

            [~, constraints] = copp.internal.problem_input(input);

            a_lin = reshape(double(a_linearization), [], 1);
            if isempty(a_lin)
                error("copp:InvalidArgument", ...
                    "a_linearization must contain at least one station.");
            end
            if any(a_lin < 0)
                error("copp:InvalidArgument", ...
                    "a_linearization must be nonnegative.");
            end

            b_lin = reshape(double(opts.b_linearization), [], 1);
            if ~isempty(b_lin) && ~isvector(opts.b_linearization)
                error("copp:InvalidArgument", ...
                    "b_linearization must be empty or a vector.");
            end

            num_stationary = double(opts.num_stationary_max);
            validateattributes(num_stationary, {'numeric'}, ...
                {'real', 'finite', 'integer', 'nonnegative', 'vector'}, ...
                'Problem', 'num_stationary_max');
            if isscalar(num_stationary)
                num_stationary = [num_stationary, num_stationary];
            elseif numel(num_stationary) == 2
                num_stationary = reshape(num_stationary, 1, 2);
            else
                error("copp:InvalidArgument", ...
                    "num_stationary_max must be a scalar or a two-element vector.");
            end

            r = constraints.idx_s_range;
            if isempty(opts.idx_s_start)
                idx_start = r(1);
            else
                validateattributes(opts.idx_s_start, {'numeric'}, ...
                    {'real', 'finite', 'integer', 'positive', 'scalar'}, ...
                    'Problem', 'idx_s_start');
                idx_start = double(opts.idx_s_start);
            end
            idx_final = idx_start + numel(a_lin) - 1;
            if constraints.len == 0 || idx_start < r(1) || idx_final > r(2)
                error("copp:InvalidArgument", ...
                    "a_linearization extends past the stored station range.");
            end

            amax_sub = reshape(double(opts.amax_substitute), [], 1);
            if ~isempty(amax_sub)
                if ~isvector(opts.amax_substitute) || numel(amax_sub) ~= numel(a_lin)
                    error("copp:InvalidArgument", ...
                        "amax_substitute must be empty or have one value per station of the problem.");
                end
                if any(isnan(amax_sub)) || any(amax_sub < 0)
                    error("copp:InvalidArgument", ...
                        "amax_substitute must be nonnegative and not NaN; Inf leaves a station unbounded.");
                end
            end

            obj.input = input;
            obj.a_linearization = a_lin;
            obj.idx_s_start = idx_start;
            obj.idx_s_final = idx_final;
            obj.idx_s_interval = [idx_start, idx_final];
            obj.a_boundary = reshape(double(opts.a_boundary), 1, 2);
            obj.b_boundary = reshape(double(opts.b_boundary), 1, 2);
            obj.num_stationary_max_start = num_stationary(1);
            obj.num_stationary_max_end = num_stationary(2);
            obj.num_stationary_max = num_stationary;
            obj.a_linearization_floor = double(opts.a_linearization_floor);
            obj.b_linearization = b_lin;
            obj.amax_substitute = amax_sub;
            obj.path_regularity_tol = double(opts.path_regularity_tol);
            obj.s_len = numel(a_lin);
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

        function varargout = native_descriptor(obj)
            %NATIVE_DESCRIPTOR Convert this MATLAB descriptor to MEX arguments.
            %
            % The first returned value is the registry id of the rows and the
            % second the native 0-based start station. a_linearization,
            % b_linearization (empty selects direct linearization), and
            % amax_substitute (empty keeps the bounds of the rows) are borrowed
            % by MEX only during the solve call, which linearizes the
            % third-order constraints and only reads the native rows.
            varargout = { ...
                copp.internal.problem_ids(obj.input), ...
                double(obj.idx_s_start - 1), ...
                double(obj.a_linearization), ...
                double(obj.a_boundary(1)), ...
                double(obj.a_boundary(2)), ...
                double(obj.b_boundary(1)), ...
                double(obj.b_boundary(2)), ...
                double(obj.num_stationary_max_start), ...
                double(obj.num_stationary_max_end), ...
                double(obj.a_linearization_floor), ...
                double(obj.b_linearization), ...
                double(obj.amax_substitute)};
        end
    end
end
