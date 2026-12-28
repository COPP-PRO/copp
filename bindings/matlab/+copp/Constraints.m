classdef Constraints < handle
    %CONSTRAINTS Constraint rows on a grid of stations, which the solvers read.
    %
    % A Constraints object holds stations and the inequality rows that the
    % solver problems read. The rows bound a = (ds/dt)^2, b = d2s/dt2, and
    % c = db/ds = (d3s/dt3)/(ds/dt) on each station:
    %
    %   first order:   a <= amax
    %   second order:  acc_a*a + acc_b*b <= acc_max
    %   third order:   sqrt(a)*(jerk_a*a + jerk_b*b + jerk_c*c + jerk_d) <= jerk_max
    %
    % PathInstance.generate_constraints turns a copp.LimitSet into rows
    % on the stations of a path, and add_limits() adds the rows of further
    % limits or the stations of the next path. Rows can also be written by
    % hand: append stations with append_s(), then add rows on stored stations
    % with add_raw_constraint_1st(), add_raw_constraint_2nd(), and
    % add_raw_constraint_3rd(). Negate a row to write a lower bound.
    %
    % Pass the rows as the first argument of a problem, alone or with the
    % path instance behind them, for example
    % copp.solver.topp2_ra.Problem({instance, constraints}). With the
    % instance, the problem checks that the path is regular enough to be
    % time-parameterized, and objectives can use the joint torques. From the
    % rows alone, it reads only the rows.
    %
    % Matrix convention:
    %   A row or column vector gives one inequality per station. In an
    %   R-by-N matrix, each column gives R inequalities for one station.
    %   To add several rows at a single station, call the method once per
    %   row with scalar inputs and the same start_idx_s.
    %
    % Indexing convention:
    %   Stations have 1-based global indices. idx_s_range is the closed range
    %   [first, last] of the stored stations; first grows when stations are
    %   removed from the front. The MEX gateway converts to the 0-based
    %   indices of the native library.

    properties (Access = private)
        %NATIVE_ID Registry id for the native handle.
        %
        % The private MEX registry maps this uint64 id to the native pointer
        % and owns it. A value of uint64(0) means this MATLAB object has no
        % live native resource.
        native_id uint64 = uint64(0)
    end

    properties (Dependent)
        %LEN Number of stored stations.
        len

        %IS_EMPTY True when no station is stored.
        is_empty

        %IDX_S_RANGE 1-based closed global station range [first, last].
        %
        % Returns [1, 0] when no station is stored, otherwise [I, J] with
        % J = I + len - 1.
        idx_s_range
    end

    methods
        function obj = Constraints(capacity)
            %CONSTRAINTS Create empty constraint rows.
            %
            % OBJ = copp.Constraints() creates rows without stations.
            % OBJ = copp.Constraints(CAPACITY) reserves room for CAPACITY
            % stations; the storage grows as needed.
            arguments
                capacity (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeInteger, mustBeNonnegative} = 0
            end

            obj.native_id = copp.internal.copp_mex('constraints_create', double(capacity));
        end

        function delete(obj)
            %DELETE Release the native handle during MATLAB cleanup.
            obj.release();
        end

        function released = release(obj)
            %RELEASE Explicitly release the native handle.
            %
            % RELEASED = release(OBJ) returns true when this call released a
            % live native handle and false when OBJ was already released.
            released = false;
            if obj.native_id ~= uint64(0)
                released = copp.internal.copp_mex('release', obj.native_id);
                obj.native_id = uint64(0);
            end
        end

        function tf = is_valid(obj)
            %IS_VALID Return whether this object still owns a live native handle.
            if obj.native_id == uint64(0)
                tf = false;
                return
            end
            tf = copp.internal.copp_mex('is_valid', obj.native_id, 'Constraints');
        end

        function value = get.len(obj)
            %GET.LEN Query the number of stored stations.
            value = copp.internal.copp_mex('constraints_len', obj.native_id_for_mex());
        end

        function value = get.is_empty(obj)
            %GET.IS_EMPTY Query whether no station is stored.
            value = copp.internal.copp_mex('constraints_is_empty', obj.native_id_for_mex());
        end

        function value = get.idx_s_range(obj)
            %GET.IDX_S_RANGE Query the 1-based closed global station range.
            value = copp.internal.copp_mex('constraints_idx_s_range', obj.native_id_for_mex());
        end

        function s = s_values(obj, idx_s_first, idx_s_last)
            %S_VALUES Return the path parameters s of stored stations.
            %
            % S = s_values(OBJ) returns the parameter of every stored station
            % as a column vector.
            %
            % S = s_values(OBJ, FIRST, LAST) returns the stations FIRST
            % through LAST, as 1-based global indices; s_values(OBJ, K, K)
            % returns the parameter of station K. LAST < FIRST returns an
            % empty column. A station outside idx_s_range raises an error.
            arguments
                obj (1,1) copp.Constraints
                idx_s_first = []
                idx_s_last = []
            end

            [from0, to0] = obj.station_window(idx_s_first, idx_s_last, 's_values');
            if to0 <= from0
                s = zeros(0, 1);
                return
            end
            s = copp.internal.copp_mex( ...
                'constraints_s_values', obj.native_id_for_mex(), from0, to0);
        end

        function amax = amax_values(obj, idx_s_first, idx_s_last)
            %AMAX_VALUES Return the first-order bounds a <= amax of stored stations.
            %
            % AMAX = amax_values(OBJ) returns the upper bound amax of
            % a = (ds/dt)^2 on every stored station as a column vector; Inf
            % leaves a station unbounded.
            %
            % AMAX = amax_values(OBJ, FIRST, LAST) returns the stations FIRST
            % through LAST, as 1-based global indices, with the same rules as
            % s_values.
            arguments
                obj (1,1) copp.Constraints
                idx_s_first = []
                idx_s_last = []
            end

            [from0, to0] = obj.station_window(idx_s_first, idx_s_last, 'amax_values');
            if to0 <= from0
                amax = zeros(0, 1);
                return
            end
            amax = copp.internal.copp_mex( ...
                'constraints_amax_values', obj.native_id_for_mex(), from0, to0);
        end

        function [e1, e2] = exceed_topp2(obj, a, opts)
            %EXCEED_TOPP2 Maximum TOPP2 constraint violations of an a profile.
            %
            % [E1, E2] = exceed_topp2(OBJ, A) evaluates the node profile
            % A = (ds/dt)^2 on the stations idx_s_start through
            % idx_s_start + numel(A) - 1. The path acceleration of each
            % interval is reconstructed by the TOPP2 relation
            % b(k) = (a(k+1) - a(k)) / (2*(s(k+1) - s(k))), and the
            % second-order rows of both endpoint stations are checked against
            % that interval's b.
            %
            % E1 is the maximum violation of 0 <= a(k) <= amax(k) and E2 the
            % maximum violation of acc_a*a + acc_b*b <= acc_max. Each value is
            % <= 0 when the profile satisfies that constraint order and
            % positive when it is violated. Both are NaN when the station range
            % is not stored or b cannot be reconstructed from A.
            %
            % A solver meets active limits only within its tolerance, so compare
            % the values of a solved profile with a small positive tolerance
            % rather than with 0.
            %
            % Name-value options:
            %   idx_s_start:
            %       1-based station of A(1). Defaults to OBJ.idx_s_range(1).
            arguments
                obj (1,1) copp.Constraints
                a {mustBeNumeric, mustBeReal, mustBeVector, mustBeFinite}
                opts.idx_s_start = []
            end

            idx_s_start = obj.resolve_start_idx_s(opts.idx_s_start, 'exceed_topp2', 'idx_s_start');
            [e1, e2] = copp.internal.copp_mex( ...
                'constraints_exceed_topp2', ...
                obj.native_id_for_mex(), ...
                double(idx_s_start - 1), ...
                double(a));
        end

        function [e1, e2, e3] = exceed_topp3(obj, a, b, opts)
            %EXCEED_TOPP3 Maximum TOPP3 constraint violations of a third-order profile.
            %
            % [E1, E2, E3] = exceed_topp3(OBJ, A, B) evaluates the node
            % profiles A = (ds/dt)^2 and B = d2s/dt2 on the stations
            % idx_s_start through idx_s_start + numel(A) - 1.
            %
            % [E1, E2, E3] = exceed_topp3(OBJ, PROFILE) takes a, b, and
            % num_stationary from a copp.Profile3rd. B and num_stationary
            % must not be passed in this form.
            %
            % E1 is the maximum violation of 0 <= a(k) <= amax(k), E2 of
            % acc_a*a(k) + acc_b*b(k) <= acc_max, and E3 of the original
            % nonlinear third-order rows
            % sqrt(a)*(jerk_a*a + jerk_b*b + jerk_c*c + jerk_d) <= jerk_max,
            % not their linearization. Each interval contributes
            % c = (b(k+1) - b(k)) / (s(k+1) - s(k)) at both of its endpoints;
            % the two stationary blocks are skipped. Each value is <= 0 when the
            % profile satisfies that constraint order and positive when it is
            % violated. All three are NaN when the station range is not
            % stored, A and B differ in length or have fewer than two entries,
            % a station interval is not strictly increasing, or PROFILE holds a
            % non-finite a or b (A and B vectors must be finite).
            %
            % A solver meets active limits only within its tolerance, so compare
            % the values of a solved profile with a small positive tolerance
            % rather than with 0.
            %
            % This audits the profile that is actually delivered, so call it
            % after post-processing such as Profile3rd.force_positive_a.
            %
            % Name-value options:
            %   num_stationary:
            %       [NS0, NSF] stationary interval counts of the profile, as
            %       stored in Profile3rd.num_stationary. Empty (default) means
            %       [0, 0] for A/B vectors; it must stay empty for a
            %       Profile3rd.
            %   idx_s_start:
            %       1-based station of A(1). Defaults to OBJ.idx_s_range(1).
            arguments
                obj (1,1) copp.Constraints
                a
                b = []
                opts.num_stationary = []
                opts.idx_s_start = []
            end

            idx_s_start = obj.resolve_start_idx_s(opts.idx_s_start, 'exceed_topp3', 'idx_s_start');

            if isa(a, 'copp.Profile3rd')
                if ~isscalar(a) || ~isempty(b) || ~isempty(opts.num_stationary)
                    error("copp:InvalidArgument", ...
                        "exceed_topp3 takes b and num_stationary from a scalar Profile3rd; do not pass them separately.");
                end
                a_values = a.a;
                b_values = a.b;
                num_stationary = a.num_stationary;
            else
                if isempty(b)
                    error("copp:InvalidArgument", ...
                        "exceed_topp3 requires b unless a is a Profile3rd.");
                end
                validateattributes(a, {'numeric'}, {'real', 'finite', 'vector'}, 'exceed_topp3', 'a');
                validateattributes(b, {'numeric'}, {'real', 'finite', 'vector'}, 'exceed_topp3', 'b');
                a_values = double(a);
                b_values = double(b);
                num_stationary = [0, 0];
                if ~isempty(opts.num_stationary)
                    num_stationary = double(opts.num_stationary);
                    validateattributes(num_stationary, {'numeric'}, ...
                        {'real', 'finite', 'integer', 'nonnegative', 'numel', 2}, ...
                        'exceed_topp3', 'num_stationary');
                end
            end

            [e1, e2, e3] = copp.internal.copp_mex( ...
                'constraints_exceed_topp3', ...
                obj.native_id_for_mex(), ...
                double(idx_s_start - 1), ...
                a_values, ...
                b_values, ...
                double(num_stationary(1)), ...
                double(num_stationary(2)));
        end

        function obj = add_limits(obj, limits, instance)
            %ADD_LIMITS Add the rows of a limit set on the stations of a path instance.
            %
            % add_limits(OBJ, LIMITS, INSTANCE) turns the copp.LimitSet
            % LIMITS into rows on the stations of the copp.PathInstance
            % INSTANCE. The stations of INSTANCE choose between two uses:
            %
            %   - They start right after the last stored station: the
            %     stations are appended, with their rows. Online planning
            %     grows one Constraints object in this way, batch by batch,
            %     and each batch brings its own limits. Number a batch with
            %     the idx_s_start option of Robot.track.
            %   - They are stored stations, at the same path parameters: these
            %     stations get more rows, and the stricter limit holds. Use a
            %     short path instance to limit only a part of a path.
            %
            % This raises an error when the stations of INSTANCE do neither,
            % LIMITS belongs to another robot, a bound does not fit the
            % stations, a jerk limit meets a path without third derivatives,
            % or the inverse dynamics fail. OBJ is then unchanged.
            arguments
                obj (1,1) copp.Constraints
                limits (1,1) copp.LimitSet
                instance (1,1) copp.PathInstance
            end

            copp.internal.copp_mex( ...
                'constraints_add_limits', ...
                obj.native_id_for_mex(), ...
                limits.native_id_for_mex(), ...
                instance.native_id_for_mex());
        end

        function obj = append_s(obj, s)
            %APPEND_S Append stations with path parameters S.
            %
            % S must be finite, strictly increasing, and start after the last
            % stored station. Empty S changes nothing.
            arguments
                obj (1,1) copp.Constraints
                s {mustBeNumeric, mustBeReal, mustBeFinite}
            end

            if isempty(s)
                return
            end
            copp.internal.copp_mex('constraints_append_s', obj.native_id_for_mex(), double(s));
        end

        function obj = add_raw_constraint_1st(obj, amax, opts)
            %ADD_RAW_CONSTRAINT_1ST Add rows a <= amax over stored stations.
            %
            % A row or column vector AMAX supplies one bound per station.
            % Element k bounds station start_idx_s + k - 1. For an R-by-N
            % matrix, the minimum of column k bounds that station.
            % Inf adds no bound.
            %
            % Name-value options:
            %   start_idx_s:
            %       1-based station of the first column. Defaults to
            %       OBJ.idx_s_range(1).
            arguments
                obj (1,1) copp.Constraints
                amax {mustBeNumeric, mustBeReal}
                opts.start_idx_s = []
            end

            start_idx_s = obj.resolve_start_idx_s(opts.start_idx_s, 'add_raw_constraint_1st', 'start_idx_s');
            copp.internal.copp_mex( ...
                'constraints_add_raw_1st', ...
                obj.native_id_for_mex(), ...
                double(start_idx_s - 1), ...
                raw_rows(amax));
        end

        function obj = add_raw_constraint_2nd(obj, acc_a, acc_b, acc_max, opts)
            %ADD_RAW_CONSTRAINT_2ND Add rows acc_a*a + acc_b*b <= acc_max.
            %
            % ACC_A, ACC_B, and ACC_MAX must have the same shape after
            % converting column vectors to row vectors. Both orientations
            % give one row per station. Column k of an R-by-N matrix gives
            % R rows for station start_idx_s + k - 1.
            %
            % Name-value options:
            %   start_idx_s:
            %       1-based station of the first column. Defaults to
            %       OBJ.idx_s_range(1).
            arguments
                obj (1,1) copp.Constraints
                acc_a {mustBeNumeric, mustBeReal, mustBeFinite}
                acc_b {mustBeNumeric, mustBeReal, mustBeFinite}
                acc_max {mustBeNumeric, mustBeReal}
                opts.start_idx_s = []
            end

            start_idx_s = obj.resolve_start_idx_s(opts.start_idx_s, 'add_raw_constraint_2nd', 'start_idx_s');
            copp.internal.copp_mex( ...
                'constraints_add_raw_2nd', ...
                obj.native_id_for_mex(), ...
                double(start_idx_s - 1), ...
                raw_rows(acc_a), ...
                raw_rows(acc_b), ...
                raw_rows(acc_max));
        end

        function obj = add_raw_constraint_3rd(obj, jerk_a, jerk_b, jerk_c, jerk_d, jerk_max, opts)
            %ADD_RAW_CONSTRAINT_3RD Add rows sqrt(a)*(jerk_a*a + jerk_b*b + jerk_c*c + jerk_d) <= jerk_max.
            %
            % JERK_A, JERK_B, JERK_C, JERK_D, and JERK_MAX must have the same
            % shape after converting column vectors to row vectors. Both
            % orientations give one row per station. Column k of an R-by-N
            % matrix gives R rows for station start_idx_s + k - 1.
            %
            % Name-value options:
            %   start_idx_s:
            %       1-based station of the first column. Defaults to
            %       OBJ.idx_s_range(1).
            arguments
                obj (1,1) copp.Constraints
                jerk_a {mustBeNumeric, mustBeReal, mustBeFinite}
                jerk_b {mustBeNumeric, mustBeReal, mustBeFinite}
                jerk_c {mustBeNumeric, mustBeReal, mustBeFinite}
                jerk_d {mustBeNumeric, mustBeReal, mustBeFinite}
                jerk_max {mustBeNumeric, mustBeReal}
                opts.start_idx_s = []
            end

            start_idx_s = obj.resolve_start_idx_s(opts.start_idx_s, 'add_raw_constraint_3rd', 'start_idx_s');
            copp.internal.copp_mex( ...
                'constraints_add_raw_3rd', ...
                obj.native_id_for_mex(), ...
                double(start_idx_s - 1), ...
                raw_rows(jerk_a), ...
                raw_rows(jerk_b), ...
                raw_rows(jerk_c), ...
                raw_rows(jerk_d), ...
                raw_rows(jerk_max));
        end

        function obj = clear(obj, opts)
            %CLEAR Remove every station and row.
            %
            % With keep_idx_s=true the next appended station takes the global
            % index of the current first station, so the indices of a sliding
            % window do not restart; with keep_idx_s=false (the default) the
            % indices restart at 1.
            arguments
                obj (1,1) copp.Constraints
                opts.keep_idx_s (1,1) logical = false
            end

            copp.internal.copp_mex( ...
                'constraints_clear', obj.native_id_for_mex(), double(opts.keep_idx_s));
        end

        function obj = pop_front_n(obj, n)
            %POP_FRONT_N Remove N stations from the front.
            arguments
                obj (1,1) copp.Constraints
                n (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeInteger, mustBeNonnegative}
            end

            copp.internal.copp_mex('constraints_pop_front_n', obj.native_id_for_mex(), double(n));
        end

        function obj = pop_back_n(obj, n)
            %POP_BACK_N Remove N stations from the back.
            arguments
                obj (1,1) copp.Constraints
                n (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeInteger, mustBeNonnegative}
            end

            copp.internal.copp_mex('constraints_pop_back_n', obj.native_id_for_mex(), double(n));
        end

        function obj = pop_front_until(obj, idx_s_cut)
            %POP_FRONT_UNTIL Remove front stations so the kept stations satisfy idx >= IDX_S_CUT.
            arguments
                obj (1,1) copp.Constraints
                idx_s_cut (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeInteger, mustBePositive}
            end

            copp.internal.copp_mex( ...
                'constraints_pop_front_until', obj.native_id_for_mex(), double(idx_s_cut - 1));
        end

        function obj = pop_back_until(obj, idx_s_cut)
            %POP_BACK_UNTIL Remove back stations so the kept stations satisfy idx < IDX_S_CUT.
            arguments
                obj (1,1) copp.Constraints
                idx_s_cut (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeInteger, mustBePositive}
            end

            copp.internal.copp_mex( ...
                'constraints_pop_back_until', obj.native_id_for_mex(), double(idx_s_cut - 1));
        end
    end

    methods (Hidden)
        function id = native_id_for_mex(obj)
            %NATIVE_ID_FOR_MEX Return the registry id after validating liveness.
            %
            % This hidden method is for package-internal calls into the private
            % MEX gateway. It keeps the raw native pointer hidden behind the
            % registry id.
            if obj.native_id == uint64(0) || ~obj.is_valid()
                error("copp:InvalidHandle", "Constraints native handle is not valid.");
            end
            id = obj.native_id;
        end
    end

    methods (Access = private)
        function adopt_native_id(obj, native_id)
            %ADOPT_NATIVE_ID Release the current handle and own NATIVE_ID instead.
            obj.release();
            obj.native_id = uint64(native_id);
        end

        function start_idx_s = resolve_start_idx_s(obj, requested, caller, arg_name)
            %RESOLVE_START_IDX_S Default a 1-based start station to idx_s_range(1).
            if isempty(requested)
                r = obj.idx_s_range;
                start_idx_s = r(1);
            else
                validateattributes(requested, {'numeric'}, ...
                    {'real', 'finite', 'integer', 'positive', 'scalar'}, ...
                    caller, arg_name);
                start_idx_s = double(requested);
            end
        end

        function [from0, to0] = station_window(obj, first, last, caller)
            %STATION_WINDOW Convert a 1-based closed range to a 0-based half-open one.
            r = obj.idx_s_range;
            if isempty(first)
                first = r(1);
            else
                validateattributes(first, {'numeric'}, ...
                    {'real', 'finite', 'integer', 'positive', 'scalar'}, caller, 'idx_s_first');
            end
            if isempty(last)
                last = r(2);
            else
                validateattributes(last, {'numeric'}, ...
                    {'real', 'finite', 'integer', 'nonnegative', 'scalar'}, caller, 'idx_s_last');
            end
            from0 = double(first) - 1;
            to0 = double(last);
        end
    end

    methods (Static, Hidden)
        function obj = from_native_id(native_id)
            %FROM_NATIVE_ID Wrap a MEX-created constraints registry id.
            obj = copp.Constraints();
            obj.adopt_native_id(native_id);
        end
    end
end

function values = raw_rows(values)
values = double(values);
if iscolumn(values) && numel(values) > 1
    values = values.';
end
end
