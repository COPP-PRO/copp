classdef Bound
    %BOUND Values of one side of a limit, for every component and station.
    %
    % A bound gives the value b_i(s) for component i at the path parameter s.
    % An upper bound must be positive and a lower bound negative; an infinite
    % value sets no limit, and no constraint row is added for it. The values
    % at a station are computed when the limit becomes constraint rows there,
    % so one bound serves any number of paths.
    %
    % Construction:
    %   B = copp.Bound(V) with a numeric scalar V is the same value for
    %   every component and every s: b_i(s) = V. A numeric vector V gives one
    %   value per component, the same for every s: b_i(s) = V(i).
    %   B = copp.Bound.piecewise(BREAKS, VALUES) is a piecewise-constant
    %   function of s, the same for every component.
    %   B = copp.Bound.from_function(F) is any function of s.
    %   B = copp.Bound.per_station(M) gives one value per component and
    %   per station of a path instance: b_i = M(i, j) at its station j.
    %
    % Limit builders such as KinematicLimits.with_component_velocity accept a
    % numeric scalar or vector wherever they accept a Bound and convert it
    % with copp.Bound(V).
    %
    % Example:
    %   % Upper bound 1 on [0, 0.5] and 2 on [0.5, 1]; 1 holds at s = 0.5.
    %   vmax = copp.Bound.piecewise([0, 0.5, 1], [1, 2]);
    %   limits = copp.KinematicLimits().with_component_velocity(vmax, -2);

    properties (SetAccess = private)
        %KIND "constant", "per_component", "piecewise", "function", or "per_station".
        kind (1,1) string = "constant"

        %VALUES Constant value, per-component values, or one value per segment.
        %
        % A column vector: one entry for a constant bound, one per component
        % for a per-component bound, and one per segment for a piecewise
        % bound. Empty for a function bound.
        values (:,1) double = zeros(0, 1)

        %BREAKS Breaks of a piecewise bound as a column vector; empty otherwise.
        breaks (:,1) double = zeros(0, 1)

        %FN Function handle of a function bound; empty otherwise.
        fn = []

        %MATRIX Values of a per-station bound, one row per component and one column per station; empty otherwise.
        matrix double = zeros(0, 0)
    end

    methods
        function obj = Bound(value)
            %BOUND Constant or per-component bound from numeric values.
            %
            % B = copp.Bound(V) with a scalar V gives b_i(s) = V for every
            % component i. A vector V gives b_i(s) = V(i), one value per
            % component, and may be a row or column. Inf and -Inf set no
            % limit; NaN is not allowed.
            arguments
                value {mustBeNumeric, mustBeReal, mustBeVector, mustBeNonNan}
            end

            if isscalar(value)
                obj.kind = "constant";
            else
                obj.kind = "per_component";
            end
            obj.values = reshape(double(value), [], 1);
        end
    end

    methods (Static)
        function obj = piecewise(breaks, values)
            %PIECEWISE Bound that is constant on each segment of s.
            %
            % B = copp.Bound.piecewise(BREAKS, VALUES) with breaks
            % b_0 < b_1 < ... < b_m and values v_0, ..., v_(m-1) is v_j for
            % b_j <= s <= b_(j+1), the same for every component. BREAKS holds
            % m + 1 >= 2 finite, strictly increasing values and VALUES holds m
            % values. At an interior break both neighboring values hold, so
            % the stricter one applies: the smaller for an upper bound and the
            % larger for a lower bound. A station outside [b_0, b_m] is an
            % error. An infinite value leaves its segment unbounded.
            arguments
                breaks {mustBeNumeric, mustBeReal, mustBeVector, mustBeFinite}
                values {mustBeNumeric, mustBeReal, mustBeVector, mustBeNonNan}
            end

            if numel(breaks) < 2 || numel(values) ~= numel(breaks) - 1
                error("copp:InvalidArgument", ...
                    "Bound.piecewise needs m + 1 >= 2 breaks and m values; got %d breaks and %d values.", ...
                    numel(breaks), numel(values));
            end
            if any(diff(double(breaks)) <= 0)
                error("copp:InvalidArgument", ...
                    "Bound.piecewise breaks must increase strictly.");
            end

            obj = copp.Bound(Inf);
            obj.kind = "piecewise";
            obj.values = reshape(double(values), [], 1);
            obj.breaks = reshape(double(breaks), [], 1);
        end

        function obj = from_function(fn)
            %FROM_FUNCTION Bound given by any function of s.
            %
            % B = copp.Bound.from_function(F) calls V = F(S) with the
            % scalar path parameter S of each station when the limit becomes
            % constraint rows, in PathInstance.generate_constraints and
            % Constraints.add_limits. V must be a real vector with one value
            % per component: V(i) gives b_i(s). Inf leaves component i
            % unbounded at that station; NaN is an error.
            %
            % The copp.LimitSet that holds the limit keeps F alive. An
            % error raised in F stops the call that adds the constraint rows
            % with the identifier and message of that error.
            %
            % Example:
            %   % Velocity bound that tightens toward the end of the path.
            %   vmax = copp.Bound.from_function(@(s) [1; 1; 2] * (1 - 0.5 * s));
            arguments
                fn (1,1) function_handle
            end

            obj = copp.Bound(Inf);
            obj.kind = "function";
            obj.values = zeros(0, 1);
            obj.fn = fn;
        end

        function obj = per_station(values)
            %PER_STATION Bound with one value per component and per station of a path instance.
            %
            % B = copp.Bound.per_station(M) with a k-by-n matrix M gives
            % b_i = M(i, j) for component i at station j of a path instance,
            % counted from the first station of the instance: one row per
            % component and one column per station. Such a limit fits only
            % path instances with n stations and is an error on any other. To
            % limit a part of a longer path, use a path instance on just these
            % stations; see Constraints.add_limits. An infinite value leaves
            % its component unbounded at that station; NaN is not allowed.
            %
            % Example:
            %   % A joint acceleration bound that falls from 10 to 5 over 151
            %   % stations, the same for all six joints.
            %   amax = copp.Bound.per_station(repmat(linspace(10, 5, 151), 6, 1));
            arguments
                values {mustBeNumeric, mustBeReal, mustBeNonempty, mustBeNonNan}
            end

            if ~ismatrix(values)
                error("copp:InvalidArgument", ...
                    "Bound.per_station needs a matrix with one row per component and one column per station.");
            end
            obj = copp.Bound(Inf);
            obj.kind = "per_station";
            obj.values = zeros(0, 1);
            obj.matrix = double(values);
        end
    end

    methods (Static, Hidden)
        function bound = coerce(value, name)
            %COERCE Convert a Bound or numeric values into a Bound.
            if isa(value, 'copp.Bound')
                if ~isscalar(value)
                    error("copp:InvalidArgument", "%s must be a scalar copp.Bound.", name);
                end
                bound = value;
            elseif isnumeric(value)
                if isempty(value) || ~isvector(value) || ~isreal(value) || any(isnan(value))
                    error("copp:InvalidArgument", ...
                        "%s must be a non-NaN real scalar or vector, or a copp.Bound.", name);
                end
                bound = copp.Bound(value);
            else
                error("copp:InvalidArgument", ...
                    "%s must be a numeric scalar or vector, or a copp.Bound.", name);
            end
        end
    end

    methods (Hidden)
        function s = native_struct(obj)
            %NATIVE_STRUCT Describe this bound for the private MEX gateway.
            %
            % The kind codes match the C ABI CoppBoundKind values.
            switch obj.kind
                case "constant"
                    code = 1;
                case "per_component"
                    code = 2;
                case "piecewise"
                    code = 3;
                case "function"
                    code = 4;
                otherwise
                    code = 5;
            end
            s = struct( ...
                'kind', code, ...
                'values', obj.values, ...
                'breaks', obj.breaks, ...
                'fn', {obj.fn}, ...
                'matrix', obj.matrix);
        end
    end
end
