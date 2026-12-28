classdef SignedBound
    %SIGNEDBOUND Upper and lower values of a two-sided bound.
    %
    % A signed bound bounds a value c from both sides, c_min <= c <= c_max,
    % with c_max from MAX and c_min from MIN. The two need not be symmetric.
    % Each side is a copp.Bound, or a numeric scalar or vector that
    % converts to one; MAX must be positive and MIN negative, and an infinite
    % value sets no limit on that side.
    %
    % Construction:
    %   B = copp.SignedBound(MAX, MIN)
    %   B = copp.SignedBound.symmetric(LIMIT) bounds -LIMIT <= c <= LIMIT
    %   with a constant positive LIMIT.
    %
    % The limit builders, such as KinematicLimits.with_component_velocity,
    % take either one SignedBound or its two sides.
    %
    % Example:
    %   velocity = copp.SignedBound.symmetric(1);
    %   acceleration = copp.SignedBound([4; 4; 2], -[4; 4; 2]);
    %   limits = copp.KinematicLimits() ...
    %       .with_component_velocity(velocity) ...
    %       .with_component_acceleration(acceleration);

    properties (SetAccess = private)
        %MAX Upper side c_max, a copp.Bound with positive values.
        max

        %MIN Lower side c_min, a copp.Bound with negative values.
        min
    end

    methods
        function obj = SignedBound(max, min)
            %SIGNEDBOUND Two-sided bound min <= c <= max.
            %
            % B = copp.SignedBound(MAX, MIN) takes each side as a
            % copp.Bound or as numeric values for copp.Bound(V).
            arguments
                max
                min
            end

            obj.max = copp.Bound.coerce(max, "max");
            obj.min = copp.Bound.coerce(min, "min");
        end
    end

    methods (Static)
        function obj = symmetric(limit)
            %SYMMETRIC Bound -LIMIT <= c <= LIMIT with a constant positive LIMIT.
            arguments
                limit (1,1) {mustBeNumeric, mustBeReal, mustBePositive}
            end

            obj = copp.SignedBound(double(limit), -double(limit));
        end
    end

    methods (Static, Hidden)
        function bound = from_sides(sides, name)
            %FROM_SIDES Build a SignedBound from {B} or {MAX, MIN}.
            if numel(sides) == 1 && isa(sides{1}, 'copp.SignedBound') && isscalar(sides{1})
                bound = sides{1};
            elseif numel(sides) == 2
                bound = copp.SignedBound(sides{1}, sides{2});
            else
                error("copp:InvalidArgument", ...
                    "%s takes a copp.SignedBound or its two sides, MAX and MIN.", name);
            end
        end
    end

    methods (Hidden)
        function s = native_struct(obj)
            %NATIVE_STRUCT Describe both sides for the private MEX gateway.
            s = struct('max', obj.max.native_struct(), 'min', obj.min.native_struct());
        end
    end
end
