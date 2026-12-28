classdef KinematicLimits
    %KINEMATICLIMITS Bounds on the velocity, acceleration, and jerk of a space.
    %
    % In the configuration space, robot.config(), the velocity is
    % dq/dt = q'(s) * ds/dt, and each field bounds every joint i:
    %
    %   component_velocity:      vmin_i <= dq_i/dt <= vmax_i
    %   component_acceleration:  amin_i <= d2q_i/dt2 <= amax_i
    %   component_jerk:          jmin_i <= d3q_i/dt3 <= jmax_i
    %
    % Every field is optional and set by a builder method; an unset field sets
    % no limit. Each side of a field is a copp.Bound: a constant, one value
    % per component, a piecewise-constant function of s, or any function of s.
    % The jerk field needs third derivatives of the path. Constraint rows are
    % added in the order velocity, acceleration, jerk.
    %
    % Add the limits to a copp.LimitSet with LimitSet.add_kinematic; on
    % the stations of a path instance they become constraint rows.
    %
    % Example:
    %   limits = copp.LimitSet(robot);
    %   limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    %       .with_component_velocity([1; 1; 2], -[1; 1; 2]) ...
    %       .with_component_acceleration(copp.SignedBound.symmetric(4)));

    properties (SetAccess = private)
        %COMPONENT_VELOCITY Bounds vmin_i <= dq_i/dt <= vmax_i, or [] when unset.
        component_velocity = []

        %COMPONENT_ACCELERATION Bounds amin_i <= d2q_i/dt2 <= amax_i, or [] when unset.
        component_acceleration = []

        %COMPONENT_JERK Bounds jmin_i <= d3q_i/dt3 <= jmax_i, or [] when unset.
        component_jerk = []
    end

    methods
        function obj = KinematicLimits()
            %KINEMATICLIMITS No limits; add them with the builder methods.
        end

        function obj = with_component_velocity(obj, varargin)
            %WITH_COMPONENT_VELOCITY Bound the velocity of each component.
            %
            % L = with_component_velocity(L, MAX, MIN) sets
            % vmin_i <= dq_i/dt <= vmax_i, with vmax from MAX and vmin from
            % MIN. L = with_component_velocity(L, B) takes both sides from the
            % copp.SignedBound B. MAX and MIN are each a copp.Bound or
            % numeric values for copp.Bound(V).
            obj.component_velocity = copp.SignedBound.from_sides(varargin, "with_component_velocity");
        end

        function obj = with_component_acceleration(obj, varargin)
            %WITH_COMPONENT_ACCELERATION Bound the acceleration of each component.
            %
            % L = with_component_acceleration(L, MAX, MIN) sets
            % amin_i <= d2q_i/dt2 <= amax_i, with amax from MAX and amin from
            % MIN. L = with_component_acceleration(L, B) takes both sides from
            % the copp.SignedBound B.
            obj.component_acceleration = copp.SignedBound.from_sides(varargin, "with_component_acceleration");
        end

        function obj = with_component_jerk(obj, varargin)
            %WITH_COMPONENT_JERK Bound the jerk of each component.
            %
            % L = with_component_jerk(L, MAX, MIN) sets
            % jmin_i <= d3q_i/dt3 <= jmax_i, with jmax from MAX and jmin from
            % MIN. L = with_component_jerk(L, B) takes both sides from the
            % copp.SignedBound B. Jerk limits need third derivatives of
            % the path.
            obj.component_jerk = copp.SignedBound.from_sides(varargin, "with_component_jerk");
        end
    end

    methods (Hidden)
        function s = native_struct(obj)
            %NATIVE_STRUCT Describe the limits for the private MEX gateway.
            %
            % An unset field is passed as [], which sets no limit.
            s = struct( ...
                'component_velocity', copp.KinematicLimits.field_struct(obj.component_velocity), ...
                'component_acceleration', copp.KinematicLimits.field_struct(obj.component_acceleration), ...
                'component_jerk', copp.KinematicLimits.field_struct(obj.component_jerk));
        end
    end

    methods (Static, Access = private)
        function s = field_struct(bound)
            if isempty(bound)
                s = [];
            else
                s = bound.native_struct();
            end
        end
    end
end
