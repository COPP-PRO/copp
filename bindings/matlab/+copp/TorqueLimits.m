classdef TorqueLimits
    %TORQUELIMITS Torque limits on the joints of a robot.
    %
    % The torque field bounds taumin_i <= tau_i <= taumax_i for each joint i,
    % with one value per joint. The torque tau comes from the inverse dynamics
    % of the robot, so the robot needs them when the limits become constraint
    % rows; copp.PointMass gives tau = d2q/dt2. Add the limits to a
    % copp.LimitSet with LimitSet.add_dynamic.
    %
    % Example:
    %   limits = copp.LimitSet(robot);
    %   limits.add_dynamic(copp.TorqueLimits() ...
    %       .with_torque([10; 10; 5], -[10; 10; 5]));

    properties (SetAccess = private)
        %TORQUE Bounds taumin_i <= tau_i <= taumax_i, or [] when unset.
        torque = []
    end

    methods
        function obj = TorqueLimits()
            %TORQUELIMITS No limits; add them with the builder methods.
        end

        function obj = with_torque(obj, varargin)
            %WITH_TORQUE Bound the torque of each joint.
            %
            % L = with_torque(L, MAX, MIN) sets taumin_i <= tau_i <= taumax_i,
            % with taumax from MAX and taumin from MIN. L = with_torque(L, B)
            % takes both sides from the copp.SignedBound B. MAX and MIN
            % are each a copp.Bound or numeric values for
            % copp.Bound(V).
            obj.torque = copp.SignedBound.from_sides(varargin, "with_torque");
        end
    end

    methods (Hidden)
        function s = native_struct(obj)
            %NATIVE_STRUCT Describe the torque bound for the private MEX gateway.
            %
            % An unset torque bound is passed as [], which sets no limit.
            if isempty(obj.torque)
                s = [];
            else
                s = obj.torque.native_struct();
            end
        end
    end
end
