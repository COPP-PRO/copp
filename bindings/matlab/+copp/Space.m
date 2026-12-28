classdef Space
    %SPACE Handle of a space of a robot.
    %
    % Every robot has the configuration space, returned by robot.config():
    % the coordinates the robot drives, such as joints or machine axes, along
    % which the path is planned. Limits name the space they bound, and a path
    % is given in a space:
    %
    %   robot = copp.Robot(3);
    %   joints = robot.config();
    %   limits = copp.LimitSet(robot);
    %   limits.add_kinematic(joints, copp.KinematicLimits() ...
    %       .with_component_velocity(1, -1));
    %   instance = robot.track(joints, path, s);
    %
    % A handle is a small value. Handles of the same space are equal under
    % isequal. A handle is valid only with the robot that created it; using
    % it with another robot raises copp:InvalidArgument. Get handles from
    % a robot: copp.Space() names no space.

    properties (SetAccess = private)
        %COMPONENTS Number of components of a velocity in the space.
        %
        % A limit given as one value per component, for example in
        % KinematicLimits.with_component_velocity, has this many values. For
        % the configuration space, it is the number of joints.
        components (1,1) double = 0
    end

    properties (Access = private)
        %ROBOT_KEY Key of the robot that created the handle; zero for none.
        robot_key (1,1) uint64 = uint64(0)

        %INDEX Position of the space among the spaces of the robot.
        index (1,1) double = 0
    end

    methods (Static, Hidden)
        function obj = from_native(native)
            %FROM_NATIVE Wrap the space struct that the MEX gateway returns.
            obj = copp.Space();
            obj.robot_key = native.robot;
            obj.index = native.index;
            obj.components = native.components;
        end
    end

    methods (Hidden)
        function native = native_struct(obj)
            %NATIVE_STRUCT Struct form passed to the private MEX gateway.
            if obj.robot_key == uint64(0)
                error("copp:InvalidArgument", ...
                    "The space handle names no space: get one from a robot, for example with robot.config().");
            end
            native = struct('robot', obj.robot_key, 'index', obj.index, 'components', obj.components);
        end
    end
end
