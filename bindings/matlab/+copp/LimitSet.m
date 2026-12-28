classdef LimitSet < handle
    %LIMITSET Limits in physical terms: how fast a machine, a tool, or a process may move.
    %
    % A set holds any number of limits. add_kinematic() bounds the motion in
    % one space of the robot, and add_dynamic() bounds the torque. Limits may
    % overlap: each one gives its own constraint rows, so the stricter limit
    % holds.
    %
    % Bound at least the velocity and the acceleration of every joint.
    % Without acceleration or torque limits, the speed jumps between
    % neighboring stations, for example from rest to full speed. When no
    % limit bounds the motion at some station, the solver raises an error.
    %
    % A set belongs to one robot, but it knows no path and no station, so it
    % serves any number of paths of this robot. It becomes constraint rows on
    % the stations of a copp.PathInstance in one of two ways:
    %
    %   - PathInstance.generate_constraints creates the copp.Constraints
    %     of one path;
    %   - Constraints.add_limits adds rows to existing constraints, for new
    %     stations after the last one or for stations that are there already.
    %
    % Example:
    %   robot = copp.Robot(3);
    %   limits = copp.LimitSet(robot);
    %   limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    %       .with_component_velocity(1, -1) ...
    %       .with_component_acceleration(4, -4));
    %   instance = robot.track(robot.config(), path, linspace(0, 1, 1001));
    %   constraints = instance.generate_constraints(limits);
    %
    % Mistakes are reported as early as they can be known:
    %   - When a limit is added: a space of another robot, a wrong number of
    %     values, an upper value that is not positive, a lower value that is
    %     not negative, or NaN.
    %   - When the set becomes constraint rows: a piecewise bound that does
    %     not cover the stations, or a wrong value from a bound function.
    %
    % Lifetime:
    %   The set keeps the MATLAB functions of its function bounds alive. A
    %   path instance and its constraint rows do not need the set: release it
    %   whenever no further rows are needed.

    properties (Access = private)
        %NATIVE_ID Registry id for the native CoppLimitSet handle.
        %
        % The private MEX registry maps this uint64 id to the native pointer
        % and owns it. A value of uint64(0) means this MATLAB object has no
        % live native resource.
        native_id uint64 = uint64(0)
    end

    properties (Dependent)
        %IS_EMPTY True when the set has no limits.
        is_empty
    end

    methods
        function obj = LimitSet(robot)
            %LIMITSET Create an empty limit set for ROBOT.
            %
            % OBJ = copp.LimitSet(ROBOT) creates a set without limits for
            % the paths of the copp.Robot ROBOT. The set does not keep
            % ROBOT alive.
            if nargin == 0
                % MATLAB calls constructors without arguments to fill object
                % arrays, and copy() starts from such an object. It owns no
                % native handle.
                return
            end
            if ~(isa(robot, 'copp.Robot') && isscalar(robot))
                error("copp:InvalidArgument", "LimitSet takes a scalar copp.Robot.");
            end

            obj.native_id = copp.internal.copp_mex('limit_set_create', robot.native_id_for_mex());
        end

        function delete(obj)
            %DELETE Release the native limit set during MATLAB cleanup.
            obj.release();
        end

        function released = release(obj)
            %RELEASE Explicitly release the native limit set.
            %
            % RELEASED = release(OBJ) returns true when this call released a
            % live native handle and false when OBJ was already released.
            % Constraint rows created from the set stay valid.
            released = false;
            if obj.native_id ~= uint64(0)
                released = copp.internal.copp_mex('release', obj.native_id);
                obj.native_id = uint64(0);
            end
        end

        function tf = is_valid(obj)
            %IS_VALID Return whether this object still owns a live native limit set.
            if obj.native_id == uint64(0)
                tf = false;
                return
            end
            tf = copp.internal.copp_mex('is_valid', obj.native_id, 'LimitSet');
        end

        function value = get.is_empty(obj)
            %GET.IS_EMPTY Query whether the set has no limits.
            value = copp.internal.copp_mex('limit_set_is_empty', obj.native_id_for_mex());
        end

        function obj = add_kinematic(obj, space, limits)
            %ADD_KINEMATIC Bound the motion in a space.
            %
            % add_kinematic(OBJ, SPACE, LIMITS) adds the
            % copp.KinematicLimits LIMITS on the copp.Space SPACE,
            % for example robot.config(), and returns OBJ so that calls can be
            % chained.
            %
            % This raises copp:InvalidArgument when SPACE belongs to
            % another robot, a bound has the wrong number of values, an upper
            % value is not positive, a lower value is not negative, or a value
            % is NaN. The set is then unchanged.
            arguments
                obj (1,1) copp.LimitSet
                space (1,1) copp.Space
                limits (1,1) copp.KinematicLimits
            end

            copp.internal.copp_mex( ...
                'limit_set_add_kinematic', ...
                obj.native_id_for_mex(), ...
                space.native_struct(), ...
                limits.native_struct());
        end

        function obj = add_dynamic(obj, limits)
            %ADD_DYNAMIC Bound the torque that the dynamics of the robot give.
            %
            % add_dynamic(OBJ, LIMITS) adds the copp.TorqueLimits LIMITS
            % and returns OBJ so that calls can be chained. The torques come
            % from the inverse dynamics given to the robot, which it needs
            % when the rows are generated, not yet when the limits are added;
            % see copp.PointMass.
            %
            % This raises copp:InvalidArgument when the bound does not
            % have one value per joint, an upper value is not positive, a
            % lower value is not negative, or a value is NaN. The set is then
            % unchanged.
            arguments
                obj (1,1) copp.LimitSet
                limits (1,1) copp.TorqueLimits
            end

            copp.internal.copp_mex( ...
                'limit_set_add_dynamic', ...
                obj.native_id_for_mex(), ...
                limits.native_struct());
        end

        function other = copy(obj)
            %COPY Return a copy of the set, with the same limits.
            %
            % OTHER = copy(OBJ) returns a new LimitSet. The copy and the set
            % change independently, so one set can be the common part of
            % several: copy it, then add the limits that differ.
            other = copp.LimitSet();
            other.native_id = copp.internal.copp_mex('limit_set_clone', obj.native_id_for_mex());
        end
    end

    methods (Hidden)
        function id = native_id_for_mex(obj)
            %NATIVE_ID_FOR_MEX Return the registry id after validating liveness.
            if obj.native_id == uint64(0) || ~obj.is_valid()
                error("copp:InvalidHandle", "LimitSet native handle is not valid.");
            end
            id = obj.native_id;
        end
    end
end
