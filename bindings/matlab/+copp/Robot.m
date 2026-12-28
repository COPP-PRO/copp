classdef Robot < handle
    %ROBOT Robot model: joints and inverse dynamics.
    %
    % A Robot holds what is the same on every path: the number of joints and
    % the inverse dynamics. Limits live in a copp.LimitSet, and track()
    % pairs the robot with a path on a grid of stations. The path instance
    % turns the limits into the constraint rows that the solvers read:
    %
    %   robot = copp.Robot(3);
    %   limits = copp.LimitSet(robot);
    %   limits.add_kinematic(robot.config(), copp.KinematicLimits() ...
    %       .with_component_velocity(1, -1) ...
    %       .with_component_acceleration(4, -4));
    %   instance = robot.track(robot.config(), path, linspace(0, 1, 1001));
    %   constraints = instance.generate_constraints(limits);
    %   problem = copp.solver.topp2_ra.Problem({instance, constraints});
    %   a = copp.solver.topp2_ra.solve(problem);
    %
    % Spaces:
    %   A space is the quantity that a path and a limit refer to. Every robot
    %   has the configuration space, robot.config(), whose components are
    %   the joint positions q.
    %
    % Lifetime:
    %   A path instance shares the robot, so the robot can be released before
    %   its instances.
    %
    % Matrix convention:
    %   Joint vectors are dim-by-1 columns, and sampled path data are
    %   dim-by-N matrices with one column per station.

    properties (Access = private)
        %NATIVE_ID Registry id for the native CoppRobot handle.
        %
        % The private MEX registry maps this uint64 id to a CoppRobot* and owns
        % the actual pointer. A value of uint64(0) means this MATLAB object has
        % no live native resource.
        native_id uint64 = uint64(0)
    end

    properties (Dependent)
        %DIM Number of joints, fixed at construction.
        dim
    end

    methods
        function obj = Robot(dim, opts)
            %ROBOT Construct a robot model with DIM joints.
            %
            % OBJ = copp.Robot(DIM) creates a robot with DIM joints and no
            % inverse dynamics. Torque limits and automatic computation of
            % torque coefficients raise copp:SolverError on its paths.
            % COPP2 and COPP3 problems can still take torque_coefficients.
            %
            % OBJ = copp.Robot(DIM, InverseDynamics=copp.PointMass(DIM))
            % gives each joint a unit point mass, tau = d2q/dt2; COPP computes
            % these torques without calling MATLAB code.
            %
            % OBJ = copp.Robot(DIM, InverseDynamics=F) uses the inverse
            % dynamics F, called pointwise whenever COPP needs joint torques,
            % for torque limits and torque objectives:
            %
            %   tau = F(q, dq, ddq)
            %
            % q, dq, and ddq are dim-by-1 columns: the joint positions,
            % velocities dq/dt, and accelerations d2q/dt2 of one state. F is a
            % function handle or a scalar object with an feval method, and must
            % return a real finite vector with dim entries. An error raised in
            % F stops the calling operation with the identifier and message
            % of that error. The dynamics are fixed for the life of the robot.
            %
            % The torques must have the form
            %
            %   tau = M(q)*ddq + C(q, dq)*dq + g(q) + f(q, sign(dq))
            %
            % where M(q) is the inertia matrix, C(q, dq) the Coriolis and
            % centrifugal matrix with C(q, k*dq) = k*C(q, dq) for any scalar k,
            % g(q) the gravity term, and f the friction. Use 0 as the sign of
            % zero and near-zero velocities, for example abs(dq(i)) <= 1e-16;
            % sign(dq) alone gives 0 only for velocities that are exactly zero.
            %
            % The friction f may only be Coulomb friction, or no friction
            % (f = 0). Coulomb friction may depend on the joint positions and
            % on the direction of each joint velocity, but not on the size of
            % the velocity, and it is zero for a joint whose velocity is zero.
            % It may be asymmetric: for example f(i) is f_plus(i), -f_minus(i),
            % or 0 when dq(i) > 0, dq(i) < 0, or dq(i) == 0, respectively,
            % where the magnitudes f_plus(i) and f_minus(i) of the two
            % directions may differ and may depend on q. Viscous friction, such
            % as D*dq, and any other friction that changes with the size of the
            % velocity are not supported: the library does not detect them, and
            % torque limits and torque objectives then use wrong torques.
            arguments
                dim (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, mustBePositive}
                opts.InverseDynamics = []
            end

            if isempty(opts.InverseDynamics)
                obj.native_id = copp.internal.copp_mex('robot_create', double(dim));
            else
                dynamics = copp.Robot.checked_dynamics(opts.InverseDynamics, dim);
                obj.native_id = copp.internal.copp_mex( ...
                    'robot_create', double(dim), dynamics);
            end
        end

        function delete(obj)
            %DELETE Release the native robot handle during MATLAB cleanup.
            obj.release();
        end

        function released = release(obj)
            %RELEASE Explicitly release the native CoppRobot handle.
            %
            % RELEASED = release(OBJ) returns true when this call released a
            % live native handle and false when OBJ was already released. Path
            % instances of the robot stay valid: they share the robot model.
            released = false;
            if obj.native_id ~= uint64(0)
                released = copp.internal.copp_mex('release', obj.native_id);
                obj.native_id = uint64(0);
            end
        end

        function tf = is_valid(obj)
            %IS_VALID Return whether this object still owns a live native robot.
            if obj.native_id == uint64(0)
                tf = false;
                return
            end
            tf = copp.internal.copp_mex('is_valid', obj.native_id, 'Robot');
        end

        function value = get.dim(obj)
            %GET.DIM Query the number of joints.
            value = copp.internal.copp_mex('robot_dim', obj.native_id_for_mex());
        end

        function space = config(obj)
            %CONFIG Configuration space of the robot: the joint positions q.
            %
            % SPACE = config(OBJ) returns the copp.Space handle to pass to
            % track(), LimitSet.add_kinematic, and PathInstance.eval. A path
            % in this space gives q(s), and copp.KinematicLimits bound
            % the joint velocities, accelerations, and jerks.
            space = copp.Space.from_native( ...
                copp.internal.copp_mex('robot_config', obj.native_id_for_mex()));
        end

        function instance = track(obj, space, path, s, opts)
            %TRACK Put a path on a grid of stations.
            %
            % INSTANCE = track(OBJ, SPACE, PATH, S) returns a
            % copp.PathInstance: the path PATH of this robot on the
            % stations S. SPACE is the space in which PATH is given:
            % OBJ.config(), where PATH gives the joint positions q(s). S must
            % be finite, strictly increasing, non-empty, and within the
            % parameter range of PATH. The instance holds no limits:
            % PathInstance.generate_constraints turns a copp.LimitSet into
            % constraint rows on its stations.
            %
            % PATH is either
            %   - a copp.Path, evaluated at the stations, and later by
            %     PathInstance.eval anywhere in its range; or
            %   - a struct with fields q, dq, and ddq, and optionally dddq:
            %     the path and its first derivatives with respect to s, as
            %     dim-by-N matrices with one column per station, N = numel(S).
            %     The instance reads them only at the stations.
            %
            % Jerk limits need third derivatives: a Path that has them, or a
            % dddq field. The instance shares the robot and the path, so both
            % can be released before the instance.
            %
            % Name-value options:
            %   idx_s_start:
            %       1-based id of the first station, 1 by default. Online
            %       planning numbers each batch of stations after the last
            %       one, so that Constraints.add_limits appends the batch.
            %   path_regularity_tol:
            %       Tolerance of the check that a problem given the instance
            %       runs: the path must be regular enough to be
            %       time-parameterized. Nonnegative, or Inf to skip the check;
            %       [] keeps the default of the native library.
            arguments
                obj (1,1) copp.Robot
                space (1,1) copp.Space
                path
                s {mustBeNumeric, mustBeReal, mustBeVector, mustBeFinite}
                opts.idx_s_start (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, mustBePositive} = 1
                opts.path_regularity_tol = []
            end

            tol = opts.path_regularity_tol;
            if ~isempty(tol) && ~(isnumeric(tol) && isreal(tol) && isscalar(tol) && ~isnan(tol) && tol >= 0)
                error("copp:InvalidArgument", ...
                    "path_regularity_tol must be a nonnegative scalar; Inf skips the check.");
            end

            [is_path, source] = copp.PathInstance.source_args(path, "track");
            if is_path
                id = copp.internal.copp_mex( ...
                    'robot_track_path', obj.native_id_for_mex(), space.native_struct(), source{:}, double(s));
            else
                id = copp.internal.copp_mex( ...
                    'robot_track_derivatives', obj.native_id_for_mex(), space.native_struct(), source{:}, double(s));
            end
            instance = copp.PathInstance.from_native_id(id);
            % The settings apply to the new instance before anyone else can
            % read it; afterwards the instance never changes.
            if opts.idx_s_start ~= 1
                copp.internal.copp_mex( ...
                    'instance_set_idx_s_start', id, double(opts.idx_s_start - 1));
            end
            if ~isempty(tol)
                copp.internal.copp_mex('instance_set_path_regularity_tol', id, double(tol));
            end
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
                error("copp:InvalidHandle", "Robot native handle is not valid.");
            end
            id = obj.native_id;
        end
    end

    methods (Static, Hidden)
        function dynamics = checked_dynamics(dynamics, dim)
            %CHECKED_DYNAMICS Check an InverseDynamics argument for DIM joints.
            %
            % DYNAMICS must be a copp.PointMass for DIM joints, a function
            % handle, or a scalar object with an feval method; otherwise this
            % raises copp:InvalidArgument. A PointMass becomes the argument
            % that the MEX gateway reads for it.
            if isa(dynamics, 'copp.PointMass') && isscalar(dynamics)
                if dynamics.dim ~= dim
                    error("copp:InvalidArgument", ...
                        "InverseDynamics is a PointMass for %d joints, and the robot has %d.", ...
                        dynamics.dim, dim);
                end
                dynamics = "point_mass";
            elseif ~isscalar(dynamics) || ...
                    ~(isa(dynamics, 'function_handle') || ...
                      (isobject(dynamics) && ismethod(dynamics, 'feval')))
                error("copp:InvalidArgument", ...
                    "InverseDynamics must be a copp.PointMass, a function handle tau = F(q, dq, ddq), or a callable object with an feval method.");
            end
        end
    end
end
