classdef ScpOptions
    %SCPOPTIONS Settings of sequential convex programming (SCP), the outer iteration of copp.solver.scp.ScpSolver.
    %
    % A run solves the third-order problem up to max_iterations times. The
    % first solve linearizes the third-order constraints around the initial
    % reference profile; every later solve linearizes around the profile of
    % the solve before it. The count includes the first solve and leaves out
    % the TOPP2-RA solve that creates a missing reference. It does not depend
    % on the iteration settings of the third-order solver.
    %
    % The run compares the objective values OLD and NEW of two consecutive
    % solves. They are a hit when
    % abs(NEW - OLD) <= objective_rel_tol * max(abs(OLD), abs(NEW)); a miss
    % sets the number of hits back to zero. The run stops after
    % max_iterations solves or after consecutive_hits hits in a row. Neither
    % proves that the profile is optimal. Each method of the solver says
    % which objective it compares.
    %
    % OPTS = copp.solver.scp.ScpOptions() does a single third-order
    % solve. OPTS = copp.solver.scp.ScpOptions(Name=Value) sets the
    % properties below by name.
    %
    % Example:
    %   options_scp = copp.solver.scp.ScpOptions(max_iterations=5);
    %
    % See also copp.solver.scp.ScpSolver, copp.solver.scp.ScpResult

    properties
        %MAX_ITERATIONS Largest number of third-order solves of a run, at least one.
        %
        % The count includes the first solve. The default 1 does a single
        % solve.
        max_iterations (1,1) double {mustBeInteger, mustBePositive} = 1

        %OBJECTIVE_REL_TOL Relative tolerance of the objective change, finite and nonnegative.
        %
        % 0 asks for equal objective values. [] turns this stopping rule off,
        % and the run does max_iterations solves. Default 1e-4.
        objective_rel_tol = 1.0e-4

        %CONSECUTIVE_HITS Number of hits in a row that stops the run, at least one.
        %
        % It has no effect when objective_rel_tol is []. Default 1.
        consecutive_hits (1,1) double {mustBeInteger, mustBePositive} = 1

        %AMAX_SUBSTITUTE Whether the initial reference replaces the first-order upper bounds during the run.
        %
        % If true, every third-order solve of the run reads the initial
        % reference as the first-order upper bounds on the stations of the
        % solver, in place of the bounds of the constraint rows. The initial
        % reference is the reference of the solver when the run starts: the
        % given a_ref, the TOPP2-RA profile when none was given, or the
        % profile of an earlier solve with update_reference=true. It replaces
        % the bounds and is not combined with them, so a given a_ref must be
        % suitable as an upper bound: otherwise it may loosen speed limits or
        % exclude wanted states. Later solves change only the linearization.
        % The constraint rows do not change, so other solves on them still see
        % their original bounds. Default false.
        amax_substitute (1,1) logical = false
    end

    methods
        function obj = ScpOptions(opts)
            %SCPOPTIONS Create the settings of a run.
            %
            % OPTS = copp.solver.scp.ScpOptions() does a single third-order
            % solve. OPTS = copp.solver.scp.ScpOptions(Name=Value) sets
            % max_iterations, objective_rel_tol, consecutive_hits, and
            % amax_substitute by name.
            arguments
                opts.max_iterations (1,1) double {mustBeInteger, mustBePositive} = 1
                opts.objective_rel_tol = 1.0e-4
                opts.consecutive_hits (1,1) double {mustBeInteger, mustBePositive} = 1
                opts.amax_substitute (1,1) logical = false
            end
            obj.max_iterations = opts.max_iterations;
            obj.objective_rel_tol = opts.objective_rel_tol;
            obj.consecutive_hits = opts.consecutive_hits;
            obj.amax_substitute = opts.amax_substitute;
        end

        function obj = set.objective_rel_tol(obj, value)
            if ~isempty(value) && ~(isnumeric(value) && isreal(value) && isscalar(value) ...
                    && isfinite(value) && value >= 0)
                error("copp:InvalidArgument", ...
                    "objective_rel_tol must be [] or a finite nonnegative scalar.");
            end
            if isempty(value)
                obj.objective_rel_tol = [];
            else
                obj.objective_rel_tol = double(value);
            end
        end
    end

    methods (Hidden)
        function values = native_args(obj)
            %NATIVE_ARGS Return the settings in the order that the MEX gateway reads.
            values = {double(obj.max_iterations), obj.objective_rel_tol, ...
                double(obj.consecutive_hits), logical(obj.amax_substitute)};
        end
    end
end
