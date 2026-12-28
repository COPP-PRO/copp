classdef ScpResult
    %SCPRESULT Result of a solve of copp.solver.scp.ScpSolver.
    %
    % It holds the profile of the last third-order solve and tells how the
    % run ended. A solve that fails raises its error, and no earlier profile
    % is returned.
    %
    % See also copp.solver.scp.ScpSolver, copp.solver.scp.ScpOptions

    properties (SetAccess = private)
        %PROFILE The profile of the last third-order solve, a copp.Profile3rd.
        profile

        %ITERATIONS Number of third-order solves of the run.
        %
        % The TOPP2-RA solve that creates a missing reference is not counted.
        iterations

        %STOP_REASON The rule that stopped the run.
        %
        % "iteration_limit" when the run did max_iterations third-order
        % solves; "objective_tolerance" when the objective change stayed
        % within objective_rel_tol for consecutive_hits solves in a row.
        % Neither reason proves that the profile is optimal.
        stop_reason
    end

    methods (Access = private)
        function obj = ScpResult(profile, iterations, stop_reason)
            %SCPRESULT Private constructor; the solver creates the results.
            obj.profile = profile;
            obj.iterations = iterations;
            obj.stop_reason = stop_reason;
        end
    end

    methods (Static, Hidden)
        function obj = from_native(native)
            %FROM_NATIVE Create a result from the struct of the MEX gateway.
            profile = copp.Profile3rd(native.a, native.b, num_stationary=native.num_stationary);
            obj = copp.solver.scp.ScpResult(profile, double(native.iterations), string(native.stop_reason));
        end
    end
end
