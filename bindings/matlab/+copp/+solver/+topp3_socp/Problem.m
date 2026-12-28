classdef Problem < copp.solver.topp3.Problem
    %PROBLEM TOPP3-SOCP problem descriptor.
    %
    % This class is a package-specific facade over the shared
    % copp.solver.topp3.Problem descriptor. topp3_socp.solve accepts the
    % shared descriptor too; use this facade when the solver namespace improves
    % readability. Construction does not linearize the third-order
    % constraints; solve() linearizes them and only reads the rows.

    methods
        function obj = Problem(input, a_linearization, opts)
            %PROBLEM Construct a TOPP3-SOCP problem descriptor.
            %
            % P = copp.solver.topp3_socp.Problem(INPUT, A_LINEARIZATION)
            % creates a descriptor for topp3_socp.solve on INPUT, a
            % copp.Constraints object or a cell {instance, constraints}
            % with the copp.PathInstance behind the rows. Name-value
            % options are the same as copp.solver.topp3.Problem. A shared
            % copp.solver.topp3.Problem can also be passed to solve().
            arguments
                input
                a_linearization {mustBeNumeric, mustBeReal, mustBeVector, mustBeFinite}
                opts.idx_s_start = []
                opts.a_boundary (1,2) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeNonnegative} = [0, 0]
                opts.b_boundary (1,2) {mustBeNumeric, mustBeReal, mustBeFinite} = [0, 0]
                opts.num_stationary_max = 1
                opts.a_linearization_floor (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBePositive} = 1.0e-10
                opts.b_linearization {mustBeNumeric, mustBeReal, mustBeFinite} = []
                opts.amax_substitute {mustBeNumeric, mustBeReal} = []
                opts.path_regularity_tol = []
            end

            obj@copp.solver.topp3.Problem( ...
                input, ...
                a_linearization, ...
                idx_s_start=opts.idx_s_start, ...
                a_boundary=opts.a_boundary, ...
                b_boundary=opts.b_boundary, ...
                num_stationary_max=opts.num_stationary_max, ...
                a_linearization_floor=opts.a_linearization_floor, ...
                b_linearization=opts.b_linearization, ...
                amax_substitute=opts.amax_substitute, ...
                path_regularity_tol=opts.path_regularity_tol);
        end
    end
end
