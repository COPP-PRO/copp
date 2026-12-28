classdef Options
    %OPTIONS TOPP2-RA numerical options.
    %
    % Defaults mirror the Rust/Python TOPP2 reachable-set options:
    %   lp_feas_tol    = 1e-8
    %   a_cmp_abs_tol  = 1e-8
    %   a_cmp_rel_tol  = 1e-8
    %   verbosity      = "silent"
    %
    % Both a_cmp_abs_tol and a_cmp_rel_tol must be finite and nonnegative.
    % The larger value must be at least eps (double precision).
    %
    % The same option names are used in MATLAB, Python, and the C ABI to make
    % cross-language examples easy to compare.

    properties
        %LP_FEAS_TOL Feasibility tolerance used by TOPP2 LP subproblems.
        %
        % Smaller values request stricter feasibility checks. Values must be
        % finite and positive.
        lp_feas_tol (1,1) double {mustBeReal, mustBeFinite, mustBePositive} = 1.0e-8

        %A_CMP_ABS_TOL Absolute tolerance for comparing reachable a bounds.
        %
        % Used by reachable-set interval comparisons in TOPP2-RA.
        a_cmp_abs_tol (1,1) double {mustBeReal, mustBeFinite, mustBeNonnegative} = 1.0e-8

        %A_CMP_REL_TOL Relative tolerance for comparing reachable a bounds.
        %
        % Used together with a_cmp_abs_tol for scale-aware comparisons.
        a_cmp_rel_tol (1,1) double {mustBeReal, mustBeFinite, mustBeNonnegative} = 1.0e-8

        %VERBOSITY Native diagnostic verbosity.
        %
        % Accepted values are "silent", "summary", "debug", and "trace"
        % (case-insensitive, or copp.diag.Verbosity). The MEX gateway maps
        % these strings to CoppVerbosity.
        verbosity (1,1) string = "silent"
    end

    methods
        function obj = Options(opts)
            %OPTIONS Construct TOPP2-RA options with optional overrides.
            %
            % O = copp.solver.topp2_ra.Options() uses all native defaults.
            % O = ...Options(lp_feas_tol=1e-9, verbosity="summary") overrides
            % selected fields by name.
            arguments
                opts.lp_feas_tol (1,1) double {mustBeReal, mustBeFinite, mustBePositive} = 1.0e-8
                opts.a_cmp_abs_tol (1,1) double {mustBeReal, mustBeFinite, mustBeNonnegative} = 1.0e-8
                opts.a_cmp_rel_tol (1,1) double {mustBeReal, mustBeFinite, mustBeNonnegative} = 1.0e-8
                opts.verbosity = "silent"
            end

            obj.lp_feas_tol = opts.lp_feas_tol;
            obj.a_cmp_abs_tol = opts.a_cmp_abs_tol;
            obj.a_cmp_rel_tol = opts.a_cmp_rel_tol;
            obj.verbosity = copp.internal.normalize_verbosity(opts.verbosity);
        end

        function obj = set.a_cmp_abs_tol(obj, value)
            obj.a_cmp_abs_tol = value;
            validate_comparison_tolerances(obj);
        end

        function obj = set.a_cmp_rel_tol(obj, value)
            obj.a_cmp_rel_tol = value;
            validate_comparison_tolerances(obj);
        end

        function obj = set.verbosity(obj, value)
            obj.verbosity = copp.internal.normalize_verbosity(value);
        end
    end
end

function validate_comparison_tolerances(opts)
if max(opts.a_cmp_abs_tol, opts.a_cmp_rel_tol) < eps
    error("copp:InvalidArgument", ...
        "The larger of a_cmp_abs_tol and a_cmp_rel_tol must be at least eps.");
end
end
