classdef TorqueCoefficients
    %TORQUECOEFFICIENTS Joint torque coefficients on consecutive stations.
    %
    % At each station, tau = A * a + B * b + G, where a is squared path
    % speed and b is path acceleration. Each matrix has one row per joint
    % and one column per station. Column j belongs to idx_s_start + j - 1.
    %
    % Use copp.PathInstance.torque_coefficients to compute the matrices
    % from inverse dynamics. Pass torque_coefficients to a COPP2 or COPP3
    % problem to reuse them, including when the input is just constraints.

    properties (SetAccess = immutable)
        %IDX_S_START One-based global index of the first station.
        idx_s_start

        %DIM Number of joints.
        dim

        %LEN Number of consecutive stations.
        len

        %A Coefficients of squared path speed.
        a

        %B Coefficients of path acceleration.
        b

        %G Constant torque terms.
        g
    end

    methods
        function obj = TorqueCoefficients(idx_s_start, a, b, g)
            %TORQUECOEFFICIENTS Store finite real matrices of equal shape.
            %
            % OBJ = copp.TorqueCoefficients(IDX_S_START, A, B, G) stores
            % three dim-by-len matrices as double. Each must have at least
            % one row. IDX_S_START is a positive integer.
            if ~isnumeric(idx_s_start) || ~isreal(idx_s_start) || ~isscalar(idx_s_start) || ...
                    ~isfinite(idx_s_start) || idx_s_start < 1 || idx_s_start ~= fix(idx_s_start) || ...
                    idx_s_start > flintmax
                error("copp:InvalidArgument", "idx_s_start must be a positive integer up to flintmax.");
            end
            for item = {a, b, g}
                m = item{1};
                if ~isnumeric(m) || ~isreal(m) || ~ismatrix(m) || issparse(m) || ...
                        size(m, 1) == 0 || ~isequal(size(m), size(a)) || any(~isfinite(m(:)))
                    error("copp:InvalidArgument", ...
                        "a, b and g must be full finite real matrices of equal size with at least one row.");
                end
            end
            if size(a, 2) - 1 > flintmax - double(idx_s_start)
                error("copp:InvalidArgument", "The last station index must not exceed flintmax.");
            end
            obj.idx_s_start = full(double(idx_s_start));
            obj.dim = size(a, 1);
            obj.len = size(a, 2);
            obj.a = double(a);
            obj.b = double(b);
            obj.g = double(g);
        end
    end

    methods (Static, Hidden)
        function dim = validate_problem(coefficients, input, interval, kinds)
            %VALIDATE_PROBLEM Check the torque source and return the normalization length.
            needs_torque = any(kinds == 2 | kinds == 3);
            if isa(coefficients, 'copp.TorqueCoefficients') && isscalar(coefficients)
                if needs_torque && (interval(1) < coefficients.idx_s_start || ...
                        interval(2) - coefficients.idx_s_start >= coefficients.len)
                    error("copp:InvalidArgument", "torque_coefficients must cover the problem interval.");
                end
                dim = coefficients.dim;
            elseif ~isequal(coefficients, [])
                error("copp:InvalidArgument", "Expected a scalar copp.TorqueCoefficients or [].");
            elseif needs_torque
                instance = copp.internal.problem_input(input);
                if isempty(instance)
                    error("copp:InvalidArgument", ...
                        "Torque objectives need torque_coefficients or {instance, constraints}.");
                end
                dim = instance.dim;
            else
                dim = 0;
            end
        end
    end
end
