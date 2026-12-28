function objective = thermal_energy(weight, normalize)
%THERMAL_ENERGY Construct a thermal-energy objective descriptor.
%
% OBJ = copp.objective.thermal_energy(WEIGHT, NORMALIZE) returns a torque
% energy style objective. NORMALIZE is a per-joint nonnegative vector with
% one entry per torque row. A row or column vector is stored as a double
% column. COPP2 and COPP3 problems accept torque_coefficients from a
% copp.TorqueCoefficients. Otherwise supply a copp.PathInstance
% with inverse dynamics. SCP always requires the latter for this objective.
arguments
    weight (1,1) double {mustBeReal, mustBeFinite, mustBeNonnegative}
    normalize {mustBeNumeric, mustBeReal, mustBeFinite, mustBeNonnegative}
end

if isempty(normalize) || ~isvector(normalize)
    error("copp:InvalidArgument", "thermal_energy objective normalize must be a nonempty vector.");
end

objective = struct( ...
    'kind', "thermal_energy", ...
    'kind_code', 2.0, ...
    'weight', double(weight), ...
    'alpha', zeros(0, 1), ...
    'beta', zeros(0, 1), ...
    'normalize', double(normalize(:)));
end
