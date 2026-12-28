function ids = problem_ids(input, coefficients)
%PROBLEM_IDS Registry ids that the MEX gateway reads for a problem input.
%
% IDS = copp.internal.problem_ids(INPUT) returns the 1-by-2 uint64
% vector [instance_id, constraints_id] of a problem input, see
% copp.internal.problem_input; instance_id is zero without a path
% instance. With explicit torque coefficients the result is a struct
% containing the ids, the zero-based first station and the three matrices.
[instance, constraints] = copp.internal.problem_input(input);
if isempty(instance)
    ids = [uint64(0), constraints.native_id_for_mex()];
else
    ids = [instance.native_id_for_mex(), constraints.native_id_for_mex()];
end
if nargin > 1 && ~isempty(coefficients)
    ids = struct('ids', ids, 'idx_s_start', coefficients.idx_s_start - 1, ...
        'a', coefficients.a, 'b', coefficients.b, 'g', coefficients.g);
end
end
