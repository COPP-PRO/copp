function args = objective_args(objectives)
%OBJECTIVE_ARGS Pack objectives into the eight arrays that the MEX gateway reads.
%
% ARGS = copp.internal.objective_args(OBJECTIVES) returns a 1-by-8 cell
% of the objective kinds, weights, payload lengths, and payload values, in
% the order of copp.internal.pack_objectives_for_mex. Empty OBJECTIVES
% give eight empty arrays, which pass no objectives.
if isempty(objectives)
    args = {zeros(1, 0), zeros(1, 0), zeros(1, 0), zeros(1, 0), zeros(1, 0), ...
        zeros(0, 1), zeros(0, 1), zeros(0, 1)};
    return
end
packed = copp.internal.pack_objectives_for_mex(objectives);
args = {packed.kinds, packed.weights, packed.alpha_lengths, packed.beta_lengths, ...
    packed.normalize_lengths, packed.alpha_data, packed.beta_data, packed.normalize_data};
end
