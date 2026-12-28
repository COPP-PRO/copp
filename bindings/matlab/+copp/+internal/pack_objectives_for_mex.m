function packed = pack_objectives_for_mex(objectives)
%PACK_OBJECTIVES_FOR_MEX Normalize MATLAB objective descriptors for MEX.
%
% PACKED = copp.internal.pack_objectives_for_mex(OBJECTIVES) accepts one
% descriptor, a struct array of descriptors, or a cell array of descriptors.
% Descriptors are normally created by copp.objective.* factory functions.
%
% The returned scalar struct owns concatenated alpha/beta/normalize payloads and
% per-objective metadata arrays. MEX uses those arrays to build temporary
% CoppObjective descriptors for exactly one native solver call.

if iscell(objectives)
    items = reshape(objectives, 1, []);
elseif isstruct(objectives)
    raw = num2cell(objectives);
    items = reshape(raw, 1, []);
else
    error( ...
        "copp:InvalidArgument", ...
        "objectives must be an objective descriptor, a struct array, or a cell array.");
end

count = numel(items);
if count == 0
    error("copp:InvalidArgument", "objectives must not be empty.");
end

kinds = zeros(1, count);
weights = zeros(1, count);
alpha_lengths = zeros(1, count);
beta_lengths = zeros(1, count);
normalize_lengths = zeros(1, count);
normalized_items = cell(1, count);

for i = 1:count
    objective = normalize_objective(items{i}, i);

    kinds(i) = objective.kind_code;
    weights(i) = objective.weight;
    alpha_lengths(i) = numel(objective.alpha);
    beta_lengths(i) = numel(objective.beta);
    normalize_lengths(i) = numel(objective.normalize);
    normalized_items{i} = objective;
end

alpha_data = zeros(sum(alpha_lengths), 1);
beta_data = zeros(sum(beta_lengths), 1);
normalize_data = zeros(sum(normalize_lengths), 1);
alpha_offset = 0;
beta_offset = 0;
normalize_offset = 0;
for i = 1:count
    objective = normalized_items{i};
    if alpha_lengths(i) > 0
        alpha_data(alpha_offset + (1:alpha_lengths(i))) = objective.alpha;
        alpha_offset = alpha_offset + alpha_lengths(i);
    end
    if beta_lengths(i) > 0
        beta_data(beta_offset + (1:beta_lengths(i))) = objective.beta;
        beta_offset = beta_offset + beta_lengths(i);
    end
    if normalize_lengths(i) > 0
        normalize_data(normalize_offset + (1:normalize_lengths(i))) = objective.normalize;
        normalize_offset = normalize_offset + normalize_lengths(i);
    end
end

packed = struct();
packed.objectives = normalized_items;
packed.kinds = kinds;
packed.weights = weights;
packed.alpha_lengths = alpha_lengths;
packed.beta_lengths = beta_lengths;
packed.normalize_lengths = normalize_lengths;
packed.alpha_data = alpha_data;
packed.beta_data = beta_data;
packed.normalize_data = normalize_data;
packed.count = count;
end

function objective = normalize_objective(objective, index)
%NORMALIZE_OBJECTIVE Validate one objective descriptor struct.
required_fields = ["kind", "kind_code", "weight", "alpha", "beta", "normalize"];
if ~isstruct(objective) || numel(objective) ~= 1
    error( ...
        "copp:InvalidArgument", ...
        "objectives{%d} must be a scalar objective descriptor struct.", ...
        index);
end
for field = required_fields
    field_name = char(field);
    if ~isfield(objective, field_name)
        error( ...
            "copp:InvalidArgument", ...
            "objectives{%d} is missing required field '%s'.", ...
            index, ...
            field_name);
    end
end

kind_code = double(objective.kind_code);
if ~isscalar(kind_code) || ~isfinite(kind_code) || kind_code < 0 || kind_code > 3 || fix(kind_code) ~= kind_code
    error( ...
        "copp:InvalidArgument", ...
        "objectives{%d}.kind_code must be an integer in [0, 3].", ...
        index);
end

weight = double(objective.weight);
if ~isscalar(weight) || ~isfinite(weight) || weight < 0
    error( ...
        "copp:InvalidArgument", ...
        "objectives{%d}.weight must be finite and nonnegative.", ...
        index);
end

alpha = vector_payload(objective.alpha, "alpha", index, false);
beta = vector_payload(objective.beta, "beta", index, false);
normalize = vector_payload(objective.normalize, "normalize", index, true);

objective = struct( ...
    'kind', string(objective.kind), ...
    'kind_code', kind_code, ...
    'weight', weight, ...
    'alpha', alpha, ...
    'beta', beta, ...
    'normalize', normalize);
end

function values = vector_payload(values, name, index, require_nonnegative)
%VECTOR_PAYLOAD Convert row/column payloads into finite column vectors.
if isempty(values)
    values = zeros(0, 1);
    return
end
if ~isnumeric(values) || ~isreal(values) || ~isvector(values)
    error( ...
        "copp:InvalidArgument", ...
        "objectives{%d}.%s must be a real vector.", ...
        index, ...
        name);
end
values = double(values(:));
if any(~isfinite(values))
    error( ...
        "copp:InvalidArgument", ...
        "objectives{%d}.%s must contain only finite values.", ...
        index, ...
        name);
end
if require_nonnegative && any(values < 0)
    error( ...
        "copp:InvalidArgument", ...
        "objectives{%d}.%s must contain only nonnegative values.", ...
        index, ...
        name);
end
end
