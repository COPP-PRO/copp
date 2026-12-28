function [instance, constraints] = problem_input(input)
%PROBLEM_INPUT Split the first argument of a solver problem.
%
% [INSTANCE, CONSTRAINTS] = copp.internal.problem_input(INPUT) accepts
% a copp.Constraints object, or a 1-by-2 cell {INSTANCE, CONSTRAINTS}
% of a copp.PathInstance and the copp.Constraints of its stations.
% INSTANCE is [] without a path instance. Both handles must be valid.
if isa(input, 'copp.Constraints') && isscalar(input)
    instance = [];
    constraints = input;
elseif iscell(input) && numel(input) == 2 ...
        && isa(input{1}, 'copp.PathInstance') && isscalar(input{1}) ...
        && isa(input{2}, 'copp.Constraints') && isscalar(input{2})
    instance = input{1};
    constraints = input{2};
else
    error("copp:InvalidArgument", ...
        "A problem takes a copp.Constraints object or a cell {instance, constraints} of a copp.PathInstance and a copp.Constraints object.");
end
if ~constraints.is_valid() || (~isempty(instance) && ~instance.is_valid())
    error("copp:InvalidHandle", "The problem input holds a released native handle.");
end
end
