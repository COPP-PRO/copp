function value = normalize_verbosity(value)
%NORMALIZE_VERBOSITY Convert string/char/enum verbosity to lower-snake string.

if isnumeric(value) || islogical(value)
    error("copp:InvalidArgument", ...
        "verbosity must be 'silent', 'summary', 'debug', or 'trace'.");
end
raw = string(value);
if ~isscalar(raw) || ismissing(raw) || strlength(strtrim(raw)) == 0
    error("copp:InvalidArgument", "verbosity must not be empty.");
end
parts = split(strtrim(raw), ".");
raw = lower(parts(end));

valid = ["silent", "summary", "debug", "trace"];
if ~any(raw == valid)
    error("copp:InvalidArgument", ...
        "verbosity must be 'silent', 'summary', 'debug', or 'trace'.");
end
value = raw;
end
