function s = doc_strings()
%DOC_STRINGS Text that build_docs writes into the generated pages.
%   s = doc_strings() returns the table of the authored pages, the text
%   around their content, the headings of the reference pages, and functions
%   that describe modules and arguments.

s.pages = doc_pages();

% Text around the content of every page.
s.ui.title_suffix = " - COPP MATLAB Reference";
s.ui.module_title_suffix = " - COPP MATLAB Module";
s.ui.skip_link = "Skip to content";
s.ui.brand_title = "COPP Help Center";
s.ui.brand_subtitle = "MATLAB Reference";
s.ui.search = "Search Help Center";
s.ui.on_this_page = "On this page";
s.ui.output = "Output";
s.ui.documentation_home = "Documentation Home";
s.ui.api_reference = "API Reference";
s.ui.user_guide = "User Guide";
s.ui.getting_started = "Getting Started";
s.ui.module = "Module";
s.ui.module_subtitle = "Classes, functions, and child namespaces in this MATLAB module.";
s.ui.child_modules = "Child Modules";
s.ui.module_members = "Classes and Functions";
s.ui.no_module_members = "No direct public classes or functions are documented in this module.";
s.ui.no_child_modules = "No child modules.";
s.ui.help_footer = "Generated from MATLAB help comments.";
s.ui.module_footer = "Generated from the MATLAB package tree.";
s.ui.start_here = "Start Here";
s.ui.api_namespaces = "API Namespaces";
s.ui.no_namespaces = "No generated API namespaces are available.";
% Text that stands in for missing help; %s is the name of the class,
% function, or member.
s.ui.no_help = "No MATLAB help text is available yet for %s.";
s.ui.help_for = "MATLAB help for %s.";
s.ui.member = "Member %s.";
s.ui.method = "Method %s.";
s.ui.class_in = "Class in %s.";
s.ui.function_in = "Function in %s.";
% Label before the default value of an argument.
s.ui.default_value = "Default: ";

% Headings of the reference pages. A published page whose heading reads like
% one of them gets the style of that section.
s.sections.syntax = "Syntax";
s.sections.description = "Description";
s.sections.examples = "Examples";
s.sections.input_arguments = "Input Arguments";
s.sections.name_value_arguments = "Name-Value Arguments";
s.sections.output_arguments = "Output Arguments";
s.sections.more_about = "More About";
s.sections.tips = "Tips";
s.sections.extended_capabilities = "Extended Capabilities";
s.sections.version_history = "Version History";
s.sections.see_also = "See Also";
s.sections.properties = "Properties";
s.sections.methods = "Methods";
s.sections.method_details = "Method Details";

% Words that start a paragraph of a published page, which then gets the
% style of an argument detail.
s.paragraphs.data_types = "Data Types:";
s.paragraphs.default_value = "Default:";
s.paragraphs.example = "Example:";

% Kinds of the entries that the cards of a page list.
s.kinds.guide = "guide";
s.kinds.module = "module";
s.kinds.class = "class";
s.kinds.function = "function";

% Categories of the table of contents in the MATLAB help browser.
s.categories.core_package = "Core Package";
s.categories.options_and_diagnostics = "Options and Diagnostics";
s.categories.objective_descriptors = "Objective Descriptors";
s.categories.second_order_solvers = "Second-Order Solvers";
s.categories.third_order_solvers = "Third-Order Solvers";
s.categories.interpolation = "Interpolation";

% A paragraph of help that contains one of these words, in any case,
% describes internals and stays out of the reference pages.
s.internal = [
    "native handle"
    "native_id"
    "mex gateway"
    "c abi"
    "zero-copy"
    "raw native"
    "registry id"
    "coppPath"
    ];

s.module_summary = @module_summary;
s.argument_summary = @argument_summary;
s.default_description = @default_description;
end

function pages = doc_pages()
% These two subtitles are set outside the table, because a comment line inside
% a cell array ends the current row.
second_order_subtitle = "Use reachability and SOCP solvers for second-order path-parameterization problems.";
third_order_subtitle = "Use LP and SOCP solvers for third-order models.";
pages = struct( ...
    'name', { ...
    "overview", ...
    "path", ...
    "robot_constraints", ...
    "objectives_clarabel", ...
    "solvers_topp2_copp2", ...
    "solvers_topp3_copp3", ...
    "interpolation", ...
    "errors_diagnostics", ...
    "api_reference", ...
    "s_to_t_topp2"}, ...
    'title', { ...
    "COPP for MATLAB", ...
    "Path Module", ...
    "Robot and Constraints", ...
    "Objectives and Clarabel", ...
    "TOPP2 and COPP2 Solvers", ...
    "TOPP3 and COPP3 Solvers", ...
    "Interpolation", ...
    "Errors and Diagnostics", ...
    "API Reference", ...
    "s_to_t_topp2"}, ...
    'breadcrumb', { ...
    "Documentation Home / COPP / MATLAB", ...
    "Documentation Home / COPP / MATLAB / Path", ...
    "Documentation Home / COPP / MATLAB / Robot", ...
    "Documentation Home / COPP / MATLAB / Objectives", ...
    "Documentation Home / COPP / MATLAB / Solvers / Second Order", ...
    "Documentation Home / COPP / MATLAB / Solvers / Third Order", ...
    "Documentation Home / COPP / MATLAB / Interpolation", ...
    "Documentation Home / COPP / MATLAB / Diagnostics", ...
    "Documentation Home / COPP / MATLAB / Reference", ...
    "Documentation Home / COPP / MATLAB / Interpolation"}, ...
    'subtitle', { ...
    "Mathematical orientation, package layout, and a complete first workflow.", ...
    "Build geometric paths q(s) from waypoints, callbacks, symbolic formulas, CasADi, or Jet3 formulas.", ...
    "Build robot models, add limits, track paths into constraint rows, and write rows by hand.", ...
    "Choose COPP objective terms and configure Clarabel-backed solvers.", ...
    second_order_subtitle, ...
    third_order_subtitle, ...
    "Convert path-domain profiles into time grids and sample s(t).", ...
    "Understand MATLAB exceptions, CoppError, solver statuses, verbosity, and last-error snapshots.", ...
    "Public classes, functions, solver namespaces, options, results, and profile helpers.", ...
    "Convert a TOPP2 parameter-speed profile into cumulative arrival times."});
end

function summary = module_summary(module_name)
name = string(module_name);
switch name
    case "copp"
        summary = "Core MATLAB package objects and utilities.";
    case "copp.clarabel"
        summary = "Clarabel solver settings and option adapters.";
    case "copp.diag"
        summary = "Diagnostics, error objects, and verbosity helpers.";
    case "copp.interpolation"
        summary = "Convert solver profiles between station and time domains.";
    case "copp.objective"
        summary = "Objective descriptors used by COPP solvers.";
    case "copp.solver"
        summary = "Second- and third-order solver namespaces.";
    case "copp.solver.topp2_ra"
        summary = "TOPP2 reachability-analysis solver and interpolation wrappers.";
    case "copp.solver.copp2_socp"
        summary = "Second-order convex optimization solver backed by Clarabel.";
    case "copp.solver.reach_set2"
        summary = "Second-order reach-set construction tools.";
    case "copp.solver.topp3"
        summary = "Shared third-order TOPP problem helpers.";
    case "copp.solver.topp3_lp"
        summary = "Third-order linear-programming solver backed by Clarabel.";
    case "copp.solver.topp3_socp"
        summary = "Third-order SOCP solver backed by Clarabel.";
    case "copp.solver.copp3_socp"
        summary = "Third-order COPP SOCP solver backed by Clarabel.";
    case "copp.solver.scp"
        summary = "Sequential convex programming (SCP) over a whole station interval.";
    otherwise
        summary = "MATLAB API namespace.";
end
end

function paragraphs = default_description(entry)
name = string(entry.name);
kind = string(entry.kind);
paragraphs = strings(0, 1);

if contains(name, ".solver.") && endsWith(name, ".Problem")
    namespace = extractBefore(name, strlength(name) - strlength(".Problem") + 1);
    if contains(name, "copp2_")
        paragraphs(end+1, 1) = "Use this Problem object to bind a copp.Constraints object or {instance, constraints}, COPP objective descriptors, a closed station interval, and boundary values for a = (ds/dt)^2 before calling " + namespace + ".solve.";
    elseif contains(name, "topp2_") || contains(name, "reach_set2")
        paragraphs(end+1, 1) = "Use this Problem object to bind a copp.Constraints object or {instance, constraints}, a closed station interval, and boundary values for a = (ds/dt)^2 before calling " + namespace + ".solve or a reach-set helper in the same namespace.";
    elseif contains(name, "copp3_")
        paragraphs(end+1, 1) = "Use this Problem object to bind the third-order rows of a copp.Constraints object or {instance, constraints}, COPP objective descriptors, an a_linearization seed, boundary values, and limits on stationary interval counts before calling " + namespace + ".solve.";
    else
        paragraphs(end+1, 1) = "Use this Problem object to bind the third-order rows of a copp.Constraints object or {instance, constraints}, an a_linearization seed, boundary values, and limits on stationary interval counts before calling " + namespace + ".solve.";
    end
    paragraphs(end+1, 1) = "Problem objects are lightweight MATLAB descriptors. They keep references to user-owned objects and validate shape/index contracts at construction time.";
elseif contains(name, ".solver.") && endsWith(name, ".Options")
    namespace = extractBefore(name, strlength(name) - strlength(".Options") + 1);
    paragraphs(end+1, 1) = "Use this Options object to override numerical tolerances, sampling counts, verbosity, or backend policy for " + namespace + " calls.";
    paragraphs(end+1, 1) = "Default construction is usually a good first choice; set name-value arguments only when a solve needs different precision, diagnostics, or refinement behavior.";
elseif contains(name, ".solver.") && (endsWith(name, ".solve") || endsWith(name, ".solve_expert"))
    namespace = extractBefore(name, strlength(name) - strlength("." + last_api_part(name)) + 1);
    paragraphs(end+1, 1) = "Call this function after constructing the matching " + namespace + ".Problem and options object. Normal solve functions return accepted profiles directly; expert variants return diagnostic Result objects.";
elseif kind == "class"
    paragraphs(end+1, 1) = "This MATLAB class is part of the public COPP API. Use its constructor, properties, and documented methods from the same package namespace.";
elseif kind == "function"
    paragraphs(end+1, 1) = "This MATLAB function is part of the public COPP API. See Syntax and Arguments for accepted inputs and returned values.";
end
end

function summary = argument_summary(name, role, api_name)
name = string(name);
role = string(role);
api_name = string(api_name);
if endsWith(api_name, ".TorqueCoefficients")
    if name == "idx_s_start"
        summary = "One-based index of the first station covered by the coefficient matrices.";
        return
    elseif any(name == ["a", "b", "g"])
        summary = "Matrix in tau = A a + B b + G, with one row per torque and one column per station.";
        return
    end
end
switch lower(name)
    case "s"
        summary = "Station grid or path-parameter samples. Use a real finite vector; station-grid inputs are usually strictly increasing.";
    case "a"
        summary = "Squared parameter speed (ds/dt)^2 at each of the N stations.";
    case "b"
        if endsWith(api_name, ".Profile3rd")
            summary = "Parameter acceleration d2s/dt2 at each station. The vectors a and b must both have N elements.";
        else
            summary = "Parameter acceleration on each TOPP2 interval. The output is an (N-1)-by-1 column vector.";
        end
    case "t_s"
        summary = "Cumulative arrival time at each station, returned as an N-by-1 double column vector.";
    case "t_final"
        summary = "Final traversal time. This is the last element of the cumulative time grid.";
    case "t0"
        if startsWith(last_api_part(api_name), "t_to_s_")
            summary = "First sample time in seconds when sampling uniformly with dt. The arrival times in t_s stay unchanged.";
        elseif startsWith(last_api_part(api_name), "s_to_t_")
            summary = "Arrival time at the first station in seconds. The cumulative time grid starts at t_s(1) = t0.";
        else
            summary = "Start time of the trajectory in seconds.";
        end
    case "t"
        summary = "Time value or vector of time samples.";
    case "t_sample"
        summary = "User-provided time samples where \(s(t)\) should be evaluated.";
    case "dt"
        summary = "Uniform time step in seconds from the selected sampling start time.";
    case "s_t"
        summary = "Sampled path parameter values s(t).";
    case "path"
        summary = "A copp.Path object. Robot.track also accepts a struct of path derivatives with fields q, dq, ddq, and optionally dddq.";
    case "robot"
        summary = "A copp.Robot robot model: joints and inverse dynamics.";
    case "input"
        summary = "Pass a copp.Constraints object or {instance, constraints}. Torque objectives use inverse dynamics from the instance unless the problem accepts and receives explicit torque_coefficients. SCP always uses the instance for torque objectives.";
    case "torque_coefficients"
        summary = "A copp.TorqueCoefficients object covering the problem interval. Its matrices take precedence over coefficients from the path instance.";
    case "instance"
        summary = "A copp.PathInstance: a path of a robot on a station grid.";
    case "space"
        summary = "Space of the path or limit. The MATLAB API supports the configuration space, robot.config().";
    case "limits"
        if endsWith(api_name, "add_kinematic")
            summary = "A copp.KinematicLimits with the limits to add on the space.";
        elseif endsWith(api_name, "add_dynamic")
            summary = "A copp.TorqueLimits with the torque limits to add.";
        else
            summary = "A copp.LimitSet of the robot of the path instance.";
        end
    case "inversedynamics"
        summary = "Inverse dynamics of the robot model: a copp.PointMass, or tau = F(q, dq, ddq), called pointwise with dim-by-1 columns.";
    case "capacity"
        summary = "Number of stations to reserve room for; the storage grows as needed.";
    case "start_idx_s"
        summary = "1-based station of the first column of the rows. Defaults to the first stored station.";
    case "keep_idx_s"
        summary = "Whether the stations appended after clear() continue the global station indices instead of restarting at 1.";
    case "idx_s_cut"
        summary = "1-based global station index where the stored stations are cut.";
    case "problem"
        summary = "Problem struct or object for the selected solver namespace.";
    case "objectives"
        summary = "Objective descriptor or cell array of descriptors created by copp.objective functions.";
    case "options"
        summary = "Solver options struct or object for the selected solver namespace.";
    case "settings"
        summary = "Clarabel or solver settings object.";
    case "result"
        summary = "Structured solver result containing the optimized profile and solver metadata.";
    case "profile"
        summary = "Third-order profile object containing a, b, and stationary interval counts.";
    case "waypoints"
        summary = "Waypoint matrix whose columns are path samples. MATLAB APIs use dim-by-N layout.";
    case "q"
        summary = "Path position samples, returned as a dim-by-N matrix.";
    case "dq"
        summary = "First derivative of the path with respect to the path parameter.";
    case "ddq"
        summary = "Second derivative of the path with respect to the path parameter.";
    case "dddq"
        summary = "Third derivative of the path with respect to the path parameter.";
    case "q_expr"
        summary = "Symbolic or CasADi expression defining the geometric path.";
    case "symbol"
        summary = "Scalar symbolic or CasADi variable used as the path parameter.";
    case "s_range"
        summary = "Two-element vector [s_min, s_max] defining the valid path range.";
    case "idx_s_interval"
        summary = "Closed 1-based station interval [idx_s_start, idx_s_final] covered by the problem.";
    case "idx_s_start"
        if endsWith(api_name, "track")
            summary = "1-based id of the first station of the path instance, 1 by default. A further batch of stations starts right after the last station of the constraints.";
        else
            summary = "1-based start station for third-order problems. The covered interval runs from this station through the stored profile length.";
        end
    case "path_regularity_tol"
        if endsWith(api_name, "track")
            summary = "Tolerance of the path-regularity check that a problem given the path instance runs. Nonnegative, or Inf to skip the check; [] keeps the default.";
        else
            summary = "Tolerance of the path-regularity check of this problem, which replaces that of the path instance: nonnegative, or Inf to skip the check. [] keeps the tolerance of the path instance; without a path instance there is no check.";
        end
    case "a_boundary"
        summary = "Endpoint squared-parameter-speed values [a_start, a_final] for the selected station interval.";
    case "b_boundary"
        summary = "Endpoint path-acceleration values [b_start, b_final] for third-order profiles.";
    case "a_linearization"
        summary = "Seed a(s) profile used to linearize third-order constraints.";
    case "a_linearization_floor"
        summary = "Positive floor applied to a_linearization when forming third-order linearization data.";
    case "b_linearization"
        summary = "Optional b(s) profile paired with a_linearization. Empty selects direct linearization; the a and b of a previously solved third-order profile select adaptive linearization.";
    case "amax_substitute"
        if endsWith(api_name, ".ScpOptions")
            summary = "Logical scalar. If true, every solve in this run uses the initial reference profile in place of the first-order upper bounds. If false, the original bounds apply.";
        else
            summary = "Optional first-order bounds a(k) <= amax_substitute(k), one per station of the problem, that replace the bounds of the rows. Empty keeps the bounds of the rows.";
        end
    case "tolerance"
        summary = "Absolute waypoint-fitting tolerance in input units: a scalar for every selected axis, or one value per entry of axes.";
    case "axes"
        summary = "1-based waypoint rows allowed to deviate within tolerance. Empty selects every row.";
    case "parameters"
        summary = "Optional strictly increasing path parameter of each waypoint column. Empty assigns the columns uniformly on [0, 1].";
    case "max_refinements"
        summary = "Maximum number of adaptive knot-refinement passes used by waypoint fitting.";
    case "max_segments"
        summary = "Maximum number of polynomial spans used by the fitted axes.";
    case "report"
        summary = "Waypoint-fitting report struct, or [] for paths not built by Path.from_waypoints_fitting.";
    case "succeeded"
        summary = "True if no local repair reported a failure, including when no repair was attempted. On false, the returned profile may contain partial adjustments.";
    case {"e1", "e2", "e3"}
        summary = "Maximum first-, second-, or third-order constraint violation. Values <= 0 are feasible; NaN means the range is unavailable.";
    case "num_stationary"
        summary = "Stationary interval counts [start, end] of a third-order profile.";
    case "num_stationary_max"
        summary = "Maximum numbers of stationary intervals at the start and end of the profile.";
    case "include_final"
        summary = "Whether sampling helpers should include the final time sample exactly.";
    case "verbosity"
        summary = "Diagnostic verbosity. Common values are silent, summary, debug, and trace.";
    case "has_a"
        summary = "Whether a second-order expert result contains an accepted a profile.";
    case "has_profile"
        summary = "Whether a third-order expert result contains an accepted Profile3rd.";
    case "solver_status"
        summary = "Backend solver status normalized to a lower-snake-case MATLAB string.";
    case "objective_value"
        summary = "Weighted COPP objective value reported by the solver when available.";
    case "objective_terms"
        summary = "Per-objective unweighted values reported by expert solver results.";
    case "dim"
        summary = "Positive integer path dimension or number of robot joints.";
    otherwise
        if role == "output"
            summary = "Returned value from " + api_name + ". See Description for its shape and meaning.";
        elseif role == "name-value"
            summary = "Name-value option for " + api_name + ".";
        else
            summary = "Input value for " + api_name + ". See Description for accepted shape and constraints.";
        end
end
end

function part = last_api_part(api_name)
parts = split(string(api_name), ".");
part = parts(end);
end
