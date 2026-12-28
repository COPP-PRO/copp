function package_toolbox(licenseFiles)
matlabRoot = string(fileparts(fileparts(mfilename("fullpath"))));
repo = fileparts(fileparts(matlabRoot));

packageDir = "+copp";
assert(isfolder(fullfile(matlabRoot, packageDir)), "COPP MATLAB package folder was not found.");

toolboxName = "COPP for MATLAB";

artifactRoot = fullfile(repo, "release-artifacts");
packageName = string(getenv("COPP_MATLAB_PACKAGE_NAME"));
assert(~isempty(regexp(packageName, "^copp-matlab-[A-Za-z0-9._-]+$", "once")), ...
    "Expected a MATLAB package name from the package metadata step.");
stageRoot = fullfile(repo, "dist", packageName);
outputFile = fullfile(artifactRoot, packageName + ".mltbx");
outputShaFile = outputFile + ".sha256";
if isfile(outputFile)
    delete(outputFile);
end
if isfile(outputShaFile)
    delete(outputShaFile);
end
if isfolder(stageRoot)
    rmdir(stageRoot, "s");
end
if ~isfolder(artifactRoot)
    mkdir(artifactRoot);
end
mkdir(stageRoot);

copyfile(fullfile(matlabRoot, packageDir), fullfile(stageRoot, packageDir));
copyfile(fullfile(matlabRoot, "examples"), fullfile(stageRoot, "examples"));
copyfile(fullfile(matlabRoot, "README.md"), fullfile(stageRoot, "MATLAB-README.md"));
% The repository README stays out of the toolbox: it is the
% Rust-facing overview, and every relative link in it dangles once
% it is separated from the repository tree.
if nargin < 1 || isempty(licenseFiles)
    licenseFiles = "LICENSE";
else
    licenseFiles = string(licenseFiles);
end
for fileName = ["CHANGELOG.md", licenseFiles]
    copyfile(fullfile(repo, fileName), fullfile(stageRoot, fileName));
end

% Collect every platform's MEX gateway into a single package. A
% missing platform has to fail the job here: the toolbox would still
% package and install, and would only break at the first call on the
% platform whose gateway went missing.
internalDir = fullfile(stageRoot, packageDir, "+internal");
gateways = dir(fullfile(repo, "mex-gateways", "copp_mex.mex*"));
assert(~isempty(gateways), "No MEX gateways were downloaded from the build jobs.");
gatewayNames = string({gateways.name});
for extension = ["mexa64", "mexmaca64", "mexmaci64", "mexw64"]
    assert(any(gatewayNames == "copp_mex." + extension), ...
        "No MEX gateway was downloaded for %s. Found: %s", ...
        extension, strjoin(gatewayNames, ", "));
end
assert(numel(gateways) == 4, ...
    "Expected exactly 4 MEX gateways, found %d: %s", ...
    numel(gateways), strjoin(gatewayNames, ", "));
for i = 1:numel(gateways)
    copyfile(fullfile(gateways(i).folder, gateways(i).name), internalDir);
end

toolboxId = "0d55637d-8f40-49b9-9d1a-7cad2cf11bd1";
toolboxVersion = string(getenv("COPP_MATLAB_TOOLBOX_VERSION"));
outputFile = fullfile(artifactRoot, packageName + ".mltbx");

previousDir = pwd;
restoreDir = onCleanup(@() cd(previousDir));
cd(stageRoot);
opts = matlab.addons.toolbox.ToolboxOptions(stageRoot, toolboxId);
opts.ToolboxName = toolboxName;
opts.ToolboxVersion = toolboxVersion;
opts.Summary = "MATLAB bindings for COPP.";
opts.Description = "MATLAB package wrapping the COPP native solver core through a MEX gateway.";
opts.AuthorName = "COPP-PRO";
opts.AuthorEmail = "hello@copp.pro";
opts.ToolboxMatlabPath = {"."};
opts.OutputFile = outputFile;
minRelease = strtrim(string(getenv("COPP_MATLAB_MIN_RELEASE")));
if strlength(minRelease) == 0
    minRelease = "R2024a";
end
opts.MinimumMatlabRelease = minRelease;
opts.MaximumMatlabRelease = "";
opts.SupportedPlatforms.Win64 = true;
if isfield(opts.SupportedPlatforms, 'Mac')
    opts.SupportedPlatforms.Mac = true;
else
    if isfield(opts.SupportedPlatforms, 'Maci64')
        opts.SupportedPlatforms.Maci64 = true;
    end
    if isfield(opts.SupportedPlatforms, 'Maca64')
        opts.SupportedPlatforms.Maca64 = true;
    end
end
opts.SupportedPlatforms.Glnxa64 = true;
opts.SupportedPlatforms.MatlabOnline = false;

matlab.addons.toolbox.packageToolbox(opts);
end
