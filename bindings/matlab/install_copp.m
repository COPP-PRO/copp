function info = install_copp(opts)
%INSTALL_COPP Download and install a prebuilt COPP MATLAB toolbox.
%
% install_copp() downloads the .mltbx asset from the latest COPP GitHub
% Release, installs it, and verifies that the installed MATLAB package can
% report its version. One toolbox covers every supported platform, so the
% detected platform only narrows down diagnostics.
%
% install_copp(Version="v0.1.0") installs a specific release tag.
% install_copp(DryRun=true) prints the candidate toolbox locations without
% downloading or installing anything.
%
% Run this from a folder that does not itself contain a +copp package. The
% post-install check resolves copp.version() from the current folder first, so
% running it inside a clone of COPP-PRO/copp-matlab (which ships +copp without
% a MEX gateway) reports a failure even though the toolbox installed fine.
arguments
    opts.Version (1,1) string = "latest"
    opts.Repository (1,1) string = "COPP-PRO/copp"
    opts.AssetRoot (1,1) string = ""
    opts.Package (1,1) string {mustBeMember(opts.Package, ["auto", "copp"])} = "auto"
    opts.AgreeToLicense (1,1) logical = true
    opts.KeepDownload (1,1) logical = false
    opts.DryRun (1,1) logical = false
    opts.Timeout (1,1) double {mustBePositive} = 120
end

platform = coppMatlabPlatform();
locations = candidateToolboxLocations(opts.Repository, opts.AssetRoot, opts.Version);

fprintf("COPP MATLAB platform: %s\n", platform);
fprintf("COPP MATLAB release: %s\n", opts.Version);
fprintf("Candidate toolbox locations:\n");
for i = 1:numel(locations)
    fprintf("  %s\n", locations(i));
end

if opts.DryRun
    info = struct( ...
        "Name", "COPP MATLAB dry run", ...
        "Version", char(opts.Version), ...
        "Guid", "", ...
        "Platform", char(platform), ...
        "ToolboxLocations", locations);
    return
end

toolboxFile = string(tempname) + ".mltbx";
sha256File = toolboxFile + ".sha256";
cleanup = onCleanup(@() cleanupTempFiles(toolboxFile, sha256File, opts.KeepDownload));

sourceLocation = "";
lastError = [];
httpOptions = weboptions(Timeout=opts.Timeout);
for i = 1:numel(locations)
    if isInsecureHttpLocation(locations(i))
        error("copp:InstallError", ...
            "Insecure HTTP toolbox URL is not permitted (use https://): %s", locations(i));
    end
    try
        if isfile(locations(i))
            fprintf("Copying %s\n", locations(i));
            copyfile(locations(i), toolboxFile);
            localSha256 = locations(i) + ".sha256";
            if isfile(localSha256)
                copyfile(localSha256, sha256File);
                verifyToolboxSha256(toolboxFile, sha256File, locations(i));
            end
        elseif isRemoteLocation(locations(i))
            fprintf("Downloading %s\n", locations(i));
            websave(toolboxFile, locations(i), httpOptions);
            sha256Location = locations(i) + ".sha256";
            fprintf("Downloading %s\n", sha256Location);
            websave(sha256File, sha256Location, httpOptions);
            verifyToolboxSha256(toolboxFile, sha256File, locations(i));
        else
            error("copp:InstallError", "Candidate toolbox file does not exist: %s", locations(i));
        end
        sourceLocation = locations(i);
        break
    catch err
        if isfile(toolboxFile)
            delete(toolboxFile);
        end
        if isfile(sha256File)
            delete(sha256File);
        end
        if strcmp(err.identifier, "copp:Sha256Error")
            error("copp:InstallError", "%s", err.message);
        end
        lastError = err;
    end
end

if strlength(sourceLocation) == 0
    if isempty(lastError)
        error("copp:InstallError", "No COPP MATLAB toolbox locations were generated.");
    end
    error("copp:InstallError", ...
        "Could not find or download a COPP MATLAB toolbox for platform %s. Last error: %s", ...
        platform, lastError.message);
end

fprintf("Installing %s\n", toolboxFile);
info = matlab.addons.toolbox.installToolbox(toolboxFile, opts.AgreeToLicense);
rehash toolboxcache

versionText = verifyInstalledPackage(opts.Package, opts.Version, info);
fprintf("Installed COPP MATLAB package version: %s\n", versionText);
end

function platform = coppMatlabPlatform()
arch = lower(string(computer("arch")));
switch arch
    case {"win64", "pcwin64"}
        platform = "windows-x86_64";
    case {"glnxa64"}
        platform = "linux-x86_64";
    case {"maca64"}
        platform = "macos-aarch64";
    case {"maci64"}
        platform = "macos-x86_64";
    otherwise
        error("copp:InstallError", ...
            "Unsupported MATLAB platform architecture: %s.", arch);
end
end

function locations = candidateToolboxLocations(repository, assetRoot, version)
% One universal toolbox ships every platform's MEX gateway, so the asset name
% carries no platform suffix. Releases publish two copies of the same file: the
% immutable tagged name, and the stable name that /releases/latest/download/
% resolves without a GitHub API call.
assetStable = "copp-matlab.mltbx";
locations = strings(0, 1);

if strlength(assetRoot) > 0
    if isfolder(assetRoot)
        resolvedRoot = canonicalLocalDir(assetRoot);
        if version ~= "latest"
            tag = normalizeReleaseTag(version);
            locations(end + 1, 1) = fullfile(resolvedRoot, "copp-matlab-" + tag + ".mltbx");
        else
            locations(end + 1, 1) = fullfile(resolvedRoot, assetStable);
            localAssets = dir(fullfile(resolvedRoot, "copp-matlab*.mltbx"));
            for i = 1:numel(localAssets)
                locations(end + 1, 1) = fullfile(canonicalLocalDir(localAssets(i).folder), localAssets(i).name); %#ok<AGROW>
            end
        end
        locations = unique(locations, "stable");
    else
        if isInsecureHttpLocation(assetRoot)
            error("copp:InstallError", ...
                "Insecure HTTP AssetRoot URL is not permitted (use https://): %s", assetRoot);
        end
        if version ~= "latest"
            tag = normalizeReleaseTag(version);
            locations(end + 1, 1) = joinUrl(assetRoot, "copp-matlab-" + tag + ".mltbx");
        else
            locations(end + 1, 1) = joinUrl(assetRoot, assetStable);
        end
    end
    return
end

if strlength(repository) > 0
    repoBase = "https://github.com/" + repository;
    if version == "latest"
        locations(end + 1, 1) = repoBase + "/releases/latest/download/" + assetStable;
        tag = latestReleaseTag(repository);
        includeTaggedAssets = strlength(tag) > 0;
    else
        tag = normalizeReleaseTag(version);
        includeTaggedAssets = true;
    end
    if includeTaggedAssets
        releaseBase = repoBase + "/releases/download/" + tag + "/";
        locations(end + 1, 1) = releaseBase + assetStable;
        locations(end + 1, 1) = releaseBase + "copp-matlab-" + tag + ".mltbx";
    end
end
end

function tag = latestReleaseTag(repository)
tag = "";
try
    httpOptions = weboptions(Timeout=30);
    data = webread("https://api.github.com/repos/" + repository + "/releases/latest", httpOptions);
    if isstruct(data) && isfield(data, "tag_name")
        tag = string(data.tag_name);
    end
catch err
    % The stable latest/download URL can still work without GitHub API access,
    % so this is not fatal. Warn anyway: without the tag the tagged asset names
    % cannot be built, and a later failure would otherwise look like a missing
    % release rather than an unreachable API.
    warning("copp:InstallWarning", ...
        "Could not query the latest release tag from the GitHub API. Falling back to stable release asset names. Reason: %s", ...
        err.message);
end
end

function tag = normalizeReleaseTag(version)
tag = string(version);
if ~startsWith(tag, "v") && ~isempty(regexp(char(tag), "^[0-9]+(\.[0-9]+){1,3}([+-].*)?$", "once"))
    tag = "v" + tag;
end
end

function url = joinUrl(root, asset)
root = string(regexprep(char(root), "/+$", ""));
url = root + "/" + asset;
end

function result = isRemoteLocation(location)
location = lower(string(location));
result = startsWith(location, "https://");
end

function result = isInsecureHttpLocation(location)
location = lower(strtrim(string(location)));
result = startsWith(location, "http://");
end

function verifyToolboxSha256(toolboxFile, sha256File, sourceLocation)
expectedText = strtrim(string(fileread(char(sha256File))));
tokens = regexp(char(expectedText), '^([0-9a-fA-F]{64})(?:\s|$)', 'tokens', 'once');
if isempty(tokens)
    error("copp:Sha256Error", ...
        "Invalid SHA-256 checksum file format for %s.", sourceLocation);
end
expectedHex = lower(string(tokens{1}));
actualHex = computeFileSha256(toolboxFile);
if actualHex ~= expectedHex
    error("copp:Sha256Error", ...
        "SHA-256 checksum mismatch for %s (expected %s, got %s).", ...
        sourceLocation, expectedHex, actualHex);
end
end

function resolved = canonicalLocalDir(folderPath)
resolved = string(folderPath);
if usejava('jvm')
    try
        resolved = string(java.io.File(char(folderPath)).getCanonicalPath());
        return
    catch
    end
end
entries = dir(char(folderPath));
if ~isempty(entries)
    resolved = string(entries(1).folder);
end
end

function digestHex = computeFileSha256(filePath)
if usejava('jvm')
    fid = fopen(char(filePath), 'rb');
    if fid < 0
        error("copp:Sha256Error", "Could not open downloaded toolbox for SHA-256 verification: %s", filePath);
    end
    fileCleanup = onCleanup(@() fclose(fid));

    md = java.security.MessageDigest.getInstance('SHA-256');
    chunkSize = 65536;
    while true
        chunk = fread(fid, chunkSize, '*uint8');
        if isempty(chunk)
            break
        end
        md.update(chunk);
    end
    rawBytes = typecast(md.digest(), 'uint8');
    digestHex = lower(string(reshape(dec2hex(rawBytes, 2).', 1, [])));
    return
end

if ispc
    [status, output] = system(sprintf('certutil -hashfile "%s" SHA256', strrep(char(filePath), '"', '""')));
elseif ismac
    [status, output] = system(['shasum -a 256 ', '''', strrep(char(filePath), '''', '''\'''''), '''']);
else
    [status, output] = system(['sha256sum ', '''', strrep(char(filePath), '''', '''\'''''), '''']);
end
if status ~= 0
    error("copp:Sha256Error", "Failed to compute SHA-256 checksum: %s", strtrim(output));
end
tokens = regexp(output, '([0-9a-fA-F]{64})', 'tokens', 'once');
if isempty(tokens)
    error("copp:Sha256Error", "Could not parse SHA-256 output: %s", strtrim(output));
end
digestHex = lower(string(tokens{1}));
end

function versionText = verifyInstalledPackage(packageName, expectedVersion, info)
if packageName == "auto", targetPackage = "copp"; else, targetPackage = string(packageName); end

if targetPackage == "copp"
    mexPath = which("copp.internal.copp_mex");
    if isempty(mexPath)
        error("copp:InstallError", "Installed copp MEX gateway was not found on the MATLAB path.");
    end
    versionText = string(feval("copp.version"));
else
    error("copp:InstallError", "Unsupported package name: %s", targetPackage);
end

normalizedExpected = '';
if expectedVersion ~= "latest"
    normalizedExpected = regexprep(char(expectedVersion), '^v', '');
elseif (isstruct(info) && isfield(info, "Version")) || (isobject(info) && isprop(info, "Version"))
    normalizedExpected = regexprep(char(string(info.Version)), '^v', '');
end
if ~isempty(normalizedExpected) && ~strcmp(char(strtrim(versionText)), normalizedExpected)
    error("copp:InstallError", ...
        "Installed %s version (%s) does not match requested release (%s).", ...
        targetPackage, char(versionText), normalizedExpected);
end
end


function cleanupTempFiles(toolboxFile, sha256File, keepDownload)
if isfile(sha256File)
    delete(sha256File);
end
if keepDownload || ~isfile(toolboxFile)
    return
end
delete(toolboxFile);
end
