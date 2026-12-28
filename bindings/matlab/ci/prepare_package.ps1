$ErrorActionPreference = "Stop"
$refName = $env:GITHUB_REF_NAME
if ($env:GITHUB_EVENT_NAME -eq "pull_request") {
    $refName = "pr-$env:PR_NUMBER"
}

$safeRefName = $refName -replace '[^A-Za-z0-9._-]', '-'
$cargoMatch = Select-String -Path Cargo.toml -Pattern '^version\s*=\s*"([^"]+)"' |
    Select-Object -First 1
if (-not $cargoMatch) {
    throw "Could not read version from Cargo.toml."
}
$crateVersion = $cargoMatch.Matches[0].Groups[1].Value

if ($env:GITHUB_REF_TYPE -eq "tag") {
    $tagVersion = $env:GITHUB_REF_NAME -replace '^v', ''
    if ($tagVersion -cne $crateVersion) {
        throw "Tag $env:GITHUB_REF_NAME does not match Cargo.toml version $crateVersion."
    }
}

# MATLAB toolbox versions accept only the numeric part of a Cargo version.
$toolboxVersion = ($crateVersion -split '[+-]')[0]
"COPP_MATLAB_PACKAGE_NAME=copp-matlab-$safeRefName" >> $env:GITHUB_ENV
"COPP_MATLAB_TOOLBOX_VERSION=$toolboxVersion" >> $env:GITHUB_ENV
