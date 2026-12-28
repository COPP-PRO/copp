$ErrorActionPreference = "Stop"

$taggedPath = Join-Path "release-artifacts" "$env:COPP_MATLAB_PACKAGE_NAME.mltbx"
if (-not (Test-Path -LiteralPath $taggedPath -PathType Leaf)) {
    throw "Expected MATLAB toolbox was not found: $taggedPath"
}

$stablePath = Join-Path "release-artifacts" "copp-matlab.mltbx"
Copy-Item -LiteralPath $taggedPath -Destination $stablePath -Force

foreach ($path in @($taggedPath, $stablePath)) {
    $name = [System.IO.Path]::GetFileName($path)
    $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $name" | Set-Content -LiteralPath "$path.sha256" -NoNewline
}
