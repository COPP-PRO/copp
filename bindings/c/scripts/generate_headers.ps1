$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$cRoot = (Resolve-Path (Join-Path $scriptDir "..")).Path
$repoRoot = (Resolve-Path (Join-Path (Join-Path $cRoot "..") "..")).Path
$includeRoot = Join-Path (Join-Path $cRoot "include") "copp"
$buildRoot = Join-Path $cRoot "build"
$generatedHeader = Join-Path $buildRoot "copp_cbindgen_full.h"
$configPath = Join-Path $cRoot "cbindgen.toml"
$nl = "`n"
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
# Resolve every declaration before writing any of the split headers.
$pendingHeaders = [ordered]@{}

function Normalize-CoppNewlines {
    param([Parameter(Mandatory = $true)][string]$Text)

    return (($Text -replace "`r`n", "`n") -replace "`r", "`n")
}


New-Item -ItemType Directory -Force -Path $buildRoot | Out-Null
New-Item -ItemType Directory -Force -Path $includeRoot | Out-Null

$legacyHeaders = @(
    "status.h",
    "types.h",
    "version.h",
    (Join-Path "solver" "common.h"),
    (Join-Path "solver" "formulation.h"),
    (Join-Path "solver" "interpolation.h"),
    (Join-Path "solver" "reach_set2.h"),
    (Join-Path "solver" "topp2_ra.h"),
    (Join-Path "solver" "copp2_socp.h")
)
foreach ($legacyHeader in $legacyHeaders) {
    $legacyPath = Join-Path $includeRoot $legacyHeader
    if (Test-Path $legacyPath) {
        Remove-Item -LiteralPath $legacyPath -Force
    }
}
$legacySolverDir = Join-Path $includeRoot "solver"
if ((Test-Path $legacySolverDir) -and -not (Get-ChildItem -LiteralPath $legacySolverDir -Force)) {
    Remove-Item -LiteralPath $legacySolverDir -Force
}

Push-Location $repoRoot
try {
    & cbindgen --quiet --config $configPath --crate copp --output $generatedHeader
    if ($LASTEXITCODE -ne 0) {
        throw "cbindgen failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

$fullText = [System.IO.File]::ReadAllText($generatedHeader, [System.Text.Encoding]::UTF8)

function Convert-CoppDocs {
    param([Parameter(Mandatory = $true)][string]$Text)

    $converted = $Text
    $converted = $converted -replace '\[`CoppStatus::Ok`\]', '`COPP_STATUS_OK`'
    $converted = $converted -replace '\[`([^`\]]+)`\]\([^)]*\)', '`$1`'
    $converted = $converted -replace '\[`([^`\]]+)`\]', '`$1`'
    $converted = $converted -replace '(?m)^ \* # Safety\s*$', ' * \par Safety'
    $converted = $converted -replace '(?m)^ \* # Errors\s*$', ' * \par Errors'
    $converted = $converted -replace '(?m)^ \* # Parameters\s*$', ' * \par Parameters'
    $converted = $converted -replace '(?m)^ \* # Returns\s*$', ' * \par Returns'
    $converted = $converted -replace '(?m)^ \* # Notes\s*$', ' * \par Notes'
    $converted = $converted -replace 'Rust-owned', 'library-owned'
    $converted = $converted -replace 'Rust-allocated', 'COPP-allocated'
    $converted = $converted -replace 'Rust allocation capacity', 'Allocation capacity'
    $converted = $converted -replace 'Rust caught a panic at the C ABI boundary', 'COPP caught an internal panic at the C ABI boundary'
    $converted = $converted -replace 'Return the Rust crate version from `Cargo\.toml`', 'Return the COPP library version'
    $converted = $converted -replace 'Rust internals', 'COPP internals'
    $converted = $converted -replace 'before passing it to Rust internals', 'before passing it to COPP internals'
    $converted = $converted -replace 'before Rust uses it', 'before COPP uses it'
    $converted = $converted -replace 'Rust converts it', 'COPP converts it'
    $converted = $converted -replace 'Rust reduces', 'COPP reduces'
    $converted = $converted -replace 'C callers pass profile parts explicitly instead of constructing a\s+\*\s+`Topp3ProfileRef`:', 'C callers pass profile parts explicitly:'
    $converted = $converted -replace 'C callers pass profile parts explicitly instead of constructing a\s+\*\s+`Topp3ProfileRef`\.', 'C callers pass profile parts explicitly.'
    $converted = $converted -replace 'C callers pass profile parts explicitly instead of constructing a\s+\*\s+`Topp3ProfileMut`\.', 'C callers pass mutable profile parts explicitly.'
    $converted = $converted -replace 'C callers pass profile parts explicitly instead of constructing a\s+`Topp3ProfileRef`:', 'C callers pass profile parts explicitly:'
    $converted = $converted -replace 'C callers pass profile parts explicitly instead of constructing a\s+`Topp3ProfileRef`\.', 'C callers pass profile parts explicitly.'
    $converted = $converted -replace 'C callers pass profile parts explicitly instead of constructing a\s+`Topp3ProfileMut`\.', 'C callers pass mutable profile parts explicitly.'
    $converted = $converted -replace 'the Rust return flag', 'the operation result flag'
    $converted = $converted -replace 'This C ABI builds a Rust ([A-Z0-9]+) problem', 'This C ABI builds an internal $1 problem'
    $converted = $converted -replace 'The solver builds the Rust problem', 'The solver builds the internal problem'
    $converted = $converted -replace 'Building the Rust problem', 'Building the internal problem'
    $converted = $converted -replace 'Building the Rust TOPP3 problem', 'Building the internal TOPP3 problem'
    $converted = $converted -replace 'Building the Rust `Topp3Problem`', 'Building the internal `Topp3Problem`'
    $converted = $converted -replace 'This expert entry mirrors Rust `([^`]+)`', 'This expert entry mirrors `$1`'
    $converted = $converted -replace 'These fields mirror Rust `([^`]+)`', 'These fields match `$1`'
    $converted = $converted -replace 'This mirrors Rust `([^`]+)`', 'This matches `$1`'
    $converted = $converted -replace 'The tolerance fields mirror Rust `([^`]+)`', 'The tolerance fields match `$1`'
    $converted = $converted -replace 'The field order follows the Rust `ReachSet2`\s+ \* struct: `a_max` first, then `a_min`\.  Both vectors are library-owned', 'The field order is `a_max` first, then `a_min`. Both vectors are library-owned'
    $converted = $converted -replace 'This performs the same backward pass as Rust `reach_set2_backward`:', 'This performs the same backward pass as `reach_set2_backward`:'
    $converted = $converted -replace "This helper mirrors Rust's ``([^``]+)`` layout rule", 'This helper uses the public COPP profile layout'
    return $converted
}

function Get-CoppBlock {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$Pattern
    )

    $match = [regex]::Match($fullText, "(?ms)$Pattern")
    if (-not $match.Success) {
        throw "Could not find generated C declaration for $Name"
    }

    $declStart = $match.Index
    $declEnd = $match.Index + $match.Length
    $docEnd = $fullText.LastIndexOf("*/", $declStart)
    if ($docEnd -ge 0) {
        $between = $fullText.Substring($docEnd + 2, $declStart - ($docEnd + 2))
        if ($between -match "^\s*$") {
            $docStart = $fullText.LastIndexOf("/**", $docEnd)
            if ($docStart -ge 0) {
                return (Convert-CoppDocs -Text ($fullText.Substring($docStart, $declEnd - $docStart))).Trim()
            }
        }
    }

    return (Convert-CoppDocs -Text $match.Value).Trim()
}

function Join-CoppBlocks {
    param([Parameter(Mandatory = $true)][string[]]$Blocks)
    return Normalize-CoppNewlines -Text (($Blocks | ForEach-Object { $_.Trim() }) -join ($nl + $nl))
}

function Write-CoppHeader {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][string]$Guard,
        [string[]]$Includes = @(),
        [Parameter(Mandatory = $true)][string]$Body,
        [string]$Group = "",
        [string]$Brief = ""
    )

    $path = Join-Path $includeRoot $RelativePath
    $dir = Split-Path -Parent $path
    New-Item -ItemType Directory -Force -Path $dir | Out-Null

    $lines = [System.Collections.Generic.List[string]]::new()
    $lines.Add("#ifndef $Guard")
    $lines.Add("#define $Guard")
    if ($Group) {
        $lines.Add("")
        $lines.Add("/**")
        $lines.Add(" * \file $RelativePath")
        if ($Brief) {
            $lines.Add(" * \brief $Brief")
        }
        $lines.Add(" * \ingroup $Group")
        $lines.Add(" */")
    }
    if ($Includes.Count -gt 0) {
        $lines.Add("")
        foreach ($include in $Includes) {
            $lines.Add("#include $include")
        }
    }
    $lines.Add("")
    $lines.Add("#ifdef __cplusplus")
    $lines.Add('extern "C" {')
    $lines.Add("#endif")
    $lines.Add("")
    if ($Group) {
        $lines.Add("/**")
        $lines.Add(" * \addtogroup $Group")
        $lines.Add(" * @{")
        $lines.Add(" */")
        $lines.Add("")
    }
    $lines.Add((Normalize-CoppNewlines -Text $Body.Trim()))
    if ($Group) {
        $lines.Add("")
        $lines.Add("/** @} */")
    }
    $lines.Add("")
    $lines.Add("#ifdef __cplusplus")
    $lines.Add("}")
    $lines.Add("#endif")
    $lines.Add("")
    $lines.Add("#endif /* $Guard */")

    $pendingHeaders[$path] = ($lines -join $nl) + $nl
}

function Write-CoppUmbrellaHeader {
    $path = Join-Path $includeRoot "copp.h"
    $lines = @(
        "#ifndef COPP_H",
        "#define COPP_H",
        "",
        "/*",
        " * COPP C ABI umbrella header.",
        " *",
        " * Include this file for the full C ABI surface, or include a narrower header",
        " * such as `"copp/path.h`" or `"copp/topp2.h`" for smaller translation",
        " * units.",
        " */",
        "",
        "#include `"copp/core.h`"",
        "#include `"copp/path.h`"",
        "#include `"copp/robot.h`"",
        "#include `"copp/formulation.h`"",
        "#include `"copp/interpolation.h`"",
        "#include `"copp/topp2.h`"",
        "#include `"copp/copp2.h`"",
        "#include `"copp/topp3.h`"",
        "#include `"copp/copp3.h`"",
        "",
        "#endif /* COPP_H */"
    )
    $pendingHeaders[$path] = ($lines -join $nl) + $nl
}

function Get-CoppEnumBlock {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$SentinelPrefix
    )

    $enumPattern = "typedef enum $Name\s*\{(?<body>.*?)\}\s*$Name;"
    $match = [regex]::Match($fullText, "(?ms)$enumPattern")
    if ($match.Success) {
        $raw = Get-CoppBlock $Name $enumPattern
        $body = ([regex]::Match($raw, "(?ms)typedef enum $Name\s*\{(?<body>.*?)\}\s*$Name;")).Groups["body"].Value.TrimEnd()
        $body = $body -replace ",\s*\z", ""
        $prefix = $raw.Substring(0, $raw.IndexOf("typedef enum $Name"))
    } else {
        # cbindgen emits transparent i32 wrappers as a typedef followed by one
        # documented #define per public associated constant, in declaration order.
        $alias = "typedef int32_t $Name;"
        $raw = Get-CoppBlock $Name ([regex]::Escape($alias))
        $prefix = $raw.Substring(0, $raw.Length - $alias.Length)
        $definePattern = "(?m)^#define ${Name}_(?<variant>\w+)[ \t]+(?<value>[^\r\n]+)"
        $defines = [regex]::Matches($fullText, $definePattern)
        if ($defines.Count -eq 0) {
            throw "Could not find generated C constants for $Name"
        }
        $members = foreach ($define in $defines) {
            $variant = $define.Groups["variant"].Value
            $value = $define.Groups["value"].Value.Trim()
            $suffix = $variant -creplace '([A-Z]+)([A-Z][a-z])', '$1_$2' -creplace '([a-z0-9])([A-Z])', '$1_$2'
            $member = "${SentinelPrefix}_$($suffix.ToUpperInvariant()) = $value"
            $declaration = Get-CoppBlock $variant ("^" + [regex]::Escape($define.Value))
            $documented = $declaration.Substring(0, $declaration.Length - $define.Value.Length) + $member
            $documented -replace '(?m)^', '    '
        }
        $body = $members -join ("," + $nl)
    }
    return ($prefix + @"
#ifdef __cplusplus
enum $Name : int32_t {
#else
enum $Name {
#endif
$body
#ifndef __cplusplus
    ,
    /** \cond INTERNAL */
    ${SentinelPrefix}__ABI_I32_MIN = (-2147483647 - 1),
    ${SentinelPrefix}__ABI_I32_MAX = 2147483647
    /** \endcond */
#endif
};
typedef enum $Name $Name;
"@).Trim()
}

$blocks = @{
    CoppStatus = Get-CoppEnumBlock "CoppStatus" "COPP_STATUS"
    CoppPathOutOfRangeMode = Get-CoppEnumBlock "CoppPathOutOfRangeMode" "COPP_PATH_OUT_OF_RANGE_MODE"
    CoppPathParametrization = Get-CoppEnumBlock "CoppPathParametrization" "COPP_PATH_PARAMETRIZATION"
    CoppVerbosity = Get-CoppEnumBlock "CoppVerbosity" "COPP_VERBOSITY"
    CoppObjectiveKind = Get-CoppEnumBlock "CoppObjectiveKind" "COPP_OBJECTIVE_KIND"
    CoppClarabelDirectSolveMethod = Get-CoppEnumBlock "CoppClarabelDirectSolveMethod" "COPP_CLARABEL_DIRECT_SOLVE_METHOD"
    CoppClarabelSolverStatus = Get-CoppEnumBlock "CoppClarabelSolverStatus" "COPP_CLARABEL_SOLVER_STATUS"
    CoppPath = Get-CoppBlock "CoppPath" "typedef struct CoppPath\s+CoppPath;"
    CoppRobot = Get-CoppBlock "CoppRobot" "typedef struct CoppRobot\s+CoppRobot;"
    CoppLimitSet = Get-CoppBlock "CoppLimitSet" "typedef struct CoppLimitSet\s+CoppLimitSet;"
    CoppPathInstance = Get-CoppBlock "CoppPathInstance" "typedef struct CoppPathInstance\s+CoppPathInstance;"
    CoppConstraints = Get-CoppBlock "CoppConstraints" "typedef struct CoppConstraints\s+CoppConstraints;"
    CoppTorqueCoefficients = Get-CoppBlock "CoppTorqueCoefficients" "typedef struct CoppTorqueCoefficients\s+CoppTorqueCoefficients;"
    CoppSpace = Get-CoppBlock "CoppSpace" "typedef struct CoppSpace\s*\{.*?\}\s*CoppSpace;"
    CoppJet3 = Get-CoppBlock "CoppJet3" "typedef struct CoppJet3\s*\{.*?\}\s*CoppJet3;"
    CoppMatrixLayout = Get-CoppEnumBlock "CoppMatrixLayout" "COPP_MATRIX_LAYOUT"
    CoppVecF64 = Get-CoppBlock "CoppVecF64" "typedef struct CoppVecF64\s*\{.*?\}\s*CoppVecF64;"
    CoppVecUsize = Get-CoppBlock "CoppVecUsize" "typedef struct CoppVecUsize\s*\{.*?\}\s*CoppVecUsize;"
    CoppMatrixF64 = Get-CoppBlock "CoppMatrixF64" "typedef struct CoppMatrixF64\s*\{.*?\}\s*CoppMatrixF64;"
    CoppMatrixViewF64 = Get-CoppBlock "CoppMatrixViewF64" "typedef struct CoppMatrixViewF64\s*\{.*?\}\s*CoppMatrixViewF64;"
    CoppSliceF64 = Get-CoppBlock "CoppSliceF64" "typedef struct CoppSliceF64\s*\{.*?\}\s*CoppSliceF64;"
    CoppSliceMutF64 = Get-CoppBlock "CoppSliceMutF64" "typedef struct CoppSliceMutF64\s*\{.*?\}\s*CoppSliceMutF64;"
    CoppSliceUsize = Get-CoppBlock "CoppSliceUsize" "typedef struct CoppSliceUsize\s*\{.*?\}\s*CoppSliceUsize;"
    CoppPathOptions = Get-CoppBlock "CoppPathOptions" "typedef struct CoppPathOptions\s*\{.*?\}\s*CoppPathOptions;"
    CoppSmoothingOptions = Get-CoppBlock "CoppSmoothingOptions" "typedef struct CoppSmoothingOptions\s*\{.*?\}\s*CoppSmoothingOptions;"
    CoppSmoothingReport = Get-CoppBlock "CoppSmoothingReport" "typedef struct CoppSmoothingReport\s*\{.*?\}\s*CoppSmoothingReport;"
    CoppPathParametricFn = Get-CoppBlock "CoppPathParametricFn" "typedef (?:enum )?CoppStatus\s+\(\*CoppPathParametricFn\)\(.*?\);"
    CoppPathEvaluate2ndFn = Get-CoppBlock "CoppPathEvaluate2ndFn" "typedef (?:enum )?CoppStatus\s+\(\*CoppPathEvaluate2ndFn\)\(.*?\);"
    CoppPathEvaluate3rdFn = Get-CoppBlock "CoppPathEvaluate3rdFn" "typedef (?:enum )?CoppStatus\s+\(\*CoppPathEvaluate3rdFn\)\(.*?\);"
    CoppInverseDynamicsFn = Get-CoppBlock "CoppInverseDynamicsFn" "typedef (?:enum )?CoppStatus\s+\(\*CoppInverseDynamicsFn\)\(.*?\);"
    CoppBoundKind = Get-CoppEnumBlock "CoppBoundKind" "COPP_BOUND_KIND"
    CoppBoundFn = Get-CoppBlock "CoppBoundFn" "typedef (?:enum )?CoppStatus\s+\(\*CoppBoundFn\)\(.*?\);"
    CoppBound = Get-CoppBlock "CoppBound" "typedef struct CoppBound\s*\{.*?\}\s*CoppBound;"
    CoppSignedBound = Get-CoppBlock "CoppSignedBound" "typedef struct CoppSignedBound\s*\{.*?\}\s*CoppSignedBound;"
    CoppKinematicLimits = Get-CoppBlock "CoppKinematicLimits" "typedef struct CoppKinematicLimits\s*\{.*?\}\s*CoppKinematicLimits;"
    CoppTorqueLimits = Get-CoppBlock "CoppTorqueLimits" "typedef struct CoppTorqueLimits\s*\{.*?\}\s*CoppTorqueLimits;"
    CoppClarabelSettings = Get-CoppBlock "CoppClarabelSettings" "typedef struct CoppClarabelSettings\s*\{.*?\}\s*CoppClarabelSettings;"
    CoppClarabelOptions = Get-CoppBlock "CoppClarabelOptions" "typedef struct CoppClarabelOptions\s*\{.*?\}\s*CoppClarabelOptions;"
    CoppClarabelLinearSolverInfo = Get-CoppBlock "CoppClarabelLinearSolverInfo" "typedef struct CoppClarabelLinearSolverInfo\s*\{.*?\}\s*CoppClarabelLinearSolverInfo;"
    Copp2SocpResult = Get-CoppBlock "Copp2SocpResult" "typedef struct Copp2SocpResult\s*\{.*?\}\s*Copp2SocpResult;"
    Copp3SocpResult = Get-CoppBlock "Copp3SocpResult" "typedef struct Copp3SocpResult\s*\{.*?\}\s*Copp3SocpResult;"
    CoppReachSet2Result = Get-CoppBlock "CoppReachSet2Result" "typedef struct CoppReachSet2Result\s*\{.*?\}\s*CoppReachSet2Result;"
    CoppObjective = Get-CoppBlock "CoppObjective" "typedef struct CoppObjective\s*\{.*?\}\s*CoppObjective;"
    Copp2Problem = Get-CoppBlock "Copp2Problem" "typedef struct Copp2Problem\s*\{.*?\}\s*Copp2Problem;"
    CoppProfile3rd = Get-CoppBlock "CoppProfile3rd" "typedef struct CoppProfile3rd\s*\{.*?\}\s*CoppProfile3rd;"
    Topp3Problem = Get-CoppBlock "Topp3Problem" "typedef struct Topp3Problem\s*\{.*?\}\s*Topp3Problem;"
    Copp3Problem = Get-CoppBlock "Copp3Problem" "typedef struct Copp3Problem\s*\{.*?\}\s*Copp3Problem;"
    CoppScpOptions = Get-CoppBlock "CoppScpOptions" "typedef struct CoppScpOptions\s*\{.*?\}\s*CoppScpOptions;"
    CoppScpStopReason = Get-CoppEnumBlock "CoppScpStopReason" "COPP_SCP_STOP_REASON"
    CoppScpResult = Get-CoppBlock "CoppScpResult" "typedef struct CoppScpResult\s*\{.*?\}\s*CoppScpResult;"
    CoppScpSolverSettings = Get-CoppBlock "CoppScpSolverSettings" "typedef struct CoppScpSolverSettings\s*\{.*?\}\s*CoppScpSolverSettings;"
    CoppScpSolver = Get-CoppBlock "CoppScpSolver" "typedef struct CoppScpSolver\s+CoppScpSolver;"
    Topp2RaOptions = Get-CoppBlock "Topp2RaOptions" "typedef struct Topp2RaOptions\s*\{.*?\}\s*Topp2RaOptions;"
    Topp2Problem = Get-CoppBlock "Topp2Problem" "typedef struct Topp2Problem\s*\{.*?\}\s*Topp2Problem;"
}

function Get-CoppFunction {
    param([Parameter(Mandatory = $true)][string]$Name)
    # cbindgen emits top-level prototypes at column one, including pointer returns.
    # Keep the return type with the declaration, even when cbindgen wraps the name.
    $symbol = [regex]::Escape($Name)
    return Get-CoppBlock $Name "^[A-Za-z_][\w \t*]*(?:\r?\n[ \t]*)?\b$symbol\s*\([^;{}]*\);"
}

$jet3Helpers = @"
#ifdef __cplusplus
}
#endif

/**
 * Construct a constant automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_constant(double x)
{
    struct CoppJet3 out = {x, 0.0, 0.0, 0.0};
    return out;
}

/**
 * Add two automatic-differentiation scalars.
 */
static inline struct CoppJet3 copp_add(struct CoppJet3 a, struct CoppJet3 b)
{
    struct CoppJet3 out = {a.v + b.v, a.d1 + b.d1, a.d2 + b.d2, a.d3 + b.d3};
    return out;
}

/**
 * Add a floating-point constant to an automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_add_f64(struct CoppJet3 a, double b)
{
    struct CoppJet3 out = {a.v + b, a.d1, a.d2, a.d3};
    return out;
}

/**
 * Subtract two automatic-differentiation scalars.
 */
static inline struct CoppJet3 copp_sub(struct CoppJet3 a, struct CoppJet3 b)
{
    struct CoppJet3 out = {a.v - b.v, a.d1 - b.d1, a.d2 - b.d2, a.d3 - b.d3};
    return out;
}

/**
 * Subtract a floating-point constant from an automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_sub_f64(struct CoppJet3 a, double b)
{
    struct CoppJet3 out = {a.v - b, a.d1, a.d2, a.d3};
    return out;
}

/**
 * Subtract an automatic-differentiation scalar from a floating-point constant.
 */
static inline struct CoppJet3 copp_f64_sub(double a, struct CoppJet3 b)
{
    struct CoppJet3 out = {a - b.v, -b.d1, -b.d2, -b.d3};
    return out;
}

/**
 * Negate an automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_neg(struct CoppJet3 x)
{
    struct CoppJet3 out = {-x.v, -x.d1, -x.d2, -x.d3};
    return out;
}

/**
 * Multiply two automatic-differentiation scalars.
 */
static inline struct CoppJet3 copp_mul(struct CoppJet3 a, struct CoppJet3 b)
{
    struct CoppJet3 out = {
        a.v * b.v,
        a.d1 * b.v + a.v * b.d1,
        a.d2 * b.v + 2.0 * a.d1 * b.d1 + a.v * b.d2,
        a.d3 * b.v + 3.0 * (a.d2 * b.d1 + a.d1 * b.d2) + a.v * b.d3};
    return out;
}

/**
 * Multiply an automatic-differentiation scalar by a floating-point constant.
 */
static inline struct CoppJet3 copp_mul_f64(struct CoppJet3 a, double b)
{
    struct CoppJet3 out = {a.v * b, a.d1 * b, a.d2 * b, a.d3 * b};
    return out;
}

/**
 * Divide a floating-point constant by an automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_f64_div(double a, struct CoppJet3 b)
{
    const double inv = 1.0 / b.v;
    const double inv2 = inv * inv;
    const double inv3 = inv2 * inv;
    const double inv4 = inv3 * inv;
    const double d1sq = b.d1 * b.d1;
    struct CoppJet3 out = {
        a * inv,
        -a * inv2 * b.d1,
        a * (2.0 * inv3 * d1sq - inv2 * b.d2),
        a * (-6.0 * inv4 * d1sq * b.d1 + 6.0 * inv3 * b.d1 * b.d2 - inv2 * b.d3)};
    return out;
}

/**
 * Divide an automatic-differentiation scalar by a floating-point constant.
 */
static inline struct CoppJet3 copp_div_f64(struct CoppJet3 a, double b)
{
    return copp_mul_f64(a, 1.0 / b);
}

/**
 * Divide two automatic-differentiation scalars.
 */
static inline struct CoppJet3 copp_div(struct CoppJet3 a, struct CoppJet3 b)
{
    return copp_mul(a, copp_f64_div(1.0, b));
}

/**
 * Apply sine to an automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_sin(struct CoppJet3 x)
{
    const double sv = sin(x.v);
    const double cv = cos(x.v);
    const double d1sq = x.d1 * x.d1;
    struct CoppJet3 out = {
        sv,
        cv * x.d1,
        -sv * d1sq + cv * x.d2,
        -cv * d1sq * x.d1 - 3.0 * sv * x.d1 * x.d2 + cv * x.d3};
    return out;
}

/**
 * Apply cosine to an automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_cos(struct CoppJet3 x)
{
    const double sv = sin(x.v);
    const double cv = cos(x.v);
    const double d1sq = x.d1 * x.d1;
    struct CoppJet3 out = {
        cv,
        -sv * x.d1,
        -cv * d1sq - sv * x.d2,
        sv * d1sq * x.d1 - 3.0 * cv * x.d1 * x.d2 - sv * x.d3};
    return out;
}

/**
 * Apply exponential to an automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_exp(struct CoppJet3 x)
{
    const double ev = exp(x.v);
    const double d1sq = x.d1 * x.d1;
    struct CoppJet3 out = {
        ev,
        ev * x.d1,
        ev * (d1sq + x.d2),
        ev * (d1sq * x.d1 + 3.0 * x.d1 * x.d2 + x.d3)};
    return out;
}

/**
 * Apply natural logarithm to an automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_log(struct CoppJet3 x)
{
    const double inv = 1.0 / x.v;
    const double inv2 = inv * inv;
    const double inv3 = inv2 * inv;
    const double d1sq = x.d1 * x.d1;
    struct CoppJet3 out = {
        log(x.v),
        inv * x.d1,
        -inv2 * d1sq + inv * x.d2,
        2.0 * inv3 * d1sq * x.d1 - 3.0 * inv2 * x.d1 * x.d2 + inv * x.d3};
    return out;
}

/**
 * Apply square root to an automatic-differentiation scalar.
 */
static inline struct CoppJet3 copp_sqrt(struct CoppJet3 x)
{
    const double sqrtv = sqrt(x.v);
    const double inv_sqrt = 1.0 / sqrtv;
    const double inv_v_sqrt = inv_sqrt / x.v;
    const double inv_v2_sqrt = inv_v_sqrt / x.v;
    const double d1sq = x.d1 * x.d1;
    struct CoppJet3 out = {
        sqrtv,
        0.5 * inv_sqrt * x.d1,
        -0.25 * inv_v_sqrt * d1sq + 0.5 * inv_sqrt * x.d2,
        0.375 * inv_v2_sqrt * d1sq * x.d1 - 0.75 * inv_v_sqrt * x.d1 * x.d2 + 0.5 * inv_sqrt * x.d3};
    return out;
}

/**
 * Raise an automatic-differentiation scalar to an integer power.
 */
static inline struct CoppJet3 copp_powi(struct CoppJet3 x, int n)
{
    if (n == 0) {
        return copp_constant(1.0);
    }

    const double nf = (double)n;
    const double coeff2 = nf * (nf - 1.0);
    const double coeff3 = coeff2 * (nf - 2.0);
    const double dv = nf * pow(x.v, nf - 1.0);
    const double ddv = coeff2 == 0.0 ? 0.0 : coeff2 * pow(x.v, nf - 2.0);
    const double dddv = coeff3 == 0.0 ? 0.0 : coeff3 * pow(x.v, nf - 3.0);
    const double d1sq = x.d1 * x.d1;
    struct CoppJet3 out = {
        pow(x.v, (double)n),
        dv * x.d1,
        ddv * d1sq + dv * x.d2,
        dddv * d1sq * x.d1 + 3.0 * ddv * x.d1 * x.d2 + dv * x.d3};
    return out;
}

#ifdef __cplusplus
extern "C" {
#endif
"@

# Inline helpers are C functions, so they stay outside the linkage block.
$inlineHelpersBegin = @'
#ifdef __cplusplus
}
#endif
'@

$inlineHelpersEnd = @'
#ifdef __cplusplus
extern "C" {
#endif
'@

$boundHelpers = @'
/**
 * Build a bound of kind `COPP_BOUND_KIND_NONE` with every field cleared.
 */
static inline struct CoppBound copp_bound_none(void)
{
    struct CoppBound bound;
    bound.kind = COPP_BOUND_KIND_NONE;
    bound.value = 0.0;
    bound.values.data = NULL;
    bound.values.len = 0;
    bound.breaks.data = NULL;
    bound.breaks.len = 0;
    bound.function = NULL;
    bound.user_data = NULL;
    bound.matrix.data = NULL;
    bound.matrix.rows = 0;
    bound.matrix.cols = 0;
    bound.matrix.layout = COPP_MATRIX_LAYOUT_COLUMN_MAJOR;
    bound.matrix.leading_dim = 0;
    return bound;
}

/**
 * Build a bound with `value` for every component at every station.
 */
static inline struct CoppBound copp_bound_constant(double value)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_CONSTANT;
    bound.value = value;
    return bound;
}

/**
 * Build a bound with `values[i]` for component `i` at every station.
 *
 * `values` holds `len` entries, one per component. COPP copies them when the
 * limit is added.
 */
static inline struct CoppBound copp_bound_per_component(const double *values, size_t len)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_PER_COMPONENT;
    bound.values.data = values;
    bound.values.len = len;
    return bound;
}

/**
 * Build a bound with entry `(i, j)` of `values` for component `i` at station
 * `j` of a path instance.
 *
 * `values` has one row per component and one column per station; see
 * `CoppBound`. COPP copies the matrix when the limit is added.
 */
static inline struct CoppBound copp_bound_per_station(struct CoppMatrixViewF64 values)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_PER_STATION;
    bound.matrix = values;
    return bound;
}

/**
 * Build a piecewise-constant bound of the path parameter.
 *
 * `breaks` holds `num_breaks` strictly increasing values and `values` holds
 * `num_values = num_breaks - 1` values; see `CoppBound`. COPP copies both
 * arrays when the limit is added.
 */
static inline struct CoppBound copp_bound_piecewise(
    const double *breaks,
    size_t num_breaks,
    const double *values,
    size_t num_values)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_PIECEWISE;
    bound.breaks.data = breaks;
    bound.breaks.len = num_breaks;
    bound.values.data = values;
    bound.values.len = num_values;
    return bound;
}

/**
 * Build a bound whose values `function` writes at each station.
 *
 * `function` and `user_data` must remain valid as long as `CoppBound`
 * requires.
 */
static inline struct CoppBound copp_bound_function(CoppBoundFn function, void *user_data)
{
    struct CoppBound bound = copp_bound_none();
    bound.kind = COPP_BOUND_KIND_FUNCTION;
    bound.function = function;
    bound.user_data = user_data;
    return bound;
}

/**
 * Build the two-sided bound `min <= c <= max`.
 */
static inline struct CoppSignedBound copp_signed_bound(struct CoppBound max, struct CoppBound min)
{
    struct CoppSignedBound bound;
    bound.max = max;
    bound.min = min;
    return bound;
}

/**
 * Build the symmetric bound `-limit <= c <= limit` for every component, with
 * `limit > 0`.
 */
static inline struct CoppSignedBound copp_signed_bound_symmetric(double limit)
{
    return copp_signed_bound(copp_bound_constant(limit), copp_bound_constant(-limit));
}
'@


$cargoToml = [System.IO.File]::ReadAllText((Join-Path $repoRoot "Cargo.toml"), [System.Text.Encoding]::UTF8)
$packageSection = [regex]::Match($cargoToml, '(?ms)^\[package\][ \t]*\r?$(.*?)(?=^\[|\z)')
if (-not $packageSection.Success) {
    throw "Could not find [package] in Cargo.toml"
}
$packageVersion = [regex]::Match($packageSection.Groups[1].Value, '(?m)^[ \t]*version[ \t]*=[ \t]*"([^"]+)"')
if (-not $packageVersion.Success) {
    throw "Could not find [package].version in Cargo.toml"
}
$coppVersion = $packageVersion.Groups[1].Value
$coppVersionParts = [regex]::Match($coppVersion, '^(\d+)\.(\d+)\.(\d+)')
if (-not $coppVersionParts.Success) {
    throw "Cargo.toml [package].version '$coppVersion' does not start with MAJOR.MINOR.PATCH"
}
$versionMacros = @"
/**
 * Major version of the COPP headers.
 *
 * The ``COPP_VERSION_*`` macros are generated from the COPP package version
 * together with these headers. Compare ``COPP_VERSION_STRING`` with
 * ``copp_version()`` to detect a header/library version mismatch at run time.
 */
#define COPP_VERSION_MAJOR $($coppVersionParts.Groups[1].Value)

/**
 * Minor version of the COPP headers.
 */
#define COPP_VERSION_MINOR $($coppVersionParts.Groups[2].Value)

/**
 * Patch version of the COPP headers.
 */
#define COPP_VERSION_PATCH $($coppVersionParts.Groups[3].Value)

/**
 * Full version string of the COPP headers.
 *
 * A library that matches these headers returns the same string from
 * `copp_version()`.
 */
#define COPP_VERSION_STRING "$coppVersion"
"@

Write-CoppUmbrellaHeader

Write-CoppHeader "core.h" "COPP_CORE_H" @(
    "<stddef.h>",
    "<stdbool.h>",
    "<stdint.h>"
) (Join-CoppBlocks @(
    $blocks.CoppStatus,
    (Get-CoppFunction "copp_status_message"),
    (Get-CoppFunction "copp_last_error_code"),
    (Get-CoppFunction "copp_last_error_message"),
    (Get-CoppFunction "copp_last_error_message_len"),
    (Get-CoppFunction "copp_last_error_message_copy"),
    (Get-CoppFunction "copp_clear_last_error"),
    (Get-CoppFunction "copp_set_last_error_message"),
    (Get-CoppFunction "copp_set_last_error_message_n"),
    (Get-CoppFunction "copp_version"),
    $versionMacros,
    $blocks.CoppVerbosity,
    $blocks.CoppClarabelDirectSolveMethod,
    $blocks.CoppClarabelSolverStatus,
    $blocks.CoppClarabelLinearSolverInfo,
    $blocks.CoppClarabelSettings,
    $blocks.CoppClarabelOptions,
    (Get-CoppFunction "copp_clarabel_default_options"),
    $blocks.CoppMatrixLayout,
    $blocks.CoppMatrixViewF64,
    @"
/**
 * Build a contiguous column-major matrix view.
 *
 * This is the recommended zero-copy input layout for COPP C APIs.
 */
#ifdef __cplusplus
#define COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(data_, rows_, cols_) \
    CoppMatrixViewF64{(data_), (rows_), (cols_), COPP_MATRIX_LAYOUT_COLUMN_MAJOR, (rows_)}
#else
#define COPP_MATRIX_VIEW_F64_COLUMN_MAJOR(data_, rows_, cols_) \
    ((struct CoppMatrixViewF64){(data_), (rows_), (cols_), COPP_MATRIX_LAYOUT_COLUMN_MAJOR, (rows_)})
#endif

/**
 * Build a contiguous row-major matrix view.
 *
 * COPP accepts this layout, but it converts the input to column-major temporary
 * storage before use.
 */
#ifdef __cplusplus
#define COPP_MATRIX_VIEW_F64_ROW_MAJOR(data_, rows_, cols_) \
    CoppMatrixViewF64{(data_), (rows_), (cols_), COPP_MATRIX_LAYOUT_ROW_MAJOR, (cols_)}
#else
#define COPP_MATRIX_VIEW_F64_ROW_MAJOR(data_, rows_, cols_) \
    ((struct CoppMatrixViewF64){(data_), (rows_), (cols_), COPP_MATRIX_LAYOUT_ROW_MAJOR, (cols_)})
#endif
"@,
    $blocks.CoppSliceF64,
    $blocks.CoppSliceMutF64,
    $blocks.CoppSliceUsize,
    $blocks.CoppVecF64,
    $blocks.CoppVecUsize,
    $blocks.CoppMatrixF64,
    (Get-CoppFunction "copp_vec_f64_free"),
    (Get-CoppFunction "copp_vec_usize_free"),
    (Get-CoppFunction "copp_matrix_f64_free"),
    @"
/**
 * Forward declaration for third-order profiles returned by TOPP3/COPP3 solvers.
 *
 * Include `copp/formulation.h` for the full definition and
 * `copp_profile_3rd_free`.
 */
struct CoppProfile3rd;
"@,
    (Get-CoppFunction "copp_clarabel_solution_to_profile_2nd"),
    (Get-CoppFunction "copp_clarabel_solution_to_profile_3rd")
)) -Group "copp_core" -Brief "Core status, memory, matrix, and shared solver option types."

Write-CoppHeader "path.h" "COPP_PATH_H" @(
    "<stddef.h>",
    "<math.h>",
    '"copp/core.h"'
) (Join-CoppBlocks @(
    $blocks.CoppPath,
    $blocks.CoppJet3,
    $blocks.CoppPathOutOfRangeMode,
    $blocks.CoppPathParametrization,
    $blocks.CoppPathOptions,
    $blocks.CoppPathParametricFn,
    $blocks.CoppPathEvaluate2ndFn,
    $blocks.CoppPathEvaluate3rdFn,
    $jet3Helpers,
    (Get-CoppFunction "copp_path_default_options"),
    (Get-CoppFunction "copp_path_from_line_segment"),
    (Get-CoppFunction "copp_path_from_polyline_legs"),
    (Get-CoppFunction "copp_path_from_waypoints_interpolating"),
    (Get-CoppFunction "copp_path_from_waypoints"),
    $blocks.CoppSmoothingOptions,
    $blocks.CoppSmoothingReport,
    (Get-CoppFunction "copp_smoothing_default_options"),
    (Get-CoppFunction "copp_path_from_waypoints_fitting"),
    (Get-CoppFunction "copp_path_smoothing_report"),
    (Get-CoppFunction "copp_smoothing_report_free"),
    (Get-CoppFunction "copp_path_from_parametric"),
    (Get-CoppFunction "copp_path_from_evaluator_2nd"),
    (Get-CoppFunction "copp_path_from_evaluator_3rd"),
    (Get-CoppFunction "copp_path_dim"),
    (Get-CoppFunction "copp_path_s_range"),
    (Get-CoppFunction "copp_path_evaluate_q"),
    (Get-CoppFunction "copp_path_evaluate_up_to_2nd"),
    (Get-CoppFunction "copp_path_evaluate_up_to_3rd"),
    (Get-CoppFunction "copp_path_free")
)) -Group "copp_path" -Brief "Path construction, metadata, evaluation, and callback path APIs."

Write-CoppHeader "robot.h" "COPP_ROBOT_H" @(
    "<stddef.h>",
    "<stdint.h>",
    '"copp/core.h"',
    '"copp/path.h"'
) (Join-CoppBlocks @(
    $blocks.CoppRobot,
    $blocks.CoppLimitSet,
    $blocks.CoppPathInstance,
    $blocks.CoppConstraints,
    $blocks.CoppTorqueCoefficients,
    $blocks.CoppSpace,
    $blocks.CoppInverseDynamicsFn,
    $blocks.CoppBoundKind,
    $blocks.CoppBoundFn,
    $blocks.CoppBound,
    $blocks.CoppSignedBound,
    $blocks.CoppKinematicLimits,
    $blocks.CoppTorqueLimits,
    $inlineHelpersBegin,
    $boundHelpers,
    $inlineHelpersEnd,
    (Get-CoppFunction "copp_robot_create"),
    (Get-CoppFunction "copp_point_mass_dynamics"),
    (Get-CoppFunction "copp_robot_dim"),
    (Get-CoppFunction "copp_robot_config"),
    (Get-CoppFunction "copp_robot_track_path"),
    (Get-CoppFunction "copp_robot_track_derivatives"),
    (Get-CoppFunction "copp_robot_free"),
    (Get-CoppFunction "copp_limit_set_create"),
    (Get-CoppFunction "copp_limit_set_add_kinematic"),
    (Get-CoppFunction "copp_limit_set_add_dynamic"),
    (Get-CoppFunction "copp_limit_set_is_empty"),
    (Get-CoppFunction "copp_limit_set_clone"),
    (Get-CoppFunction "copp_limit_set_free"),
    (Get-CoppFunction "copp_path_instance_set_idx_s_start"),
    (Get-CoppFunction "copp_path_instance_set_path_regularity_tol"),
    (Get-CoppFunction "copp_path_instance_path_regularity_tol"),
    (Get-CoppFunction "copp_path_instance_dim"),
    (Get-CoppFunction "copp_path_instance_source"),
    (Get-CoppFunction "copp_path_instance_len"),
    (Get-CoppFunction "copp_path_instance_idx_s_start"),
    (Get-CoppFunction "copp_path_instance_s"),
    (Get-CoppFunction "copp_path_instance_eval"),
    (Get-CoppFunction "copp_path_instance_check_path_regularity"),
    (Get-CoppFunction "copp_path_instance_torque_coefficients"),
    (Get-CoppFunction "copp_path_instance_generate_constraints"),
    (Get-CoppFunction "copp_path_instance_free"),
    (Get-CoppFunction "copp_constraints_create"),
    (Get-CoppFunction "copp_constraints_append_s"),
    (Get-CoppFunction "copp_constraints_add_raw_1st"),
    (Get-CoppFunction "copp_constraints_add_raw_2nd"),
    (Get-CoppFunction "copp_constraints_add_raw_3rd"),
    (Get-CoppFunction "copp_constraints_add_limits"),
    (Get-CoppFunction "copp_constraints_clear"),
    (Get-CoppFunction "copp_constraints_pop_front_n"),
    (Get-CoppFunction "copp_constraints_pop_back_n"),
    (Get-CoppFunction "copp_constraints_pop_front_until"),
    (Get-CoppFunction "copp_constraints_pop_back_until"),
    (Get-CoppFunction "copp_constraints_len"),
    (Get-CoppFunction "copp_constraints_is_empty"),
    (Get-CoppFunction "copp_constraints_idx_s_start"),
    (Get-CoppFunction "copp_constraints_idx_s_end"),
    (Get-CoppFunction "copp_constraints_constraint_rows"),
    (Get-CoppFunction "copp_constraints_get_s"),
    (Get-CoppFunction "copp_constraints_get_amax"),
    (Get-CoppFunction "copp_constraints_s_vec"),
    (Get-CoppFunction "copp_constraints_amax_vec"),
    (Get-CoppFunction "copp_constraints_acc_constraints_at"),
    (Get-CoppFunction "copp_constraints_jerk_constraints_at"),
    (Get-CoppFunction "copp_constraints_exceed_topp2"),
    (Get-CoppFunction "copp_constraints_exceed_topp3"),
    (Get-CoppFunction "copp_constraints_free"),
    (Get-CoppFunction "copp_torque_coefficients_create"),
    (Get-CoppFunction "copp_torque_coefficients_idx_s_start"),
    (Get-CoppFunction "copp_torque_coefficients_len"),
    (Get-CoppFunction "copp_torque_coefficients_is_empty"),
    (Get-CoppFunction "copp_torque_coefficients_dim"),
    (Get-CoppFunction "copp_torque_coefficients_matrices"),
    (Get-CoppFunction "copp_torque_coefficients_free")
)) -Group "copp_robot" -Brief "Robot models, limit sets, path instances, and constraint rows."

Write-CoppHeader "formulation.h" "COPP_FORMULATION_H" @(
    "<stddef.h>",
    "<stdint.h>",
    '"copp/core.h"',
    '"copp/robot.h"'
) (Join-CoppBlocks @(
    $blocks.CoppObjectiveKind,
    $blocks.CoppObjective,
    $blocks.Copp2Problem,
    $blocks.Topp2Problem,
    $blocks.CoppProfile3rd,
    (Get-CoppFunction "copp_profile_3rd_free"),
    $blocks.Topp3Problem,
    $blocks.Copp3Problem,
    $blocks.CoppScpOptions,
    (Get-CoppFunction "copp_scp_default_options"),
    $blocks.CoppScpStopReason,
    $blocks.CoppScpResult,
    (Get-CoppFunction "copp_scp_result_free"),
    $blocks.CoppScpSolverSettings
)) -Group "copp_formulation" -Brief "TOPP/COPP problem descriptors, objectives, SCP settings, and profile ownership."

Write-CoppHeader "interpolation.h" "COPP_INTERPOLATION_H" @(
    "<stdbool.h>",
    '"copp/core.h"'
) (Join-CoppBlocks @(
    (Get-CoppFunction "copp_a_to_b_2nd"),
    (Get-CoppFunction "copp_s_to_t_2nd"),
    (Get-CoppFunction "copp_t_to_s_uniform_2nd"),
    (Get-CoppFunction "copp_t_to_s_non_uniform_2nd"),
    (Get-CoppFunction "copp_s_to_t_3rd"),
    (Get-CoppFunction "copp_t_to_s_uniform_3rd"),
    (Get-CoppFunction "copp_t_to_s_non_uniform_3rd"),
    (Get-CoppFunction "copp_force_positive_a_3rd")
)) -Group "copp_interpolation" -Brief "Second- and third-order interpolation utilities."

Write-CoppHeader "topp2.h" "COPP_TOPP2_H" @(
    "<stddef.h>",
    '"copp/core.h"',
    '"copp/formulation.h"'
) (Join-CoppBlocks @(
    $blocks.Topp2RaOptions,
    (Get-CoppFunction "topp2_ra_default_options"),
    (Get-CoppFunction "topp2_ra"),
    $blocks.CoppReachSet2Result,
    (Get-CoppFunction "copp_reach_set2_backward"),
    (Get-CoppFunction "copp_reach_set2_bidirectional"),
    (Get-CoppFunction "copp_reach_set2_result_free")
)) -Group "copp_topp2" -Brief "TOPP2-RA and second-order reachable-set APIs."

Write-CoppHeader "copp2.h" "COPP_COPP2_H" @(
    "<stddef.h>",
    "<stdbool.h>",
    "<stdint.h>",
    '"copp/core.h"',
    '"copp/formulation.h"'
) (Join-CoppBlocks @(
    $blocks.Copp2SocpResult,
    (Get-CoppFunction "copp2_socp"),
    (Get-CoppFunction "copp2_socp_expert"),
    (Get-CoppFunction "copp2_socp_result_free")
)) -Group "copp_copp2" -Brief "COPP2-SOCP solver APIs."

Write-CoppHeader "topp3.h" "COPP_TOPP3_H" @(
    "<stddef.h>",
    '"copp/core.h"',
    '"copp/formulation.h"'
) (Join-CoppBlocks @(
    @"
/**
 * Forward declaration for expert TOPP3-SOCP diagnostics.
 *
 * Include `copp/copp3.h` when the full `Copp3SocpResult` definition or
 * `copp3_socp_result_free` is needed.
 */
typedef struct Copp3SocpResult Copp3SocpResult;
"@,
    (Get-CoppFunction "topp3_lp"),
    (Get-CoppFunction "topp3_lp_expert"),
    (Get-CoppFunction "topp3_socp"),
    (Get-CoppFunction "topp3_socp_expert")
)) -Group "copp_topp3" -Brief "TOPP3-LP and TOPP3-SOCP APIs."

Write-CoppHeader "copp3.h" "COPP_COPP3_H" @(
    "<stddef.h>",
    "<stdbool.h>",
    "<stdint.h>",
    '"copp/core.h"',
    '"copp/formulation.h"'
) (Join-CoppBlocks @(
    $blocks.Copp3SocpResult,
    (Get-CoppFunction "copp3_socp"),
    (Get-CoppFunction "copp3_socp_expert"),
    (Get-CoppFunction "copp3_socp_result_free"),
    $blocks.CoppScpSolver,
    (Get-CoppFunction "copp_scp_solver_create"),
    (Get-CoppFunction "copp_scp_solver_clone"),
    (Get-CoppFunction "copp_scp_solver_free"),
    (Get-CoppFunction "copp_scp_solver_topp3_lp"),
    (Get-CoppFunction "copp_scp_solver_topp3_socp"),
    (Get-CoppFunction "copp_scp_solver_copp3_socp"),
    (Get-CoppFunction "copp_scp_solver_a_ref"),
    (Get-CoppFunction "copp_scp_solver_result"),
    (Get-CoppFunction "copp_scp_solver_profile")
)) -Group "copp_copp3" -Brief "COPP3-SOCP and SCP solver APIs."

foreach ($path in $pendingHeaders.Keys) {
    [System.IO.File]::WriteAllText($path, $pendingHeaders[$path], $utf8NoBom)
}
Write-Host "Generated split C headers under $includeRoot"
