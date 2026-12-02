param(
    [switch]$Download,
    [switch]$FetchRoutes,
    [switch]$HighsOnly,
    [string]$Gams = ""
)

$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Download) {
        python scripts/download_data.py
        if ($LASTEXITCODE -ne 0) { throw "Public input retrieval failed" }
    }
    python scripts/prepare_facilities.py
    if ($LASTEXITCODE -ne 0) { throw "Facility preparation failed" }
    $routeArguments = @()
    if ($FetchRoutes) { $routeArguments += "--fetch" }
    python scripts/build_routes.py @routeArguments
    if ($LASTEXITCODE -ne 0) { throw "Route screening failed" }
    $solverArguments = @()
    if ($Gams) { $solverArguments += @("--gams", $Gams) }
    if ($HighsOnly) { $solverArguments += "--highs-only" }
    python scripts/solve_study.py @solverArguments
    if ($LASTEXITCODE -ne 0) { throw "Study solve or numerical validation failed" }
    python scripts/generate_web_assets.py
    if ($LASTEXITCODE -ne 0) { throw "Browser assets could not be generated" }
    python tests/validate_outputs.py
    if ($LASTEXITCODE -ne 0) { throw "Published result validation failed" }
}
finally {
    Pop-Location
}
