param(
    [switch]$Release
)

$ErrorActionPreference = "Stop"

function Invoke-Check {
    param(
        [string]$Name,
        [scriptblock]$Action
    )
    Write-Host ""
    Write-Host "=== $Name ===" -ForegroundColor Cyan

    # cargo writes warnings to stderr. Windows PowerShell turns those into
    # NativeCommandError while ErrorActionPreference is Stop, so run native
    # commands with Continue and decide success from the process exit code.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Action
        $exitCode = $LASTEXITCODE
        if ($null -eq $exitCode) {
            $exitCode = if ($?) { 0 } else { 1 }
        }
    } finally {
        $ErrorActionPreference = $previous
    }

    if ($exitCode -ne 0) {
        Write-Host ""
        Write-Host "FAILED: $Name (exit code $exitCode)" -ForegroundColor Red
        exit $exitCode
    }
    Write-Host "PASSED: $Name" -ForegroundColor Green
}

Invoke-Check "cargo fmt --all -- --check" { cargo fmt --all -- --check }
Invoke-Check "cargo check --all-targets" { cargo check --all-targets }
Invoke-Check "cargo test --all-targets" { cargo test --all-targets }
Invoke-Check "cargo clippy --all-targets" { cargo clippy --all-targets }

if ($Release) {
    Invoke-Check "cargo build --release" { cargo build --release }
}

Write-Host ""
Write-Host "All checks passed." -ForegroundColor Green
exit 0
