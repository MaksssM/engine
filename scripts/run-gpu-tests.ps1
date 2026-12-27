<#
.SYNOPSIS
  Runs the GPU validation tests and aggregates their [gpu-check]
  markers into a single run/passed/failed/skipped report.

.DESCRIPTION
  Rust test statics are per test binary, so cargo cannot aggregate
  GPU check counts across binaries. GPU tests in src/renderer.rs
  emit one structured marker per registered check:

    [gpu-check] status=pass id=renderer::<test> adapter="<name>"
    backend=<backend> device_type=<type> vendor=0x.. device=0x..
    reason="<reason>"

  This runner executes `cargo test --all-targets -- --nocapture`,
  parses every marker, checks the accounting invariants
  (run = passed + failed, total = run + skipped), detects duplicate
  check ids, treats a nonzero cargo exit code or a log without any
  markers as an incomplete crashed run (never an empty success),
  and exits nonzero on any failure. In strict mode (default) any
  skipped check also fails the run; pass -AllowSkips to permit
  skips on hosts without a suitable adapter.

  Use -SelfTest to exercise the parser/aggregator against synthetic
  fixtures without running cargo.
#>
[CmdletBinding()]
param(
    [string]$TestFilter = "",
    [switch]$AllowSkips,
    [switch]$SelfTest,
    [string]$LogPath = ""
)

$script:GpuCheckPattern = '^\[gpu-check\]\s+status=(pass|fail|skip)\s+id=(\S+)\s+adapter="([^"]*)"\s+backend=(\S+)\s+device_type=(\S+)\s+vendor=(\S+)\s+device=(\S+)\s+reason="([^"]*)"'

function Parse-GpuCheckLines {
    param([string[]]$Lines)
    $checks = @()
    foreach ($line in $Lines) {
        $match = [regex]::Match($line, $script:GpuCheckPattern)
        if ($match.Success) {
            $checks += [pscustomobject]@{
                Status     = $match.Groups[1].Value
                Id         = $match.Groups[2].Value
                Adapter    = $match.Groups[3].Value
                Backend    = $match.Groups[4].Value
                DeviceType = $match.Groups[5].Value
                Vendor     = $match.Groups[6].Value
                Device     = $match.Groups[7].Value
                Reason     = $match.Groups[8].Value
            }
        }
    }
    return $checks
}

function Get-GpuCheckSummary {
    param($Checks)
    $passed = @($Checks | Where-Object { $_.Status -eq "pass" }).Count
    $failed = @($Checks | Where-Object { $_.Status -eq "fail" }).Count
    $skipped = @($Checks | Where-Object { $_.Status -eq "skip" }).Count
    $duplicates = @()
    if (@($Checks).Count -gt 0) {
        $duplicates = @(
            $Checks |
                Group-Object Id |
                Where-Object { $_.Count -gt 1 } |
                ForEach-Object { [pscustomobject]@{ Id = $_.Name; Count = $_.Count } }
        )
    }
    $adapters = @()
    if (@($Checks).Count -gt 0) {
        $adapters = @($Checks | Select-Object -ExpandProperty Adapter -Unique)
    }
    return [pscustomobject]@{
        Total      = @($Checks).Count
        Run        = $passed + $failed
        Passed     = $passed
        Failed     = $failed
        Skipped    = $skipped
        Duplicates = $duplicates
        Adapters   = $adapters
    }
}

function Test-GpuCheckSummary {
    param(
        $Summary,
        [int]$CargoExitCode,
        [bool]$Strict
    )
    $errors = @()
    if ($CargoExitCode -ne 0) {
        $errors += "cargo test exited with code $CargoExitCode (crashed or incomplete run)"
    }
    if ($Summary.Total -eq 0) {
        $errors += "no [gpu-check] markers found (empty run is not success)"
    }
    foreach ($duplicate in @($Summary.Duplicates)) {
        $errors += "duplicate gpu-check id: $($duplicate.Id) x$($duplicate.Count)"
    }
    if ($Summary.Failed -gt 0) {
        $errors += "gpu checks failed: $($Summary.Failed)"
    }
    if ($Strict -and $Summary.Skipped -gt 0) {
        $errors += "gpu checks skipped: $($Summary.Skipped) (strict mode; pass -AllowSkips to permit skips)"
    }
    if ($Summary.Run -ne ($Summary.Passed + $Summary.Failed)) {
        $errors += "accounting invariant violated: run != passed + failed"
    }
    if ($Summary.Total -ne ($Summary.Run + $Summary.Skipped)) {
        $errors += "accounting invariant violated: total != run + skipped"
    }
    return $errors
}

function Invoke-GpuRunnerSelfTest {
    $failures = 0
    function Assert-Case {
        param([string]$Name, [bool]$Condition)
        if ($Condition) {
            Write-Host "[selftest] PASS $Name"
        }
        else {
            Write-Host "[selftest] FAIL $Name"
            $script:SelfTestFailures += 1
        }
    }
    $script:SelfTestFailures = 0

    $passA = '[gpu-check] status=pass id=renderer::a adapter="NVIDIA GeForce RTX 5060 Ti" backend=Vulkan device_type=DiscreteGpu vendor=0x10de device=0x2d04 reason="completed"'
    $passB = '[gpu-check] status=pass id=renderer::b adapter="NVIDIA GeForce RTX 5060 Ti" backend=Vulkan device_type=DiscreteGpu vendor=0x10de device=0x2d04 reason="completed"'
    $skipC = '[gpu-check] status=skip id=renderer::c adapter="none" backend=none device_type=none vendor=0x0 device=0x0 reason="no_adapter_or_device_not_acquired"'
    $failD = '[gpu-check] status=fail id=renderer::d adapter="NVIDIA GeForce RTX 5060 Ti" backend=Vulkan device_type=DiscreteGpu vendor=0x10de device=0x2d04 reason="panic"'

    # pass-only fixture: clean strict success
    $checks = @(Parse-GpuCheckLines @($passA, $passB))
    $summary = Get-GpuCheckSummary $checks
    $errors = @(Test-GpuCheckSummary $summary 0 $true)
    Assert-Case "pass-only strict ok" ($summary.Total -eq 2 -and $summary.Passed -eq 2 -and $errors.Count -eq 0)
    Assert-Case "adapter metadata preserved" ($summary.Adapters -contains "NVIDIA GeForce RTX 5060 Ti")

    # skip fixture: strict fails, non-strict passes
    $checks = @(Parse-GpuCheckLines @($passA, $skipC))
    $summary = Get-GpuCheckSummary $checks
    $strictErrors = @(Test-GpuCheckSummary $summary 0 $true)
    $relaxedErrors = @(Test-GpuCheckSummary $summary 0 $false)
    Assert-Case "skip counted separately, never as pass" ($summary.Skipped -eq 1 -and $summary.Passed -eq 1 -and $summary.Run -eq 1)
    Assert-Case "skip fails strict mode" ($strictErrors.Count -gt 0)
    Assert-Case "skip allowed with -AllowSkips" ($relaxedErrors.Count -eq 0)

    # panic-fail fixture: marker fail plus nonzero cargo exit
    $checks = @(Parse-GpuCheckLines @($passA, $failD))
    $summary = Get-GpuCheckSummary $checks
    $errors = @(Test-GpuCheckSummary $summary 101 $true)
    Assert-Case "panic fail marker counted" ($summary.Failed -eq 1 -and $summary.Run -eq 2)
    Assert-Case "failed check fails the run" ($errors.Count -gt 0)

    # duplicate id fixture
    $checks = @(Parse-GpuCheckLines @($passA, $passA))
    $summary = Get-GpuCheckSummary $checks
    $errors = @(Test-GpuCheckSummary $summary 0 $true)
    Assert-Case "duplicate id detected" ($summary.Duplicates.Count -eq 1 -and $errors.Count -gt 0)

    # incomplete log fixture: no markers at all is never success
    $checks = @(Parse-GpuCheckLines @("test result: ok. 5 passed; 0 failed"))
    $summary = Get-GpuCheckSummary $checks
    $errors = @(Test-GpuCheckSummary $summary 0 $true)
    Assert-Case "empty log is not success" ($summary.Total -eq 0 -and $errors.Count -gt 0)

    # crashed binary fixture: markers present but cargo exit nonzero
    $checks = @(Parse-GpuCheckLines @($passA))
    $summary = Get-GpuCheckSummary $checks
    $errors = @(Test-GpuCheckSummary $summary 101 $true)
    Assert-Case "crashed binary is not empty success" ($errors.Count -gt 0)

    # multi-binary aggregation: two binaries' logs concatenated
    $checks = @(Parse-GpuCheckLines @($passA, $passB, $passA.Replace("renderer::a", "renderer::a2"), $skipC))
    $summary = Get-GpuCheckSummary $checks
    $errors = @(Test-GpuCheckSummary $summary 0 $false)
    Assert-Case "multi-binary aggregation sums counts" ($summary.Total -eq 4 -and $summary.Passed -eq 3 -and $summary.Skipped -eq 1 -and $errors.Count -eq 0)
    Assert-Case "arithmetic invariants hold" ($summary.Run -eq ($summary.Passed + $summary.Failed) -and $summary.Total -eq ($summary.Run + $summary.Skipped))

    if ($script:SelfTestFailures -gt 0) {
        Write-Host "[selftest] FAILED: $($script:SelfTestFailures) case(s)"
        return 1
    }
    Write-Host "[selftest] ALL PASS"
    return 0
}

if ($SelfTest) {
    exit (Invoke-GpuRunnerSelfTest)
}

if ([string]::IsNullOrWhiteSpace($LogPath)) {
    $LogPath = Join-Path $env:TEMP "p573-stage-a\gpu-run.log"
}
$logDirectory = Split-Path $LogPath -Parent
if (-not [string]::IsNullOrWhiteSpace($logDirectory)) {
    New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
}

$repoRoot = Split-Path $PSScriptRoot -Parent
$cargoArgs = @("test", "--all-targets")
if (-not [string]::IsNullOrWhiteSpace($TestFilter)) {
    $cargoArgs += $TestFilter
}
$cargoArgs += @("--", "--nocapture")

Write-Host "Running: cargo $($cargoArgs -join ' ') (log: $LogPath)"
# Start-Process with file redirection captures raw bytes. Piping
# through Tee-Object would wrap long [gpu-check] marker lines at the
# host width and split them across physical log lines.
$errPath = "$LogPath.err"
$proc = Start-Process -FilePath "cargo" -ArgumentList $cargoArgs -WorkingDirectory $repoRoot -RedirectStandardOutput $LogPath -RedirectStandardError $errPath -Wait -PassThru -NoNewWindow
$cargoExit = $proc.ExitCode

$lines = @(Get-Content $LogPath)
if (Test-Path $errPath) {
    $lines += @(Get-Content $errPath)
}
Get-Content $LogPath -Tail 5 | ForEach-Object { Write-Host $_ }
if ($lines -match "test result: FAILED") {
    if ($cargoExit -eq 0) {
        $cargoExit = 101
    }
}
$checks = @(Parse-GpuCheckLines $lines)
$summary = Get-GpuCheckSummary $checks
$errors = @(Test-GpuCheckSummary $summary $cargoExit (-not $AllowSkips))

Write-Host ""
Write-Host "GPU checks: total=$($summary.Total) run=$($summary.Run) passed=$($summary.Passed) failed=$($summary.Failed) skipped=$($summary.Skipped)"
if (@($summary.Adapters).Count -gt 0) {
    Write-Host "GPU adapters: $(@($summary.Adapters) -join ', ')"
}
$adapterLines = @($lines | Select-String -Pattern '^\[gpu-tests\] adapter=' | ForEach-Object { $_.Line } | Select-Object -Unique)
foreach ($adapterLine in $adapterLines) {
    Write-Host $adapterLine
}
Write-Host "GPU log: $LogPath"

if ($errors.Count -gt 0) {
    foreach ($errorLine in $errors) {
        Write-Host "ERROR: $errorLine"
    }
    Write-Host "GPU checks: FAILED"
    exit 1
}

Write-Host "GPU checks: OK"
exit 0
