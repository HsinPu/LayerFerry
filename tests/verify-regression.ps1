# Exercise the real Windows PowerShell monitor and replay only in memory.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Suite)
$ErrorActionPreference='Stop'
$scriptPath=Join-Path $PSScriptRoot 'verify.ps1'
. $scriptPath -Suite $Suite
$originalRoot=$root
$firstOut=Join-Path $originalRoot 't00-001'
$stdout=Join-Path $originalRoot 'watch/t00-001.stdout'
function Reject-Receipt([string]$Label,[scriptblock]$Change) {
    $sample=Get-Content -LiteralPath $stdout -Raw -Encoding UTF8 | ConvertFrom-Json
    & $Change $sample
    try { Confirm-Verification $firstOut $sample }
    catch { Write-Output "REJECT $Label : $($_.Exception.Message)"; return }
    throw "Accepted inconsistent receipt: $Label"
}
Reject-Receipt 'status' {param($r) $r.result.status='FAIL'}
Reject-Receipt 'outer' {param($r) $r.result.outer_exit=1}
Reject-Receipt 'cleanup' {param($r) $r.result.cleanup.pending_reads=1}
Reject-Receipt 'inventory' {param($r) $r.result.inventory.mtp=30}
Reject-Receipt 'source' {param($r) $r.result.inventory.source_sha256[0]='0'*64}
Reject-Receipt 'case' {param($r) $r.case_id='TINY-VERIFY'}
Reject-Receipt 'run' {param($r) $r.run_id='r-0-0'}
Reject-Receipt 'seal' {param($r) $r.batch_sha256='0'*64}
Confirm-Verification $firstOut $first
Write-Output 'PASS original receipt unchanged'

# Exercise a real non-zero exit. Only a disposable suite is invalid; no weights are edited.
$invalid = Join-Path $originalRoot 'invalid-suite.json'
[IO.File]::WriteAllText($invalid, '{}')
$negativeEvidence = $null
$rejected = $false
try {
    & $scriptPath -Suite $invalid | ForEach-Object {
        if ($_ -match '^Evidence (.+)$') { $negativeEvidence = $Matches[1] }
    }
} catch {
    if ($_.Exception.Message -notlike 'Verification failed, inspect *') { throw }
    $rejected = $true
}
if (-not $rejected -or -not $negativeEvidence) { throw 'Expected a rejected invalid suite' }
$record = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $negativeEvidence 'watch/t00-001.json') | ConvertFrom-Json
if ($record.exit -ne 2 -or $record.timed_out -ne $false -or
    (Test-Path -LiteralPath (Join-Path $negativeEvidence 'watch/t00-002.json')) -or
    (Test-Path -LiteralPath (Join-Path $negativeEvidence 't00-002'))) {
    throw 'Wrong exit code or second run after rejection'
}
Write-Output "PASS invalid suite exit 2; no second run: $negativeEvidence"

# Boundary and lifecycle checks use the same predicate as the monitor and re-reader.
$observed=Get-Content -Raw -LiteralPath (Join-Path $originalRoot 'watch/t00-001.json')
foreach ($ms in 129999,130000,130001) {
    $sample=$observed | ConvertFrom-Json
    $sample.elapsed_ms=$ms
    if ((Test-ConfirmedExit $sample) -ne ($ms -lt 130000)) { throw "Wrong deadline decision: $ms" }
}
foreach ($key in 'exit_confirmed','streams_closed','timed_out','kill_requested') {
    $sample=$observed | ConvertFrom-Json
    $sample.$key=-not $sample.$key
    if (Test-ConfirmedExit $sample) { throw "False success: $key" }
}
$missing=Join-Path $originalRoot 'absent.exe'
$prefix=Join-Path $originalRoot 'watch/failed-start'
$noStart=Invoke-VerificationChild $missing @('--version') $prefix $null $sourceHash
if ($noStart.outcome -cne 'START_FAILED' -or $noStart.exit_confirmed -or $null -ne $noStart.exit -or
    $noStart.kill_requested -or (Test-ConfirmedExit $noStart) -or -not (Test-Path -LiteralPath "$prefix.json")) {
    throw 'Unstarted child reported an exit'
}
Write-Output 'PASS supervision boundary, lifecycle, failed launch'
