# Compile tests/support/timeout_child.rs first. This runs the real 130 s monitor.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Fixture,[Parameter(Mandatory)][string]$Suite)
$ErrorActionPreference='Stop'
if ([IO.Path]::GetFileName($Fixture) -cne 'timeout_child.exe') { throw 'Use the dedicated fixture' }
$monitor=Join-Path $PSScriptRoot 'verify.ps1'
$evidence=$null
$blocked=$false
try {
    & $monitor -Suite $Suite -Exe $Fixture | ForEach-Object {
        if ($_ -match '^Evidence (.+)$') { $evidence=$Matches[1]; Write-Output $_ }
    }
} catch {
    if ($_.Exception.Message -notlike 'Verification failed, inspect *') { throw }
    $blocked=$true
}
if (-not $blocked -or -not $evidence) { throw 'Did not block timeout' }
$state=Get-Content -Raw -LiteralPath (Join-Path $evidence 'watch/t00-001.json') | ConvertFrom-Json
$out=Join-Path $evidence 't00-001'
$held=[int][IO.File]::ReadAllText((Join-Path $out 'held.pid'))
if ($held -ne $state.pid -or $state.outcome -cne 'TIMEOUT' -or $state.deadline_ms -ne 130000 -or
    $state.elapsed_ms -lt 130000 -or -not $state.kill_requested -or -not $state.timed_out -or
    -not $state.exit_confirmed -or -not $state.streams_closed -or $null -eq $state.exit -or
    $state.exit -eq 0 -or $state.exit -eq 7 -or $state.binary -cne (Get-FileHash $Fixture).Hash) {
    throw 'Unconfirmed fixture timeout'
}
if ((Test-Path -LiteralPath (Join-Path $evidence 'watch/t00-002.json')) -or
    (Test-Path -LiteralPath (Join-Path $evidence 't00-002')) -or
    (Get-ChildItem -Recurse -LiteralPath $out -Filter '*.complete.json')) { throw 'Unexpected retry or seal' }
$probe=[IO.File]::Open((Join-Path $out '.writer'),'Open','ReadWrite','None')
$probe.Dispose()
Write-Output "PASS timeout pid=$held elapsed=$($state.elapsed_ms) exit=$($state.exit) marker=released"
