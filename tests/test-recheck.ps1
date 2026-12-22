# Replay a supervised pair on copies only. No original evidence is edited.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Evidence,[Parameter(Mandatory)][string]$Suite,[Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference='Stop'
$tool=Join-Path $PSScriptRoot 'verify-recheck.ps1'
if (-not (Test-Path -LiteralPath $tool)) { throw 'No post-publication supervisor' }
# Leave room for the nested suite key and .tmp suffix under Windows PowerShell 5.1.
$parent=Join-Path ([IO.Path]::GetTempPath()) ('lf-rc-'+[guid]::NewGuid().ToString('N').Substring(0,16))
New-Item -ItemType Directory -Path $parent | Out-Null
Write-Output "Copies $parent"
function Check-Exit([string]$Location,[int]$Expected) {
    $lines=& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $tool -Evidence $Location -Suite $Suite -Exe $Exe
    if ($LASTEXITCODE -ne $Expected) { throw "Expected $Expected got $LASTEXITCODE $lines" }
}
foreach ($kind in 'busy','missing-batch','pending','wrong-suite','unconfirmed','result','events','batch') {
    $copy=Join-Path $parent $kind
    Copy-Item -Recurse -LiteralPath $Evidence -Destination $copy
    $out=Join-Path $copy 't00-002'
    $mark=Join-Path $copy 'watch/t00-002.revoked.json'
    $receipt=Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $copy 'watch/t00-002.stdout') | ConvertFrom-Json
    Check-Exit $copy 0
    if ($kind -eq 'unconfirmed') {
        $path=Join-Path $copy 'watch/t00-002.json'
        $record=Get-Content -Raw -LiteralPath $path | ConvertFrom-Json
        $record.exit_confirmed=$false
        $record | ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath $path
        Check-Exit $copy 3
        if (Test-Path -LiteralPath $mark) { throw 'Unconfirmed exit incorrectly revoked' }
        Write-Output 'PASS unconfirmed exit blocked'
        continue
    }
    if ($kind -eq 'pending') {
        [IO.File]::WriteAllText("$mark.tmp",'{')
        Check-Exit $copy 4
        if ((Test-Path -LiteralPath $mark) -or [IO.File]::ReadAllText("$mark.tmp") -cne '{') { throw 'Pending decision changed' }
        Write-Output 'PASS pending decision blocked'
        continue
    }
    if ($kind -eq 'wrong-suite') {
        $other=Join-Path $copy 'other.json'
        [IO.File]::WriteAllText($other,'{}')
        $original=$Suite
        try { $Suite=$other; Check-Exit $copy 3 } finally { $Suite=$original }
        if (Test-Path -LiteralPath $mark) { throw 'Wrong inputs revoked a valid pair' }
        Check-Exit $copy 0
        Write-Output 'PASS wrong suite blocked without revocation'
        continue
    }
    if ($kind -eq 'busy') {
        $lock=[IO.File]::Open((Join-Path $out '.writer'),'Open','Write','None')
        try { Check-Exit $copy 3 } finally { $lock.Dispose() }
        if (Test-Path -LiteralPath $mark) { throw 'Busy is not corruption' }
        Check-Exit $copy 0
        Write-Output 'PASS live writer blocked then clean retry'
        continue
    }
    $leaf=@{'missing-batch'='batch.complete.json';result='result.json';events='events.jsonl';batch='batch.complete.json'}[$kind]
    $path=(Get-ChildItem -Recurse -LiteralPath $out -Filter $leaf).FullName
    $before=[IO.File]::ReadAllBytes($path)
    if ($kind -eq 'missing-batch') {
        # No completed batch and no stdout receipt: interrupted, not a published success.
        Move-Item -LiteralPath $path -Destination "$path.tmp"
        Move-Item -LiteralPath (Join-Path $copy 'watch/t00-002.stdout') -Destination (Join-Path $copy 'watch/interrupted.tmp')
        Check-Exit $copy 3
        if (Test-Path -LiteralPath $mark) { throw 'Interrupted run incorrectly revoked' }
        Write-Output 'PASS unconfirmed batch blocked'
        continue
    }
    [IO.File]::AppendAllText($path,' ')
    $damaged=(Get-FileHash -LiteralPath $path).Hash
    Check-Exit $copy 4
    if ((Get-FileHash -LiteralPath $path).Hash -ne $damaged) { throw 'Evidence overwritten' }
    $record=Get-Content -Raw -LiteralPath $mark | ConvertFrom-Json
    foreach ($f in 'suite_id','case_id','variant_id','batch_id','run_id','batch_sha256') {
        if ($record.$f -cne $receipt.$f) { throw "Revocation mismatch $f" }
    }
    $hash=(Get-FileHash -LiteralPath $mark).Hash
    [IO.File]::WriteAllBytes($path,$before)
    Check-Exit $copy 4
    if ((Get-FileHash -LiteralPath $mark).Hash -ne $hash) { throw 'Revocation overwritten' }
    Write-Output "PASS revoked $kind even after restoration"
}
