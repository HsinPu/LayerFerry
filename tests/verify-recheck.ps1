# K02: only inspect a pair after supervised exit. No changes to the original batch.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Evidence,[Parameter(Mandatory)][string]$Suite,[Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'verify-seal.ps1')
. (Join-Path $PSScriptRoot 'verify-watch.ps1')
$exePath=(Resolve-Path -LiteralPath $Exe).Path
$suitePath=(Resolve-Path -LiteralPath $Suite).Path
$binary=(Get-FileHash -LiteralPath $exePath).Hash
$source=(Get-FileHash -LiteralPath $suitePath).Hash
$watch=Join-Path $Evidence 'watch'
$readers=@()
$code=3
try {
    $pairs=@()
    foreach ($name in 't00-001','t00-002') {
        $dir=Join-Path $Evidence $name
        foreach ($path in $Evidence,$watch,$dir) {
            if ((Get-Item -LiteralPath $path).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Invalid evidence path' }
        }
        $readers+=Open-Reader $dir
        $record=Get-Content -LiteralPath (Join-Path $watch "$name.json") -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not (Test-ConfirmedExit $record) -or
            $record.binary -cne $binary -or $record.suite -cne $source) { throw 'Unconfirmed exit or wrong inputs' }
        $log=Join-Path $watch "$name.stdout"
        $data=Read-VerifiedJson $log $record.stdout
        if ($data.run_id -cnotmatch ('^r-[a-f0-9]+-'+('{0:x}' -f $record.pid)+'$') -or
            $data.batch_id -cne ('b'+$data.run_id.Substring(1))) { throw 'Wrong supervised process' }
        $pairs+=@{dir=$dir;receipt=$data;mark=(Join-Path $watch "$name.revoked.json")}
    }
    $code=4
    foreach ($pair in $pairs) { Confirm-Published $pair.dir $pair.receipt $pair.mark }
    if ($pairs[0].receipt.suite_id -cne $pairs[1].receipt.suite_id -or
        $pairs[0].receipt.batch_id -ceq $pairs[1].receipt.batch_id) { throw 'Not an independent pair' }
    Write-Output 'PASS verified pair'
    $code=0
} catch { Write-Output "REJECT $code : $($_.Exception.Message)" }
finally { foreach ($reader in $readers) { $reader.Dispose() } }
exit $code
