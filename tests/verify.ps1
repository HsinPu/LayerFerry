# Run the same T00 executable twice, each with fresh output and a separate receipt.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Suite,
    [string]$Exe = (Join-Path $PSScriptRoot '..\target\cpu\x86_64-pc-windows-msvc\release\layerferry.exe'),
    [string]$ModelsRoot
)
$ErrorActionPreference = 'Stop'
$exePath = (Resolve-Path -LiteralPath $Exe).Path
$suitePath = (Resolve-Path -LiteralPath $Suite).Path
$root = Join-Path ([IO.Path]::GetTempPath()) ('lf-' + [guid]::NewGuid().ToString('N').Substring(0,12))
$watch = Join-Path $root 'watch'
New-Item -ItemType Directory -Path $root | Out-Null
New-Item -ItemType Directory -Path $watch | Out-Null
Write-Output "Evidence $root"

. (Join-Path $PSScriptRoot 'verify-seal.ps1')
. (Join-Path $PSScriptRoot 'verify-watch.ps1')
$binaryHash=(Get-FileHash -LiteralPath $exePath).Hash
$sourceHash=(Get-FileHash -LiteralPath $suitePath).Hash
$first = $null
foreach ($name in 't00-001','t00-002') {
    $out = Join-Path $root $name
    $log = Join-Path $watch "$name.stdout"
    $arguments = @('test', 'tiny', 'verify', '--suite', ('"' + $suitePath + '"'), '--out', ('"' + $out + '"'))
    if ($ModelsRoot) {
        $modelPath = (Resolve-Path -LiteralPath $ModelsRoot).Path
        $arguments += @('--models-root', ('"' + $modelPath + '"'))
    }
    $receipt=Invoke-VerificationChild $exePath $arguments (Join-Path $watch $name) $binaryHash $sourceHash
    if (-not (Test-ConfirmedExit $receipt)) { throw "Verification failed, inspect $watch" }
    $data = Get-Content -LiteralPath $log -Raw -Encoding UTF8 | ConvertFrom-Json
    $reader=Open-Reader $out
    try { Confirm-Published $out $data (Join-Path $watch "$name.revoked.json") }
    catch { Write-Error -ErrorAction Continue $_; exit 4 }
    finally { $reader.Dispose() }
    if ($null -eq $first) { $first = $data }
    elseif ($data.suite_id -ne $first.suite_id -or $data.batch_id -eq $first.batch_id -or
            $data.run_id -eq $first.run_id -or $data.result.model_id -ne $first.result.model_id) { throw 'Independent runs differ' }
    Write-Output "PASS $name $($data.batch_id) $($data.result.model_id)"
}