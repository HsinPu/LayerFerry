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

function Read-VerifiedJson([string]$Path, [string]$Expected) {
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Expected) {
        throw "Digest mismatch $Path"
    }
    Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Confirm-Verification([string]$OutDir, $Receipt) {
    if ($Receipt.suite_id -cnotmatch '^[0-9a-f]{64}$' -or
        $Receipt.batch_id -cnotmatch '^b-[a-f0-9]+-[a-f0-9]+$' -or
        $Receipt.run_id -cnotmatch '^r-[a-f0-9]+-[a-f0-9]+$') { throw 'Invalid receipt identity' }
    $variant = Join-Path $OutDir "$($Receipt.suite_id)\tiny-verify\source"
    $batch = Read-VerifiedJson (Join-Path $variant "batches\$($Receipt.batch_id)\batch.complete.json") $Receipt.batch_sha256
    if ($batch.status -ne 'PASS' -or $batch.runs.Count -ne 1 -or $batch.runs[0].run_id -ne $Receipt.run_id) {
        throw 'Invalid batch'
    }
    $runDir = Join-Path $variant $Receipt.run_id
    $run = Read-VerifiedJson (Join-Path $runDir 'run.complete.json') $batch.runs[0].sha256
    foreach ($field in 'suite_id','case_id','variant_id','batch_id') {
        if ($Receipt.$field -ne $batch.$field -or $Receipt.$field -ne $run.$field) { throw "Unexpected $field" }
    }
    if ($run.status -ne 'PASS' -or $run.run_id -ne $Receipt.run_id -or
        ($run.files.name -join ',') -cne 'diff.json,events.jsonl,inventory.csv,manifest.json,result.json') {
        throw 'Incomplete run'
    }
    foreach ($item in $run.files) {
        $path = Join-Path $runDir $item.name
        if ((Get-Item -LiteralPath $path).Length -ne $item.bytes -or
            (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $item.sha256) { throw "Damaged $path" }
    }
    $manifest = Get-Content -LiteralPath (Join-Path $runDir 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($manifest.executable_sha256 -ne (Get-FileHash -LiteralPath $exePath -Algorithm SHA256).Hash -or
        $manifest.source_suite_sha256 -ne (Get-FileHash -LiteralPath $suitePath -Algorithm SHA256).Hash) {
        throw 'Executable or suite changed'
    }
    $result = Get-Content -LiteralPath (Join-Path $runDir 'result.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($result.status -ne 'PASS' -or $result.model_id -ne $Receipt.result.model_id -or
        $result.model_id -ne '74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805' -or
        $result.inventory.tensors -ne 398 -or $result.inventory.text -ne 334) { throw 'Unexpected verification result' }
    foreach ($field in 'pending_reads','pending_cancels','source_leases','input_handles') {
        if ($result.cleanup.$field -ne 0) { throw "Cleanup $field" }
    }
}

$first = $null
foreach ($name in 't00-001','t00-002') {
    $out = Join-Path $root $name
    $log = Join-Path $watch "$name.stdout"
    $err = Join-Path $watch "$name.stderr"
    $arguments = @('test', 'tiny', 'verify', '--suite', ('"' + $suitePath + '"'), '--out', ('"' + $out + '"'))
    if ($ModelsRoot) {
        $modelPath = (Resolve-Path -LiteralPath $ModelsRoot).Path
        $arguments += @('--models-root', ('"' + $modelPath + '"'))
    }
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $child = Start-Process -FilePath $exePath -ArgumentList $arguments -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
    try {
        $done = $child.WaitForExit([int][math]::Max(0,130000-$timer.ElapsedMilliseconds))
        if (-not $done -and -not $child.HasExited) {
            $child.Kill()
            if (-not $child.WaitForExit(5000)) { throw 'Could not confirm child exit' }
        }
        $child.WaitForExit()
        $timer.Stop()
        $receipt = @{pid=$child.Id; elapsed_ms=$timer.ElapsedMilliseconds; exit=$child.ExitCode; timed_out=(-not $done)}
        $receipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $watch "$name.json") -Encoding UTF8
        if (-not $done -or $child.ExitCode -ne 0) { throw "Verification failed, inspect $watch" }
    } finally { $child.Dispose() }
    $data = Get-Content -LiteralPath $log -Raw -Encoding UTF8 | ConvertFrom-Json
    Confirm-Verification $out $data
    if ($null -eq $first) { $first = $data }
    elseif ($data.suite_id -ne $first.suite_id -or $data.batch_id -eq $first.batch_id -or
            $data.run_id -eq $first.run_id -or $data.result.model_id -ne $first.result.model_id) { throw 'Independent runs differ' }
    Write-Output "PASS $name $($data.batch_id) $($data.result.model_id)"
}
