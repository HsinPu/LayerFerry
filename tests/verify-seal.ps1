function Read-VerifiedJson([string]$Path, [string]$Expected) {
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Expected) {
        throw "Digest mismatch $Path"
    }
    Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Confirm-Verification([string]$OutDir, $Receipt) {
    if ($Receipt.case_id -cne 'tiny-verify' -or $Receipt.variant_id -cne 'source' -or
        $Receipt.batch_sha256 -cnotmatch '^[0-9a-f]{64}$') { throw 'Invalid receipt type or seal' }
    if ($Receipt.suite_id -cnotmatch '^[0-9a-f]{64}$' -or
        $Receipt.batch_id -cnotmatch '^b-[a-f0-9]+-[a-f0-9]+$' -or
        $Receipt.run_id -cnotmatch '^r-[a-f0-9]+-[a-f0-9]+$') { throw 'Invalid receipt identity' }
    $variant = Join-Path $OutDir "$($Receipt.suite_id)\tiny-verify\source"
    $batch = Read-VerifiedJson (Join-Path $variant "batches\$($Receipt.batch_id)\batch.complete.json") $Receipt.batch_sha256
    if ($batch.attempt -ne 1 -or $null -eq $batch.upstream -or $batch.upstream.Count -ne 0) { throw 'Invalid batch dependencies' }
    if ($batch.status -cne 'PASS' -or $batch.runs.Count -ne 1 -or $batch.runs[0].run_id -ne $Receipt.run_id) {
        throw 'Invalid batch'
    }
    $runDir = Join-Path $variant $Receipt.run_id
    $run = Read-VerifiedJson (Join-Path $runDir 'run.complete.json') $batch.runs[0].sha256
    foreach ($field in 'suite_id','case_id','variant_id','batch_id') {
        if ($Receipt.$field -cne $batch.$field -or $Receipt.$field -cne $run.$field) { throw "Unexpected $field" }
    }
    if ($run.status -cne 'PASS' -or $run.run_id -ne $Receipt.run_id -or
        ($run.files.name -join ',') -cne 'diff.json,events.jsonl,inventory.csv,manifest.json,result.json') {
        throw 'Incomplete run'
    }
    foreach ($item in $run.files) {
        $path = Join-Path $runDir $item.name
        if ((Get-Item -LiteralPath $path).Length -ne $item.bytes -or
            (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $item.sha256) { throw "Damaged $path" }
    }
    $manifest = Get-Content -LiteralPath (Join-Path $runDir 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($field in 'suite_id','case_id','variant_id','batch_id','run_id') {
        if ($manifest.$field -cne $Receipt.$field) { throw "Manifest mismatch: $field" }
    }
    if ($manifest.scope -cne 'verify' -or $manifest.profile -cne 'tiny-qwen4-v1' -or
        $manifest.schema -ne 1 -or $manifest.attempt -ne 1) { throw 'Invalid verification manifest' }
    if ($manifest.executable_sha256 -ne (Get-FileHash -LiteralPath $exePath -Algorithm SHA256).Hash -or
        $manifest.source_suite_sha256 -ne (Get-FileHash -LiteralPath $suitePath -Algorithm SHA256).Hash) {
        throw 'Executable or suite changed'
    }
    $result = Get-Content -LiteralPath (Join-Path $runDir 'result.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    # The CLI embeds the same serialized result in stdout and the sealed file.
    if (($result | ConvertTo-Json -Compress -Depth 12) -cne
        ($Receipt.result | ConvertTo-Json -Compress -Depth 12)) { throw 'Receipt differs from sealed result' }
    if ($null -ne $result.error -or $result.inner_exit -ne 0 -or $result.outer_exit -ne 0 -or
        $result.version -cne $manifest.version -or $manifest.expected_model_id -cne $result.model_id -or
        $result.expected_model_id -cne $result.model_id) { throw 'Inconsistent result' }
    if ($result.status -cne 'PASS' -or $result.model_id -ne $Receipt.result.model_id -or
        $result.model_id -ne '74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805' -or
        $result.inventory.tensors -ne 398 -or $result.inventory.text -ne 334 -or
        $result.inventory.vision -ne 33 -or $result.inventory.mtp -ne 31 -or
        $result.inventory.bf16 -ne 395 -or $result.inventory.i64 -ne 3) { throw 'Unexpected verification result' }
    $expectedSources = @(
        'd864ee062748b00ce306055bacb6abb1f9eee2d4d2d47e44cd2493c27b621c81',
        'fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc',
        '0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f'
    )
    $csv = ($run.files | Where-Object { $_.name -ceq 'inventory.csv' }).sha256
    if ($csv -cne '8ab6dc1eb8ac6b3cc2b2fd7f95b88b3a40eb24a8c73782d9f2b4a8f8dd5dc275' -or $result.inventory.sha256 -cne $csv -or
        ($result.inventory.source_sha256 -join ',') -cne ($expectedSources -join ',')) { throw 'Inventory mismatch' }
    $diff = Get-Content -LiteralPath (Join-Path $runDir 'diff.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ('first_difference' -cnotin $diff.PSObject.Properties.Name -or $null -ne $diff.first_difference) { throw 'Unexpected difference' }
    foreach ($field in 'pending_reads','pending_cancels','source_leases','input_handles') {
        if ($result.cleanup.$field -ne 0) { throw "Cleanup $field" }
    }
}

# Hold the same marker used by Output::create. Sharing violations are incomplete, not corruption.
function Open-Reader([string]$OutDir) {
    $marker=Join-Path $OutDir '.writer'
    if ((Get-Item -Force -LiteralPath $marker).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Invalid marker' }
    return [IO.File]::Open($marker,'Open','Read','Read')
}
function Confirm-Published([string]$OutDir, $Receipt, [string]$Mark) {
    if ([IO.File]::Exists($Mark) -or [IO.File]::Exists("$Mark.tmp")) { throw 'Already revoked or pending' }
    try { Confirm-Verification $OutDir $Receipt }
    catch {
        # Do not overwrite either the published evidence or a prior decision.
        $decision=[ordered]@{schema=1;outer_exit=4;reason='post_publication_check_failed'}
        foreach ($field in 'suite_id','case_id','variant_id','batch_id','run_id','batch_sha256') {
            $decision[$field]=$Receipt.$field
        }
        $buffer=[Text.Encoding]::UTF8.GetBytes(($decision | ConvertTo-Json -Compress))
        $stream=[IO.File]::Open("$Mark.tmp",'CreateNew','Write','None')
        try { $stream.Write($buffer,0,$buffer.Length);$stream.Flush($true) } finally { $stream.Dispose() }
        [IO.File]::Move("$Mark.tmp",$Mark)
        throw
    }
    if ([IO.File]::Exists($Mark) -or [IO.File]::Exists("$Mark.tmp")) { throw 'Revoked during inspection' }
}
