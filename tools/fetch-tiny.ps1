# One explicit online preparation step. The Rust executable never downloads weights.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PSScriptRoot) 'models'
$dir = Join-Path $root 'Tiny-Qwen4'
$revision = '63b032856688b3841b0d968ef6ff6a2fab6c48dc'
$files = [ordered]@{
    'config.json' = 'd864ee062748b00ce306055bacb6abb1f9eee2d4d2d47e44cd2493c27b621c81'
    'generation_config.json' = 'fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc'
    'model.safetensors' = '0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f'
}
foreach ($folder in $root, $dir) {
    if (-not (Test-Path -LiteralPath $folder)) {
        New-Item -ItemType Directory -Path $folder | Out-Null
    }
    $item = Get-Item -LiteralPath $folder -Force
    if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected a regular directory: $folder"
    }
}
foreach ($name in $files.Keys) {
    $path = Join-Path $dir $name
    if (Test-Path -LiteralPath $path) {
        if (((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $files[$name]) {
            throw "Existing file differs. Preserving $path"
        }
    } else {
        $tmp = Join-Path $dir ([guid]::NewGuid().ToString('N') + '.tmp')
        try {
            curl.exe --fail --silent --show-error --location --proto '=https' --retry 2 --max-time 180 --max-filesize 11000000 --output $tmp "https://huggingface.co/tiny-random/qwen4-moe/resolve/$revision/$name"
            if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $files[$name]) {
                throw "Download or SHA-256 failed for $name"
            }
            [IO.File]::Move($tmp, $path)
        } finally {
            if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp }
        }
    }
    Write-Output "Verified $name"
}
