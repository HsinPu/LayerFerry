[CmdletBinding()]
param([string]$Python = "", [switch]$InstallCompiler)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$native = Join-Path $project 'native\cpu'
if (-not $Python) { $Python = Join-Path $project '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Project Python is missing.' }
$zig = Join-Path $native 'tools\ziglang\zig.exe'
if (-not (Test-Path -LiteralPath $zig -PathType Leaf)) {
    if (-not $InstallCompiler) { throw 'Portable compiler is missing. Re-run with -InstallCompiler to download the pinned compiler into native/cpu/tools.' }
    $lock = Get-Content -LiteralPath (Join-Path $native 'source.lock.json') -Raw | ConvertFrom-Json
    $tools = Join-Path $native 'tools'
    New-Item -ItemType Directory -Path $tools -Force | Out-Null
    $wheel = Join-Path $tools $lock.toolchain.wheel
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest -Uri $lock.toolchain.url -OutFile $wheel
    $actual = (Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $lock.toolchain.sha256) { throw 'Portable compiler wheel SHA256 mismatch.' }
    & $Python -m pip install --no-deps --target $tools $wheel
    if ($LASTEXITCODE -ne 0) { throw 'Portable compiler install failed.' }
}
& $Python (Join-Path $native 'build_native.py')
if ($LASTEXITCODE -ne 0) { throw 'Native CPU backend build failed.' }
