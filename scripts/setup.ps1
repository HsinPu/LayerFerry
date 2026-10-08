$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')))
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required.' }
}
$taskPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $taskPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip setup failed.' }
& $taskPython -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { throw 'CUDA Torch installation failed.' }
& $taskPython -m pip install -r requirements.lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependencies installation failed.' }
& $taskPython -m pip install -e '.[test]' --no-deps
if ($LASTEXITCODE -ne 0) { throw 'LayerFerry installation failed.' }
& $taskPython -c "import torch; assert torch.__version__ == '2.6.0+cu124' and torch.cuda.is_available(), 'CUDA 12.4 Torch or GPU unavailable'; print(torch.__version__, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'CUDA runtime validation failed.' }
& $taskPython scripts/download_model.py --model qwen38-flash-next-gsq-q2
if ($LASTEXITCODE -ne 0) { throw 'Model download/verification failed.' }
Push-Location -LiteralPath web
try {
    & npm.cmd ci
    if ($LASTEXITCODE -ne 0) { throw 'Web dependencies failed.' }
    & npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw 'Web build failed.' }
} finally { Pop-Location }
Write-Host 'Ready. Run start_layerferry.bat. CUDA driver, Python 3.12 and Node.js are required.'
