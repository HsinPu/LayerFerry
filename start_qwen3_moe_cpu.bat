@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run setup_layerferry.bat first.
  pause
  exit /b 1
)
if not exist "models\Qwen\Qwen3-30B-A3B\quantized\Qwen\Q4_K_M\Qwen3-30B-A3B-Q4_K_M.gguf" (
  echo Download the pinned model first:
  echo .venv\Scripts\python.exe scripts\download_model.py --model qwen3-30b-a3b-q4km
  pause
  exit /b 1
)
if not exist "native\cpu\build\layerferry_cpu.dll" (
  echo Build the optional CPU backend first:
  echo powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_cpu_backend.ps1 -InstallCompiler
  pause
  exit /b 1
)
echo LayerFerry: Qwen3-30B-A3B Q4_K_M, non-thinking, context 2048, expert cache 2 GiB, native CPU miss fraction 0.5, overlap off.
echo Open http://127.0.0.1:8082 after Model ready. Press Ctrl+C to release GPU memory.
".venv\Scripts\python.exe" -m layerferry --config configs\qwen3-moe-hybrid.yaml serve
if errorlevel 1 pause
