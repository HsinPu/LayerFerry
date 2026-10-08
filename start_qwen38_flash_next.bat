@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run setup_layerferry.bat first.
  pause
  exit /b 1
)
set "LF_MODEL_DIR=models\Qwen\Qwen3.8-Flash-Next\quantized\ISTA-DASLab\Q2_0"
if not exist "%LF_MODEL_DIR%\Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf" goto missing
if not exist "%LF_MODEL_DIR%\Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf" goto missing
echo LayerFerry: experimental Flash-Next Q2_0, context 512, GPU cache 0.5 GiB.
echo Open http://127.0.0.1:8083 after Model ready. Ctrl+C releases GPU memory.
".venv\Scripts\python.exe" -m layerferry --config configs\qwen38-flash-next-gpu.yaml serve
if errorlevel 1 pause
exit /b
:missing
echo Both model shards are required. Download with:
echo .venv\Scripts\python.exe scripts\download_model.py --model qwen38-flash-next-gsq-q2
pause
exit /b 1
