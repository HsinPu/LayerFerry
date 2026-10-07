@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run setup_layerferry.bat first.
  pause
  exit /b 1
)
echo LayerFerry: loading OLMoE GGUF. Open http://127.0.0.1:8082 after Model ready.
echo Press Ctrl+C to stop and release GPU memory.
".venv\Scripts\python.exe" -m layerferry serve
if errorlevel 1 pause
