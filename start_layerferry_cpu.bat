@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run setup_layerferry.bat first.
  pause
  exit /b 1
)
if not exist "native\cpu\build\layerferry_cpu.dll" (
  echo Build the optional CPU backend first:
  echo powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_cpu_backend.ps1 -InstallCompiler
  pause
  exit /b 1
)
echo LayerFerry CPU profile: open http://127.0.0.1:8082 after Model ready.
echo Press Ctrl+C to stop and release CPU/GPU resources.
".venv\Scripts\python.exe" -m layerferry --config configs/hybrid-native.yaml serve
if errorlevel 1 pause
