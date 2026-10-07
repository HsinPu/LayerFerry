@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m pytest tests -q
if errorlevel 1 goto failed
pushd web
call npm.cmd test -- --run
if errorlevel 1 goto web_failed
call npm.cmd run build
if errorlevel 1 goto web_failed
call npm.cmd run test:ui
if errorlevel 1 goto web_failed
popd
echo All automated checks passed.
exit /b 0
:web_failed
popd
:failed
pause
exit /b 1
