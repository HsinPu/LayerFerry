@echo off
setlocal
cd /d "%~dp0"
call "%~dp0start_qwen38_flash_next.bat"
exit /b %errorlevel%
