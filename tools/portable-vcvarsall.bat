@echo off
rem LayerFerry portable MSVC environment, x64 only. No registry changes.
if /i not "%~1"=="x64" if /i not "%~1"=="amd64" exit /b 2
for %%I in ("%~dp0..\..\..") do set "LF_MS=%%~fI"
set "VCINSTALLDIR=%LF_MS%\VC\"
set "VCToolsInstallDir=%VCINSTALLDIR%Tools\MSVC\14.44.35207\"
set "WindowsSdkDir=%LF_MS%\SDK\"
set "WindowsSDKVersion=10.0.26100.0\"
set "VSCMD_ARG_TGT_ARCH=x64"
set "VSCMD_ARG_HOST_ARCH=x64"
set "CC=%VCToolsInstallDir%bin\Hostx64\x64\cl.exe"
if not exist "%CC%" exit /b 3
set "PATH=%VCToolsInstallDir%bin\Hostx64\x64;%WindowsSdkDir%bin\%WindowsSDKVersion%x64;%PATH%"
set "INCLUDE=%VCToolsInstallDir%include;%WindowsSdkDir%Include\%WindowsSDKVersion%ucrt;%WindowsSdkDir%Include\%WindowsSDKVersion%shared;%WindowsSdkDir%Include\%WindowsSDKVersion%um;%WindowsSdkDir%Include\%WindowsSDKVersion%winrt"
set "LIB=%VCToolsInstallDir%lib\x64;%WindowsSdkDir%Lib\%WindowsSDKVersion%ucrt\x64;%WindowsSdkDir%Lib\%WindowsSDKVersion%um\x64"
exit /b 0