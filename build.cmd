@echo off
rem Build the QBIT miner with the MSVC environment loaded, so nvcc can find cl.exe.
setlocal
set VSWHERE=C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe
if exist "%VSWHERE%" (
  for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -property installationPath`) do set VSPATH=%%i
)
if defined VSPATH (
  if exist "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
)
cd /d %~dp0
cargo build --release
endlocal
