@echo off
rem Build native get.exe with MSVC. Run from a Developer Command Prompt,
rem or after vcvars64.bat. Output: get.exe in this folder.
setlocal
cd /d "%~dp0"
cl /EHsc /O2 get.cpp ws2_32.lib /Fe:get.exe
if errorlevel 1 (
  echo Build failed. Is this a Developer Command Prompt for VS?
  exit /b 1
)
echo Built get.exe
endlocal
