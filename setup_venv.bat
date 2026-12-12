@echo off
cd /d "%~dp0"
python -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo.
echo Setup complete. For ONNX export, also run:
echo   venv\Scripts\python -m pip install -r requirements-export.txt
pause
