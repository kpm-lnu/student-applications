@echo off
setlocal
cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 goto missing_python

python app.py
if errorlevel 1 goto failed
exit /b 0

:missing_python
echo Python was not found.
echo Install Python 3.10 or newer with Tcl/Tk and enable Add Python to PATH.
echo Then open this folder in a terminal and run:
echo python -m pip install -r requirements.txt
echo.
pause
exit /b 1

:failed
echo.
echo The application stopped with an error. Read the message above.
echo If a package is missing, run:
echo python -m pip install -r requirements.txt
echo.
pause
exit /b 1
