@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "OSCAR.pyw"
) else (
    start "" pythonw "OSCAR.pyw"
)
