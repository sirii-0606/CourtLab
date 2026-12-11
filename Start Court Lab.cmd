@echo off
cd /d "%~dp0"
python -m scripts.serve_dashboard --open
if errorlevel 1 pause
