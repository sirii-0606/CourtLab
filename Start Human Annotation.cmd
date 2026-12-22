@echo off
cd /d "%~dp0"
echo Starting PitchLab Human Annotation Studio via WSL...
echo Open in browser: http://127.0.0.1:8779/#annotate
start "" "http://127.0.0.1:8779/#annotate"
wsl.exe bash scripts/start_human_v1_annotate_wsl.sh
if errorlevel 1 pause
