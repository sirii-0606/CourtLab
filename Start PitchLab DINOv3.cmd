@echo off
cd /d "%~dp0"
if not exist "artifacts\cricket-real-pilot-84\ablations\full_model.joblib" (
  echo The real DINOv3 bundle is missing. See README.md for the training workflow.
  pause
  exit /b 1
)
echo PitchLab DINOv3 will be available at http://127.0.0.1:8778/
wsl.exe bash scripts/run_real_wsl.sh serve --port 8778 --artifacts-dir artifacts/cricket-real-pilot-84 --bundle artifacts/cricket-real-pilot-84/ablations/full_model.joblib --open
if errorlevel 1 pause
