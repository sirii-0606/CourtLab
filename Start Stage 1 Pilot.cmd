@echo off
cd /d "%~dp0"
set PITCHLAB_ANNOTATION_MANIFEST=data/stage1_pilot/manifests/pilot_v1.jsonl
set PITCHLAB_JOBS_DIR=runs/stage1-pilot
python -m cricketlab serve --open
