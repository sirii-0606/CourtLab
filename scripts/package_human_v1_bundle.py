"""Attach the trained DINOv3 Shot Specialist to the frozen C01 human_v1 bundle and smoke-test."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from cricketlab.inference import CricketPredictor
from cricketlab.training import load_bundle, save_bundle
from cricketlab.video_analysis import analyze_video_clip

ROOT = Path(__file__).resolve().parents[1]
BASE_BUNDLE = ROOT / "runs/human_v1/val_tuning/C01_reg_base5_tcn_ord_s42.joblib"
SHOT_SPEC = ROOT / "runs/shot_specialist_v1/shot_specialist.joblib"
OUT_BUNDLE = ROOT / "runs/human_v1/bundles/pitchlab_human_v1_c01_shot_specialist.joblib"


def main() -> None:
    bundle = load_bundle(BASE_BUNDLE)
    spec = joblib.load(SHOT_SPEC)
    bundle["shot_specialist"] = spec
    bundle["model_version"] = "pitchlab-human-v1-c01-shot-specialist"
    OUT_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    save_bundle(OUT_BUNDLE, bundle, overwrite=True)
    print(f"Saved upgraded bundle to {OUT_BUNDLE}", flush=True)

    predictor = CricketPredictor(OUT_BUNDLE)
    for rel in (
        "data/analysis_testset/videos/cover/AT_COVER_04.mp4",
        "data/analysis_testset/videos/defense/AT_DEFENSE_01.mp4",
    ):
        vpath = ROOT / rel
        res = analyze_video_clip(predictor, side_video=vpath, action_id=vpath.stem)
        pred = res["prediction"]
        print(
            f"SMOKE {vpath.stem}: status={pred['status']} tech={pred['technique']} "
            f"E[y]={pred['expected_grade']} shot_call={pred['shot_call']} "
            f"top_shots={sorted(pred['shot_type'].items(), key=lambda kv: -kv[1])[:3]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
