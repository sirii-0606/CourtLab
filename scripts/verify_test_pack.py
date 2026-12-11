"""Check the archived evaluation and video checksums for this checkout."""

import argparse
import json
from pathlib import Path

from shot_prototype.artifacts import digest_file, read_manifest


ROOT = Path(__file__).resolve().parents[1]
TESTING = ROOT / "data/testing"
ARCHIVE = ROOT / "artifacts/v4.2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(require_full=False):
    manifest = TESTING / "test.jsonl"
    clips = read_manifest(manifest)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    allowed = {source["clip_id"]: source for source in read_json(TESTING / "sources.json")}
    report = read_json(ARCHIVE / "evaluation.json")
    metadata = read_json(ARCHIVE / "run.json")
    bundle = ROOT / "runs/tennis-quality-v4.2-pilot300.joblib"
    if digest_file(bundle) != metadata["bundle_sha256"] or report["summary"] != metadata["summary"]:
        raise ValueError("The bundle or evaluation differs from the recorded run.")
    original = ROOT / "data/rubric-v4/test-pilot-300-final.jsonl"
    if digest_file(original) != metadata["manifest_sha256"]:
        raise ValueError("The original manifest differs from the recorded run.")
    if report["summary"]["count"] != len(clips):
        raise ValueError("Evaluation count differs from the test manifest.")
    if allowed.keys() - {clip.clip_id for clip in clips}:
        raise ValueError("Attribution contains a clip absent from the test manifest.")

    available = 0
    for clip, row, result in zip(clips, rows, report["clips"], strict=True):
        if (clip.clip_id, clip.label, clip.group) != (result["clip_id"], result["label"], result["group"]):
            raise ValueError(f"Evaluation identity mismatch for {clip.clip_id}")
        source = allowed.get(clip.clip_id)
        if source and (row["path"], row["sha256"]) != (source["file"], source["sha256"]):
            raise ValueError(f"Attribution mismatch for {clip.clip_id}")
        if result["status"] == "ok" and not (ARCHIVE / result["plot"]).is_file():
            raise ValueError(f"Missing placement plot for {clip.clip_id}")
        if clip.path.is_file():
            if digest_file(clip.path) != row["sha256"]:
                raise ValueError(f"Video checksum mismatch for {clip.clip_id}")
            available += 1
        elif source or require_full:
            raise ValueError(f"Missing video for {clip.clip_id}")
    print(f"Verified {available}/{len(clips)} test videos, the saved bundle, and all archived result rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Require every video in the held-out manifest.")
    args = parser.parse_args()
    try:
        verify(require_full=args.full)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
