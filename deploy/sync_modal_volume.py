"""Sync local PitchLab pilot artifacts, bundles, and jobs to the Modal Volume."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOLUME = os.environ.get("PITCHLAB_MODAL_VOLUME") or os.environ.get("CRICKETLAB_MODAL_VOLUME") or "pitch-lab-data"


def modal_put(volume_name: str, local_path: Path, remote_path: str) -> None:
    if not local_path.exists():
        print(f"Skipping missing {local_path}", flush=True)
        return
    cmd = [sys.executable, "-m", "modal", "volume", "put", "--force", volume_name, str(local_path), remote_path]
    print(f"Uploading {local_path} -> {volume_name}:{remote_path}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--skip-jobs", action="store_true")
    args = parser.parse_args()

    if not args.skip_pilot:
        modal_put(args.volume, ROOT / "artifacts" / "cricket-pilot", "/cricket-pilot")
    if not args.skip_jobs:
        modal_put(args.volume, ROOT / "runs" / "cricket-jobs", "/jobs")
    print("PitchLab Modal volume sync complete.", flush=True)


if __name__ == "__main__":
    main()
