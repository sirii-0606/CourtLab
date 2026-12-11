"""Upload local videos, saved uploads, and cached evaluation runs to the Modal Volume."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOLUME = os.environ.get("COURT_LAB_MODAL_VOLUME", "court-lab-data")


def modal_put(volume_name: str, local_path: Path, remote_path: str):
    if not local_path.exists():
        print(f"Skipping missing {local_path}", flush=True)
        return
    cmd = [sys.executable, "-m", "modal", "volume", "put", "--force", volume_name, str(local_path), remote_path]
    print(f"Uploading {local_path} -> {volume_name}:{remote_path}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", default=DEFAULT_VOLUME, help="Modal Volume name (default: court-lab-data)")
    parser.add_argument("--skip-videos", action="store_true", help="Skip uploading data/testing/videos")
    parser.add_argument("--skip-uploads", action="store_true", help="Skip uploading runs/dashboard")
    parser.add_argument("--skip-eval", action="store_true", help="Skip uploading runs/my-v42-test")
    args = parser.parse_args()

    if not args.skip_videos:
        modal_put(args.volume, ROOT / "data" / "testing" / "videos", "/testing-videos")
    if not args.skip_uploads:
        modal_put(args.volume, ROOT / "runs" / "dashboard", "/jobs")
    if not args.skip_eval:
        modal_put(args.volume, ROOT / "runs" / "my-v42-test", "/my-v42-test")
    print("Modal volume sync complete.", flush=True)


if __name__ == "__main__":
    main()
