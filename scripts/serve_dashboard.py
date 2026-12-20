"""Start the PitchLab FastAPI video analysis server and dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path
import webbrowser

import uvicorn

from cricketlab.api import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open PitchLab in the default browser")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/cricket-pilot"))
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()

    app = create_app(artifacts_dir=args.artifacts_dir, bundle_path=args.bundle)
    url = f"http://{args.host}:{args.port}/"
    print(f"PitchLab dashboard at {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
