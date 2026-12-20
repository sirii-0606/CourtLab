"""Build a separate, held-out *video analysis* test set for PitchLab.

Purpose: evaluate the upload-a-video -> "good shot / bad shot" analysis flow on clips that
were never used for training, validation, held-out evaluation, or the starter downloads.

Source: the `test/` split of the public Hugging Face archive `rokmr/cricket-shot` (Apache-2.0).
Disjointness guarantees (all enforced, otherwise the clip is skipped):
  * archive member path not present in any earlier provenance file under `data/`
  * SHA-256 of the transcoded MP4 not present in any earlier provenance file or manifest
  * SHA-256 unique inside the new test set

Output (default `data/analysis_testset/`):
  videos/<source_class>/<clip_id>.mp4
  manifest.json / manifest.csv   (clip id, path, source class, mapped shot type, sha256, member)
  README.md                      (provenance, license, intended use, honest limitations)

The archive provides the *shot type* of each clip, not a good/bad coaching label, so this set
measures robustness, auto-impact detection, shot-type agreement and verdict behaviour. It does
not claim a good-vs-bad accuracy number.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tarfile

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.fetch_online_datasets import HF_SHOT_MAP, _guess_shot_from_title, _transcode_to_mp4  # noqa: E402
from cricketlab.storage import digest_file, read_actions, write_json  # noqa: E402

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".webm", ".mkv")


def _collect_used(data_dir: Path) -> tuple[set[str], set[str]]:
    """Return (archive member paths, sha256 digests) used anywhere in earlier datasets."""
    members: set[str] = set()
    digests: set[str] = set()
    for prov in data_dir.glob("*/sources_provenance.json"):
        for entry in json.loads(prov.read_text(encoding="utf-8")):
            if entry.get("member"):
                members.add(str(entry["member"]))
            if entry.get("sha256"):
                digests.add(str(entry["sha256"]))
    for manifest in list(data_dir.glob("*/manifests/*.jsonl")) + list(data_dir.glob("*/splits/*.jsonl")):
        try:
            for action in read_actions(manifest):
                for asset in action.cameras.values():
                    digests.add(asset.sha256)
        except Exception:
            continue
    return members, digests


def build(archive: Path, output: Path, *, per_class: int, split: str, data_dir: Path) -> dict:
    used_members, used_digests = _collect_used(data_dir)
    videos_dir = output / "videos"
    work_dir = output / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    selected: list[dict] = []
    counts: dict[str, int] = {}
    seen_digests: set[str] = set()
    skipped = {"used_member": 0, "used_sha256": 0, "duplicate_in_set": 0, "transcode_error": 0}

    with tarfile.open(archive, "r:*") as tf:
        for member in tf:
            if not member.isfile() or member.size < 4096:
                continue
            parts = Path(member.name).parts
            base = Path(member.name).name
            if base.startswith("._") or "__MACOSX" in parts:
                continue
            if not base.lower().endswith(VIDEO_SUFFIXES) or split not in parts:
                continue
            raw_cls = parts[-2].lower().replace(" ", "_")
            if counts.get(raw_cls, 0) >= per_class:
                continue
            if member.name in used_members:
                skipped["used_member"] += 1
                continue

            extracted = work_dir / base
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, extracted.open("wb") as dst:
                dst.write(src.read())

            clip_idx = counts.get(raw_cls, 0) + 1
            clip_id = f"AT_{raw_cls.upper()}_{clip_idx:02d}"
            target = videos_dir / raw_cls / f"{clip_id}.mp4"
            try:
                _transcode_to_mp4(extracted, target)
            except Exception:
                skipped["transcode_error"] += 1
                extracted.unlink(missing_ok=True)
                continue
            extracted.unlink(missing_ok=True)

            digest = digest_file(target)
            if digest in used_digests:
                skipped["used_sha256"] += 1
                target.unlink(missing_ok=True)
                continue
            if digest in seen_digests:
                skipped["duplicate_in_set"] += 1
                target.unlink(missing_ok=True)
                continue

            seen_digests.add(digest)
            counts[raw_cls] = clip_idx
            selected.append(
                {
                    "clip_id": clip_id,
                    "video": target.relative_to(output).as_posix(),
                    "source_class": raw_cls,
                    "mapped_shot_type": HF_SHOT_MAP.get(raw_cls, _guess_shot_from_title(member.name)),
                    "sha256": digest,
                    "archive_member": member.name,
                    "license": "apache-2.0",
                }
            )
            if counts and len(counts) >= 10 and all(v >= per_class for v in counts.values()):
                break

    try:
        work_dir.rmdir()
    except OSError:
        pass

    manifest = {
        "name": "pitchlab-analysis-testset-v1",
        "source": "huggingface:rokmr/cricket-shot",
        "archive_split": split,
        "license": "apache-2.0",
        "clips": len(selected),
        "per_class_counts": counts,
        "disjoint_from": {
            "earlier_archive_members": len(used_members),
            "earlier_sha256_digests": len(used_digests),
        },
        "skipped": skipped,
        "items": selected,
    }
    write_json(output / "manifest.json", manifest)
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0].keys()) if selected else ["clip_id"])
        writer.writeheader()
        writer.writerows(selected)
    (output / "README.md").write_text(_readme(manifest), encoding="utf-8")
    return manifest


def _readme(manifest: dict) -> str:
    rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(manifest["per_class_counts"].items()))
    return f"""# PitchLab Video Analysis Test Set (v1)

Held-out batting clips for testing the **upload a video -> Good / Bad shot** analysis flow.

- Source: `rokmr/cricket-shot` (Apache-2.0), archive `{manifest['archive_split']}/` split
- Clips: **{manifest['clips']}** single-camera batting clips, transcoded to H.264 MP4
- Disjoint from everything used before: no archive member and no SHA-256 appears in the
  train / validation / test splits, the 84-clip benchmark pool, or the starter downloads
  ({manifest['disjoint_from']['earlier_archive_members']} members and
  {manifest['disjoint_from']['earlier_sha256_digests']} digests were excluded)

| Source class | Clips |
|---|---|
{rows}

## What this set can and cannot tell you

- It has **shot-type labels** (from the archive), not coach good/bad labels.
- Use it to check: the analysis runs end to end on unseen clips, impact is auto-detected,
  pose/bat/ball coverage, verdict distribution, OOD/abstention behaviour, latency, and shot-type agreement.
- It does **not** give a good-vs-bad accuracy number. That needs coach-graded clips; add them as a
  separate labelled set later without changing this one.

Run the analysis: `python -m scripts.run_analysis_testset` (see script docstring).
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/hf_cricketshot_full/downloads/hf_cricketshot/cricketshot.tar.gz"),
    )
    parser.add_argument("--output", type=Path, default=Path("data/analysis_testset"))
    parser.add_argument("--per-class", type=int, default=6)
    parser.add_argument("--split", default="test", help="Archive split folder to draw from")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    result = build(
        args.archive.resolve(),
        args.output.resolve(),
        per_class=args.per_class,
        split=args.split,
        data_dir=args.data_dir.resolve(),
    )
    print(json.dumps({k: v for k, v in result.items() if k != "items"}, indent=2))


if __name__ == "__main__":
    main()
