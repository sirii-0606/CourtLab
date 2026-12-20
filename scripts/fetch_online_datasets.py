"""Fetch open-licensed online cricket batting videos and stage them for PitchLab annotation.

Supports:
  1. Wikimedia Commons (`--source wikimedia`): CC-BY-SA real match cricket batting clips,
     transcoded to browser/OpenCV-friendly H.264 MP4 with full provenance metadata.
  2. Hugging Face (`--source huggingface`, default `rokmr/cricket-shot`, Apache-2.0):
     Streams or downloads labeled cricket shot video clips into PitchLab manifests.
  3. Source catalog inspection (`--list-sources`): Probes live public availability & file lists.

Every downloaded clip is registered as a valid PitchLab `ActionRecord` in
`<output>/manifests/unlabeled.jsonl` (review_status="pending", technique/contact="unknown")
so you can open `python -m cricketlab serve --open` -> **Annotate Clips** immediately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import urllib.parse
import urllib.request

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cricketlab.ingest import ingest_action
from cricketlab.schemas import ReviewStatus
from cricketlab.storage import atomic_write, read_actions, write_actions, write_json


USER_AGENT = "PitchLab/1.0 (educational cricket batting research dataset tool)"

WIKIMEDIA_CATEGORIES = (
    "Category:Videos of cricket",
    "Category:Videos of cricket by Acabashi",
)

BATTING_KEYWORDS = (
    "bat",
    "batsman",
    "batter",
    "drive",
    "pull",
    "cut",
    "flick",
    "shot",
    "four",
    "six",
    "runs",
    "yorker",
    "wicket",
    "bowled",
    "leave",
    "sweep",
    "hit",
    "stroke",
    "crease",
    "delivery",
)

HF_SHOT_MAP = {
    "cover": "cover_drive",
    "cover_drive": "cover_drive",
    "straight": "straight_drive",
    "straight_drive": "straight_drive",
    "drive": "straight_drive",
    "cut": "cut",
    "square_cut": "cut",
    "late_cut": "cut",
    "pull": "pull",
    "hook": "pull",
    "pullshot": "pull",
    "defense": "defensive",
    "defensive": "defensive",
    "defence": "defensive",
    "flick": "flick",
    "legglance": "flick",
    "leg_glance": "flick",
    "sweep": "other",
    "lofted": "other",
}


def _http_get_json(url: str, timeout: int = 20) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    def _write(temp: Path) -> None:
        with urllib.request.urlopen(req, timeout=timeout) as resp, temp.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)

    return atomic_write(dest, _write)


def _transcode_to_mp4(source: Path, target_mp4: Path) -> Path:
    from imageio_ffmpeg import get_ffmpeg_exe

    def _encode(temp: Path) -> None:
        subprocess.run(
            [
                get_ffmpeg_exe(),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-vf",
                "scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(temp),
            ],
            check=True,
        )

    return atomic_write(target_mp4, _encode)


def _guess_shot_from_title(title: str) -> str:
    low = title.lower()
    if "cover" in low:
        return "cover_drive"
    if "straight" in low:
        return "straight_drive"
    if "pull" in low or "hook" in low:
        return "pull"
    if "cut" in low:
        return "cut"
    if "defen" in low or "block" in low:
        return "defensive"
    if "flick" in low or "glance" in low:
        return "flick"
    return "other"


def _slugify(text: str, max_len: int = 44) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return cleaned[:max_len] or "clip"


def list_public_sources() -> dict:
    """Query live metadata from Wikimedia Commons, Hugging Face, and GitHub."""
    report: dict = {}

    # 1. Wikimedia Commons
    wm_files: list[str] = []
    for cat in WIKIMEDIA_CATEGORIES:
        qs = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmtype": "file",
                "cmlimit": "50",
                "format": "json",
            }
        )
        try:
            data = _http_get_json(f"https://commons.wikimedia.org/w/api.php?{qs}")
            for item in data.get("query", {}).get("categorymembers", []):
                title = item.get("title", "")
                if title not in wm_files:
                    wm_files.append(title)
        except Exception as error:
            report[f"wikimedia_{cat}_error"] = str(error)
    report["wikimedia_commons"] = {
        "total_listed": len(wm_files),
        "sample_files": wm_files[:20],
    }

    # 2. Hugging Face candidates
    hf_results = {}
    for repo in ("rokmr/cricket-shot", "rokmr/cricketshot", "lokeshreddy700232/cricket-shot"):
        try:
            info = _http_get_json(f"https://huggingface.co/api/datasets/{repo}")
            siblings = [
                {"file": s.get("rfilename"), "size_bytes": s.get("size")}
                for s in info.get("siblings", [])[:12]
            ]
            hf_results[repo] = {"license": info.get("cardData", {}).get("license"), "files": siblings}
        except Exception as error:
            hf_results[repo] = {"error": str(error)}
    report["huggingface"] = hf_results

    # 3. GitHub CricShot10k
    try:
        gh = _http_get_json("https://api.github.com/repos/Dihan69/CricShot10k")
        report["github_cricshot10k"] = {
            "url": gh.get("html_url"),
            "description": gh.get("description"),
            "stars": gh.get("stargazers_count"),
            "license": (gh.get("license") or {}).get("spdx_id"),
        }
    except Exception as error:
        report["github_cricshot10k"] = {"error": str(error)}

    return report


def fetch_wikimedia_cricket(
    output_dir: Path,
    *,
    max_clips: int = 12,
    max_size_mb: float = 45.0,
) -> dict:
    """Download CC-licensed real cricket match batting videos from Wikimedia Commons."""
    out = output_dir.resolve()
    raw_cache = out / "downloads" / "wikimedia_raw"
    raw_dir = out / "raw"
    manifest_path = out / "manifests" / "unlabeled.jsonl"
    provenance_path = out / "sources_provenance.json"

    candidates: list[str] = []
    for cat in WIKIMEDIA_CATEGORIES:
        qs = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmtype": "file",
                "cmlimit": "50",
                "format": "json",
            }
        )
        data = _http_get_json(f"https://commons.wikimedia.org/w/api.php?{qs}")
        for item in data.get("query", {}).get("categorymembers", []):
            title = item.get("title", "")
            if title not in candidates and title.lower().endswith((".webm", ".ogv", ".mp4")):
                candidates.append(title)

    # Prioritize titles clearly describing batting actions/shots
    def _rank(title: str) -> tuple[int, str]:
        low = title.lower()
        hits = sum(1 for kw in BATTING_KEYWORDS if kw in low)
        return (-hits, low)

    candidates.sort(key=_rank)

    existing_actions = read_actions(manifest_path) if manifest_path.is_file() else []
    existing_ids = {a.action_id for a in existing_actions}
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else []

    downloaded = []
    skipped = []

    for title in candidates:
        if len(downloaded) >= max_clips:
            break
        qs = urllib.parse.urlencode(
            {
                "action": "query",
                "titles": title,
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "format": "json",
            }
        )
        info_resp = _http_get_json(f"https://commons.wikimedia.org/w/api.php?{qs}")
        pages = info_resp.get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        iinfo = (page.get("imageinfo") or [None])[0]
        if not iinfo or not iinfo.get("url"):
            skipped.append({"title": title, "reason": "No direct download URL"})
            continue

        size_mb = float(iinfo.get("size", 0)) / (1024 * 1024)
        if size_mb > max_size_mb or size_mb <= 0.05:
            skipped.append({"title": title, "reason": f"Size {size_mb:.2f} MiB outside (0.05, {max_size_mb}) MiB"})
            continue

        stem = Path(title.replace("File:", "")).stem
        slug = _slugify(stem)
        action_id = f"WM_{len(existing_actions) + 1:03d}_{slug[:24].upper()}"
        if action_id in existing_ids:
            continue

        raw_ext = Path(urllib.parse.urlparse(iinfo["url"]).path).suffix or ".webm"
        raw_file = raw_cache / f"{slug}{raw_ext}"
        player_id = f"P_WM_{len(existing_actions) + 1:03d}"
        session_id = "S_WIKIMEDIA"
        target_mp4 = raw_dir / player_id / session_id / action_id / "side.mp4"

        try:
            if not raw_file.is_file():
                _download_file(iinfo["url"], raw_file)
            if raw_ext.lower() == ".mp4":
                target_mp4.parent.mkdir(parents=True, exist_ok=True)
                target_mp4.write_bytes(raw_file.read_bytes())
            else:
                _transcode_to_mp4(raw_file, target_mp4)

            shot_hint = _guess_shot_from_title(title)
            record = ingest_action(
                action_id=action_id,
                player_id=player_id,
                session_id=session_id,
                side_video=target_mp4,
                shot_type=shot_hint,
                sync_method="single_camera_online",
                base_dir=out,
            ).model_copy(
                update={
                    "review_status": ReviewStatus.PENDING,
                    "notes": f"Source: Wikimedia Commons ({title}). Verify shot_type, contact timestamp, and technique rubric manually.",
                }
            )
            existing_actions.append(record)
            existing_ids.add(action_id)

            extmeta = iinfo.get("extmetadata") or {}
            prov_entry = {
                "action_id": action_id,
                "source": "Wikimedia Commons",
                "title": title,
                "url": iinfo["url"],
                "description_url": iinfo.get("descriptionurl"),
                "license": (extmeta.get("LicenseShortName") or {}).get("value", "CC-BY-SA"),
                "artist": re.sub(r"<[^>]+>", "", (extmeta.get("Artist") or {}).get("value", "Unknown")).strip(),
                "size_mb": round(size_mb, 2),
                "local_mp4": str(target_mp4.relative_to(out).as_posix()),
                "sha256": record.cameras["side"].sha256,
            }
            provenance.append(prov_entry)
            downloaded.append(prov_entry)
        except Exception as error:
            skipped.append({"title": title, "reason": str(error)})

    if existing_actions:
        write_actions(manifest_path, existing_actions)
    write_json(provenance_path, provenance)
    return {
        "source": "wikimedia",
        "downloaded_count": len(downloaded),
        "total_manifest_actions": len(existing_actions),
        "manifest": str(manifest_path),
        "provenance": str(provenance_path),
        "downloaded": downloaded,
        "skipped": skipped[:10],
    }


def fetch_huggingface_cricketshot(
    output_dir: Path,
    *,
    repo_id: str = "rokmr/cricket-shot",
    max_per_class: int = 5,
    stream_max_clips: int | None = None,
) -> dict:
    """Download or stream cricket shot clips from a public Hugging Face archive (e.g., rokmr/cricket-shot)."""
    out = output_dir.resolve()
    dl_dir = out / "downloads" / "hf_cricketshot"
    raw_dir = out / "raw"
    manifest_path = out / "manifests" / "unlabeled.jsonl"
    provenance_path = out / "sources_provenance.json"

    info = _http_get_json(f"https://huggingface.co/api/datasets/{repo_id}")
    tar_files = [
        s["rfilename"]
        for s in info.get("siblings", [])
        if str(s.get("rfilename", "")).endswith((".tar.gz", ".tgz", ".tar"))
    ]
    if not tar_files:
        raise ValueError(f"No .tar/.tar.gz video archives found in Hugging Face dataset {repo_id!r}")

    archive_name = tar_files[0]
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(archive_name)}"
    local_tar = dl_dir / Path(archive_name).name

    existing_actions = read_actions(manifest_path) if manifest_path.is_file() else []
    existing_ids = {a.action_id for a in existing_actions}
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else []

    per_class_counts: dict[str, int] = {}
    imported = []

    def _consume_tar(tf) -> None:
        for member in tf:
            if not member.isfile() or member.size < 4096:
                continue
            base_name = Path(member.name).name
            if base_name.startswith("._") or "__MACOSX" in Path(member.name).parts:
                continue
            low_name = base_name.lower()
            if not low_name.endswith((".mp4", ".avi", ".mov", ".webm", ".mkv")):
                continue
            parts = Path(member.name).parts
            raw_cls = parts[-2].lower().replace(" ", "_") if len(parts) >= 2 else "other"
            shot_type = HF_SHOT_MAP.get(raw_cls, _guess_shot_from_title(member.name))
            if per_class_counts.get(shot_type, 0) >= max_per_class:
                continue

            per_class_counts[shot_type] = per_class_counts.get(shot_type, 0) + 1
            idx = len(existing_actions) + 1
            action_id = f"HF_{idx:04d}_{shot_type.upper()}"
            if action_id in existing_ids:
                continue

            player_id = f"P_HF_{idx:04d}"
            session_id = f"S_HF_{idx:04d}_{raw_cls.upper()}"
            extracted = dl_dir / "extracted" / Path(member.name).name
            extracted.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            with src_fh, extracted.open("wb") as dst_fh:
                dst_fh.write(src_fh.read())

            target_mp4 = raw_dir / player_id / session_id / action_id / "side.mp4"
            if extracted.suffix.lower() == ".mp4":
                target_mp4.parent.mkdir(parents=True, exist_ok=True)
                target_mp4.write_bytes(extracted.read_bytes())
            else:
                _transcode_to_mp4(extracted, target_mp4)

            record = ingest_action(
                action_id=action_id,
                player_id=player_id,
                session_id=session_id,
                side_video=target_mp4,
                shot_type=shot_type,
                sync_method="single_camera_online",
                base_dir=out,
            ).model_copy(
                update={
                    "review_status": ReviewStatus.PENDING,
                    "notes": f"Source: HuggingFace {repo_id} ({member.name}). Verify player_id grouping, contact timestamp, and coach rubric manually.",
                }
            )
            existing_actions.append(record)
            existing_ids.add(action_id)
            entry = {
                "action_id": action_id,
                "source": f"HuggingFace:{repo_id}",
                "member": member.name,
                "source_class": raw_cls,
                "mapped_shot_type": shot_type,
                "license": info.get("cardData", {}).get("license", "apache-2.0"),
                "local_mp4": str(target_mp4.relative_to(out).as_posix()),
                "sha256": record.cameras["side"].sha256,
            }
            provenance.append(entry)
            imported.append(entry)
            if stream_max_clips is not None and len(imported) >= stream_max_clips:
                break

    if stream_max_clips is not None and not local_tar.is_file():
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as resp:
            with tarfile.open(fileobj=resp, mode="r|*") as tf:
                _consume_tar(tf)
    else:
        if not local_tar.is_file():
            _download_file(url, local_tar, timeout=600)
        with tarfile.open(local_tar, "r:*") as tf:
            _consume_tar(tf)

    if existing_actions:
        write_actions(manifest_path, existing_actions)
    write_json(provenance_path, provenance)
    return {
        "source": f"huggingface:{repo_id}",
        "imported_count": len(imported),
        "per_class": per_class_counts,
        "manifest": str(manifest_path),
        "provenance": str(provenance_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-sources", action="store_true", help="Inspect live public dataset metadata")
    parser.add_argument("--source", choices=("wikimedia", "huggingface"), default="wikimedia")
    parser.add_argument("--output", type=Path, default=Path("data/online_starter"))
    parser.add_argument("--max-clips", type=int, default=12, help="Max Wikimedia clips to fetch")
    parser.add_argument("--max-size-mb", type=float, default=45.0, help="Max file size per Wikimedia clip")
    parser.add_argument("--hf-repo", default="rokmr/cricket-shot")
    parser.add_argument("--max-per-class", type=int, default=5, help="Max clips per shot class from HF archive")
    parser.add_argument("--stream-max-clips", type=int, default=None, help="Stream at most N clips without saving full archive")
    args = parser.parse_args()

    if args.list_sources:
        print(json.dumps(list_public_sources(), indent=2))
        return

    if args.source == "wikimedia":
        res = fetch_wikimedia_cricket(args.output, max_clips=args.max_clips, max_size_mb=args.max_size_mb)
    else:
        res = fetch_huggingface_cricketshot(
            args.output,
            repo_id=args.hf_repo,
            max_per_class=args.max_per_class,
            stream_max_clips=args.stream_max_clips,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
