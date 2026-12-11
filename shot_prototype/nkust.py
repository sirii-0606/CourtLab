"""Materialize paired NKUST clips and create an unlabeled review manifest."""

from collections import defaultdict
import csv
from io import TextIOWrapper
import json
from pathlib import Path, PurePosixPath
import re
from shutil import copyfileobj
from zipfile import ZipFile
from zlib import crc32

from .artifacts import atomic_write


LANDING_FIELDS = ("To-Closest-Doubles-Sideline-Distance (m)", "To-Baseline-Distance (m)")
CATEGORIES = {
    ("Indoor Field", "Straight Shot"): ("indoor", "straight", "Indoor Field - Straight Shot.csv"),
    ("Indoor Field", "Cross-court Shot"): ("indoor", "crosscourt", "Indoor Field - Crosscourt Shot.csv"),
    ("Outdoor Field", "Straight Shot"): ("outdoor", "straight", "Outdoor Field - Straight Shot.csv"),
    ("Outdoor Field", "Cross-court Shot"): ("outdoor", "crosscourt", "Outdoot Field - Crosscourt Shot.csv"),
}
VIEWS = {"Side-View": "side", "Top-View": "top"}


def archive_members(archive):
    grouped = defaultdict(dict)
    for item in archive.infolist():
        parts = PurePosixPath(item.filename).parts
        if len(parts) != 5 or parts[1:3] not in CATEGORIES or parts[3] not in VIEWS:
            continue
        match = re.fullmatch(r"[A-Za-z]+(\d+)\.mp4", parts[4], re.IGNORECASE)
        if match is None:
            continue
        index, view = int(match[1]), VIEWS[parts[3]]
        views = grouped[parts[1:3]].setdefault(index, {})
        if view in views:
            raise ValueError(f"Duplicate NKUST camera view for {parts[1:3]}, stroke {index}, {view}")
        views[view] = item
    if set(grouped) != set(CATEGORIES):
        raise ValueError("The archive does not contain all four NKUST categories")
    return grouped


def landing_records(archive, name):
    candidates = [n for n in archive.namelist() if PurePosixPath(n).name == name]
    if len(candidates) != 1:
        raise ValueError(f"Expected one NKUST landing record named {name}")
    with archive.open(candidates[0]) as file, TextIOWrapper(file, encoding="utf-8-sig") as text:
        return {int(row["Index"]): tuple(float(row[field]) for field in LANDING_FIELDS)
                for row in csv.DictReader(text)}


def extract_member(archive, item, path):
    if path.is_file() and path.stat().st_size == item.file_size:
        checksum = 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum = crc32(block, checksum)
        if checksum == item.CRC:
            return

    def write(temporary):
        with archive.open(item) as source, temporary.open("wb") as target:
            copyfileobj(source, target, length=1024 * 1024)

    atomic_write(path, write)


def prepare_nkust(archive_path, output, per_category=None):
    if per_category is not None and per_category < 1:
        raise ValueError("--per-category must be positive")
    output = Path(output)
    rows = []
    with ZipFile(archive_path) as archive:
        grouped = archive_members(archive)
        for category, (court, direction, csv_name) in CATEGORIES.items():
            landings = landing_records(archive, csv_name)
            for index in sorted(grouped[category])[:per_category]:
                views = grouped[category][index]
                if set(views) != set(VIEWS.values()):
                    raise ValueError(f"Missing NKUST camera view for {court} {direction} stroke {index}")
                stroke = f"nkust-v4-{court}-{direction}-{index:03}"
                evidence = None
                if index in landings:
                    sideline, baseline = landings[index]
                    evidence = f"Landing (m): doubles sideline {sideline:g}, baseline {baseline:g}"
                for view, item in sorted(views.items()):
                    clip_id = f"{stroke}-{view}"
                    relative = Path("clips") / f"{clip_id}.mp4"
                    extract_member(archive, item, output / relative)
                    rows.append({
                        "clip_id": clip_id, "path": relative.as_posix(), "group": "nkust-v4",
                        "stroke_id": stroke, "camera": f"gopro-{view}", "stroke_type": "forehand",
                        "source_outcome": evidence, "label": None,
                    })
    manifest = output / "review.jsonl"
    atomic_write(manifest, lambda path: path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    ))
    return {"manifest": str(manifest), "clips": len(rows), "paired_strokes": len(rows) // 2}
