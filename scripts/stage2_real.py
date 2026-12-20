"""Rebuild the restricted review queue from local source archives and scorecards."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from cricketlab.ingest import ingest_action
from cricketlab.schemas import ReviewStatus
from cricketlab.splits import assert_player_disjoint_splits, detect_reencoded_duplicates
from cricketlab.storage import read_actions, write_actions, write_json

ROOT = Path("data/stage2/real")


def verify_striker(row):
    league = {"1385700": "odis", "1327507": "t20s"}.get(row["match"], "ipl")
    with ZipFile(f"runs/batter-scan/{league}.zip") as archive:
        match = json.loads(archive.read(row["match"] + ".json"))
    matches = 0
    for innings in match["innings"]:
        score = 0
        for over in innings["overs"]:
            legal = 0
            for ball in over["deliveries"]:
                position = f"{over['over']}.{legal}"
                striker = match["info"]["registry"]["people"][ball["batter"]]
                if (score, position, striker) == (int(row["runs_before"]), row["over_before"], row["player"]):
                    matches += 1
                score += ball["runs"]["total"]
                legal += not {"wides", "noballs"}.intersection(ball.get("extras", {}))
    if matches != 1:
        raise ValueError(row["id"])


def build():
    actions = []
    (ROOT / "videos").mkdir(exist_ok=True)
    with (ROOT / "screening.csv").open(newline="") as handle, ZipFile("runs/ipl23.zip") as archive:
        for row in csv.DictReader(handle):
            verify_striker(row)
            aid = "S2_" + row["id"]
            dest = ROOT / "videos" / (aid + ".mp4")
            payload = (archive.read(row["member"]) if row["source"] == "ipl"
                       else (Path("runs/stage2-source") / Path(row["member"]).name).read_bytes())
            if dest.exists() and dest.read_bytes() != payload:
                raise ValueError(f"Source has changed for {aid}")
            if not dest.exists():
                dest.write_bytes(payload)
            a = ingest_action(action_id=aid, player_id="CS_" + row["player"],
                session_id="CS_" + row["match"], side_video=dest, base_dir=ROOT,
                skill_band="professional", consent_status="restricted", uncertainty_ms=0)
            a.player.permitted_use = ["training"]
            a.split = "train"
            a.cameras["side"].camera_angle = "oblique"
            a.synchronization.verified = False
            a.review_status = ReviewStatus.PENDING
            a.labels.technique.coach_id = "unreviewed"
            a.labels.technique.confidence = 0
            a.labels.contact.evidence_source = "single_broadcast"
            a.notes = "Review only. No impact annotation. Exclude from all losses including shot type until reviewed."
            actions.append(a)
    if len({a.cameras["side"].sha256 for a in actions}) != len(actions):
        raise ValueError("Repeated video")
    manifest = ROOT / "pending.jsonl"
    write_actions(manifest, actions)
    actions = read_actions(manifest)
    train, val = [read_actions(Path(f"data/batter_cohort/{s}.jsonl")) for s in ("train","validation")]
    manual = read_actions(Path("data/cricket_clips/manual_test.jsonl"))
    report = assert_player_disjoint_splits({"train": train + actions, "validation": val, "manual": manual})
    for group, folder in [(actions, ROOT), (train + val, Path("data/batter_cohort")),
                          (manual, Path("data/cricket_clips"))]:
        for action in group:
            for asset in action.cameras.values():
                path = folder / asset.path
                if not path.is_file():
                    raise FileNotFoundError(path)
                asset.path = str(path.resolve())
    existing = train + val + manual
    hits = detect_reencoded_duplicates({"new": actions, "existing": existing})
    hits.extend(detect_reencoded_duplicates({"new": actions}, cross_partition_only=False))
    print(report, len(hits))
    write_json(Path("runs/stage2-duplicates.json"), {"split_check": report, "flags": hits})


if __name__ == "__main__":
    build()
