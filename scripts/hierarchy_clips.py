"""Build a training-only sensitivity cohort from the local IPL archive."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from cricketlab.ingest import ingest_action
from cricketlab.schemas import ReviewStatus
from cricketlab.splits import assert_player_disjoint_splits
from cricketlab.storage import read_actions, write_actions

ROOT = Path("data/stage2/hierarchy")
DEV = Path("data/stage2/research_v2/manifests")


def verify(row, match):
    found = []
    for innings in match["innings"]:
        score = 0
        for over in innings["overs"]:
            legal = 0
            for ball in over["deliveries"]:
                if score == int(row["score"]) and over["over"] * 10 + legal == int(row["position"]):
                    found.append(match["info"]["registry"]["people"][ball["batter"]])
                score += ball["runs"]["total"]
                legal += not {"wides", "noballs"}.intersection(ball.get("extras", {}))
    if found.count(row["player"]) != 1:
        raise ValueError(row)


def main():
    train, val = [read_actions(DEV / f"{s}.jsonl") for s in ("train", "validation")]
    players = {a.player.player_id for a in train}
    hashes = {v.sha256 for a in train for v in a.cameras.values()}
    extra = []
    (ROOT / "videos").mkdir(exist_ok=True)
    with ZipFile("runs/ipl23.zip") as videos, ZipFile("runs/batter-scan/ipl.zip") as scores, (ROOT/"screens.csv").open() as f:
        for row in csv.DictReader(f):
            verify(row, json.loads(scores.read(row["match"] + ".json")))
            aid = "IPL22_" + row["clip"]
            dest = ROOT / "videos" / (aid + ".mp4")
            content = videos.read(row["member"])
            if dest.exists() and dest.read_bytes() != content:
                raise ValueError("Changed video")
            if not dest.exists():
                dest.write_bytes(content)
            lo, hi = 40 * int(row["first"]), 40 * (int(row["last"]) + 1)
            a = ingest_action(action_id=aid, player_id="CS_" + row["player"], session_id="CS_" + row["match"],
                side_video=dest, handedness="right" if row["player"] == "29e95537" else "left",
                skill_band="professional", consent_status="restricted", contact_ms=lo, base_dir=Path("."),
                shot_type="unknown", uncertainty_ms=0)
            cam = a.cameras["side"]
            cam.path = dest.as_posix()
            if (a.player.player_id not in players or cam.sha256 in hashes or cam.fps != 25
                    or hi > 40 * cam.frame_count):
                raise ValueError(aid)
            hashes.add(cam.sha256)
            cam.camera_angle = "oblique"
            a.player.permitted_use = ["training"]
            a.split = "train"
            a.review_status = ReviewStatus.PENDING
            a.synchronization.verified = False
            event = a.events["bat_ball_contact"]
            event.review_status = ReviewStatus.PENDING
            event.annotator_id = "ai_screen"
            event.uncertainty_ms = hi - lo
            a.labels.contact.evidence_source = "single_broadcast"
            a.labels.contact.timestamp_interval_ms = (lo, hi)
            a.labels.technique.coach_id = "ai_screen_pending"
            a.labels.technique.confidence = 0
            a.notes = "Single preliminary screen. No consensus grade. Research sensitivity only."
            extra.append(a)
    print(assert_player_disjoint_splits({"train": train + extra, "validation": val}))
    write_actions(ROOT/"pending.jsonl", extra)


if __name__ == "__main__":
    main()
