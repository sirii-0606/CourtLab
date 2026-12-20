"""Optional 60 Hz pipeline fixtures. Never append these to real research splits."""
from collections import Counter
from pathlib import Path

import numpy as np

from cricketlab.ingest import ingest_action, write_synthetic_action_videos
from cricketlab.schemas import ReviewStatus
from cricketlab.splits import assert_player_disjoint_splits
from cricketlab.storage import write_actions, write_json
from cricketlab.sync import check_sync_quality

ROOT = Path("data/stage2/synthetic60")
SHOTS = ("cover_drive", "cut", "defensive", "pull", "straight_drive", "flick")


def build(root=ROOT):
    rng = np.random.default_rng(194)
    parts = {}
    summary = {"scope": "Synthetic pipeline verification only. No estimates of real batting ability."}
    for split, players, repeats in (("train", 6, 2), ("validation", 3, 1), ("test", 13, 1)):
        actions = []
        for p in range(players):
            pid = f"SIM60_{split}_{p:02d}"
            stride, lift = rng.uniform(.78, 1.22), rng.uniform(-.26, .26)
            for session in range(repeats):
                sid = f"{pid}_S{session}"
                for family in range(3):
                    shot = SHOTS[(p + family) % len(SHOTS)]
                    for grade in range(3):
                        aid = f"{sid}_{int(rng.integers(10**8,10**9))}"
                        contact = str(rng.choice(("clean", "miscued", "edge")))
                        offset = round(float(rng.uniform(-8,8)), 2)
                        front, side, t = write_synthetic_action_videos(
                            root/"raw"/split/pid, action_id=aid, technique_level=grade,
                            contact_class=contact, shot_type=shot, fps=60, offset_ms=offset,
                            duration_sec=float(rng.uniform(1.4,1.8)), seed=int(rng.integers(2**30)),
                            stride_scale=stride, lift_offset=lift)
                        a = ingest_action(action_id=aid, player_id=pid, session_id=sid,
                            front_video=front, side_video=side, contact_ms=t, offset_ms=offset,
                            uncertainty_ms=0, base_dir=root, shot_type=shot)
                        a.labels.technique.overall = grade
                        a.labels.technique.coach_id = "synthetic_renderer"
                        a.labels.contact.contact_class = contact
                        a.labels.contact.timestamp_interval_ms = (t-1, t+1)
                        a.notes = summary["scope"]
                        a.split = split
                        a.review_status = ReviewStatus.PENDING
                        check_sync_quality(a)
                        if not all(abs(cam.fps - 60) < .001 for cam in a.cameras.values()):
                            raise ValueError(aid)
                        actions.append(a)
            print(pid, len(actions), flush=True)
        parts[split] = actions
        summary[split] = dict(grades=dict(Counter(str(a.labels.technique.overall) for a in actions)),
                              shots=dict(Counter(a.labels.shot_type for a in actions)))
    summary["splits"] = assert_player_disjoint_splits(parts)
    (root/"manifests").mkdir(exist_ok=True)
    for split, actions in parts.items():
        write_actions(root/"manifests"/f"{split}.jsonl", actions)
    write_json(root/"summary.json", summary)


if __name__ == "__main__":
    build()
