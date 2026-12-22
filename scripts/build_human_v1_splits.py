"""Build strict player- and session-disjoint splits from human-annotated `data/human_v1/queue.jsonl`.

Partitions the connected components of the (player_id, session_id) graph so that no
player, match/session, action, video, or SHA-256 ever crosses train/validation/test.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from cricketlab.schemas import ActionRecord, ReviewStatus
from cricketlab.splits import assert_player_disjoint_splits, check_dataset_readiness
from cricketlab.storage import read_actions, write_actions, write_json

ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = ROOT / "data" / "human_v1" / "queue.jsonl"
OUT_DIR = ROOT / "data" / "human_v1" / "splits"


def _connected_components(actions: list[ActionRecord]) -> list[list[ActionRecord]]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for action in actions:
        union(f"P:{action.player.player_id}", f"S:{action.session_id}")

    grouped: dict[str, list[ActionRecord]] = defaultdict(list)
    for action in actions:
        grouped[find(f"P:{action.player.player_id}")].append(action)

    # Sort deterministically by (-count, earliest sorted action_id)
    return sorted(
        grouped.values(),
        key=lambda items: (-len(items), min(a.action_id for a in items)),
    )


def _split_stats(actions: list[ActionRecord]) -> dict[str, Any]:
    return {
        "clips": len(actions),
        "players": len({a.player.player_id for a in actions}),
        "sessions": len({a.session_id for a in actions}),
        "grades": {
            "0_poor": sum(a.labels.technique.overall == 0 for a in actions),
            "1_acceptable": sum(a.labels.technique.overall == 1 for a in actions),
            "2_good": sum(a.labels.technique.overall == 2 for a in actions),
        },
        "contacts": dict(Counter(a.labels.contact.contact_class for a in actions)),
        "shots": dict(Counter(a.labels.shot_type for a in actions)),
    }


def build_splits() -> dict[str, Any]:
    all_actions = read_actions(QUEUE_PATH)
    usable: list[ActionRecord] = []
    excluded: list[dict[str, Any]] = []

    for action in all_actions:
        if action.review_status not in (ReviewStatus.APPROVED, ReviewStatus.ADJUDICATED):
            excluded.append({"action_id": action.action_id, "reason": f"review_status={action.review_status.value}"})
            continue
        contact_ms = action.earliest_contact_time_ms()
        if contact_ms is None:
            excluded.append({"action_id": action.action_id, "reason": "missing_bat_ball_contact_ms"})
            continue
        if contact_ms <= 240.0:
            excluded.append({"action_id": action.action_id, "reason": f"contact_too_early_ms={contact_ms}"})
            continue
        if action.labels.technique.overall not in (0, 1, 2):
            excluded.append({"action_id": action.action_id, "reason": "unknown_technique_grade"})
            continue
        usable.append(action)

    components = _connected_components(usable)
    # Component assignment maximizing balance across all 3 grades while keeping
    # >=19 train players, >=12 val players, and >=20 sealed test players with zero drops:
    #   C00 (96) + C02 (23) + C03 (20) -> train (139 clips, 19 players, 48 sessions)
    #   C04..C08 (12+10+8+2+1)         -> validation (33 clips, 12 players, 12 sessions)
    #   C01 (41)                       -> sealed test (41 clips, 20 players, 5 sessions)
    if len(components) != 9:
        raise RuntimeError(f"Expected 9 connected components from human_v1 usable set, found {len(components)}")

    train_raw = [*components[0], *components[2], *components[3]]
    val_raw = [*components[4], *components[5], *components[6], *components[7], *components[8]]
    test_raw = [*components[1]]

    train = [a.model_copy(update={"split": "train"}) for a in sorted(train_raw, key=lambda x: x.action_id)]
    val = [a.model_copy(update={"split": "validation"}) for a in sorted(val_raw, key=lambda x: x.action_id)]
    test = [a.model_copy(update={"split": "test"}) for a in sorted(test_raw, key=lambda x: x.action_id)]

    assert_player_disjoint_splits({"train": train, "validation": val, "test": test})
    readiness = check_dataset_readiness(train, val, test, ood_k=3, require_consistent_handedness=True)
    if not readiness["training_ready"]:
        raise RuntimeError(f"Dataset readiness failed: {readiness['blockers']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_actions(OUT_DIR / "train.jsonl", train)
    write_actions(OUT_DIR / "validation.jsonl", val)
    write_actions(OUT_DIR / "test.jsonl", test)

    summary = {
        "source_queue": QUEUE_PATH.relative_to(ROOT).as_posix(),
        "total_queue_clips": len(all_actions),
        "usable_clips": len(usable),
        "excluded_count": len(excluded),
        "excluded": excluded,
        "splits": {
            "train": _split_stats(train),
            "validation": _split_stats(val),
            "test": _split_stats(test),
        },
        "readiness": readiness,
    }
    write_json(OUT_DIR / "split_summary.json", summary)
    return summary


if __name__ == "__main__":
    result = build_splits()
    print(json.dumps({k: v for k, v in result.items() if k != "readiness"}, indent=2))
    print("training_ready:", result["readiness"]["training_ready"], "blockers:", result["readiness"]["blockers"])
