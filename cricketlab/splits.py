"""Player-disjoint dataset splitting, leakage assertions, and readiness checks."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .schemas import ActionRecord, CONTACT_CLASSES, SHOT_TYPES


def _partition_keys(actions: Iterable[ActionRecord]) -> dict[str, set[str]]:
    keys: dict[str, set[str]] = {
        "player_id": set(),
        "session_id": set(),
        "action_id": set(),
        "video_id": set(),
        "sha256": set(),
    }
    for action in actions:
        keys["player_id"].add(action.player.player_id)
        keys["session_id"].add(action.session_id)
        keys["action_id"].add(action.action_id)
        for asset in action.cameras.values():
            keys["video_id"].add(asset.video_id)
            keys["sha256"].add(asset.sha256)
    return keys


_BUNDLE_FIELDS = {
    "player_id": "player_ids",
    "session_id": "session_ids",
    "action_id": "action_ids",
    "video_id": "video_ids",
    "sha256": "video_sha256",
}


def reserved_identities(train: Sequence[ActionRecord], validation: Sequence[ActionRecord]) -> dict:
    """Keep the union of fitting and calibration identities for standalone evaluation."""
    keys = _partition_keys([*train, *validation])
    return {
        "partitions": ["train", "validation"],
        **{name: sorted(keys[field]) for field, name in _BUNDLE_FIELDS.items()},
    }


def check_held_out_identities(reserved: dict, test: Sequence[ActionRecord]) -> None:
    """Reject old bundles whose calibration or video identities cannot be verified."""
    if not isinstance(reserved, dict) or reserved.get("partitions") != ["train", "validation"]:
        raise ValueError("Missing train/validation identity metadata. Rebuild the bundle before evaluation.")
    test_keys = _partition_keys(test)
    for field, name in _BUNDLE_FIELDS.items():
        values = reserved.get(name)
        if not isinstance(values, list) or not values:
            raise ValueError(f"Missing {field} identities. Rebuild the bundle before evaluation.")
        overlap = test_keys[field].intersection(values)
        if overlap:
            raise ValueError(f"Held-out leakage via {field}={min(overlap)!r} in train or validation")


def assert_player_disjoint_splits(
    partitions: dict[str, Sequence[ActionRecord]],
) -> dict[str, dict[str, int]]:
    """Enforce zero leakage of players, sessions, actions, video IDs, or file checksums across splits."""
    names = list(partitions.keys())
    key_maps = {name: _partition_keys(actions) for name, actions in partitions.items()}

    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            for field in ("player_id", "session_id", "action_id", "video_id", "sha256"):
                overlap = key_maps[name_a][field] & key_maps[name_b][field]
                if overlap:
                    sample = sorted(overlap)[0]
                    raise ValueError(
                        f"Split leakage between {name_a!r} and {name_b!r} via {field}={sample!r} "
                        f"({len(overlap)} shared)"
                    )

    return {
        name: {
            "actions": len(partitions[name]),
            "players": len(key_maps[name]["player_id"]),
            "sessions": len(key_maps[name]["session_id"]),
            "videos": len(key_maps[name]["video_id"]),
        }
        for name in names
    }


def assign_player_disjoint_splits(
    actions: Sequence[ActionRecord],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[ActionRecord], list[ActionRecord], list[ActionRecord]]:
    """Deterministically partition actions by player_id into train / validation / test splits."""
    by_player: dict[str, list[ActionRecord]] = defaultdict(list)
    for action in actions:
        by_player[action.player.player_id].append(action)

    players = sorted(by_player.keys())
    if len(players) < 3:
        raise ValueError("Need at least 3 distinct players to form train, validation, and test splits")

    rng = np.random.default_rng(seed)
    order = [players[i] for i in rng.permutation(len(players))]
    n_players = len(order)
    n_test = max(1, round(n_players * (1.0 - train_ratio - val_ratio)))
    n_val = max(1, round(n_players * val_ratio))
    n_train = n_players - n_val - n_test
    if n_train < 1:
        n_train = max(1, n_players - 2)
        n_val = 1
        n_test = n_players - n_train - n_val

    train_players = set(order[:n_train])
    val_players = set(order[n_train : n_train + n_val])

    train, val, test = [], [], []
    for action in actions:
        pid = action.player.player_id
        if pid in train_players:
            train.append(action.model_copy(update={"split": "train"}))
        elif pid in val_players:
            val.append(action.model_copy(update={"split": "validation"}))
        else:
            test.append(action.model_copy(update={"split": "test"}))

    assert_player_disjoint_splits({"train": train, "validation": val, "test": test})
    return train, val, test


def player_group_folds(
    labels: Sequence[int],
    player_ids: Sequence[str],
    seed: int = 42,
    max_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build player-grouped stratified folds for validation and calibration."""
    y = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(player_ids)
    unique_players = len(set(player_ids))
    if unique_players < 2:
        raise ValueError("Player-grouped cross-validation requires at least two independent players")

    for count in range(min(max_splits, unique_players), 1, -1):
        for offset in range(10):
            splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed + offset)
            folds = list(splitter.split(y, y, groups))
            if all(len(set(y[tr])) >= 2 for tr, _ in folds):
                return folds
    # Fallback when class diversity per fold is tight in tiny pilot sets
    splitter = StratifiedGroupKFold(n_splits=min(2, unique_players), shuffle=True, random_state=seed)
    return list(splitter.split(y, y, groups))


def check_dataset_readiness(
    train: Sequence[ActionRecord],
    validation: Sequence[ActionRecord] = (),
    test: Sequence[ActionRecord] = (),
    *,
    ood_k: int = 3,
    min_training_actions: int = 6,
    require_consistent_handedness: bool = True,
) -> dict:
    """Audit splits, consent, contact timestamps, and label coverage before extraction or training."""
    blockers: list[str] = []
    try:
        split_stats = assert_player_disjoint_splits(
            {"train": train, "validation": validation, "test": test}
        )
    except ValueError as error:
        blockers.append(str(error))
        split_stats = {}

    unconsented = [
        action.action_id
        for action in (*train, *validation, *test)
        if action.player.consent_status == "withdrawn"
    ]
    if unconsented:
        blockers.append(f"Withdrawn consent actions present: {unconsented[:5]}")

    missing_contact = [action.action_id for action in train if action.earliest_contact_time_ms() is None and not action.is_unreferenced_miss()]
    if missing_contact:
        blockers.append(
            f"{len(missing_contact)} training action(s) missing bat_ball_contact timestamp: {missing_contact[:5]}"
        )
    unreferenced_misses = {
        name: [a.action_id for a in part if a.is_unreferenced_miss()]
        for name, part in (("train", train), ("validation", validation), ("test", test))
    }
    total_unreferenced_misses = sum(len(v) for v in unreferenced_misses.values())

    usable_train = [a for a in train if not a.is_unreferenced_miss()]
    tech_labeled = [a for a in usable_train if a.labels.technique.overall in (0, 1, 2)]
    contact_labeled = [a for a in usable_train if a.labels.contact.contact_class in CONTACT_CLASSES]

    if len(usable_train) < max(min_training_actions, ood_k + 1):
        blockers.append(
            f"Need at least {max(min_training_actions, ood_k + 1)} training actions for ood_k={ood_k}; found {len(usable_train)}"
        )

    tech_players = {
        level: {a.player.player_id for a in tech_labeled if a.labels.technique.overall == level}
        for level in (0, 1, 2)
    }
    covered_levels = [level for level, pset in tech_players.items() if len(pset) >= 1]
    if len(covered_levels) < 2:
        blockers.append("Technique training requires at least two distinct technique levels across players")

    view_balance = {
        name: dict(
            Counter(
                "dual" if ("front" in a.cameras and "side" in a.cameras) else ("front_only" if "front" in a.cameras else "side_only")
                for a in part
            )
        )
        for name, part in (("train", train), ("validation", validation), ("test", test))
        if part
    }
    camera_angle_balance = {
        name: dict(Counter(a.camera_angle_bucket() for a in part))
        for name, part in (("train", train), ("validation", validation), ("test", test))
        if part
    }

    # Per-player handedness consistency check (unless switch_stance is explicitly tagged)
    handedness_by_player: dict[str, set[str]] = defaultdict(set)
    for action in (*train, *validation, *test):
        if action.labels.switch_stance:
            continue
        h_val = action.player.handedness.value
        if h_val in ("left", "right"):
            handedness_by_player[action.player.player_id].add(h_val)
    handedness_conflicts = {
        pid: sorted(vals) for pid, vals in sorted(handedness_by_player.items()) if len(vals) > 1
    }
    if require_consistent_handedness and handedness_conflicts:
        sample_pid = next(iter(handedness_conflicts))
        blockers.append(
            f"Inconsistent handedness detected for {len(handedness_conflicts)} player(s) "
            f"(e.g. {sample_pid}: {handedness_conflicts[sample_pid]}); check for mirrored clips or tag switch_stance=true"
        )

    all_actions = (*train, *validation, *test)
    below_25fps = [a.action_id for a in all_actions if a.max_camera_fps() < 25.0]
    below_50fps = [a.action_id for a in all_actions if a.max_camera_fps() < 50.0]

    return {
        "training_ready": not blockers,
        "blockers": blockers,
        "splits": split_stats,
        "technique_counts": dict(Counter(str(a.labels.technique.overall) for a in usable_train)),
        "contact_counts": dict(Counter(a.labels.contact.contact_class for a in usable_train)),
        "shot_type_counts": dict(Counter(a.labels.shot_type for a in usable_train if a.labels.shot_type in SHOT_TYPES)),
        "dual_camera_rate": round(
            sum("front" in a.cameras and "side" in a.cameras for a in usable_train) / max(len(usable_train), 1), 3
        ),
        "view_balance": view_balance,
        "camera_angle_balance": camera_angle_balance,
        "handedness_conflicts": handedness_conflicts,
        "fps_eligibility": {
            "below_25fps_count": len(below_25fps),
            "below_50fps_for_100ms_count": len(below_50fps),
            "below_25fps_action_ids": below_25fps[:20],
        },
        "usable_technique_actions": len(tech_labeled),
        "usable_contact_actions": len(contact_labeled),
        "excluded_unreferenced_misses": {
            "total": total_unreferenced_misses,
            "by_split": {k: len(v) for k, v in unreferenced_misses.items()},
            "action_ids": [aid for ids in unreferenced_misses.values() for aid in ids],
        },
    }


def compute_video_frame_signature(
    video_path: str | Path,
    *,
    num_samples: int = 8,
    horizontal_flip: bool = False,
) -> np.ndarray | None:
    """Compute a normalized low-res grayscale frame signature to detect re-encoded or mirrored duplicates."""
    path = Path(video_path)
    if not path.is_file():
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 2:
            return None
        indices = sorted({int(round(i)) for i in np.linspace(0, total - 1, min(num_samples, total))})
        needed = set(indices)
        max_idx = indices[-1]
        vecs: list[np.ndarray] = []
        for idx in range(max_idx + 1):
            if not cap.grab():
                break
            if idx in needed:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if horizontal_flip:
                        gray = cv2.flip(gray, 1)
                    small = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
                    small -= float(small.mean())
                    norm = float(np.linalg.norm(small))
                    if norm > 1e-6:
                        small /= norm
                    vecs.append(small)
        if len(vecs) < 2:
            return None
        return np.stack(vecs, axis=0)
    finally:
        cap.release()


def _signature_similarity(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Best-aligned mean cosine similarity across sampled frames (handles minor trims/re-encodes)."""
    sim_mat = sig_a @ sig_b.T
    best_a = sim_mat.max(axis=1).mean()
    best_b = sim_mat.max(axis=0).mean()
    return float(0.5 * (best_a + best_b))


def detect_reencoded_duplicates(
    partitions: dict[str, Sequence[ActionRecord]],
    *,
    base_dir: Path | None = None,
    similarity_threshold: float = 0.96,
    cross_partition_only: bool = True,
    check_mirrored: bool = True,
) -> list[dict[str, object]]:
    """Scan videos for re-encoded and horizontally mirrored duplicate deliveries across splits."""
    entries: list[dict[str, object]] = []
    for part_name, actions in partitions.items():
        for action in actions:
            for view, asset in action.cameras.items():
                vpath = action.resolve_camera_path(view, base_dir)
                if vpath is None or not vpath.is_file():
                    continue
                sig = compute_video_frame_signature(vpath, horizontal_flip=False)
                if sig is None:
                    continue
                sig_flip = compute_video_frame_signature(vpath, horizontal_flip=True) if check_mirrored else None
                entries.append(
                    {
                        "partition": part_name,
                        "action_id": action.action_id,
                        "player_id": action.player.player_id,
                        "handedness": action.player.handedness.value,
                        "view": view,
                        "sha256": asset.sha256,
                        "path": str(vpath),
                        "signature": sig,
                        "signature_flip": sig_flip,
                    }
                )

    flagged: list[dict[str, object]] = []
    for i in range(len(entries)):
        ea = entries[i]
        for j in range(i + 1, len(entries)):
            eb = entries[j]
            if cross_partition_only and ea["partition"] == eb["partition"]:
                continue
            if ea["action_id"] == eb["action_id"]:
                continue
            sim_orig = _signature_similarity(ea["signature"], eb["signature"])
            sim_flip = (
                _signature_similarity(ea["signature"], eb["signature_flip"])
                if (check_mirrored and eb["signature_flip"] is not None)
                else -1.0
            )
            best_sim = max(sim_orig, sim_flip)
            is_mirrored = bool(sim_flip > sim_orig and sim_flip >= similarity_threshold)
            if best_sim >= similarity_threshold:
                flagged.append(
                    {
                        "action_a": ea["action_id"],
                        "partition_a": ea["partition"],
                        "view_a": ea["view"],
                        "handedness_a": ea["handedness"],
                        "sha256_a": ea["sha256"],
                        "action_b": eb["action_id"],
                        "partition_b": eb["partition"],
                        "view_b": eb["view"],
                        "handedness_b": eb["handedness"],
                        "sha256_b": eb["sha256"],
                        "same_sha256": ea["sha256"] == eb["sha256"],
                        "mirrored": is_mirrored,
                        "frame_similarity": round(best_sim, 4),
                    }
                )
    return flagged
