"""Split checks and training readiness before running video inference."""

from collections import Counter

from .artifacts import LABELS, SPLIT_FIELDS, digest_file


def clip_reference(clip):
    try:
        digest = digest_file(clip.path)
    except OSError:
        digest = None
    return clip.reference(digest)


def groups_for(references):
    """Merge linked sessions and alternate views before making calibration folds."""
    membership = list(range(len(references)))
    seen = {}

    def root(index):
        while index != membership[index]:
            index = membership[index]
        return index

    for index, row in enumerate(references):
        for field in ("group", "session_id", "stroke_id"):
            if row[field]:
                key = (field, row[field])
                membership[root(index)] = root(seen.setdefault(key, index))
    return [root(index) for index in range(len(references))]


def assert_held_out(held_out, train):
    used = {key: {row[key] for row in train if row[key]} for key in SPLIT_FIELDS}
    for row in held_out:
        for key in SPLIT_FIELDS:
            if row[key] in used[key]:
                raise ValueError(f"Training/test overlap for {row['clip_id']!r} via {key}")


def distinct_stroke_count(references):
    return len({("stroke", row["stroke_id"]) if row["stroke_id"] else ("clip", row["clip_id"])
                for row in references})


def check_training(references, k, min_training_clips=0):
    if k < 1:
        raise ValueError("k must be positive")
    if min_training_clips < 0:
        raise ValueError("min_training_clips must be nonnegative")
    usable = [row for row in references if row["sha256"] and row["label"] in LABELS]
    unique_strokes = distinct_stroke_count(usable)
    counts = Counter(row["label"] for row in usable)
    groups = groups_for(references)
    clip_groups = {row["clip_id"]: group for row, group in zip(references, groups, strict=True)}
    class_groups = {label: {clip_groups[row["clip_id"]] for row in usable if row["label"] == label}
                    for label in LABELS}
    reasons = []
    if len(usable) < max(4, k + 1):
        reasons.append(f"Need at least {max(4, k + 1)} readable labeled training clips for k={k}")
    if unique_strokes < min_training_clips:
        reasons.append(f"Need at least {min_training_clips} distinct readable labeled training strokes; "
                       f"found {unique_strokes}")
    for label in LABELS:
        if len(class_groups[label]) < 2:
            reasons.append(f"Label {label!r} needs coverage in at least two independent training groups")
    hashes = Counter(row["sha256"] for row in usable)
    if any(count > 1 for count in hashes.values()):
        reasons.append("Labeled training clips contain duplicate video bytes")
    return {
        "clips": len(references),
        "groups": len(set(groups)),
        "usable_labeled": len(usable),
        "distinct_labeled_strokes": unique_strokes,
        "labels": {label: counts[label] for label in LABELS},
        "label_groups": {label: len(class_groups[label]) for label in LABELS},
        "unreviewed": sum(row["label"] is None for row in references),
        "skipped": sum(row["label"] == "skip" for row in references),
        "unreadable": [row["clip_id"] for row in references if not row["sha256"]],
        "training_ready": not reasons,
        "blockers": reasons,
    }
