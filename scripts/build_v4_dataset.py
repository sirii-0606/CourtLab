"""Extend the split manifests and initialize review files from verified v3 decisions."""

import json
import os
from pathlib import Path

from shot_prototype.artifacts import atomic_write, read_reviews, write_json


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rebase_rows(rows: list[dict], src_dir: Path, dst_dir: Path) -> list[dict]:
    rebased = []
    for row in rows:
        item = dict(row)
        raw_path = Path(item["path"])
        resolved = raw_path if raw_path.is_absolute() else (src_dir / raw_path)
        item["path"] = os.path.relpath(resolved, dst_dir).replace("\\", "/")
        rebased.append(item)
    return rebased


def write_jsonl(path: Path, rows: list[dict]) -> None:
    payload = "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"
    atomic_write(path, lambda tmp: tmp.write_text(payload, encoding="utf-8"))


def merge_reviews(rows: list[dict], base_path: Path, out_path: Path) -> int:
    reviews = read_reviews(base_path)
    if out_path.exists():
        reviews.update(read_reviews(out_path))
    unknown = reviews.keys() - {row["clip_id"] for row in rows}
    if unknown:
        raise ValueError(f"Review for {min(unknown)!r} is absent from the rebuilt manifest")
    write_json(out_path, reviews)
    return len(reviews)


def main() -> None:
    v3_dir = Path("data/rubric-v3")
    v4_dir = Path("data/rubric-v4")
    run_dir = Path("runs/rubric-v4")
    run_dir.mkdir(parents=True, exist_ok=True)

    v3_train_rows = rebase_rows(read_jsonl(v3_dir / "train.jsonl"), v3_dir, v4_dir)
    v4_train_snp = rebase_rows(read_jsonl(v4_dir / "train_snp.jsonl"), v4_dir, v4_dir)
    v3_test_rows = rebase_rows(read_jsonl(v3_dir / "independent-test.jsonl"), v3_dir, v4_dir)
    v4_test_snp = rebase_rows(read_jsonl(v4_dir / "test_snp.jsonl"), v4_dir, v4_dir)

    train_rows = v3_train_rows + v4_train_snp
    test_rows = v3_test_rows + v4_test_snp
    write_jsonl(v4_dir / "train.jsonl", train_rows)
    write_jsonl(v4_dir / "test.jsonl", test_rows)

    train_review_count = merge_reviews(train_rows, Path("runs/rubric-v3/train-reviews.json"),
                                       run_dir / "verified-train-reviews.json")
    test_review_count = merge_reviews(test_rows, Path("runs/rubric-v3/independent-test-reviews.json"),
                                      run_dir / "verified-test-reviews.json")
    print(json.dumps({
        "train_total": len(train_rows),
        "train_reviews": train_review_count,
        "test_total": len(test_rows),
        "test_reviews": test_review_count,
    }, indent=2))


if __name__ == "__main__":
    main()
