"""Inventory downloaded F³Set annotations without assigning quality labels."""

import argparse
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path


def audit(directory):
    counts, groups, hashes = {}, {}, {}
    for split in ("train", "val", "test"):
        source = directory / f"{split}.json"
        with source.open("rb") as stream:
            hashes[source.name] = file_digest(stream, "sha256").hexdigest()
        rallies = json.loads(source.read_text(encoding="utf-8"))
        groups[split] = {rally["video"].rsplit("_", 2)[0] for rally in rallies}
        counts[split] = {
            "rallies": len(rallies), "events": sum(len(rally["events"]) for rally in rallies),
            "source_matches": len(groups[split]),
        }
        for rally in rallies:
            if any(not 0 <= event["frame"] < rally["num_frames"] for event in rally["events"]):
                raise ValueError(f"Out-of-bounds event in {split}: {rally['video']}")
    overlap = {f"{first}/{second}": len(groups[first] & groups[second])
               for first, second in combinations(groups, 2)}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix in (".csv", ".txt", ".md"):
            with path.open("rb") as stream:
                hashes[path.name] = file_digest(stream, "sha256").hexdigest()
    return {
        "revision": (directory / "revision.txt").read_text(encoding="utf-8").strip(),
        "splits": counts, "source_match_overlap": overlap, "sha256": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.directory), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
