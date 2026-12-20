"""Download and Cricsheet-verify Stage 2 expansion clips (poor-execution / wickets + unseen batters)
from Apache-2.0 Hugging Face dataset `taha1418/Cricket_Delivery_Videos`.

Every downloaded clip is verified against Cricsheet ball-by-ball scorecards, checked for
>=25 fps temporal integrity, screened against existing manifests for exact/re-encoded/mirrored
duplicates, and written as a strictly UNREVIEWED blinded pending queue (`pending.jsonl`).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import urllib.request
from zipfile import ZipFile

from cricketlab.ingest import ingest_action
from cricketlab.schemas import ReviewStatus
from cricketlab.splits import assert_player_disjoint_splits, detect_reencoded_duplicates
from cricketlab.storage import atomic_write, read_actions, write_actions, write_json

ROOT = Path("data/stage2/taha_expansion")
HF_BASE = "https://huggingface.co/datasets/taha1418/Cricket_Delivery_Videos/resolve/main/videos"
UA = "PitchLabResearch/1.0 (https://github.com/pitchlab)"

MATCH_MAP = {
    ("Australia", "England"): ("odis", "1385700"),
    ("India", "South Africa"): ("t20s", "1327507"),
    ("New Zealand", "Pakistan"): ("t20s", "1339615"),
    ("Pakistan", "Zimbabwe"): ("t20s", "1502048"),
    ("Sri Lanka", "West Indies"): ("t20s", "1451816"),
}

# Verified international batter batting-hand lookup (double-checked visually in review)
KNOWN_HANDEDNESS = {
    "CS_12b610c2": "left",   # TM Head
    "CS_5f26f677": "left",   # BM Duckett
    "CS_f21043a5": "left",   # MDKJ Perera
    "CS_1777c020": "left",   # Fakhar Zaman
    "CS_372455c4": "left",   # Q de Kock
    "CS_d67d5f00": "left",   # DA Miller
    "CS_3c55c703": "left",   # JG Bethell
    "CS_33609a8c": "left",   # Saim Ayub
    "CS_3d5d51a5": "left",   # T Marumani
    "CS_b08252b8": "left",   # RP Burl
    "CS_ba5e1069": "left",   # R Ravindra
    "CS_97bdec3d": "left",   # G Motie
    "CS_3086f7a4": "left",   # Mohammad Nawaz
    "CS_e824e6ee": "left",   # TWM Latham
    "CS_9cb8d7a6": "left",   # Imad Wasim
    "CS_d014d5ac": "left",   # SE Rutherford
    "CS_7fa12533": "left",   # MS Chapman
}


def resolve_player(name: str, registry: dict[str, str]) -> tuple[str | None, str | None]:
    if not name or name.lower() == "unknown":
        return None, None
    toks = name.lower().replace(".", "").split()
    last = toks[-1]
    cands = [(full, pid) for full, pid in registry.items() if full.lower().replace(".", "").split()[-1] == last]
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1 and len(toks) > 1:
        sub = [c for c in cands if c[0].lower().startswith(toks[0][0])]
        if len(sub) == 1:
            return sub[0]
    cands2 = [(full, pid) for full, pid in registry.items() if toks[0] in full.lower().split()]
    if len(cands2) == 1:
        return cands2[0]
    return None, None


def delivery_exists(match_json: dict, bat_full: str, bowl_full: str | None, outcome_str: str) -> int:
    want_w = "wicket" in outcome_str
    want_r = None
    for n in (0, 1, 2, 3, 4, 6):
        if outcome_str.startswith(f"{n} run") or (n == 0 and "dot" in outcome_str):
            want_r = n
            break
    hits = 0
    for inn in match_json["innings"]:
        for ov in inn["overs"]:
            for b in ov["deliveries"]:
                if b["batter"] != bat_full:
                    continue
                if bowl_full and b["bowler"] != bowl_full:
                    continue
                has_w = "wickets" in b
                if want_w and not has_w:
                    continue
                if not want_w and want_r is not None and b["runs"]["batter"] != want_r:
                    continue
                hits += 1
    return hits


def select_candidates(target_total: int = 64) -> list[dict]:
    matches = {}
    for tp, (league, mid) in MATCH_MAP.items():
        with ZipFile(f"runs/batter-scan/{league}.zip") as zf:
            matches[tp] = json.loads(zf.read(f"{mid}.json"))

    already = {
        Path(r["member"]).name
        for r in csv.DictReader(Path("data/stage2/real/screening.csv").open(encoding="utf-8"))
        if r["source"] == "delivery"
    }
    cohort_val = {
        json.loads(l)["player"]["player_id"]
        for l in Path("data/batter_cohort/validation.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    rows = [
        json.loads(l)
        for l in Path("runs/delivery-list.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    verified = []
    for r in rows:
        vid = r["video"]
        if vid in already:
            continue
        resp = r["response"]
        tp = tuple(sorted((resp.get("batting_team") or "", resp.get("bowling_team") or "")))
        if tp not in matches:
            continue
        d = matches[tp]
        reg = d["info"]["registry"]["people"]
        bat_full, bat_pid = resolve_player(resp.get("batsman", ""), reg)
        bowl_full, _ = resolve_player(resp.get("bowler", ""), reg)
        if not bat_pid:
            continue
        cs_pid = "CS_" + bat_pid
        if cs_pid in cohort_val:
            continue
        out = (resp.get("outcome") or "").lower()
        if delivery_exists(d, bat_full, bowl_full, out) <= 0:
            continue
        verified.append(
            {
                "video": vid,
                "match_id": MATCH_MAP[tp][1],
                "league": MATCH_MAP[tp][0],
                "player_id": cs_pid,
                "player_name": bat_full,
                "bowler_name": bowl_full or "",
                "outcome": out,
                "hf_shot": resp.get("attempted_shot", ""),
                "is_wicket": "wicket" in out,
                "is_low": any(k in out for k in ("dot", "1 run", "2 run")),
            }
        )

    # 1. Include ALL verified wickets and ALL verified dot/1-2 run clips
    selected: list[dict] = []
    used_vids: set[str] = set()
    for item in sorted(verified, key=lambda x: x["video"]):
        if item["is_wicket"] or item["is_low"]:
            selected.append(item)
            used_vids.add(item["video"])

    # 2. Add balanced boundary clips from the same batters (to give multi-grade contrast per batter)
    #    plus top multi-clip unseen batters (Head, Miller, Labuschagne, Perera, Nissanka, Markram)
    by_player = defaultdict(list)
    for item in sorted(verified, key=lambda x: x["video"]):
        if item["video"] not in used_vids:
            by_player[item["player_id"]].append(item)

    already_pids = {s["player_id"] for s in selected}
    # First pass: 1-2 non-wicket clips for batters who already have a wicket/low clip
    for pid in sorted(already_pids):
        for item in by_player.get(pid, [])[:2]:
            if len(selected) >= target_total:
                break
            selected.append(item)
            used_vids.add(item["video"])
        if len(selected) >= target_total:
            break

    # Second pass: fill remaining slots from multi-clip unseen batters
    for pid, items in sorted(by_player.items(), key=lambda kv: -len(kv[1])):
        if len(selected) >= target_total:
            break
        for item in items[:2]:
            if item["video"] in used_vids:
                continue
            selected.append(item)
            used_vids.add(item["video"])
            if len(selected) >= target_total:
                break

    return sorted(selected, key=lambda x: x["video"])


def download_one(item: dict, dest_dir: Path) -> tuple[dict, Path]:
    num = Path(item["video"]).stem.replace("video", "")
    aid = f"S2T_CDV{num}"
    dest = dest_dir / f"{aid}.mp4"
    if not dest.exists() or dest.stat().st_size < 10_000:
        url = f"{HF_BASE}/{item['video']}"
        req = urllib.request.Request(url, headers={"User-Agent": UA})

        def _write(tmp: Path) -> None:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)

        atomic_write(dest, _write)
    return item, dest


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    vid_dir = ROOT / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    selected = select_candidates(target_total=64)
    print(
        f"Selected {len(selected)} Cricsheet-verified taha1418 clips "
        f"(wickets={sum(x['is_wicket'] for x in selected)}, "
        f"dot/1-2={sum(x['is_low'] for x in selected)}, "
        f"batters={len({x['player_id'] for x in selected})})",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda it: download_one(it, vid_dir), selected))

    # Save provenance separately (kept hidden from blinded reviewers!)
    prov_csv = ROOT / "provenance_hidden.csv"
    with prov_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["action_id", "video", "match_id", "league", "player_id", "player_name", "bowler_name", "outcome", "hf_shot"],
        )
        w.writeheader()
        actions = []
        seen_sha = set()
        for item, dest in results:
            num = Path(item["video"]).stem.replace("video", "")
            aid = f"S2T_CDV{num}"
            hand = KNOWN_HANDEDNESS.get(item["player_id"], "right")
            a = ingest_action(
                action_id=aid,
                player_id=item["player_id"],
                session_id="CS_" + item["match_id"],
                side_video=dest,
                handedness=hand,
                skill_band="professional",
                consent_status="restricted",
                uncertainty_ms=0.0,
                base_dir=ROOT,
            )
            if a.cameras["side"].sha256 in seen_sha:
                print(f"Skipping exact duplicate SHA-256: {aid}", flush=True)
                continue
            seen_sha.add(a.cameras["side"].sha256)
            a.cameras["side"].camera_angle = "oblique"
            a.synchronization.verified = False
            a.review_status = ReviewStatus.PENDING
            a.labels.technique.coach_id = "unreviewed"
            a.labels.technique.confidence = 0.0
            a.labels.contact.evidence_source = "single_broadcast"
            a.notes = "Stage 2 expansion clip (taha1418 Apache-2.0). Pending blinded double review."
            actions.append(a)
            w.writerow({"action_id": aid, **{k: item[k] for k in ("video", "match_id", "league", "player_id", "player_name", "bowler_name", "outcome", "hf_shot")}})

    manifest = ROOT / "pending.jsonl"
    write_actions(manifest, actions)
    print(f"Wrote {len(actions)} blinded pending actions to {manifest}", flush=True)

    # Check duplicates & mirrors against batter_cohort, stage2/real, and manual_test
    train = read_actions(Path("data/batter_cohort/train.jsonl"))
    val = read_actions(Path("data/batter_cohort/validation.jsonl"))
    s2_real = read_actions(Path("data/stage2/real/pending.jsonl"))
    manual = read_actions(Path("data/cricket_clips/manual_test.jsonl"))

    # Resolve absolute paths for cross-partition duplicate check
    resolved_groups = []
    for group, folder in [
        (actions, ROOT),
        (s2_real, Path("data/stage2/real")),
        (train + val, Path("data/batter_cohort")),
        (manual, Path("data/cricket_clips")),
    ]:
        cloned = []
        for act in group:
            c = act.model_copy(deep=True)
            for asset in c.cameras.values():
                p = folder / asset.path
                asset.path = str(p.resolve())
            cloned.append(c)
        resolved_groups.append(cloned)

    new_res, s2_res, cohort_res, manual_res = resolved_groups
    hits = detect_reencoded_duplicates(
        {"taha_new": new_res, "stage2_real": s2_res, "cohort": cohort_res, "manual": manual_res},
        check_mirrored=True,
    )
    hits_internal = detect_reencoded_duplicates({"taha_new": new_res}, cross_partition_only=False, check_mirrored=True)
    report = {
        "downloaded_actions": len(actions),
        "unique_players": len({a.player.player_id for a in actions}),
        "fps_values": sorted({round(a.cameras["side"].fps, 2) for a in actions}),
        "cross_partition_flags": hits,
        "internal_flags": hits_internal,
    }
    write_json(Path("runs/stage2-taha-duplicates.json"), report)
    print(
        f"Duplicate/mirror check complete: cross_flags={len(hits)}, internal_flags={len(hits_internal)}, fps={report['fps_values']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
