"""Extract strictly pre-contact batter-cropped DINOv3 features and train the PitchLab Shot Specialist.

Governance & Causality:
  - Uses ONLY `cricketshot/train` (excluding all 47 members linked to any human_v1 val/test batter
    via `runs/batter-scan/joins.json` or `data/batter_cohort/index.csv`, and excluding any SHA-256
    present in `human_v1/{val,test}` or `data/analysis_testset`) + `human_v1/splits/train.jsonl`.
  - Strictly pre-contact frames: samples 8 frames evenly across [0%, 45%] of each archive clip
    (matching the empirically verified median 0.45 contact-time ratio in `batter_cohort`), and
    uses strictly `< t_c - 200ms` cached pre-contact sequences for `human_v1` train/val clips.
  - Uses the EXACT same `RealCricketDetector` batter crop + `DinoV3Adapter.encode()` feature
    vector (3,840-D: 2x2 mid-layer spatial + 768-D CLS) used by live PitchLab studio inference.
  - Selects model & temperature strictly on `cricketshot/val` + `human_v1/splits/validation.jsonl`.
  - Evaluates `data/analysis_testset` (60 external clips) strictly as a frozen descriptive audit.
"""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import torch

from cricketlab.detection import RealCricketDetector
from cricketlab.features import CricketFeatureExtractor, FeatureCache
from cricketlab.schemas import SHOT_TYPES
from cricketlab.storage import read_actions, write_json
from cricketlab.training import fit_temperature
from cricketlab.visual import DinoV3Adapter

ROOT = Path(__file__).resolve().parents[1]
TAR_PATH = ROOT / "data/hf_cricketshot_full/downloads/hf_cricketshot/cricketshot.tar.gz"
OUT_DIR = ROOT / "runs/shot_specialist_v1"
CACHE_NPZ = OUT_DIR / "dino_shot_features_v1.npz"
HUMAN_CACHE = ROOT / "runs/human_v1/feature_cache"
YOLO_WEIGHTS = ".models/cricket-bat-prudhvi-best.pt,.models/cricket-ball-yolo-best.pt"

ARCHIVE_TO_CANONICAL = {
    "cover": "cover_drive",
    "straight": "straight_drive",
    "square_cut": "cut",
    "late_cut": "cut",
    "pull": "pull",
    "hook": "pull",
    "defense": "defensive",
    "flick": "flick",
    "sweep": "other",
    "lofted": "other",
}
SHOT_TO_IDX = {s: i for i, s in enumerate(SHOT_TYPES)}


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def summarize_dino_sequence(vecs: np.ndarray, masks: np.ndarray | None = None) -> np.ndarray:
    """Summarize strictly pre-contact (T, 3840) DINOv3 sequence into a compact, invariant clip vector.

    Uses BOTH full 3,840-D (2x2 mid-layer spatial + CLS) mean/last AND L2-normalized 768-D CLS delta:
      - mean of valid frames (3840)
      - last valid pre-contact frame (3840)
      - delta = last - first on 768-D CLS (768)
    Total = 8,448-D float32, L2-normalized per block so scales stay balanced.
    """
    arr = np.asarray(vecs, dtype=np.float32)
    if masks is not None:
        valid = np.asarray(masks, dtype=np.float32) > 0.05
        sub = arr[valid] if valid.any() else arr
    else:
        sub = arr
    if sub.shape[0] == 0:
        return np.zeros(3840 * 2 + 768, dtype=np.float32)

    def _l2(x: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(x))
        return (x / n).astype(np.float32) if n > 1e-8 else np.zeros_like(x, dtype=np.float32)

    mean_v = _l2(sub.mean(axis=0))
    last_v = _l2(sub[-1])
    delta_cls = _l2(sub[-1, -768:] - sub[0, -768:])
    return np.concatenate([mean_v, last_v, delta_cls], axis=0)


def _extract_precontact_frames_from_video(video_path: Path, *, max_frac: float = 0.45, num_frames: int = 8) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 2:
            # Fallback decode all
            frames = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            if not frames:
                return []
            end_idx = max(1, int(round((len(frames) - 1) * max_frac)))
            idxs = sorted({int(round(x)) for x in np.linspace(0, end_idx, min(num_frames, end_idx + 1))})
            return [frames[i] for i in idxs]

        end_idx = max(1, int(round((total - 1) * max_frac)))
        idxs = sorted({int(round(x)) for x in np.linspace(0, end_idx, min(num_frames, end_idx + 1))})
        needed = set(idxs)
        out = []
        for idx in range(idxs[-1] + 1):
            if not cap.grab():
                break
            if idx in needed:
                ok, f = cap.retrieve()
                if ok and f is not None:
                    out.append(f)
        return out
    finally:
        cap.release()


def _encode_clip_frames(frames: list[np.ndarray], detector: RealCricketDetector, dino: DinoV3Adapter) -> np.ndarray | None:
    if not frames:
        return None
    vecs = []
    prev_box = None
    for frame in frames:
        dets = detector.detect(frame, previous_batter_box=prev_box)
        box = dets.batter.bbox_xyxy if dets.batter is not None else prev_box
        if dets.batter is not None:
            prev_box = dets.batter.bbox_xyxy
        emb = dino.encode(frame, box)
        vecs.append(emb.vector)
    if not vecs:
        return None
    return summarize_dino_sequence(np.stack(vecs, axis=0))


def _load_blocked_identities() -> tuple[set[str], set[str]]:
    """Return (blocked_archive_members, blocked_sha256s) covering all held-out val/test/external clips."""
    val_actions = read_actions(ROOT / "data/human_v1/splits/validation.jsonl")
    test_actions = read_actions(ROOT / "data/human_v1/splits/test.jsonl")
    heldout_pids = {a.player.player_id.removeprefix("CS_") for a in (*val_actions, *test_actions)}
    blocked_shas = {c.sha256 for a in (*val_actions, *test_actions) for c in a.cameras.values()}

    for p in (ROOT / "data/analysis_testset/videos").rglob("*.mp4"):
        blocked_shas.add(_sha256_file(p))

    blocked_members: set[str] = set()
    members_path = ROOT / "runs/batter-scan/members.json"
    joins_path = ROOT / "runs/batter-scan/joins.json"
    if members_path.is_file() and joins_path.is_file():
        members_list = json.loads(members_path.read_text(encoding="utf-8"))
        joins = json.loads(joins_path.read_text(encoding="utf-8"))
        for k, entries in joins.items():
            if k.startswith("candidates_"):
                idx = int(k.split("_")[1])
                if 0 <= idx < len(members_list):
                    if any(e.get("player_id") in heldout_pids for e in entries):
                        blocked_members.add(members_list[idx])

    b_idx = ROOT / "data/batter_cohort/index.csv"
    if b_idx.is_file():
        with b_idx.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("player_id") in heldout_pids:
                    if row.get("archive_member"):
                        blocked_members.add(row["archive_member"])
                    if row.get("source_sha256"):
                        blocked_shas.add(row["source_sha256"])
    return blocked_members, blocked_shas


def extract_or_load_features() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_NPZ.is_file():
        print(f"Loading cached shot features from {CACHE_NPZ}", flush=True)
        with np.load(CACHE_NPZ, allow_pickle=False) as d:
            return {
                "X_tr_arch": d["X_tr_arch"],
                "y_tr_arch": d["y_tr_arch"],
                "ids_tr_arch": d["ids_tr_arch"].tolist(),
                "X_va_arch": d["X_va_arch"],
                "y_va_arch": d["y_va_arch"],
                "ids_va_arch": d["ids_va_arch"].tolist(),
                "X_ext": d["X_ext"],
                "y_ext": d["y_ext"],
                "ids_ext": d["ids_ext"].tolist(),
            }

    blocked_members, blocked_shas = _load_blocked_identities()
    print(f"Leakage guard: {len(blocked_members)} blocked members, {len(blocked_shas)} blocked SHA-256s", flush=True)

    detector = RealCricketDetector(yolo_weights=YOLO_WEIGHTS)
    dino = DinoV3Adapter(dino_size="vitb16", dino_device="auto")

    X_tr, y_tr, ids_tr = [], [], []
    X_va, y_va, ids_va = [], [], []
    skipped = Counter()

    with tarfile.open(TAR_PATH, "r:gz") as tf, tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        members = [
            m for m in tf.getmembers()
            if m.isfile()
            and not Path(m.name).name.startswith("._")
            and Path(m.name).suffix.lower() in (".avi", ".mp4", ".mov")
            and len(Path(m.name).parts) >= 3
            and Path(m.name).parts[-3] in ("train", "val")
        ]
        print(f"Extracting pre-contact DINOv3 features from {len(members)} cricketshot train/val clips...", flush=True)
        for i, m in enumerate(members, 1):
            parts = Path(m.name).parts
            split, raw_cls = parts[-3], parts[-2]
            canon = ARCHIVE_TO_CANONICAL.get(raw_cls)
            if canon is None:
                skipped["unknown_class"] += 1
                continue
            if split == "train" and m.name in blocked_members:
                skipped["blocked_player_member"] += 1
                continue
            fobj = tf.extractfile(m)
            if fobj is None:
                skipped["extract_none"] += 1
                continue
            blob = fobj.read()
            if _sha256_bytes(blob) in blocked_shas:
                skipped["blocked_sha256"] += 1
                continue
            vpath = tmp / Path(m.name).name
            vpath.write_bytes(blob)
            frames = _extract_precontact_frames_from_video(vpath, max_frac=0.45, num_frames=8)
            vpath.unlink(missing_ok=True)
            vec = _encode_clip_frames(frames, detector, dino)
            if vec is None:
                skipped["decode_fail"] += 1
                continue
            if split == "train":
                X_tr.append(vec)
                y_tr.append(SHOT_TO_IDX[canon])
                ids_tr.append(m.name)
            else:
                X_va.append(vec)
                y_va.append(SHOT_TO_IDX[canon])
                ids_va.append(m.name)
            if i % 100 == 0 or i == len(members):
                print(f"  [{i}/{len(members)}] arch_train={len(X_tr)} arch_val={len(X_va)} skipped={dict(skipped)}", flush=True)

    # Extract 60 external analysis_testset clips (purely descriptive audit, NEVER trained on)
    X_ext, y_ext, ids_ext = [], [], []
    ext_videos = sorted((ROOT / "data/analysis_testset/videos").rglob("*.mp4"))
    print(f"Extracting pre-contact DINOv3 features for {len(ext_videos)} external analysis_testset clips (audit only)...", flush=True)
    for vp in ext_videos:
        raw_cls = vp.parent.name
        canon = ARCHIVE_TO_CANONICAL.get(raw_cls, "other")
        frames = _extract_precontact_frames_from_video(vp, max_frac=0.45, num_frames=8)
        vec = _encode_clip_frames(frames, detector, dino)
        if vec is not None:
            X_ext.append(vec)
            y_ext.append(SHOT_TO_IDX[canon])
            ids_ext.append(vp.stem)

    payload = {
        "X_tr_arch": np.stack(X_tr, axis=0).astype(np.float32),
        "y_tr_arch": np.array(y_tr, dtype=np.int64),
        "ids_tr_arch": np.array(ids_tr),
        "X_va_arch": np.stack(X_va, axis=0).astype(np.float32),
        "y_va_arch": np.array(y_va, dtype=np.int64),
        "ids_va_arch": np.array(ids_va),
        "X_ext": np.stack(X_ext, axis=0).astype(np.float32),
        "y_ext": np.array(y_ext, dtype=np.int64),
        "ids_ext": np.array(ids_ext),
    }
    np.savez_compressed(CACHE_NPZ, **payload)
    print(f"Saved DINOv3 shot feature cache to {CACHE_NPZ}", flush=True)
    return {k: (v.tolist() if k.startswith("ids_") else v) for k, v in payload.items()}


def _load_human_cached_dino(split_path: Path, horizon_ms: int = 200) -> tuple[np.ndarray, np.ndarray, list[str]]:
    actions = read_actions(split_path)
    cache = FeatureCache(HUMAN_CACHE)
    ext = CricketFeatureExtractor(backend="real", enable_dino=True, yolo_weights=YOLO_WEIGHTS)
    X, y, ids = [], [], []
    for a in actions:
        if a.labels.shot_type not in SHOT_TO_IDX:
            continue
        p = cache._cache_path(a, ext, horizon_ms)
        if not p.is_file():
            continue
        seq = cache._load(p, a, horizon_ms)
        if seq is None or "side_dino" not in seq.modalities:
            continue
        X.append(summarize_dino_sequence(seq.modalities["side_dino"], seq.masks["side_dino"]))
        y.append(SHOT_TO_IDX[a.labels.shot_type])
        ids.append(a.action_id)
    return np.stack(X, axis=0).astype(np.float32), np.array(y, dtype=np.int64), ids


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (logits / max(temp, 1e-4))
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    acc = (probs.argmax(axis=1) == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf >= bins[i]) & (conf <= bins[i + 1] if i == n_bins - 1 else conf < bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return round(ece, 4)


def main() -> None:
    data = extract_or_load_features()
    X_tr_h, y_tr_h, ids_tr_h = _load_human_cached_dino(ROOT / "data/human_v1/splits/train.jsonl", horizon_ms=200)
    X_va_h, y_va_h, ids_va_h = _load_human_cached_dino(ROOT / "data/human_v1/splits/validation.jsonl", horizon_ms=200)

    # Combine archive train (1,203) + human_v1 train (139, weighted 2x for broadcast domain adaptation)
    X_tr_all = np.concatenate([data["X_tr_arch"], X_tr_h, X_tr_h], axis=0)
    y_tr_all = np.concatenate([data["y_tr_arch"], y_tr_h, y_tr_h], axis=0)

    X_va_arch, y_va_arch = data["X_va_arch"], data["y_va_arch"]
    X_va_comb = np.concatenate([X_va_arch, X_va_h], axis=0)
    y_va_comb = np.concatenate([y_va_arch, y_va_h], axis=0)

    print(
        f"\nShot Specialist Splits: train={len(y_tr_all)} (arch={len(data['y_tr_arch'])} + 2x human={len(y_tr_h)}), "
        f"val_arch={len(y_va_arch)}, val_human200={len(y_va_h)}, ext_audit={len(data['y_ext'])}",
        flush=True,
    )

    # Fit StandardScaler + PCA(256) strictly on training data
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_all)
    X_va_arch_s = scaler.transform(X_va_arch)
    X_va_h_s = scaler.transform(X_va_h)
    X_va_comb_s = scaler.transform(X_va_comb)
    X_ext_s = scaler.transform(data["X_ext"])

    pca = PCA(n_components=256, random_state=42)
    Z_tr = pca.fit_transform(X_tr_s)
    Z_va_arch = pca.transform(X_va_arch_s)
    Z_va_h = pca.transform(X_va_h_s)
    Z_va_comb = pca.transform(X_va_comb_s)
    Z_ext = pca.transform(X_ext_s)

    candidates = []
    # 1. Direct L2-regularized LogisticRegression on full L2-block-normalized 8448-D features (no PCA)
    for C in (0.1, 0.5, 2.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced")
        clf.fit(X_tr_all, y_tr_all)
        logits_va_arch = clf.decision_function(X_va_arch)
        logits_va_h = clf.decision_function(X_va_h)
        logits_va_comb = clf.decision_function(X_va_comb)
        T = fit_temperature(logits_va_comb, y_va_comb, ordinal=False)
        p_arch = _softmax(logits_va_arch, T)
        p_h = _softmax(logits_va_h, T)
        candidates.append((f"logreg_raw_C{C}", False, clf, T, p_arch, p_h, clf.decision_function(data["X_ext"])))

    # 2. PCA(256) + LogisticRegression
    for C in (0.05, 0.2, 1.0):
        clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced")
        clf.fit(Z_tr, y_tr_all)
        logits_va_arch = clf.decision_function(Z_va_arch)
        logits_va_h = clf.decision_function(Z_va_h)
        logits_va_comb = clf.decision_function(Z_va_comb)
        T = fit_temperature(logits_va_comb, y_va_comb, ordinal=False)
        p_arch = _softmax(logits_va_arch, T)
        p_h = _softmax(logits_va_h, T)
        candidates.append((f"logreg_pca256_C{C}", True, clf, T, p_arch, p_h, clf.decision_function(Z_ext)))

    # 3. PCA(256) + Regularized MLP
    for alpha in (0.5, 2.0):
        mlp = MLPClassifier(hidden_layer_sizes=(128,), alpha=alpha, max_iter=300, early_stopping=True, random_state=42)
        mlp.fit(Z_tr, y_tr_all)
        eps = 1e-6
        logits_va_arch = np.log(np.clip(mlp.predict_proba(Z_va_arch), eps, 1.0))
        logits_va_h = np.log(np.clip(mlp.predict_proba(Z_va_h), eps, 1.0))
        logits_va_comb = np.log(np.clip(mlp.predict_proba(Z_va_comb), eps, 1.0))
        T = fit_temperature(logits_va_comb, y_va_comb, ordinal=False)
        p_arch = _softmax(logits_va_arch, T)
        p_h = _softmax(logits_va_h, T)
        logits_ext = np.log(np.clip(mlp.predict_proba(Z_ext), eps, 1.0))
        candidates.append((f"mlp128_pca256_a{alpha}", True, mlp, T, p_arch, p_h, logits_ext))

    best = None
    report_rows = []
    print("\n=== SHOT SPECIALIST VALIDATION COMPARISON ===", flush=True)
    for name, uses_pca, model, T, p_arch, p_h, logits_ext in candidates:
        acc_arch = float(accuracy_score(y_va_arch, p_arch.argmax(axis=1)))
        f1_arch = float(f1_score(y_va_arch, p_arch.argmax(axis=1), average="macro", zero_division=0))
        ece_arch = _ece(p_arch, y_va_arch)
        acc_h = float(accuracy_score(y_va_h, p_h.argmax(axis=1)))
        f1_h = float(f1_score(y_va_h, p_h.argmax(axis=1), average="macro", zero_division=0))
        ece_h = _ece(p_h, y_va_h)
        # Combined validation selection score (weights both archive val & human broadcast val!)
        sel_score = 0.6 * f1_arch + 0.4 * f1_h
        row = {
            "name": name,
            "uses_pca": uses_pca,
            "temperature": round(float(T), 4),
            "val_arch_acc": round(acc_arch, 4),
            "val_arch_f1": round(f1_arch, 4),
            "val_arch_ece": ece_arch,
            "val_human200_acc": round(acc_h, 4),
            "val_human200_f1": round(f1_h, 4),
            "val_human200_ece": ece_h,
            "selection_score": round(sel_score, 4),
        }
        report_rows.append(row)
        print(
            f"  {name:22s} | T={T:.2f} | ArchVal: acc={acc_arch:.3f} F1={f1_arch:.3f} ECE={ece_arch:.3f} | "
            f"HumanVal200: acc={acc_h:.3f} F1={f1_h:.3f} ECE={ece_h:.3f}",
            flush=True,
        )
        if best is None or sel_score > best[0]:
            best = (sel_score, row, uses_pca, model, T, logits_ext)

    _, best_row, uses_pca, best_model, best_T, best_logits_ext = best
    p_ext = _softmax(best_logits_ext, best_T)
    ext_acc = float(accuracy_score(data["y_ext"], p_ext.argmax(axis=1)))
    ext_f1 = float(f1_score(data["y_ext"], p_ext.argmax(axis=1), average="macro", zero_division=0))
    ext_ece = _ece(p_ext, data["y_ext"])

    # Check AT_COVER_04 specifically as a descriptive spot check
    spot = {}
    for i, cid in enumerate(data["ids_ext"]):
        if cid in ("AT_COVER_01", "AT_COVER_04", "AT_PULL_01", "AT_DEFENSE_01", "AT_FLICK_01"):
            probs_dict = {SHOT_TYPES[j]: round(float(p_ext[i, j]), 4) for j in range(len(SHOT_TYPES))}
            spot[cid] = {
                "truth": SHOT_TYPES[int(data["y_ext"][i])],
                "pred": SHOT_TYPES[int(p_ext[i].argmax())],
                "top_prob": round(float(p_ext[i].max()), 4),
                "probs": probs_dict,
            }

    print(
        f"\nSELECTED WINNER: {best_row['name']} (T={best_T:.3f})\n"
        f"EXTERNAL DESCRIPTIVE AUDIT (60 unseen clips): acc={ext_acc:.3f}, macro_F1={ext_f1:.3f}, ECE={ext_ece:.3f}\n"
        f"SPOT CHECKS: {json.dumps(spot, indent=2)}",
        flush=True,
    )

    artifact = {
        "version": 1,
        "name": best_row["name"],
        "shot_types": list(SHOT_TYPES),
        "feature_layout": "dino_3840_mean_last_delta768_l2",
        "uses_pca": uses_pca,
        "scaler": scaler if uses_pca else None,
        "pca": pca if uses_pca else None,
        "model": best_model,
        "temperature": float(best_T),
        "validation_metrics": best_row,
        "external_audit_metrics": {
            "clips": len(data["y_ext"]),
            "acc": round(ext_acc, 4),
            "macro_f1": round(ext_f1, 4),
            "ece": ext_ece,
        },
    }
    joblib.dump(artifact, OUT_DIR / "shot_specialist.joblib")
    write_json(
        OUT_DIR / "shot_specialist_report.json",
        {
            "winner": best_row,
            "candidates": report_rows,
            "external_audit": artifact["external_audit_metrics"],
            "spot_checks": spot,
        },
    )
    print("Saved artifact to runs/shot_specialist_v1/shot_specialist.joblib", flush=True)


if __name__ == "__main__":
    main()
