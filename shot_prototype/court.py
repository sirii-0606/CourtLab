"""Real broadcast tennis court-line detection and ITF homography projection."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


COURT_WIDTH_M = 10.97
COURT_LENGTH_M = 23.77

ITF_X = {"dl": 0.0, "sl": 1.37, "c": 5.485, "sr": 9.60, "dr": 10.97}
ITF_Y = {"fb": 0.0, "fs": 5.485, "net": 11.885, "ns": 18.285, "nb": 23.77}

ITF_LINE_SEGMENTS_M = (
    ((0.0, 0.0), (10.97, 0.0)),
    ((1.37, 5.485), (9.60, 5.485)),
    ((0.0, 11.885), (10.97, 11.885)),
    ((1.37, 18.285), (9.60, 18.285)),
    ((0.0, 23.77), (10.97, 23.77)),
    ((0.0, 0.0), (0.0, 23.77)),
    ((1.37, 0.0), (1.37, 23.77)),
    ((5.485, 5.485), (5.485, 18.285)),
    ((9.60, 0.0), (9.60, 23.77)),
    ((10.97, 0.0), (10.97, 23.77)),
)

_H_DEFS = (
    ("fb", 0.0, 0.0, 10.97),
    ("fs", 5.485, 1.37, 9.60),
    ("ns", 18.285, 1.37, 9.60),
    ("nb", 23.77, 0.0, 10.97),
)
_V_DEFS = (
    ("dl", 0.0, 0.0, 23.77),
    ("sl", 1.37, 0.0, 23.77),
    ("c", 5.485, 5.485, 18.285),
    ("sr", 9.60, 0.0, 23.77),
    ("dr", 10.97, 0.0, 23.77),
)
_H_HYP_PAIRS = (("fb", "nb"), ("fb", "ns"), ("fs", "nb"), ("fs", "ns"))
_V_HYP_PAIRS = (("dl", "dr"), ("sl", "sr"), ("dl", "sr"), ("sl", "dr"))


@dataclass(frozen=True)
class CourtFit:
    homography: np.ndarray
    lines_hit: int
    support: float
    interior_noise: float


def _line_from_segment(x1, y1, x2, y2):
    dx, dy = float(x2 - x1), float(y2 - y1)
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    a, b = -dy / length, dx / length
    c = -(a * x1 + b * y1)
    if b < 0 or (abs(b) < 1e-6 and a < 0):
        a, b, c = -a, -b, -c
    return a, b, c, length


def _intersect(line_a, line_b):
    a1, b1, c1 = line_a[:3]
    a2, b2, c2 = line_b[:3]
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    return np.array([(b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det], dtype=np.float64)


def _line_position(line, ref_x, ref_y, is_horiz):
    a, b, c = line[:3]
    if is_horiz:
        return (-c - a * ref_x) / (b if abs(b) > 1e-6 else 1e-6)
    return (-c - b * ref_y) / (a if abs(a) > 1e-6 else 1e-6)


def _cluster_lines(segments, mid_x, mid_y, is_horiz, dist_thr, ang_thr):
    parsed = []
    for x1, y1, x2, y2 in segments:
        line = _line_from_segment(x1, y1, x2, y2)
        if line is None:
            continue
        ang = math.atan2(line[0], line[1])
        pos = _line_position(line, mid_x, mid_y, is_horiz)
        parsed.append((line, ang, pos, line[3]))
    parsed.sort(key=lambda item: item[3], reverse=True)
    clusters = []
    for line, ang, pos, length in parsed:
        for cluster in clusters:
            da = abs(ang - cluster["ang"])
            if da > math.pi / 2:
                da = abs(math.pi - da)
            if da < ang_thr and abs(pos - cluster["pos"]) < dist_thr:
                cluster["items"].append((line, length))
                lines = np.array([item[0][:3] for item in cluster["items"]])
                weights = np.array([item[1] for item in cluster["items"]])
                avg = (lines * weights[:, None]).sum(axis=0) / weights.sum()
                avg /= max(math.hypot(avg[0], avg[1]), 1e-8)
                cluster["ang"] = math.atan2(avg[0], avg[1])
                cluster["line"] = tuple(avg)
                cluster["pos"] = _line_position(avg, mid_x, mid_y, is_horiz)
                cluster["weight"] = float(weights.sum())
                break
        else:
            clusters.append({"items": [(line, length)], "ang": ang, "pos": pos, "line": line[:3], "weight": length})
    clusters.sort(key=lambda cluster: cluster["weight"], reverse=True)
    return clusters


def estimate_court_homography(bgr):
    """Fit a broadcast ITF court homography (court meters -> image pixels) when cleanly supported."""
    if bgr is None or bgr.size == 0:
        return None
    orig_h, orig_w = bgr.shape[:2]
    scale = 640.0 / max(orig_w, 1)
    nw, nh = 640, max(1, round(orig_h * scale))
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th_h = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11)))
    th_v = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1)))

    bright = (gray > 45).astype(np.uint8)
    mask_h = ((th_h > 10).astype(np.uint8) & bright) * 255
    mask_v = ((th_v > 10).astype(np.uint8) & bright) * 255
    ridge_any = ((mask_h > 0) | (mask_v > 0)).astype(np.float32)

    supp_h = np.clip(cv2.GaussianBlur(mask_h.astype(np.float32) / 255.0, (7, 7), 2.0) * 2.5, 0.0, 1.0)
    supp_v = np.clip(cv2.GaussianBlur(mask_v.astype(np.float32) / 255.0, (7, 7), 2.0) * 2.5, 0.0, 1.0)

    segs_h = cv2.HoughLinesP(mask_h, 1, np.pi / 180, threshold=45, minLineLength=45, maxLineGap=20)
    segs_v = cv2.HoughLinesP(mask_v, 1, np.pi / 180, threshold=40, minLineLength=38, maxLineGap=20)
    h_list = [seg for seg in (segs_h.reshape(-1, 4) if segs_h is not None else [])
              if abs(seg[3] - seg[1]) <= 0.14 * max(abs(seg[2] - seg[0]), 1)]
    v_list = [seg for seg in (segs_v.reshape(-1, 4) if segs_v is not None else [])
              if abs(seg[3] - seg[1]) > 0.50 * max(abs(seg[2] - seg[0]), 1)]

    h_clust = sorted(_cluster_lines(h_list, nw / 2, nh / 2, is_horiz=True, dist_thr=8.0, ang_thr=0.05)[:7],
                     key=lambda c: c["pos"])
    v_clust = sorted(_cluster_lines(v_list, nw / 2, nh / 2, is_horiz=False, dist_thr=10.0, ang_thr=0.08)[:9],
                     key=lambda c: c["pos"])
    if len(h_clust) < 2 or len(v_clust) < 2:
        return None

    h_samples = {k: np.column_stack([np.linspace(x0, x1, 20), np.full(20, y), np.ones(20)]) for k, y, x0, x1 in _H_DEFS}
    v_samples = {k: np.column_stack([np.full(22, x), np.linspace(y0, y1, 22), np.ones(22)]) for k, x, y0, y1 in _V_DEFS}
    interior_pts = np.column_stack([
        np.r_[np.linspace(2.0, 4.8, 6), np.linspace(6.1, 8.9, 6), np.linspace(2.0, 8.9, 8), np.linspace(2.0, 8.9, 8)],
        np.r_[np.full(12, 9.0), np.full(8, 2.7), np.full(8, 21.0)],
        np.ones(28),
    ])
    court_corners = np.array([[[0.0, 0.0], [COURT_WIDTH_M, 0.0], [COURT_WIDTH_M, COURT_LENGTH_M], [0.0, COURT_LENGTH_M]]],
                             dtype=np.float32)

    best, best_score = None, -1.0
    for hi in range(len(h_clust)):
        for hj in range(hi + 1, len(h_clust)):
            l_top, l_bot = h_clust[hi]["line"], h_clust[hj]["line"]
            for vi in range(len(v_clust)):
                for vj in range(vi + 1, len(v_clust)):
                    l_left, l_right = v_clust[vi]["line"], v_clust[vj]["line"]
                    tl, tr = _intersect(l_top, l_left), _intersect(l_top, l_right)
                    br, bl = _intersect(l_bot, l_right), _intersect(l_bot, l_left)
                    if any(pt is None for pt in (tl, tr, br, bl)):
                        continue
                    w_top, w_bot = tr[0] - tl[0], br[0] - bl[0]
                    if w_top < 40 or w_bot < w_top * 1.05:
                        continue
                    if bl[1] - tl[1] < 24 or br[1] - tr[1] < 24:
                        continue
                    pts_img = np.array([tl, tr, br, bl], dtype=np.float32)

                    for hk1, hk2 in _H_HYP_PAIRS:
                        y1, y2 = ITF_Y[hk1], ITF_Y[hk2]
                        for vk1, vk2 in _V_HYP_PAIRS:
                            x1, x2 = ITF_X[vk1], ITF_X[vk2]
                            pts_crt = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                            h_cand = cv2.getPerspectiveTransform(pts_crt, pts_img)
                            if abs(np.linalg.det(h_cand)) < 1e-7:
                                continue
                            corners = cv2.perspectiveTransform(court_corners, h_cand)[0]
                            w_fb, w_nb = corners[1, 0] - corners[0, 0], corners[2, 0] - corners[3, 0]
                            h_l, h_r = corners[3, 1] - corners[0, 1], corners[2, 1] - corners[1, 1]
                            if w_fb < 0.18 * nw or w_nb < max(0.38 * nw, w_fb * 1.12) or w_nb > nw * 1.9:
                                continue
                            if min(h_l, h_r) < 0.28 * nh or max(abs(corners[1, 1] - corners[0, 1]), abs(corners[2, 1] - corners[3, 1])) > 0.10 * nh:
                                continue
                            if corners[3, 0] - corners[0, 0] > -0.02 * nw or corners[2, 0] - corners[1, 0] < 0.02 * nw:
                                continue
                            if not (0.28 * nw <= 0.25 * corners[:, 0].sum() <= 0.72 * nw):
                                continue
                            if corners[:, 1].min() < 0.03 * nh or corners[:, 1].max() > 1.25 * nh:
                                continue

                            ip = (h_cand @ interior_pts.T).T
                            ip = ip[:, :2] / ip[:, 2:3]
                            in_ip = (ip[:, 0] >= 0) & (ip[:, 0] < nw) & (ip[:, 1] >= 0) & (ip[:, 1] < nh)
                            if in_ip.sum() < 12:
                                continue
                            int_noise = float(ridge_any[ip[in_ip, 1].astype(int), ip[in_ip, 0].astype(int)].mean())
                            if int_noise > 0.10:
                                continue

                            total_pts, hits, h_hit, v_hit = 0, 0.0, 0, 0
                            for arr in h_samples.values():
                                proj = (h_cand @ arr.T).T
                                proj = proj[:, :2] / proj[:, 2:3]
                                inside = (proj[:, 0] >= 0) & (proj[:, 0] < nw) & (proj[:, 1] >= 0) & (proj[:, 1] < nh)
                                if inside.sum() < 4:
                                    continue
                                vals = supp_h[proj[inside, 1].astype(int), proj[inside, 0].astype(int)]
                                total_pts += len(vals)
                                hits += float(vals.sum())
                                if vals.mean() > 0.30:
                                    h_hit += 1
                            for arr in v_samples.values():
                                proj = (h_cand @ arr.T).T
                                proj = proj[:, :2] / proj[:, 2:3]
                                inside = (proj[:, 0] >= 0) & (proj[:, 0] < nw) & (proj[:, 1] >= 0) & (proj[:, 1] < nh)
                                if inside.sum() < 4:
                                    continue
                                vals = supp_v[proj[inside, 1].astype(int), proj[inside, 0].astype(int)]
                                total_pts += len(vals)
                                hits += float(vals.sum())
                                if vals.mean() > 0.28:
                                    v_hit += 1
                            lines_hit = h_hit + v_hit
                            if total_pts < 60 or h_hit < 2 or v_hit < 3 or lines_hit < 6:
                                continue
                            score = (hits / total_pts) + 0.05 * lines_hit - 0.8 * int_noise
                            if score > best_score:
                                best_score = score
                                best = (h_cand, lines_hit, hits / total_pts, int_noise)

    if best is None or best[1] < 6 or best[2] < 0.34:
        return None
    h_scaled, lines_hit, support, int_noise = best
    h_full = np.diag([1.0 / scale, 1.0 / scale, 1.0]) @ h_scaled
    return CourtFit(h_full, int(lines_hit), round(float(support), 3), round(float(int_noise), 3))


def project_image_point_to_court(homography_inv, xy):
    """Map an image pixel (x, y) to ITF court coordinates (x_m, y_m)."""
    vec = homography_inv @ np.array([float(xy[0]), float(xy[1]), 1.0], dtype=np.float64)
    if abs(vec[2]) < 1e-6:
        return None
    x_m, y_m = vec[0] / vec[2], vec[1] / vec[2]
    if not (np.isfinite(x_m) and np.isfinite(y_m)) or abs(x_m) > 30.0 or abs(y_m) > 45.0:
        return None
    return [round(float(x_m), 2), round(float(y_m), 2)]


def project_court_lines(homography):
    """Project all 10 ITF court line segments into image pixel coordinates."""
    pts = np.array(ITF_LINE_SEGMENTS_M, dtype=np.float32).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(pts, homography).reshape(len(ITF_LINE_SEGMENTS_M), 2, 2)
    return np.round(projected, 1).tolist()


def hitter_ground_point(keypoints_2d, bbox_xyxy):
    """Estimate player ground contact point using projected ankles inside box bounds or box bottom-center."""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    la, ra = keypoints_2d.get("l_ankle"), keypoints_2d.get("r_ankle")
    if la is not None and ra is not None:
        ax = 0.5 * (la[0] + ra[0])
        ay = max(la[1], ra[1])
        if (x1 - 0.2 * w <= ax <= x2 + 0.2 * w) and (y1 + 0.55 * h <= ay <= y2 + 0.2 * h):
            return [round(float(ax), 1), round(float(ay), 1)]
    return [round(0.5 * (x1 + x2), 1), round(y2, 1)]


def build_court_telemetry(samples, frames_telemetry, contact_pos):
    """Run court-line homography across sampled frames and project in-court player trajectories."""
    fits = [estimate_court_homography(samples[f["sample_index"]].frame) for f in frames_telemetry]
    direct_indices = [i for i, fit in enumerate(fits) if fit is not None]
    required = max(2, len(frames_telemetry) // 3)
    if len(direct_indices) < required:
        for f in frames_telemetry:
            f["court"] = {"detected": False}
        return {
            "detected": False,
            "locked_frames": len(direct_indices),
            "total_frames": len(frames_telemetry),
            "reason": f"Only {len(direct_indices)}/{len(frames_telemetry)} sampled frames passed broadcast ITF court-line verification (non-broadcast angle or occluded lines).",
        }

    hitter_pts = []
    supports = []
    for pos, f in enumerate(frames_telemetry):
        fit = fits[pos]
        source = "direct"
        if fit is None:
            nearest = min(direct_indices, key=lambda idx: abs(idx - pos))
            fit = fits[nearest]
            source = "nearest_locked"
        else:
            supports.append(fit.support)
        try:
            h_inv = np.linalg.inv(fit.homography)
        except np.linalg.LinAlgError:
            f["court"] = {"detected": False}
            continue
        ground_px = hitter_ground_point(f["pose_mhr70"]["keypoints_2d"], f["hitter_bbox_xyxy"])
        hitter_m = project_image_point_to_court(h_inv, ground_px)
        others_m = []
        for other in f.get("other_person_bboxes", ()):
            ox1, oy1, ox2, oy2 = other["bbox_xyxy"]
            op_m = project_image_point_to_court(h_inv, (0.5 * (ox1 + ox2), oy2))
            if op_m is not None and -2.5 <= op_m[0] <= COURT_WIDTH_M + 2.5 and -4.5 <= op_m[1] <= COURT_LENGTH_M + 4.5:
                others_m.append(op_m)
        f["court"] = {
            "detected": hitter_m is not None,
            "source": source,
            "support": fit.support,
            "hitter_m": hitter_m,
            "ground_px": ground_px,
            "other_players_m": others_m,
            "lines_px": project_court_lines(fit.homography),
        }
        if hitter_m is not None:
            hitter_pts.append(hitter_m)

    distance_m = 0.0
    if len(hitter_pts) >= 2:
        pts_arr = np.asarray(hitter_pts, dtype=np.float64)
        distance_m = float(np.linalg.norm(np.diff(pts_arr, axis=0), axis=1).sum())
    contact_court = frames_telemetry[contact_pos].get("court", {}).get("hitter_m") if frames_telemetry else None
    side = None
    if contact_court is not None:
        side = "near" if contact_court[1] >= ITF_Y["net"] else "far"
    return {
        "detected": True,
        "standard": "ITF_10.97x23.77m",
        "width_m": COURT_WIDTH_M,
        "length_m": COURT_LENGTH_M,
        "net_y_m": ITF_Y["net"],
        "locked_frames": len(direct_indices),
        "total_frames": len(frames_telemetry),
        "mean_support": round(float(np.mean(supports)), 3) if supports else None,
        "distance_covered_m": round(distance_m, 2),
        "contact_pos_m": contact_court,
        "hitter_side": side,
    }
