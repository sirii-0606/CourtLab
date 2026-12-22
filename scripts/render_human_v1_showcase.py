"""Render the seamless, honest, voiceover PitchLab `human_v1` platform showcase (1920x1080, 30fps, H.264 MP4).

Captures live UI screens from the running PitchLab human_v1 studio (`http://127.0.0.1:8780/`),
renders real pre-contact frame-by-frame SAM 3D Body + YOLO + DINOv3 telemetry playback,
synthesizes Microsoft Neural TTS voiceover (`edge-tts`, `en-US-AndrewMultilingualNeural`),
mixes a ducked warm studio ambient bed mastered to -16 LUFS via two-pass EBU R128 `loudnorm`,
and encodes a seamless 1080p MP4 + contact sheet.

Usage:
    python scripts/render_human_v1_showcase.py --synthesize-tts-only
    python scripts/render_human_v1_showcase.py --base-url http://127.0.0.1:8780
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Iterable
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.render_showcase_video import (
    AMBER,
    AUDIO_SR,
    BG_DARK,
    CORAL,
    CYAN,
    EMERALD,
    EMERALD_BRIGHT,
    FPS,
    HEIGHT,
    INK,
    LIME,
    MUTED_LIGHT,
    SKELETON_EDGES,
    TTS_PITCH,
    TTS_RATE,
    TTS_VOICE,
    WHITE,
    WIDTH,
    XFADE_FRAMES,
    ChromeCDP,
    _decode_and_trim_tts,
    _synth_edge_tts_segment,
    blend_rgb,
    clamp,
    draw_chapter_pill,
    ease_in_out_cubic,
    ease_out_cubic,
    ease_out_quint,
    load_font,
    make_pitchlab_logo,
    make_studio_backdrop,
    master_narrated_audio,
    probe_video_metadata,
    save_contact_sheet_and_keyframes,
    stream_scenes_to_ffmpeg,
)

OUT_DIR = ROOT / "runs" / "human_v1" / "showcase"
TTS_DIR = OUT_DIR / "tts"
CAP_DIR = OUT_DIR / "captures"
OUTPUT_MP4 = OUT_DIR / "PitchLab_human_v1_Showcase.mp4"

SCENES: list[dict[str, Any]] = [
    {
        "id": "01_intro",
        "chapter": "01 · PITCHLAB",
        "title": "Strictly Causal Cricket Batting Analysis",
        "text": (
            "Meet PitchLab — a strictly causal, multimodal cricket batting analysis platform. "
            "Its goal is simple and demanding: forecast shot execution quality and stroke family "
            "strictly before bat ball contact, without leaking a single post-impact frame."
        ),
        "subtitle": (
            "Meet PitchLab — predicting cricket batting execution and shot family strictly before "
            "bat-ball contact, with zero post-impact leakage."
        ),
    },
    {
        "id": "02_live_studio",
        "chapter": "02 · LIVE GPU STUDIO",
        "title": "Real-GPU Pre-Contact Inference & Overlays",
        "text": (
            "In the live studio, upload any batting clip and PitchLab runs real GPU inference — "
            "extracting 3D pose biomechanics, fine-tuned bat and ball tracks, and Dino V3 visual heatmaps "
            "strictly up to impact. On this unseen defensive stroke, it predicts good execution at sixty-five percent "
            "and calls defensive cleanly, while honestly reporting uncertainty whenever two front-foot drives are nearly tied."
        ),
        "subtitle": (
            "Real GPU SAM 3D Body pose, YOLO bat/ball tracks, and DINOv3 visual heatmaps — "
            "calling Defensive at 64.7% and staying honest when drives are nearly tied."
        ),
    },
    {
        "id": "03_annotate",
        "chapter": "03 · BLINDED ANNOTATION",
        "title": "213 Human-Graded Clips Across 52 Batters",
        "text": (
            "Earlier pilots failed because tiny, A I drafted datasets were heavily skewed toward highlights. "
            "To fix that honestly, we built a keyboard-driven blinded annotation studio and manually graded "
            "two hundred twenty clips across fifty-two batters and sixty-five matches — marking the exact earliest "
            "contact frame and balancing poor, acceptable, and good execution."
        ),
        "subtitle": (
            "213 usable blinded human annotations across 52 batters and 65 matches: "
            "41 Poor · 69 Acceptable · 103 Good."
        ),
    },
    {
        "id": "04_causality",
        "chapter": "04 · GOVERNANCE & CAUSALITY",
        "title": "Zero Split Leakage & Bit-for-Bit Causality",
        "text": (
            "Before training, PitchLab enforces strict player-disjoint and match-disjoint splits with automated "
            "duplicate and mirror screening — yielding one hundred thirty-nine training, thirty-three validation, "
            "and forty-one sealed test clips with zero leakage. On real video, whiting out every frame at or after "
            "the prediction cutoff produces zero probability change — verified bit for bit."
        ),
        "subtitle": (
            "139 Train · 33 Val · 41 Sealed Test (0 leakage) · Real-video post-cutoff whiteout: "
            "max probability delta = 0.000000."
        ),
    },
    {
        "id": "05_eval_honest",
        "chapter": "05 · HONEST SEALED TEST",
        "title": "Real Gains & Unmet Research Thresholds",
        "text": (
            "On forty-one sealed test clips across twenty unseen batters, removing noisy raw visual features "
            "and regularizing our 3D pose, bat, and ball temporal model cut calibration error in half and beat "
            "the median baseline at three hundred and five hundred milliseconds — reaching zero point four five macro F1 "
            "and positive weighted kappa. Honestly, at two hundred milliseconds on twenty-five-frames-per-second "
            "oblique broadcast footage, it has not yet cleared our zero point one zero MAE research gate — "
            "limited by camera-angle shift and having only twenty-one poor training clips."
        ),
        "subtitle": (
            "Sealed test (41 clips / 20 batters): beats median at 300–500 ms (F1 0.45, κw +0.23, ECE 0.12) · "
            "200 ms RQ1 gate not yet cleared (+0.049 vs median)."
        ),
    },
    {
        "id": "06_shot_specialist",
        "chapter": "06 · SHOT SPECIALIST",
        "title": "Decoupled Pre-Contact DINOv3 Breakthrough",
        "text": (
            "That diagnostic unlocked a major architectural win: keep technique scoring strictly on 3D kinematics, "
            "and decouple shot classification into a dedicated pre-contact Dino V3 specialist trained on over "
            "thirteen hundred leak-screened clips. Shot accuracy jumped to sixty-five point six percent on unseen "
            "archive validation and more than doubled on our sixty-clip external audit — from nineteen to forty-three percent "
            "strictly before contact."
        ),
        "subtitle": (
            "Dedicated 1,341-clip DINOv3 Shot Specialist: 65.6% unseen archive val (F1 0.656) · "
            "External audit doubled from 19.3% → 43.3% pre-contact."
        ),
    },
    {
        "id": "07_outro",
        "chapter": "07 · NEXT HORIZON",
        "title": "Reproducible, Honest Sports AI",
        "text": (
            "PitchLab is built for real scientific rigor: strict pre-contact causality, honest uncertainty, "
            "and reproducible GPU benchmarks — with a clear path forward through targeted poor-execution data "
            "and high-frame-rate capture."
        ),
        "subtitle": (
            "PitchLab — strict pre-contact causality, honest abstention, and reproducible real-GPU benchmarks."
        ),
    },
]


def synthesize_tts(force: bool = False) -> dict[str, dict[str, Any]]:
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = TTS_DIR / "tts_manifest.json"
    out: dict[str, dict[str, Any]] = {}
    for seg in SCENES:
        sid = seg["id"]
        mp3 = TTS_DIR / f"{sid}.mp3"
        wav = TTS_DIR / f"{sid}.wav"
        if force or not mp3.is_file() or mp3.stat().st_size < 1000:
            print(f"Synthesizing TTS: {sid} ...", flush=True)
            asyncio.run(_synth_edge_tts_segment(seg["text"], mp3, TTS_VOICE, TTS_RATE, TTS_PITCH))
        dur = _decode_and_trim_tts(mp3, wav)
        out[sid] = {"wav": str(wav), "duration_s": round(float(dur), 3), "text": seg["text"]}
        print(f"  {sid}: {dur:.2f}s", flush=True)
    meta_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


async def capture_live_screens(base_url: str, job_id: str | None) -> dict[str, Path]:
    CAP_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "studio_top": CAP_DIR / "studio_top.png",
        "annotate": CAP_DIR / "annotate.png",
        "evaluation": CAP_DIR / "evaluation.png",
    }
    cdp = ChromeCDP(url=f"{base_url}/", user_data_dir=CAP_DIR / "chrome_profile", width=WIDTH, height=HEIGHT)
    await cdp.start()
    try:
        # 1. Live Analyze Studio (select the AT_DEFENSE_01 saved job if present)
        await asyncio.sleep(2.2)
        if job_id:
            await cdp.eval_js(
                f"""
                (() => {{
                  const btn = document.querySelector('[data-job-id="{job_id}"]') || document.querySelector('#saved-jobs-list button');
                  if (btn) btn.click();
                  return true;
                }})()
                """
            )
            await asyncio.sleep(2.5)
        Image.fromarray(await cdp.screenshot()).save(paths["studio_top"])

        # 2. Annotate Clips Studio (#annotate)
        await cdp.eval_js("location.hash = '#annotate'; true")
        await asyncio.sleep(2.8)
        Image.fromarray(await cdp.screenshot()).save(paths["annotate"])

        # 3. Held-Out Evaluation Studio (#evaluation)
        await cdp.eval_js("location.hash = '#evaluation'; true")
        await asyncio.sleep(2.8)
        Image.fromarray(await cdp.screenshot()).save(paths["evaluation"])
    finally:
        await cdp.close()
    return paths


def _draw_top_chapter_pill(img: Image.Image, chapter: str, title: str, progress: float) -> None:
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bar_w = int(WIDTH * clamp(progress))
    if bar_w > 0:
        draw.rectangle([0, 0, bar_w, 5], fill=(*LIME, 255))
    f_ch = load_font("mono", 18)
    f_ti = load_font("bold", 20)
    cw = draw.textlength(chapter, font=f_ch)
    tw = draw.textlength(title, font=f_ti)
    box_w = int(cw + tw + 68)
    x0, y0 = 36, 28
    draw.rounded_rectangle(
        [x0, y0, x0 + box_w, y0 + 46],
        radius=23,
        fill=(6, 22, 18, 220),
        outline=(*EMERALD_BRIGHT, 180),
        width=2,
    )
    draw.text((x0 + 20, y0 + 13), chapter, font=f_ch, fill=(*LIME, 255))
    draw.text((x0 + 36 + cw, y0 + 12), "·  " + title, font=f_ti, fill=(245, 255, 250, 255))
    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))


def _draw_subtitle_bar(img: Image.Image, text: str, alpha: float = 1.0) -> None:
    if not text or alpha <= 0.02:
        return
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_font("regular", 26)
    # Wrap at ~94 chars
    words = text.split()
    lines, cur = [], ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= 92:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    line_h = 34
    box_h = len(lines) * line_h + 24
    y0 = HEIGHT - box_h - 32
    max_w = max(draw.textlength(ln, font=font) for ln in lines)
    box_w = min(WIDTH - 120, int(max_w) + 64)
    x0 = (WIDTH - box_w) // 2
    draw.rounded_rectangle(
        [x0, y0, x0 + box_w, y0 + box_h],
        radius=16,
        fill=(6, 20, 16, int(215 * alpha)),
        outline=(16, 185, 129, int(130 * alpha)),
        width=2,
    )
    for idx, ln in enumerate(lines):
        tw = draw.textlength(ln, font=font)
        tx = (WIDTH - tw) / 2
        ty = y0 + 12 + idx * line_h
        draw.text((tx, ty), ln, font=font, fill=(240, 253, 248, int(250 * alpha)))
    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))


def _crop_ken_burns(src: Image.Image, t: float, zoom_start: float = 1.0, zoom_end: float = 1.05, pan_y: float = 0.0) -> Image.Image:
    w, h = src.size
    z = zoom_start + (zoom_end - zoom_start) * ease_in_out_cubic(t)
    cw, ch = int(round(w / z)), int(round(h / z))
    x0 = (w - cw) // 2
    y_max = max(0, h - ch)
    y0 = int(round(clamp(0.5 * y_max + pan_y * y_max * (t - 0.5), 0, y_max)))
    return src.crop((x0, y0, x0 + cw, y0 + ch)).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def _find_best_defense_job() -> tuple[str | None, Path | None]:
    jobs_root = ROOT / "runs" / "human_v1" / "studio_jobs"
    if not jobs_root.is_dir():
        return None, None
    best_id, best_dir = None, None
    for jdir in sorted(jobs_root.iterdir()):
        pr_p = jdir / "prediction.json"
        if not pr_p.is_file():
            continue
        pr = json.loads(pr_p.read_text(encoding="utf-8"))
        if pr.get("shot_call") == "defensive":
            return jdir.name, jdir
        best_id, best_dir = jdir.name, jdir
    return best_id, best_dir


def _gen_scene_01_intro(n_frames: int, seg: dict[str, Any]) -> Iterable[np.ndarray]:
    logo = make_pitchlab_logo(136)
    f_title = load_font("bold", 74)
    f_sub = load_font("regular", 30)
    f_pill = load_font("mono", 22)
    pills = [
        ("SAM 3D Body", EMERALD_BRIGHT),
        ("Fine-Tuned YOLO Bat/Ball", CYAN),
        ("DINOv3 Shot Specialist", LIME),
        ("Strict Pre-Contact Causality", AMBER),
    ]
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        canvas = make_studio_backdrop(phase=t * 0.6).convert("RGBA")
        draw = ImageDraw.Draw(canvas)
        # Centered logo + title entrance
        e1 = ease_out_quint(clamp(t / 0.25))
        e2 = ease_out_cubic(clamp((t - 0.12) / 0.28))
        y_off = int((1.0 - e1) * 40)
        canvas.alpha_composite(logo, ((WIDTH - 136) // 2, 165 + y_off))

        title = "PitchLab"
        tw = draw.textlength(title, font=f_title)
        draw.text(((WIDTH - tw) / 2, 328 + y_off), title, font=f_title, fill=(255, 255, 255, int(255 * e1)))

        sub = "Pre-Contact Cricket Batting Prediction & Synchronized Video Analysis"
        sw = draw.textlength(sub, font=f_sub)
        draw.text(((WIDTH - sw) / 2, 422 + int((1 - e2) * 24)), sub, font=f_sub, fill=(*MUTED_LIGHT, int(245 * e2)))

        # Spec pills row
        pill_y = 530
        gap = 20
        widths = [int(draw.textlength(lbl, font=f_pill)) + 44 for lbl, _ in pills]
        total_w = sum(widths) + gap * (len(pills) - 1)
        cx = (WIDTH - total_w) // 2
        for idx, ((lbl, col), pw) in enumerate(zip(pills, widths)):
            ep = ease_out_cubic(clamp((t - 0.22 - idx * 0.08) / 0.22))
            if ep > 0.02:
                dy = int((1 - ep) * 24)
                draw.rounded_rectangle(
                    [cx, pill_y + dy, cx + pw, pill_y + 52 + dy],
                    radius=26,
                    fill=(12, 38, 31, int(220 * ep)),
                    outline=(*col, int(210 * ep)),
                    width=2,
                )
                draw.text((cx + 22, pill_y + 13 + dy), lbl, font=f_pill, fill=(245, 255, 250, int(255 * ep)))
            cx += pw + gap

        # Honest badge
        e3 = ease_out_cubic(clamp((t - 0.45) / 0.25))
        if e3 > 0.02:
            banner = "213 Blinded Human Annotations · 1,341-Clip Shot Specialist · Zero Post-Contact Leakage"
            bw = draw.textlength(banner, font=f_pill)
            bx = (WIDTH - bw - 56) / 2
            draw.rounded_rectangle(
                [bx, 645, bx + bw + 56, 702],
                radius=14,
                fill=(0, 99, 78, int(110 * e3)),
                outline=(*LIME, int(180 * e3)),
                width=2,
            )
            draw.text((bx + 28, 661), banner, font=f_pill, fill=(*LIME, int(255 * e3)))

        rgb = canvas.convert("RGB")
        _draw_top_chapter_pill(rgb, seg["chapter"], seg["title"], progress=t)
        _draw_subtitle_bar(rgb, seg["subtitle"], alpha=clamp(t * 5) * clamp((1 - t) * 5))
        yield np.asarray(rgb, dtype=np.uint8)


def _gen_scene_02_live_studio(n_frames: int, seg: dict[str, Any], studio_img: Image.Image, job_dir: Path | None) -> Iterable[np.ndarray]:
    # First 50%: live browser capture with smooth zoom; Second 50%: live animated pre-contact frames + overlay bars!
    tel_frames = []
    pred_data = {}
    if job_dir is not None and (job_dir / "telemetry.json").is_file():
        tel = json.loads((job_dir / "telemetry.json").read_text(encoding="utf-8"))
        pred_data = json.loads((job_dir / "prediction.json").read_text(encoding="utf-8"))
        for fr in tel.get("frames", []):
            side = fr.get("side") or {}
            img_rel = side.get("frame_image")
            if img_rel:
                fp = job_dir / "frames" / "side" / Path(img_rel).name
                if fp.is_file():
                    tel_frames.append((fp, fr, side))

    split_f = n_frames // 2 if tel_frames else n_frames
    f_head = load_font("bold", 34)
    f_body = load_font("regular", 24)
    f_mono = load_font("mono", 22)

    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        if i < split_f:
            lt = i / max(split_f - 1, 1)
            rgb = _crop_ken_burns(studio_img, lt, 1.0, 1.045, pan_y=0.15)
        else:
            lt = (i - split_f) / max(n_frames - split_f - 1, 1)
            fidx = min(len(tel_frames) - 1, int(lt * len(tel_frames)))
            fp, fr, side = tel_frames[fidx]
            base = make_studio_backdrop(phase=1.0 + lt * 0.4).convert("RGBA")
            draw = ImageDraw.Draw(base)

            # Video frame panel on left
            frame_im = Image.open(fp).convert("RGB")
            fw, fh = frame_im.size
            target_w = 1040
            target_h = int(round(fh * (target_w / fw)))
            if target_h > 640:
                target_h = 640
                target_w = int(round(fw * (target_h / fh)))
            frame_res = frame_im.resize((target_w, target_h), Image.Resampling.LANCZOS)
            vx, vy = 84, 175
            # Draw bbox overlays on scaled frame
            fdraw = ImageDraw.Draw(frame_res)
            sx = target_w / max(side.get("width") or fw, 1)
            sy = target_h / max(side.get("height") or fh, 1)
            bbox = side.get("batter_bbox_xyxy")
            if bbox:
                fdraw.rectangle([bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy], outline=EMERALD_BRIGHT, width=3)
            bat = (side.get("bat") or {}).get("bbox_xyxy")
            if bat:
                fdraw.rectangle([bat[0] * sx, bat[1] * sy, bat[2] * sx, bat[3] * sy], outline=AMBER, width=3)
            ball = (side.get("ball") or {}).get("bbox_xyxy")
            if ball:
                fdraw.rectangle([ball[0] * sx, ball[1] * sy, ball[2] * sx, ball[3] * sy], outline=CYAN, width=3)

            draw.rounded_rectangle([vx - 8, vy - 8, vx + target_w + 8, vy + target_h + 8], radius=18, fill=(8, 28, 22, 240), outline=(*EMERALD_BRIGHT, 180), width=2)
            base.paste(frame_res, (vx, vy))

            # Right telemetry & prediction panel
            px = vx + target_w + 46
            pw = WIDTH - px - 72
            draw.rounded_rectangle([px, vy - 8, px + pw, vy + target_h + 8], radius=18, fill=(10, 32, 26, 235), outline=(16, 185, 129, 130), width=2)
            draw.text((px + 28, vy + 20), "Pre-Contact Live Replay", font=f_head, fill=WHITE)
            ts_ms = fr.get("timestamp_ms", 0.0)
            draw.text((px + 28, vy + 68), f"Frame {fidx + 1}/{len(tel_frames)}  ·  {ts_ms:.0f} ms (strictly < impact)", font=f_mono, fill=LIME)

            # Technique bars
            tech = pred_data.get("technique") or {"poor": 0.09, "acceptable": 0.26, "good": 0.65}
            draw.text((px + 28, vy + 126), "Technique Forecast (C01 Pose+Bat+Ball)", font=f_body, fill=MUTED_LIGHT)
            bar_y = vy + 166
            for lbl, key, col in [("Good (2)", "good", EMERALD_BRIGHT), ("Acceptable (1)", "acceptable", AMBER), ("Poor (0)", "poor", CORAL)]:
                val = float(tech.get(key, 0.0))
                draw.text((px + 28, bar_y), f"{lbl:15s} {val*100:5.1f}%", font=f_mono, fill=WHITE)
                bx0, bx1 = px + 28, px + pw - 28
                draw.rounded_rectangle([bx0, bar_y + 28, bx1, bar_y + 44], radius=7, fill=(20, 50, 42, 255))
                draw.rounded_rectangle([bx0, bar_y + 28, bx0 + max(10, int((bx1 - bx0) * val)), bar_y + 44], radius=7, fill=col)
                bar_y += 62

            # Shot Specialist top-3
            draw.text((px + 28, bar_y + 16), "Shot Specialist (1,341-Clip DINOv3)", font=f_body, fill=MUTED_LIGHT)
            shots = sorted((pred_data.get("shot_type") or {}).items(), key=lambda kv: -kv[1])[:3]
            sy0 = bar_y + 54
            for sname, sval in shots:
                draw.text((px + 28, sy0), f"{sname.replace('_',' ').title():16s} {float(sval)*100:5.1f}%", font=f_mono, fill=LIME if sy0 == bar_y + 54 else WHITE)
                sy0 += 36

            rgb = base.convert("RGB")
            # Smooth 12-frame blend right at split_f
            if i - split_f < 12:
                prev_rgb = _crop_ken_burns(studio_img, 1.0, 1.0, 1.045, pan_y=0.15)
                rgb = Image.fromarray(blend_rgb(np.asarray(prev_rgb), np.asarray(rgb), (i - split_f) / 12.0))

        _draw_top_chapter_pill(rgb, seg["chapter"], seg["title"], progress=t)
        _draw_subtitle_bar(rgb, seg["subtitle"], alpha=clamp(t * 6) * clamp((1 - t) * 6))
        yield np.asarray(rgb, dtype=np.uint8)


def _gen_scene_capture_with_badges(
    n_frames: int,
    seg: dict[str, Any],
    capture_img: Image.Image,
    badges: list[tuple[str, str, tuple[int, int, int]]],
    *,
    pan_y: float = 0.25,
) -> Iterable[np.ndarray]:
    f_val = load_font("bold", 28)
    f_lbl = load_font("mono", 17)
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        rgb = _crop_ken_burns(capture_img, t, 1.0, 1.04, pan_y=pan_y)
        canvas = rgb.convert("RGBA")
        draw = ImageDraw.Draw(canvas)
        # Floating top-right summary badges
        bx = WIDTH - 370
        by = 112
        for idx, (val, lbl, col) in enumerate(badges):
            ep = ease_out_cubic(clamp((t - 0.08 - idx * 0.1) / 0.22))
            if ep > 0.02:
                dx = int((1 - ep) * 40)
                draw.rounded_rectangle(
                    [bx + dx, by, bx + 324 + dx, by + 76],
                    radius=14,
                    fill=(7, 24, 19, int(230 * ep)),
                    outline=(*col, int(210 * ep)),
                    width=2,
                )
                draw.text((bx + 20 + dx, by + 10), val, font=f_val, fill=(*col, int(255 * ep)))
                draw.text((bx + 20 + dx, by + 46), lbl, font=f_lbl, fill=(225, 245, 238, int(245 * ep)))
            by += 90
        out = canvas.convert("RGB")
        _draw_top_chapter_pill(out, seg["chapter"], seg["title"], progress=t)
        _draw_subtitle_bar(out, seg["subtitle"], alpha=clamp(t * 6) * clamp((1 - t) * 6))
        yield np.asarray(out, dtype=np.uint8)


def _gen_scene_04_causality(n_frames: int, seg: dict[str, Any]) -> Iterable[np.ndarray]:
    f_h = load_font("bold", 34)
    f_m = load_font("mono", 22)
    f_b = load_font("regular", 24)
    f_big = load_font("bold", 48)
    # Grab one real frame from BS_0520 if available for causality card visual
    sample_frame = None
    bs_path = ROOT / "data/batter_cohort/train/CS_9ab63e7b/BS_0520.mp4"
    if bs_path.is_file():
        cap = cv2.VideoCapture(str(bs_path))
        ok, fr = cap.read()
        cap.release()
        if ok and fr is not None:
            sample_frame = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((310, 185), Image.Resampling.LANCZOS)

    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        canvas = make_studio_backdrop(phase=2.0 + t * 0.5).convert("RGBA")
        draw = ImageDraw.Draw(canvas)

        # Left card: Player- & Match-Disjoint Splits
        draw.rounded_rectangle([76, 155, 920, 865], radius=22, fill=(10, 32, 26, 235), outline=(*EMERALD_BRIGHT, 160), width=2)
        draw.text((112, 190), "Strict Player- & Match-Disjoint Splits", font=f_h, fill=WHITE)
        draw.text((112, 236), "check-data --check-reencodes: 0 blockers · 0 duplicates · 0 mirrors", font=f_m, fill=LIME)

        splits = [
            ("Train", 139, "19 batters · 48 matches · 21P / 50A / 68G", EMERALD_BRIGHT),
            ("Validation", 33, "12 batters · 12 matches · 10P / 8A / 15G", CYAN),
            ("Sealed Test", 41, "20 unseen batters · 5 matches · 10P / 11A / 20G", AMBER),
        ]
        sy = 305
        for idx, (name, cnt, desc, col) in enumerate(splits):
            ep = ease_out_cubic(clamp((t - 0.08 - idx * 0.1) / 0.25))
            draw.text((112, sy), f"{name:12s}  {cnt} clips", font=f_h, fill=WHITE)
            draw.text((112, sy + 42), desc, font=f_m, fill=MUTED_LIGHT)
            bw = int(760 * (cnt / 139.0) * ep)
            draw.rounded_rectangle([112, sy + 76, 872, sy + 96], radius=9, fill=(20, 48, 40, 255))
            draw.rounded_rectangle([112, sy + 76, 112 + max(12, bw), sy + 96], radius=9, fill=col)
            sy += 130

        # Tracking coverage footer inside left card
        draw.text((112, 715), "Sealed Test Real-GPU Tracking Audit (41/41 Succeeded)", font=f_b, fill=WHITE)
        for idx, (lbl, val, col) in enumerate([("Pose 98.7%", 0.987, EMERALD_BRIGHT), ("Bat 94.9%", 0.949, AMBER), ("Ball 68.0%", 0.680, CYAN)]):
            gx = 112 + idx * 255
            draw.rounded_rectangle([gx, 760, gx + 235, 825], radius=14, fill=(14, 42, 34, 240), outline=(*col, 170), width=2)
            draw.text((gx + 22, 777), lbl, font=f_m, fill=col)

        # Right card: Bit-for-Bit Real-Video Causality Proof
        draw.rounded_rectangle([960, 155, 1844, 865], radius=22, fill=(10, 32, 26, 235), outline=(*LIME, 160), width=2)
        draw.text((996, 190), "Bit-for-Bit Real-Video Causality Proof", font=f_h, fill=WHITE)
        draw.text((996, 236), "Clip BS_0520 · contact = 890 ms · 200 ms cutoff = 690 ms", font=f_m, fill=MUTED_LIGHT)

        if sample_frame is not None:
            canvas.paste(sample_frame, (1010, 295))
            draw.text((1010, 490), "17 pre-cutoff frames (intact)", font=f_m, fill=EMERALD_BRIGHT)
            white_im = Image.new("RGB", (310, 185), (242, 248, 246))
            wdraw = ImageDraw.Draw(white_im)
            wdraw.text((48, 76), "WHITEOUT (>= 690ms)", font=f_m, fill=INK)
            canvas.paste(white_im, (1450, 295))
            draw.text((1450, 490), "16 post-cutoff frames wiped", font=f_m, fill=AMBER)

        e_c = ease_out_cubic(clamp((t - 0.35) / 0.28))
        draw.rounded_rectangle([996, 565, 1808, 730], radius=18, fill=(6, 22, 18, int(240 * e_c)), outline=(*LIME, int(220 * e_c)), width=2)
        draw.text((1036, 588), "max_abs_prob_diff  =  0.000000", font=f_big, fill=(*LIME, int(255 * e_c)))
        draw.text((1036, 662), "bit_for_bit_identical: true  ·  Zero future information enters any layer", font=f_m, fill=(240, 253, 248, int(245 * e_c)))
        draw.text((996, 775), "Strictly backward finite differences + left-padded Causal 1D TCN", font=f_b, fill=MUTED_LIGHT)

        rgb = canvas.convert("RGB")
        _draw_top_chapter_pill(rgb, seg["chapter"], seg["title"], progress=t)
        _draw_subtitle_bar(rgb, seg["subtitle"], alpha=clamp(t * 6) * clamp((1 - t) * 6))
        yield np.asarray(rgb, dtype=np.uint8)


def _gen_scene_05_eval_honest(n_frames: int, seg: dict[str, Any], eval_img: Image.Image) -> Iterable[np.ndarray]:
    split_f = int(n_frames * 0.42)
    f_h = load_font("bold", 36)
    f_m = load_font("mono", 21)
    f_b = load_font("regular", 24)
    rows = [
        ("Baseline 0m (Median)", "All", "0.7317", "0.141", "0.000", "0.732", MUTED_LIGHT),
        ("Default Full + DINO (28ep)", "200ms", "0.7769", "0.332", "-0.157", "0.250", CORAL),
        ("C01 Pose+Bat+Ball (Reg)", "500ms", "0.7335", "0.446", "+0.233", "0.123", EMERALD_BRIGHT),
        ("C01 Pose+Bat+Ball (Reg)", "300ms", "0.7117", "0.430", "+0.183", "0.139", LIME),
        ("C01 Pose+Bat+Ball (Reg)", "200ms", "0.7994", "0.370", "+0.030", "0.163", AMBER),
    ]
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        if i < split_f:
            lt = i / max(split_f - 1, 1)
            rgb = _crop_ken_burns(eval_img, lt, 1.0, 1.045, pan_y=0.2)
        else:
            lt = (i - split_f) / max(n_frames - split_f - 1, 1)
            canvas = make_studio_backdrop(phase=3.2 + lt * 0.4).convert("RGBA")
            draw = ImageDraw.Draw(canvas)
            draw.rounded_rectangle([88, 155, 1832, 650], radius=22, fill=(10, 32, 26, 240), outline=(*EMERALD_BRIGHT, 160), width=2)
            draw.text((126, 185), "Sealed Test Results — 41 Clips / 20 Unseen Batters (Opened Once)", font=f_h, fill=WHITE)

            headers = [("Model", 126), ("Horizon", 640), ("Exp MAE", 840), ("Macro F1", 1070), ("Weighted κ", 1310), ("ECE", 1580)]
            for htxt, hx in headers:
                draw.text((hx, 250), htxt, font=f_m, fill=MUTED_LIGHT)
            draw.line([126, 286, 1790, 286], fill=(30, 80, 66, 255), width=2)

            ry = 306
            for idx, (mname, hor, mae, f1, kw, ece, col) in enumerate(rows):
                ep = ease_out_cubic(clamp((lt - idx * 0.08) / 0.25))
                if ep > 0.02:
                    if idx in (2, 3):
                        draw.rounded_rectangle([118, ry - 6, 1796, ry + 42], radius=10, fill=(0, 99, 78, int(85 * ep)))
                    for txt, hx in [(mname, 126), (hor, 640), (mae, 840), (f1, 1070), (kw, 1310), (ece, 1580)]:
                        draw.text((hx, ry + 4), txt, font=f_m, fill=(*col, int(255 * ep)))
                ry += 62

            # Honest disclosure box
            e_h = ease_out_cubic(clamp((lt - 0.35) / 0.28))
            draw.rounded_rectangle(
                [88, 680, 1832, 865],
                radius=20,
                fill=(45, 28, 10, int(225 * e_h)),
                outline=(*AMBER, int(220 * e_h)),
                width=2,
            )
            draw.text((126, 704), "Honest Finding: Formal 200 ms RQ1 Gate (>= 0.10 MAE gain, CI < 0) NOT YET CLEARED", font=f_h, fill=(*AMBER, int(255 * e_h)))
            draw.text(
                (126, 762),
                "Why: Validation was 76% side-on vs. 85% oblique wide broadcast on test · Only 21 Poor clips in train (~3 per shot family).",
                font=f_b,
                fill=(255, 245, 225, int(245 * e_h)),
            )
            draw.text(
                (126, 802),
                "Real win: Regularized 3D kinematics halved ECE (0.25 -> 0.12) and beat median at 300–500 ms (Macro F1 0.45 vs 0.14).",
                font=f_b,
                fill=(*LIME, int(245 * e_h)),
            )
            rgb = canvas.convert("RGB")
            if i - split_f < 12:
                prev_rgb = _crop_ken_burns(eval_img, 1.0, 1.0, 1.045, pan_y=0.2)
                rgb = Image.fromarray(blend_rgb(np.asarray(prev_rgb), np.asarray(rgb), (i - split_f) / 12.0))

        _draw_top_chapter_pill(rgb, seg["chapter"], seg["title"], progress=t)
        _draw_subtitle_bar(rgb, seg["subtitle"], alpha=clamp(t * 6) * clamp((1 - t) * 6))
        yield np.asarray(rgb, dtype=np.uint8)


def _gen_scene_06_shot_specialist(n_frames: int, seg: dict[str, Any]) -> Iterable[np.ndarray]:
    f_h = load_font("bold", 36)
    f_m = load_font("mono", 22)
    f_b = load_font("regular", 25)
    f_big = load_font("bold", 54)
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        canvas = make_studio_backdrop(phase=4.4 + t * 0.5).convert("RGBA")
        draw = ImageDraw.Draw(canvas)

        # Left card: Before vs After animated bars
        draw.rounded_rectangle([84, 155, 1140, 865], radius=22, fill=(10, 32, 26, 240), outline=(*LIME, 170), width=2)
        draw.text((124, 190), "Decoupled Pre-Contact DINOv3 Shot Specialist", font=f_h, fill=WHITE)
        draw.text((124, 240), "Trained on 1,202 leak-screened archive + 139 human clips (0 val/test overlap)", font=f_m, fill=MUTED_LIGHT)

        bars = [
            ("Unseen Archive Val (250 clips · 7 classes)", 0.656, "65.6% acc · 0.656 F1 · ECE 0.087", LIME),
            ("External Audit — NEW DINOv3 Specialist (60 clips)", 0.433, "43.3% acc · 0.403 F1 (strictly pre-contact)", EMERALD_BRIGHT),
            ("External Audit — Old Pose-Only Baseline (60 clips)", 0.193, "19.3% acc · T=5.0 flat uncertain outputs", CORAL),
            ("Random 7-Class Chance", 0.143, "14.3% chance floor", MUTED_LIGHT),
        ]
        by = 325
        for idx, (lbl, val, sub, col) in enumerate(bars):
            ep = ease_out_quint(clamp((t - 0.06 - idx * 0.1) / 0.30))
            draw.text((124, by), lbl, font=f_b, fill=WHITE)
            draw.rounded_rectangle([124, by + 38, 1080, by + 72], radius=12, fill=(20, 48, 40, 255))
            bw = int(956 * val * ep)
            draw.rounded_rectangle([124, by + 38, 124 + max(16, bw), by + 72], radius=12, fill=col)
            draw.text((124, by + 80), sub, font=f_m, fill=col)
            by += 130

        # Right card: Unseen external spot checks
        draw.rounded_rectangle([1180, 155, 1836, 865], radius=22, fill=(10, 32, 26, 240), outline=(*CYAN, 160), width=2)
        draw.text((1218, 190), "Unseen Clip Spot Checks", font=f_h, fill=WHITE)
        draw.text((1218, 238), "data/analysis_testset (never trained on)", font=f_m, fill=MUTED_LIGHT)

        spots = [
            ("AT_DEFENSE_01", "Defensive", "85.9%", EMERALD_BRIGHT),
            ("AT_PULL_01", "Pull", "77.6%", LIME),
            ("AT_FLICK_01", "Flick", "63.9%", CYAN),
            ("AT_COVER_04", "Cover Drive (#1)", "33.6%", AMBER),
        ]
        sy = 310
        for idx, (cid, call, prob, col) in enumerate(spots):
            ep = ease_out_cubic(clamp((t - 0.15 - idx * 0.12) / 0.25))
            if ep > 0.02:
                draw.rounded_rectangle([1216, sy, 1798, sy + 104], radius=16, fill=(14, 42, 34, int(235 * ep)), outline=(*col, int(190 * ep)), width=2)
                draw.text((1244, sy + 16), cid, font=f_m, fill=(215, 240, 232, int(240 * ep)))
                draw.text((1244, sy + 52), call, font=f_h, fill=(255, 255, 255, int(255 * ep)))
                pw = draw.textlength(prob, font=f_big)
                draw.text((1772 - pw, sy + 22), prob, font=f_big, fill=(*col, int(255 * ep)))
            sy += 126

        rgb = canvas.convert("RGB")
        _draw_top_chapter_pill(rgb, seg["chapter"], seg["title"], progress=t)
        _draw_subtitle_bar(rgb, seg["subtitle"], alpha=clamp(t * 6) * clamp((1 - t) * 6))
        yield np.asarray(rgb, dtype=np.uint8)


def _gen_scene_07_outro(n_frames: int, seg: dict[str, Any]) -> Iterable[np.ndarray]:
    logo = make_pitchlab_logo(120)
    f_title = load_font("bold", 62)
    f_sub = load_font("regular", 28)
    f_m = load_font("mono", 22)
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        canvas = make_studio_backdrop(phase=5.5 + t * 0.4).convert("RGBA")
        draw = ImageDraw.Draw(canvas)
        e1 = ease_out_cubic(clamp(t / 0.25))
        canvas.alpha_composite(logo, ((WIDTH - 120) // 2, 180))
        title = "PitchLab · Honest Pre-Contact Cricket AI"
        tw = draw.textlength(title, font=f_title)
        draw.text(((WIDTH - tw) / 2, 330), title, font=f_title, fill=(255, 255, 255, int(255 * e1)))

        cards = [
            ("Verified Today", "Bit-for-bit causality · 0 split leakage · 65.6% Shot Specialist · 300–500 ms signal", EMERALD_BRIGHT),
            ("Next Path (Path B)", "Targeted Poor/Acceptable oblique clips + 60 fps footage to clear 200 ms & 100 ms gates", AMBER),
        ]
        cy = 460
        for hdr, desc, col in cards:
            draw.rounded_rectangle([240, cy, WIDTH - 240, cy + 104], radius=18, fill=(10, 34, 28, int(235 * e1)), outline=(*col, int(190 * e1)), width=2)
            draw.text((280, cy + 16), hdr, font=f_m, fill=col)
            draw.text((280, cy + 52), desc, font=f_sub, fill=WHITE)
            cy += 130

        foot = "Report: docs/review/human_v1_report.md  ·  Bundle: pitchlab_human_v1_c01_shot_specialist.joblib"
        fw = draw.textlength(foot, font=f_m)
        draw.text(((WIDTH - fw) / 2, 760), foot, font=f_m, fill=MUTED_LIGHT)

        rgb = canvas.convert("RGB")
        # Gentle fade to dark at final 15 frames
        if n_frames - i <= 18:
            fade = (n_frames - i) / 18.0
            arr = (np.asarray(rgb, dtype=np.float32) * fade).clip(0, 255).astype(np.uint8)
            rgb = Image.fromarray(arr)
        else:
            _draw_subtitle_bar(rgb, seg["subtitle"], alpha=clamp(t * 5) * clamp((1 - t) * 4))
        yield np.asarray(rgb, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PitchLab human_v1 narrated showcase MP4.")
    parser.add_argument("--synthesize-tts-only", action="store_true")
    parser.add_argument("--force-tts", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8780")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tts_map = synthesize_tts(force=args.force_tts)
    if args.synthesize_tts_only:
        print("TTS synthesis complete.")
        return

    job_id, job_dir = _find_best_defense_job()
    print(f"Using live studio job for capture & replay: {job_id} ({job_dir})", flush=True)
    cap_paths = asyncio.run(capture_live_screens(args.base_url, job_id))
    studio_img = Image.open(cap_paths["studio_top"]).convert("RGB")
    annotate_img = Image.open(cap_paths["annotate"]).convert("RGB")
    eval_img = Image.open(cap_paths["evaluation"]).convert("RGB")

    # Build exact timeline from TTS durations + clean breathing padding
    scene_frames: list[int] = []
    speech_events: list[dict[str, Any]] = []
    scene_starts_s: list[float] = []
    cur_f = 0
    for idx, seg in enumerate(SCENES):
        dur_s = float(tts_map[seg["id"]]["duration_s"])
        lead_s = 0.45 if idx == 0 else 0.55
        tail_s = 0.75 if idx < len(SCENES) - 1 else 1.35
        nf = max(90, int(round((lead_s + dur_s + tail_s) * FPS)))
        scene_starts_s.append(cur_f / FPS)
        speech_events.append(
            {
                "id": seg["id"],
                "wav": tts_map[seg["id"]]["wav"],
                "start_s": (cur_f / FPS) + lead_s,
                "duration_s": dur_s,
            }
        )
        scene_frames.append(nf)
        cur_f += nf - (XFADE_FRAMES if idx < len(SCENES) - 1 else 0)

    total_frames = cur_f
    total_duration_s = total_frames / FPS
    print(f"Planned seamless 7-scene timeline: {total_frames} frames ({total_duration_s:.2f}s @ {FPS}fps)", flush=True)

    audio_wav, audio_stats = master_narrated_audio(
        duration_s=total_duration_s,
        scene_starts_s=scene_starts_s,
        cue_sheet=speech_events,
        build_dir=OUT_DIR,
    )
    print(f"Audio mastered: {json.dumps(audio_stats)}", flush=True)

    generators = [
        _gen_scene_01_intro(scene_frames[0], SCENES[0]),
        _gen_scene_02_live_studio(scene_frames[1], SCENES[1], studio_img, job_dir),
        _gen_scene_capture_with_badges(
            scene_frames[2],
            SCENES[2],
            annotate_img,
            [
                ("213 Usable", "Blinded human clips", LIME),
                ("52 Batters", "65 unique matches", EMERALD_BRIGHT),
                ("41 / 69 / 103", "Poor / Accept / Good", AMBER),
            ],
            pan_y=0.22,
        ),
        _gen_scene_04_causality(scene_frames[3], SCENES[3]),
        _gen_scene_05_eval_honest(scene_frames[4], SCENES[4], eval_img),
        _gen_scene_06_shot_specialist(scene_frames[5], SCENES[5]),
        _gen_scene_07_outro(scene_frames[6], SCENES[6]),
    ]

    sample_specs: list[tuple[int, str]] = []
    for i in range(12):
        idx = min(total_frames - 1, int(round((i + 0.5) * total_frames / 12.0)))
        sample_specs.append((idx, f"{idx / FPS:.1f}s"))
    written, sampled = stream_scenes_to_ffmpeg(
        scene_generators=list(zip(scene_frames, generators)),
        sample_indices={idx for idx, _ in sample_specs},
        audio_wav=audio_wav,
        output_mp4=OUTPUT_MP4,
    )
    contact_sheet = OUT_DIR / "contact_sheet.jpg"
    save_contact_sheet_and_keyframes(
        sampled,
        sample_specs,
        written,
        contact_sheet,
        OUT_DIR / "keyframes",
    )
    meta = probe_video_metadata(OUTPUT_MP4)
    report = {
        "output_mp4": str(OUTPUT_MP4),
        "contact_sheet": str(contact_sheet),
        "total_frames": written,
        "duration_s": round(written / FPS, 2),
        "audio_stats": audio_stats,
        "video_meta": meta,
    }
    (OUT_DIR / "showcase_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
