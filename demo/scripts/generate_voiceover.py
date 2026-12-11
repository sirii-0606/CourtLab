"""Generate Microsoft Edge Neural TTS voiceover tracks and timing metadata for Remotion."""

import asyncio
import json
from pathlib import Path
import subprocess

import edge_tts
from imageio_ffmpeg import get_ffmpeg_exe


VOICE = "en-US-AndrewMultilingualNeural"
ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "public" / "audio"

SCENES = [
    {
        "id": "hook",
        "title": "The Problem",
        "text": (
            "Judging tennis mechanics from raw video is hard. "
            "Outcome labels alone miss flawed technique, and most vision models act like a black box."
        ),
    },
    {
        "id": "architecture",
        "title": "Dual-Stream 3D + Vision Pipeline",
        "text": (
            "Court Lab pairs frozen SAM 3D Body meshes with DINOv3 spatial and semantic features "
            "across preparation, load, contact, and follow-through, projecting every stroke into a 128-dimensional metric space."
        ),
    },
    {
        "id": "evaluation",
        "title": "Held-Out Evaluation & OOD Detection",
        "text": (
            "Across 132 held-out strokes, Court Lab plots embeddings on a 2D UMAP map, "
            "scores exact cosine distances to training references, and flags out-of-distribution clips automatically."
        ),
    },
    {
        "id": "studio_top",
        "title": "Interactive Explainability Studio",
        "text": (
            "Open any clip to inspect how the model sees the shot. "
            "Toggle the SAM 3D mesh, MHR70 skeleton, and DINOv3 patch norms, or compare raw and AI overlays side by side."
        ),
    },
    {
        "id": "studio_bottom",
        "title": "Kinematics & Tactical Court Projection",
        "text": (
            "Scrub the timeline to inspect wrist velocity peaks across stroke phases, "
            "explore temporal similarity matrices, and project player movement onto an ITF court."
        ),
    },
    {
        "id": "outro",
        "title": "Zero Fabrication",
        "text": (
            "Zero fabricated overlays. Every mesh, heatmap, and score comes straight from pipeline tensors. "
            "Explore Court Lab today."
        ),
    },
]


def probe_duration_sec(path: Path) -> float:
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-i", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in proc.stderr.splitlines():
        if "Duration:" in line:
            part = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
            hh, mm, ss = part.split(":")
            return int(hh) * 3600 + int(mm) * 60 + float(ss)
    raise RuntimeError(f"Could not determine duration for {path}")


async def synthesize_scene(scene: dict) -> dict:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    out_mp3 = AUDIO_DIR / f"{scene['id']}.mp3"
    for attempt in range(3):
        words = []
        try:
            async def _run():
                communicate = edge_tts.Communicate(scene["text"], VOICE, rate="+0%")
                with out_mp3.open("wb") as handle:
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            handle.write(chunk["data"])
                        elif chunk["type"] == "WordBoundary":
                            words.append({
                                "text": chunk["text"],
                                "offsetMs": round(chunk["offset"] / 10_000, 1),
                                "durationMs": round(chunk["duration"] / 10_000, 1),
                            })

            await asyncio.wait_for(_run(), timeout=25)
            if out_mp3.stat().st_size > 1000:
                break
        except (TimeoutError, asyncio.TimeoutError, OSError) as err:
            if attempt == 2:
                raise RuntimeError(f"Failed TTS for {scene['id']}: {err}") from err
            await asyncio.sleep(1)
    duration_sec = probe_duration_sec(out_mp3)
    return {
        "id": scene["id"],
        "title": scene["title"],
        "text": scene["text"],
        "audioFile": f"audio/{scene['id']}.mp3",
        "durationSec": round(duration_sec, 3),
        "words": words,
    }


async def main():
    results = []
    for scene in SCENES:
        meta = await synthesize_scene(scene)
        print(f"Generated {meta['audioFile']} ({meta['durationSec']:.2f}s, {len(meta['words'])} word markers)")
        results.append(meta)
    manifest = ROOT / "src" / "voiceover-manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"voice": VOICE, "scenes": results}, indent=2), encoding="utf-8")
    print(f"Wrote {manifest}")


if __name__ == "__main__":
    asyncio.run(main())
