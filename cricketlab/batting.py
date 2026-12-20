"""Descriptive player history and separate, retrospective evidence for uploaded clips."""
from pathlib import Path
from statistics import median
import math

from .storage import read_json


def shot_call(probabilities):
    ranking = sorted(probabilities.items(), key=lambda pair: -pair[1])
    if len(ranking) < 2 or ranking[0][1] < .50 or ranking[0][1] - ranking[1][1] < .15:
        return None
    return ranking[0][0]


def impact_evidence(frames, impact):
    """Conservative 2D proximity + trajectory change. Never infer sweet spot or runs."""
    for view in ('side', 'front'):
        for i in range(2, len(frames)-2):
            if abs(frames[i]['timestamp_ms'] - impact) > 100:
                continue
            window = frames[i-2:i+3]
            if any(not 0 < b['timestamp_ms']-a['timestamp_ms'] <= 60 for a,b in zip(window,window[1:])):
                continue
            region = frames[i].get(view) or {}
            bat = region.get('bat') or {}
            box = region.get('batter_bbox_xyxy')
            if not box or bat.get('state')!='detected' or bat.get('confidence',0)<.4:
                continue
            balls = [(f.get(view) or {}).get('ball') or {} for f in window]
            if any(b.get('state')!='detected' or b.get('confidence',0)<.3 for b in balls):
                continue
            pts = [b['center_px'] for b in balls]
            x,y = pts[2]
            left,top,right,bottom = bat['bbox_xyxy']
            h = box[3]-box[1]
            if h<=0 or math.hypot(max(left-x,x-right,0),max(top-y,y-bottom,0)) > .035*h:
                continue
            if math.dist((x,y),((box[0]+box[2])/2,(box[1]+box[3])/2)) > h:
                continue
            steps = [(b[0]-a[0],b[1]-a[1]) for a,b in zip(pts,pts[1:])]
            if not all(.015*h < math.hypot(*d) < .8*h for d in steps):
                continue
            def cosine(a,b):
                return (a[0]*b[0]+a[1]*b[1])/(math.hypot(*a)*math.hypot(*b))
            if cosine(*steps[:2])>.8 and cosine(*steps[2:])>.8 and cosine(*steps[1:3])<.5:
                return dict(status='possible_contact', view=view, timestamp_ms=frames[i]['timestamp_ms'])
    return dict(status='unresolved')


def style_sample(telemetry, view):
    frames = [f for f in telemetry['frames'] if f['timestamp_ms'] < telemetry['contact_ms']]
    poses = [(f.get(view) or {}).get('pose') or {} for f in frames]
    valid = [p for p in poses if p.get('valid')]
    if len(valid)<max(5,len(frames)*.65):
        return {}
    sample = {}
    for key in ('head_displacement','stride_span','balance_offset','shoulder_hip_cos'):
        values = [abs(p[key]) for p in valid if p.get(key) is not None and math.isfinite(p[key])]
        if len(values)>=5:
            sample[key] = round(median(values),4)
    return sample


def compare_history(root: Path, meta, telemetry):
    """Compare only earlier completed, distinct uploads for an explicitly identified batter."""
    player = meta['player_id']
    if player == 'P_UPLOAD' or not player:
        return None
    view = 'side' if meta['has_side'] else 'front'
    current = style_sample(telemetry,view)
    seen = set(meta['video_hashes'])
    samples = []
    for path in sorted(root.glob('*/job.json')):
        try:
            other = read_json(path)
            if (other['status']!='complete' or other['player_id']!=player
                    or other['handedness']!=meta['handedness'] or not other['has_'+view]
                    or not other.get('video_hashes') or seen.intersection(other['video_hashes'])):
                continue
            prior = read_json(path.parent/'telemetry.json')
            if any(prior.get(k)!=telemetry.get(k) for k in ('backend','extractor_version','bundle_name')):
                continue
            if prior['headline_prediction']['status']!='prediction_available':
                continue
            sample = style_sample(prior,view)
            if sample:
                seen.update(other['video_hashes'])
                samples.append(sample)
        except (KeyError, ValueError, OSError, TypeError):
            continue
    metrics = {}
    for key,value in current.items():
        values = [s[key] for s in samples if key in s]
        if len(values)>=3:
            metrics[key] = dict(current=value, usual=round(median(values),4), count=len(values))
    return dict(player=player, view=view, count=len(samples), metrics=metrics)



def player_forecast(action, references, similarities, threshold):
    """Local estimate from independently reviewed, same-player training examples only."""
    if action.split != "unassigned" or action.player.player_id in ("P_UPLOAD", "unknown"):
        return None
    seen = {asset.sha256 for asset in action.cameras.values()}
    matches = []
    for ref, similarity in sorted(zip(references, similarities), key=lambda row: -row[1]):
        hashes = set(ref.get("camera_sha256", {}).values())
        if (not ref.get("reviewed") or ref["player_id"] != action.player.player_id
                or ref["action_id"] == action.action_id or ref["session_id"] == action.session_id
                or not hashes or hashes & seen or 1 - similarity > threshold
                or ref["technique_label"] not in ("good","acceptable","poor")
                or ref["contact_label"] not in ("clean","edge","miss","miscued")):
            continue
        seen.update(hashes)
        matches.append(ref)
        if len(matches)==5:
            break
    if len(matches)<5:
        return None
    quality = sum({"good":1, "acceptable":.5, "poor":0}[m["technique_label"]] for m in matches)/len(matches)
    clean = sum(m["contact_label"]=="clean" for m in matches)
    return dict(count=len(matches), technique_score=quality, clean_count=clean,
                result="good" if quality>=.5 else "bad")
