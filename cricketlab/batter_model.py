"""Experimental player-conditioned shot and run heads on frozen, masked features."""
import numpy as np

SHOTS = ("cover_drive", "straight_drive", "cut", "pull", "defensive", "flick", "other")
RUNS = ("dot", "1_3", "four", "six", "wicket")
HORIZONS = (500, 300, 200, 100, 0)


def prefix(data, horizon):
    """Only selected rows enter aggregation. Features are packed at valid times."""
    times, valid = data["times"], data["valid"]
    cutoff = float(data["cutoff"]) - horizon
    if horizon < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid horizon or time order")
    n = int(np.searchsorted(times, cutoff - 1e-6))
    good = times[:n][valid[:n]]
    audit = dict(input_quality=float(len(good)/max(1,n)), frames=n, valid_frames=len(good),
                 last_ms=float(good[-1]) if len(good) else None,
                 feature_ms=float(data["latency"][n-1]) if n else 0.)
    if len(good) < 3 or len(good)*2 < n or cutoff-good[-1] > 180:
        return None, audit
    x = data["features"][:len(good)].astype(float)
    if not np.isfinite(x).all():
        return None, audit
    stance = x[:2].mean(0)
    recent = x[-2:].mean(0)
    return np.stack([stance, recent, recent-stance, x[-1]-x[-2]]), audit


def normalize(x, center):
    delta = x - center
    return (delta / np.maximum(1e-8, np.linalg.norm(delta, axis=-1, keepdims=True))).reshape(len(x), -1)/2


def kernel(x, y, players, gallery):
    same = (players[:, None] == gallery[None, :]) & (players[:, None] != "")
    return (x @ y.T) * (1. + same)


def fit(samples):
    if any(r["split"] != "train" for r, _ in samples):
        raise ValueError("Training only")
    rows, x = zip(*samples)
    center = np.mean(x, axis=0)
    gallery = normalize(np.array(x), center)
    players = np.array([r["player_id"] for r in rows])
    gram = kernel(gallery, gallery, players, players)
    distance = 1 - gallery @ gallery.T
    distance[players[:, None] == players[None, :]] = np.inf
    if not np.isfinite(distance.min(1)).all():
        raise ValueError("Need multiple players")
    model = dict(center=center, gallery=gallery, players=players,
                 threshold=np.quantile(distance.min(1), .95))
    for name, labels in (("shot_type", SHOTS), ("outcome", RUNS)):
        targets = np.array([r.get(name) for r in rows])
        mask = np.isin(targets, labels)
        y = (targets[mask, None] == np.array(labels)).astype(float)
        if not len(y):
            continue
        weights = np.zeros((len(x), len(labels)))
        weights[mask] = np.linalg.solve(gram[mask][:, mask]+.5*np.eye(len(y)), y-y.mean(0))
        model[name] = weights
        model[name+"_seen"] = y.sum(0)>0
    return model


def predict(model, x, player_id=""):
    if x is None:
        return {"status":"insufficient_evidence"}
    z = normalize(x[None], model["center"])
    sim = kernel(z, model["gallery"], np.array([player_id]), model["players"])
    distance = float(1 - (z @ model["gallery"].T).max())
    result = dict(personalized=bool(player_id and player_id in model["players"]),
                  ood_distance=distance, threshold=float(model["threshold"]),
                  status="out_of_distribution" if distance > model["threshold"] else "prediction_available")
    for name, labels in (("shot_type", SHOTS), ("outcome", RUNS)):
        if name in model:
            scores = (sim @ model[name])[0]
            scores[~model[name+"_seen"]] = -np.inf
            result["raw_"+name] = labels[scores.argmax()]
            if result["status"] == "prediction_available":
                result[name] = result["raw_"+name]
    return result
