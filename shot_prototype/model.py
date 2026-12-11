"""Training-only preprocessing, supervised contrastive learning, and calibration."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn.functional import normalize


EMBEDDING_DIM = 128


class EmbeddingProjector(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, 128), nn.GELU(), nn.Linear(128, EMBEDDING_DIM))

    def forward(self, features):
        return normalize(self.layers(features), dim=1)


def supervised_contrastive_loss(embeddings, labels, temperature=0.1):
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = (labels[:, None] == labels[None, :]) & ~diagonal
    logits = (embeddings @ embeddings.T) / temperature
    log_probabilities = logits - logits.masked_fill(diagonal, -torch.inf).logsumexp(1, keepdim=True)
    return -(log_probabilities.masked_fill(~positives, 0).sum(1) / positives.sum(1)).mean()


def fit_preprocessor(features, seed):
    scaler = StandardScaler().fit(features)
    scaled = scaler.transform(features)
    rank = min(256, np.linalg.matrix_rank(scaled), len(scaled) - 1)
    if rank < 1:
        raise ValueError("Training features have no variance")
    pca = PCA(n_components=int(rank), svd_solver="randomized", random_state=seed).fit(scaled)
    return scaler, pca


def train_head(reduced, labels, epochs, seed, device, geometry_weight):
    inputs = torch.as_tensor(reduced, dtype=torch.float32, device=device)
    targets = torch.as_tensor(labels, dtype=torch.long, device=device)
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    head = EmbeddingProjector(inputs.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
    for _ in range(epochs):
        for indices in torch.randperm(len(inputs), generator=generator, device=device).split(128):
            examples = inputs[indices].repeat((2, 1))
            examples += 0.03 * torch.randn(examples.shape, generator=generator, device=device)
            embedding = head(examples)
            loss = supervised_contrastive_loss(embedding, targets[indices].repeat(2))
            if geometry_weight:
                reference = normalize(examples, dim=1)
                loss = loss + geometry_weight * nn.functional.mse_loss(
                    embedding @ embedding.T, reference @ reference.T
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.cpu().eval()


def fit_projector(features, labels, epochs, seed, device="cpu", geometry_weight=0.0):
    scaler, pca = fit_preprocessor(features, seed)
    return scaler, pca, train_head(pca.transform(scaler.transform(features)), labels, epochs, seed, device,
                                   geometry_weight)


def project(pipeline, features):
    scaler, pca, head = pipeline
    inputs = torch.tensor(pca.transform(scaler.transform(features)), dtype=torch.float32)
    with torch.inference_mode():
        return np.ascontiguousarray(head(inputs).numpy(), dtype=np.float32)


def centroids(embeddings, labels):
    means = np.stack([embeddings[labels == label].mean(axis=0) for label in (0, 1)])
    lengths = np.linalg.norm(means, axis=1, keepdims=True)
    if np.any(lengths < 1e-8):
        raise ValueError("A class centroid has near-zero length")
    return means / lengths


def centroid_margin(embeddings, centers):
    similarities = embeddings @ centers.T
    return similarities[:, 1:2] - similarities[:, 0:1]


def fit_margin_calibrator(margins, labels, seed):
    """Calibrate confidence from grouped predictions at an equal class prior."""
    calibrator = LogisticRegression(class_weight="balanced", fit_intercept=False, random_state=seed)
    calibrator.fit(margins, labels)
    # The sign already expresses which centroid is closer. Constrain the slope
    # to preserve that direction. Weak or reversed fold evidence yields scores
    # very close to 0.5 on both sides of the decision boundary.
    calibrator.coef_[0, 0] = max(1e-6, calibrator.coef_[0, 0])
    return calibrator


def select_not_good_threshold(probabilities, labels, accepted):
    """Reduce false alarms while retaining at least 85% of grouped true detections."""
    baseline = accepted & (probabilities >= .5) & (labels == 0)
    if not baseline.any():
        return .5
    required = int(np.ceil(.85 * baseline.sum()))
    best = (0, .5)
    for threshold in np.unique(probabilities[(probabilities > .5) & accepted]):
        flagged = accepted & (probabilities >= threshold)
        if (flagged & baseline).sum() >= required:
            removed = int((accepted & (labels == 1) & (probabilities >= .5) & ~flagged).sum())
            if removed > best[0]:
                best = (removed, float(threshold))
    return best[1]


def grouped_folds(labels, groups, seed):
    for count in range(min(5, len(set(groups))), 1, -1):
        for offset in range(10):
            splitter = StratifiedGroupKFold(count, shuffle=True, random_state=seed + offset)
            folds = list(splitter.split(labels, labels, groups))
            if all(len(set(labels[train])) == 2 for train, _ in folds):
                return folds
    raise ValueError("Grouped calibration requires both labels across enough independent training groups")


def training_ood_threshold(train, k):
    within = train @ train.T
    np.fill_diagonal(within, -np.inf)
    kth = np.partition(within, -k, axis=1)[:, -k]
    return float(np.percentile(np.clip(1 - kth, 0, 2), 95))


def validation_distances(train, validation, k):
    # Small grouped folds can contain fewer than k+1 training points.
    k = min(k, len(train) - 1)
    cutoff = training_ood_threshold(train, k)
    query = validation @ train.T
    return np.clip(1 - np.partition(query, -k, axis=1)[:, -k], 0, 2) <= cutoff, cutoff


def fit_calibrated_model(features, labels, groups, epochs, seed, device="cpu", k=3, protect_good=False):
    folds = grouped_folds(labels, groups, seed)
    budgets = sorted({max(1, epochs // 4), max(1, epochs // 2), epochs})
    candidates = {
        (budget, weight): (np.empty((len(labels), 1)), np.zeros(len(labels), dtype=bool), [])
        for budget in budgets for weight in (0.0, 1.0, 4.0)
    }
    for train, validation in folds:
        scaler, pca = fit_preprocessor(features[train], seed)
        reduced = pca.transform(scaler.transform(features[train]))
        for (budget, weight), (margins, accepted, thresholds) in candidates.items():
            head = train_head(reduced, labels[train], budget, seed, device, weight)
            fold = (scaler, pca, head)
            reference = project(fold, features[train])
            queries = project(fold, features[validation])
            margins[validation] = centroid_margin(queries, centroids(reference, labels[train]))
            accepted[validation], cutoff = validation_distances(reference, queries, k)
            thresholds.append(cutoff)

    metrics = []
    for (budget, weight), (margins, accepted, thresholds) in candidates.items():
        predictions = margins[:, 0] >= 0
        correct = predictions == labels
        recall = [float((correct & accepted)[labels == label].mean()) for label in (0, 1)]
        raw_recall = [float(correct[labels == label].mean()) for label in (0, 1)]
        metrics.append({"epochs": budget, "geometry_weight": weight, "fold_ood_thresholds": thresholds,
                        "coverage": float(accepted.mean()), "recall_not_good": recall[0], "recall_good": recall[1],
                        "balanced_recall_including_rejected": float(np.mean(recall)),
                        "balanced_raw_recall": float(np.mean(raw_recall))})
    choice = max(metrics, key=lambda row: (row["balanced_recall_including_rejected"],
                                           row["balanced_raw_recall"], -row["epochs"], -row["geometry_weight"]))
    selected, weight = choice["epochs"], choice["geometry_weight"]
    margins, accepted, _ = candidates[selected, weight]
    calibrator = fit_margin_calibrator(margins, labels, seed)
    if protect_good:
        probabilities = calibrator.predict_proba(margins)[:, 0]
        threshold = select_not_good_threshold(probabilities, labels, accepted)
        before = accepted & (probabilities >= .5)
        after = accepted & (probabilities >= threshold)
        choice.update(not_good_probability_threshold=threshold, operating_point={
            "before": {"true_not_good": int((before & (labels == 0)).sum()),
                       "good_flagged_not_good": int((before & (labels == 1)).sum())},
            "after": {"true_not_good": int((after & (labels == 0)).sum()),
                      "good_flagged_not_good": int((after & (labels == 1)).sum())},
        })
    return fit_projector(features, labels, selected, seed, device, weight), calibrator, choice, metrics
