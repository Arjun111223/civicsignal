# -*- coding: utf-8 -*-
"""Metrics for grouping quality and persistent-problem discovery.

Standard clustering indices alone are not enough here, for two reasons.

First, **noise is a first-class outcome**.  A system that assigns every one-off
complaint to some cluster has not succeeded; it has destroyed the signal.  So we
score noise separately (``noise_precision`` / ``noise_recall``) instead of
letting ``-1`` act as one giant cluster.

Second, **the unit an administrator cares about is the problem, not the
complaint**.  Two systems can have identical ARI while one splits a chronic
problem into five fragments and the other merges five problems into one blob.
``match_problems`` therefore reports fragmentation and merging directly, and
``persistence_detection`` scores the thing the project actually promises: did we
find the problems that genuinely keep coming back?
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
)


# --------------------------------------------------------------------------- #
# Pair-level scoring
# --------------------------------------------------------------------------- #


def pair_counts(truth: np.ndarray, predicted: np.ndarray) -> Dict[str, int]:
    """Confusion counts over *pairs* of complaints.

    A pair is "linked" by the prediction only if both members share a real
    cluster id; a complaint marked noise is linked to nothing, which is the
    behaviour an operator expects.
    """
    truth = np.asarray(truth)
    predicted = np.asarray(predicted)
    n = truth.size
    tp = fp = fn = tn = 0
    for i in range(n - 1):
        same_truth = truth[i + 1 :] == truth[i]
        if truth[i] < 0:
            same_truth = np.zeros_like(same_truth, dtype=bool)
        same_pred = predicted[i + 1 :] == predicted[i]
        if predicted[i] < 0:
            same_pred = np.zeros_like(same_pred, dtype=bool)
        tp += int(np.sum(same_truth & same_pred))
        fp += int(np.sum(~same_truth & same_pred))
        fn += int(np.sum(same_truth & ~same_pred))
        tn += int(np.sum(~same_truth & ~same_pred))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def pair_prf(truth: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Pair-level precision / recall / F1 - the clearest grouping metric."""
    counts = pair_counts(truth, predicted)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "pair_precision": float(precision),
        "pair_recall": float(recall),
        "pair_f1": float(f1),
        **{k: float(v) for k, v in counts.items()},
    }


def noise_scores(truth: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """How well the system recognises genuinely unrelated one-off complaints."""
    truth_noise = np.asarray(truth) < 0
    pred_noise = np.asarray(predicted) < 0
    tp = int(np.sum(truth_noise & pred_noise))
    precision = tp / max(1, int(pred_noise.sum()))
    recall = tp / max(1, int(truth_noise.sum()))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "noise_precision": float(precision),
        "noise_recall": float(recall),
        "noise_f1": float(f1),
        "predicted_noise_fraction": float(pred_noise.mean()),
        "true_noise_fraction": float(truth_noise.mean()),
    }


def clustering_scores(truth: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Index-based clustering quality on the complaints that have a true problem.

    Predicted noise inside the labelled subset is expanded into unique singleton
    ids, so failing to group a complaint is penalised as a miss rather than
    rewarded by lumping all misses together.
    """
    truth = np.asarray(truth)
    predicted = np.asarray(predicted)
    labelled = truth >= 0
    y_true = truth[labelled]
    y_pred = predicted[labelled].copy()
    if y_pred.size:
        next_id = int(y_pred.max()) + 1 if y_pred.max() >= 0 else 0
        for index in np.flatnonzero(y_pred < 0):
            y_pred[index] = next_id
            next_id += 1
    if y_true.size == 0:
        return {"ari": 0.0, "nmi": 0.0, "homogeneity": 0.0, "completeness": 0.0, "v_measure": 0.0}
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(y_true, y_pred)
    return {
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "v_measure": float(v_measure),
    }


# --------------------------------------------------------------------------- #
# Problem-level matching
# --------------------------------------------------------------------------- #


@dataclass
class ProblemMatching:
    """Optimal one-to-one assignment between true problems and clusters."""

    gt_to_cluster: Dict[int, int]
    iou: Dict[int, float]
    detected: List[int]
    fragmentation: float
    merging: float
    detection_rate: float
    mean_iou: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "detection_rate": round(self.detection_rate, 4),
            "mean_iou": round(self.mean_iou, 4),
            "fragmentation": round(self.fragmentation, 4),
            "merging": round(self.merging, 4),
            "n_detected": len(self.detected),
        }


def match_problems(
    truth: np.ndarray, predicted: np.ndarray, *, iou_threshold: float = 0.5
) -> ProblemMatching:
    """Hungarian matching of true problems to predicted clusters by IoU.

    ``fragmentation`` is the average number of predicted clusters a single true
    problem is split across; ``merging`` is the average number of true problems
    packed into one predicted cluster.  Both are 1.0 for a perfect system.
    """
    truth = np.asarray(truth)
    predicted = np.asarray(predicted)
    true_ids = [int(t) for t in sorted(set(truth.tolist())) if t >= 0]
    pred_ids = [int(p) for p in sorted(set(predicted.tolist())) if p >= 0]
    if not true_ids:
        return ProblemMatching({}, {}, [], 0.0, 0.0, 0.0, 0.0)
    if not pred_ids:
        return ProblemMatching({}, {t: 0.0 for t in true_ids}, [], 0.0, 0.0, 0.0, 0.0)

    iou_matrix = np.zeros((len(true_ids), len(pred_ids)), dtype=float)
    for i, t in enumerate(true_ids):
        truth_mask = truth == t
        for j, p in enumerate(pred_ids):
            pred_mask = predicted == p
            intersection = int(np.sum(truth_mask & pred_mask))
            if intersection == 0:
                continue
            union = int(np.sum(truth_mask | pred_mask))
            iou_matrix[i, j] = intersection / union

    rows, cols = linear_sum_assignment(-iou_matrix)
    gt_to_cluster: Dict[int, int] = {}
    iou: Dict[int, float] = {t: 0.0 for t in true_ids}
    for row, col in zip(rows, cols):
        if iou_matrix[row, col] > 0:
            gt_to_cluster[true_ids[row]] = pred_ids[col]
            iou[true_ids[row]] = float(iou_matrix[row, col])

    detected = [t for t in true_ids if iou[t] >= iou_threshold]

    fragments: List[int] = []
    for t in true_ids:
        clusters = {int(p) for p in predicted[truth == t] if p >= 0}
        fragments.append(max(1, len(clusters)))
    merges: List[int] = []
    for p in pred_ids:
        problems = {int(t) for t in truth[predicted == p] if t >= 0}
        merges.append(max(1, len(problems)))

    return ProblemMatching(
        gt_to_cluster=gt_to_cluster,
        iou=iou,
        detected=detected,
        fragmentation=float(np.mean(fragments)),
        merging=float(np.mean(merges)),
        detection_rate=len(detected) / len(true_ids),
        mean_iou=float(np.mean(list(iou.values()))),
    )


# --------------------------------------------------------------------------- #
# Persistence detection
# --------------------------------------------------------------------------- #


def cluster_majority_problem(
    truth: np.ndarray, predicted: np.ndarray, cluster_id: int
) -> Tuple[Optional[int], float, float]:
    """Which true problem dominates a predicted cluster.

    Returns ``(problem_label, purity, coverage)`` where *purity* is the share of
    the cluster's complaints belonging to that problem and *coverage* is the
    share of that problem's complaints captured by this cluster.
    """
    members = np.asarray(truth)[np.asarray(predicted) == cluster_id]
    if members.size == 0:
        return None, 0.0, 0.0
    labelled = members[members >= 0]
    if labelled.size == 0:
        return None, 0.0, 0.0
    values, counts = np.unique(labelled, return_counts=True)
    best = int(values[int(np.argmax(counts))])
    hits = int(counts.max())
    purity = hits / members.size
    total = int(np.sum(np.asarray(truth) == best))
    coverage = hits / total if total else 0.0
    return best, float(purity), float(coverage)


def persistence_detection(
    truth: np.ndarray,
    predicted: np.ndarray,
    *,
    gt_persistent_by_label: Dict[int, bool],
    predicted_persistent_by_cluster: Dict[int, bool],
    min_purity: float = 0.5,
    min_coverage: float = 0.3,
) -> Dict[str, float]:
    """Score the project's actual promise: finding problems that keep returning.

    The two numbers answer the two questions an administrator asks, and they are
    deliberately measured in different units:

    **Precision** (per flagged cluster) - *"when CivicSignal tells me a location
    has a recurring problem, how often is that true?"*  A flagged cluster counts
    as correct when at least ``min_purity`` of its complaints come from one true
    problem and that problem is genuinely persistent.

    **Recall** (per true problem) - *"of the problems that really do keep coming
    back, how many did it surface?"*  A persistent problem counts as found when
    some flagged cluster is dominated by it and captures at least
    ``min_coverage`` of its complaints.

    Measuring precision over clusters and recall over problems is what keeps
    fragmentation honest: splitting one chronic problem into three briefs cannot
    earn triple credit on recall, and merging unrelated problems into one brief
    is punished by the purity requirement on precision.
    """
    truth = np.asarray(truth)
    predicted = np.asarray(predicted)

    tp = fp = 0
    found: Dict[int, bool] = {}
    for cluster, flagged in predicted_persistent_by_cluster.items():
        if not flagged:
            continue
        problem, purity, coverage = cluster_majority_problem(truth, predicted, cluster)
        if (
            problem is not None
            and purity >= min_purity
            and gt_persistent_by_label.get(problem, False)
        ):
            tp += 1
            if coverage >= min_coverage:
                found[problem] = True
        else:
            fp += 1

    persistent_labels = [label for label, flag in gt_persistent_by_label.items() if flag]
    fn = sum(1 for label in persistent_labels if not found.get(label, False))
    recalled = len(persistent_labels) - fn

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = recalled / len(persistent_labels) if persistent_labels else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "persistence_precision": float(precision),
        "persistence_recall": float(recall),
        "persistence_f1": float(f1),
        "persistence_tp_clusters": float(tp),
        "persistence_fp_clusters": float(fp),
        "persistence_problems_found": float(recalled),
        "persistence_problems_missed": float(fn),
        "n_true_persistent_problems": float(len(persistent_labels)),
    }


def precision_at_k(
    ranked_cluster_ids: Sequence[int],
    truth: np.ndarray,
    predicted: np.ndarray,
    gt_persistent_by_label: Dict[int, bool],
    k_values: Sequence[int] = (5, 10, 15),
    min_purity: float = 0.5,
) -> Dict[str, float]:
    """Precision@K of the ranking - exactly what an administrator reads first."""
    out: Dict[str, float] = {}
    verdicts: Dict[int, bool] = {}
    for cluster in ranked_cluster_ids:
        problem, purity, _coverage = cluster_majority_problem(truth, predicted, cluster)
        verdicts[cluster] = bool(
            problem is not None
            and purity >= min_purity
            and gt_persistent_by_label.get(problem, False)
        )
    for k in k_values:
        head = list(ranked_cluster_ids)[:k]
        out[f"precision_at_{k}"] = (
            sum(1 for c in head if verdicts.get(c, False)) / len(head) if head else 0.0
        )
    return out


def summarise_all(
    truth: np.ndarray,
    predicted: np.ndarray,
    *,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """All grouping metrics in one dictionary, for the ablation tables."""
    matching = match_problems(truth, predicted, iou_threshold=iou_threshold)
    out: Dict[str, float] = {}
    out.update(clustering_scores(truth, predicted))
    out.update(pair_prf(truth, predicted))
    out.update(noise_scores(truth, predicted))
    out.update(matching.to_dict())
    out["n_clusters"] = float(len({int(p) for p in predicted if p >= 0}))
    return out
