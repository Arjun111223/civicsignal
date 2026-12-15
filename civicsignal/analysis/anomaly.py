# -*- coding: utf-8 -*-
"""Anomaly detection at two levels.

**Complaint level** - the clustering already yields a GLOSH-style outlier score
per complaint.  A complaint that sits at the fringe of its cluster is often a
mis-grouped report, so the summary layer avoids quoting it as evidence.

**Cluster level** - an Isolation Forest over cluster *behaviour* features finds
problems whose dynamics are unlike anything else in the city: a location that
generates complaints in three languages at twice the city's relapse rate, or one
whose volume is exploding while everything around it is flat.  These are the
clusters worth a human looking at even if their raw volume is unremarkable, and
they are reported separately from the persistence ranking so that an
administrator can distinguish "biggest" from "strangest".
"""
from __future__ import annotations

import logging
from typing import Dict, List, Sequence

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)

#: Behaviour features used for cluster-level anomaly detection.
FEATURE_NAMES: Sequence[str] = (
    "size",
    "span_days",
    "inter_arrival_days",
    "burst_count",
    "trend_slope",
    "repeat_failure_rate",
    "false_closure_rate",
    "radius_m",
    "distinct_citizens_per_complaint",
    "language_entropy",
    "open_fraction",
    "severity_score",
)


def language_entropy(counts: Dict[str, int]) -> float:
    """Shannon entropy (base 2) of the language mix of a cluster.

    A problem reported in all three languages is usually a genuinely shared
    public nuisance rather than one society's private grievance.
    """
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    probabilities = np.asarray([v / total for v in counts.values() if v > 0], dtype=float)
    return float(-(probabilities * np.log2(probabilities)).sum())


def build_feature_matrix(records: Sequence[Dict[str, float]]) -> np.ndarray:
    """Stack per-cluster feature dictionaries into a matrix."""
    return np.asarray(
        [[float(record.get(name, 0.0)) for name in FEATURE_NAMES] for record in records],
        dtype=float,
    )


def score_cluster_anomalies(
    records: Sequence[Dict[str, float]], *, seed: int = 0, contamination: str | float = "auto"
) -> Dict[str, object]:
    """Return a normalised anomaly score in ``[0, 1]`` for each cluster.

    Higher means more unusual.  With fewer than 8 clusters an Isolation Forest is
    not meaningful, so a robust z-score over the same features is used instead
    and the fallback is reported explicitly.
    """
    if not records:
        return {"scores": [], "method": "none", "flagged": []}

    matrix = build_feature_matrix(records)
    scaled = StandardScaler().fit_transform(matrix)

    if matrix.shape[0] < 8:
        magnitude = np.abs(scaled).mean(axis=1)
        scores = _normalise(magnitude)
        method = "robust-zscore (too few clusters for Isolation Forest)"
    else:
        forest = IsolationForest(
            n_estimators=300, contamination=contamination, random_state=seed
        )
        forest.fit(scaled)
        # ``score_samples`` is higher for inliers; invert so higher = stranger.
        scores = _normalise(-forest.score_samples(scaled))
        method = "isolation-forest"

    threshold = float(np.percentile(scores, 85)) if len(scores) > 4 else 1.1
    flagged = [int(i) for i, value in enumerate(scores) if value >= threshold]
    LOGGER.info("cluster anomaly detection via %s: %d flagged", method, len(flagged))
    return {
        "scores": [float(v) for v in scores],
        "method": method,
        "flagged": flagged,
        "feature_names": list(FEATURE_NAMES),
    }


def _normalise(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-12:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def explain_anomaly(
    record: Dict[str, float], records: Sequence[Dict[str, float]], top_n: int = 3
) -> List[str]:
    """Name the features that make one cluster unusual, for the summary text."""
    matrix = build_feature_matrix(records)
    if matrix.shape[0] < 3:
        return []
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-9] = 1.0
    vector = np.asarray([float(record.get(name, 0.0)) for name in FEATURE_NAMES])
    z = (vector - mean) / std
    order = np.argsort(-np.abs(z))[:top_n]
    out: List[str] = []
    for index in order:
        if abs(z[index]) < 1.0:
            continue
        direction = "unusually high" if z[index] > 0 else "unusually low"
        out.append(f"{FEATURE_NAMES[index].replace('_', ' ')} is {direction} ({z[index]:+.1f} sd)")
    return out
