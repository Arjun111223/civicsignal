# -*- coding: utf-8 -*-
"""Baselines that CivicSignal has to beat to be worth building.

These are not straw men.  ``ward_category`` and ``locality_category_month`` are
what municipal dashboards actually do today, and ``kmeans_oracle_k`` is given
the true number of problems - information the real system never has.  If the
fused approach cannot beat these, the extra machinery is not justified.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans

from ..schema import Complaint
from ..text.normalize import normalize_text


def _labels_from_groups(keys: Sequence[object], min_size: int) -> np.ndarray:
    """Turn group keys into cluster ids, sending undersized groups to noise."""
    buckets: Dict[object, List[int]] = defaultdict(list)
    for index, key in enumerate(keys):
        buckets[key].append(index)
    labels = np.full(len(keys), -1, dtype=int)
    next_id = 0
    for key in sorted(buckets, key=lambda k: str(k)):
        members = buckets[key]
        if len(members) < min_size:
            continue
        for index in members:
            labels[index] = next_id
        next_id += 1
    return labels


def ward_category(complaints: Sequence[Complaint], min_size: int = 5) -> np.ndarray:
    """Today's dashboard: one row per ward per issue category."""
    return _labels_from_groups(
        [(c.ward, c.predicted_category) for c in complaints], min_size
    )


def locality_category_month(complaints: Sequence[Complaint], min_size: int = 5) -> np.ndarray:
    """A slightly finer version of the same idea, with a monthly bucket."""
    return _labels_from_groups(
        [
            (c.reported_locality, c.predicted_category, c.created_at.strftime("%Y-%m"))
            for c in complaints
        ],
        min_size,
    )


def exact_text_dedup(complaints: Sequence[Complaint], min_size: int = 5) -> np.ndarray:
    """String matching - the approach a semantic system is meant to replace."""
    return _labels_from_groups(
        [normalize_text(c.text).lower() for c in complaints], min_size
    )


def kmeans_oracle_k(
    embeddings: np.ndarray, n_problems: int, *, seed: int = 0
) -> np.ndarray:
    """k-means on embeddings, *given the true number of problems*.

    Deliberately generous: it cannot mark anything as noise and it is told ``k``,
    which the real system has to infer.
    """
    model = KMeans(n_clusters=max(2, n_problems), n_init=10, random_state=seed)
    return model.fit_predict(np.asarray(embeddings))


def agglomerative_on_fused(
    fused_distance: np.ndarray, n_problems: int
) -> np.ndarray:
    """Average-linkage agglomerative clustering on the same fused metric.

    Isolates the contribution of HDBSCAN itself: same distances, different
    flat-clustering rule, and again told the true ``k``.
    """
    model = AgglomerativeClustering(
        n_clusters=max(2, n_problems), metric="precomputed", linkage="average"
    )
    return model.fit_predict(np.asarray(fused_distance))


BASELINES = {
    "ward_category": "Group by ward x category (current municipal dashboards)",
    "locality_category_month": "Group by locality x category x month",
    "exact_text_dedup": "Exact normalised-text duplicate matching",
    "kmeans_oracle_k": "k-means on embeddings, given the true number of problems",
    "agglomerative_oracle_k": "Average-linkage on the fused metric, given true k",
}
