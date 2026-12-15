# -*- coding: utf-8 -*-
"""The fused semantic + geographic + temporal distance, and the clusterer on it.

This module is where CivicSignal's research question lives.  Three complaints
can be "the same problem" only if they agree on *what* is wrong and *where* it
is wrong; whether they agree on *when* is a more subtle matter, because a
genuinely persistent problem is by definition spread over time.

The fused distance between complaints :math:`i` and :math:`j` is

.. math::
    d_{ij} = \\frac{\\alpha\\, d^{sem}_{ij} + \\beta\\, d^{geo}_{ij}
                    + \\gamma\\, d^{time}_{ij}}{\\alpha + \\beta + \\gamma}

with each component squashed into ``[0, 1]``:

* ``d_sem``  - cosine distance between multilingual embeddings, halved.
* ``d_geo``  - great-circle distance divided by ``geo_scale_km``, capped at 1.
* ``d_time`` - absolute day difference divided by ``time_scale_days``, capped at 1.

On top of the weighted sum there are **hard gates**.  A pair separated by more
than ``geo_gate_km`` is forced to distance 1.0 no matter how identical the
wording is, which is what defeats the *category confounder* (identical garbage
complaints in two different suburbs).  An analogous optional gate exists for
time.  Gates matter because a weighted average can always be overridden by a
very small value in another term; a gate cannot.

What the experiments actually showed
-----------------------------------
The original design hypothesis was that time should be kept *out* of the
identity metric, on the reasoning that a persistent problem is by definition
spread over time.  The measurements in :mod:`civicsignal.evaluation` contradicted
that, and the defaults follow the measurements:

* A **small soft temporal weight** helps (``gamma_time = 0.10``).  It is enough
  to break ties between complaints that are otherwise identical, and not enough
  to fragment a problem that runs for months.
* A **large soft temporal weight hurts badly** (``gamma = 0.60`` drops pair-F1
  from 0.69 to 0.58) because it splits long-running problems into episodes - the
  exact failure the original hypothesis predicted, just at a higher weight than
  expected.
* A **hard temporal gate works better than a large soft weight**.  Refusing to
  link complaints more than 60 days apart raised mean development pair-F1 from
  0.708 to 0.745, whereas pushing ``gamma`` up only lowered it.  A gate encodes
  "these cannot be the same incident" without penalising everything in between,
  which is the right shape for the claim being made.

So CivicSignal is still two-stage - geography and semantics establish *identity*,
and the temporal analysis in :mod:`civicsignal.analysis` establishes
*persistence* - but the identity metric does carry a light temporal component.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Optional, Sequence

import numpy as np

from ..config import ClusterConfig
from ..text.embeddings import cosine_distance_matrix
from .geo import geo_distance_matrix
from .hdbscan_impl import HDBSCAN as BuiltinHDBSCAN

LOGGER = logging.getLogger(__name__)

__all__ = ["FusedDistance", "FusedClusterer", "ClusteringOutcome", "days_since_epoch"]


def days_since_epoch(timestamps: Sequence[datetime]) -> np.ndarray:
    """Convert timestamps to float days relative to the earliest one."""
    if not len(timestamps):
        return np.zeros(0, dtype=np.float64)
    base = min(timestamps)
    return np.asarray(
        [(ts - base).total_seconds() / 86400.0 for ts in timestamps], dtype=np.float64
    )


@dataclass
class FusedDistance:
    """The fused matrix plus its components, kept for diagnostics and ablation."""

    fused: np.ndarray
    semantic: np.ndarray
    geographic_km: np.ndarray
    temporal_days: np.ndarray
    weights: Dict[str, float]
    gated_pair_fraction: float

    def component_summary(self) -> Dict[str, float]:
        upper = np.triu_indices_from(self.fused, k=1)
        return {
            "mean_semantic": float(self.semantic[upper].mean()),
            "mean_geo_km": float(self.geographic_km[upper].mean()),
            "mean_time_days": float(self.temporal_days[upper].mean()),
            "mean_fused": float(self.fused[upper].mean()),
            "gated_pair_fraction": round(self.gated_pair_fraction, 4),
        }


def build_fused_distance(
    embeddings: np.ndarray,
    latitudes: Sequence[float],
    longitudes: Sequence[float],
    day_offsets: Sequence[float],
    config: ClusterConfig,
) -> FusedDistance:
    """Assemble the fused distance matrix described in the module docstring."""
    semantic = cosine_distance_matrix(np.asarray(embeddings, dtype=np.float32))
    semantic = np.clip(semantic / 2.0, 0.0, 1.0).astype(np.float64)

    geo_km = geo_distance_matrix(latitudes, longitudes)
    days = np.asarray(day_offsets, dtype=np.float64)
    time_days = np.abs(days[:, None] - days[None, :])

    alpha = max(0.0, float(config.alpha_semantic))
    beta = max(0.0, float(config.beta_geo))
    gamma = max(0.0, float(config.gamma_time))
    total = alpha + beta + gamma
    if total <= 0:
        raise ValueError("at least one of alpha/beta/gamma must be positive")

    fused = alpha * semantic
    if beta > 0:
        fused = fused + beta * np.minimum(geo_km / max(config.geo_scale_km, 1e-9), 1.0)
    if gamma > 0:
        fused = fused + gamma * np.minimum(time_days / max(config.time_scale_days, 1e-9), 1.0)
    fused /= total

    # --- hard gates ------------------------------------------------------- #
    gate = np.zeros_like(fused, dtype=bool)
    if config.geo_gate_km and config.geo_gate_km > 0 and beta > 0:
        gate |= geo_km > config.geo_gate_km
    if config.time_gate_days and config.time_gate_days > 0:
        gate |= time_days > config.time_gate_days
    fused[gate] = 1.0
    np.fill_diagonal(fused, 0.0)

    upper = np.triu_indices_from(fused, k=1)
    gated_fraction = float(gate[upper].mean()) if upper[0].size else 0.0
    return FusedDistance(
        fused=fused, semantic=semantic, geographic_km=geo_km, temporal_days=time_days,
        weights={"alpha_semantic": alpha, "beta_geo": beta, "gamma_time": gamma},
        gated_pair_fraction=gated_fraction,
    )


@dataclass
class ClusteringOutcome:
    """Result of clustering, independent of which backend produced it."""

    labels: np.ndarray
    probabilities: np.ndarray
    outlier_scores: np.ndarray
    backend: str
    n_clusters: int
    noise_fraction: float
    distance: FusedDistance
    cluster_persistence: Dict[int, float] = field(default_factory=dict)

    def cohesion(self, cluster_id: int) -> float:
        """Mean within-cluster similarity (``1 - mean fused distance``)."""
        idx = np.flatnonzero(self.labels == cluster_id)
        if idx.size < 2:
            return 1.0
        block = self.distance.fused[np.ix_(idx, idx)]
        upper = np.triu_indices_from(block, k=1)
        return float(1.0 - block[upper].mean())

    def summary(self) -> Dict[str, object]:
        sizes = [int((self.labels == c).sum()) for c in range(self.n_clusters)]
        return {
            "backend": self.backend,
            "n_clusters": self.n_clusters,
            "noise_fraction": round(self.noise_fraction, 4),
            "cluster_sizes": sizes,
            "median_cluster_size": float(np.median(sizes)) if sizes else 0.0,
            **self.distance.component_summary(),
        }


class FusedClusterer:
    """Clusters complaints on the fused metric, with pluggable HDBSCAN backends.

    ``backend='auto'`` uses the implementation in
    :mod:`civicsignal.cluster.hdbscan_impl`, which is always available and was
    validated against scikit-learn's reference HDBSCAN.  ``'hdbscan'`` and
    ``'sklearn'`` use the respective libraries when installed, which is useful
    for independently reproducing the reported numbers.
    """

    def __init__(self, config: Optional[ClusterConfig] = None):
        self.config = config or ClusterConfig()

    # -- backend plumbing ----------------------------------------------------- #
    def _run_backend(self, fused: np.ndarray):
        wanted = self.config.backend
        if wanted in ("hdbscan", "auto_hdbscan"):
            try:  # pragma: no cover - optional dependency
                import hdbscan as hdbscan_lib

                model = hdbscan_lib.HDBSCAN(
                    min_cluster_size=self.config.min_cluster_size,
                    min_samples=self.config.min_samples,
                    metric="precomputed",
                    cluster_selection_method=self.config.cluster_selection_method,
                    cluster_selection_epsilon=self.config.cluster_selection_epsilon,
                )
                labels = model.fit_predict(fused)
                return (labels, model.probabilities_,
                        getattr(model, "outlier_scores_", 1.0 - model.probabilities_),
                        "hdbscan")
            except Exception as exc:
                if wanted == "hdbscan":
                    raise RuntimeError("backend='hdbscan' requested but unavailable") from exc

        if wanted == "sklearn":
            from sklearn.cluster import HDBSCAN as SkHDBSCAN  # noqa: N811

            model = SkHDBSCAN(
                min_cluster_size=self.config.min_cluster_size,
                min_samples=self.config.min_samples,
                metric="precomputed",
                cluster_selection_method=self.config.cluster_selection_method,
                cluster_selection_epsilon=self.config.cluster_selection_epsilon,
                copy=True,
            )
            labels = model.fit_predict(fused)
            probabilities = getattr(model, "probabilities_", np.ones(len(labels)))
            return labels, probabilities, 1.0 - probabilities, "sklearn"

        model = BuiltinHDBSCAN(
            min_cluster_size=self.config.min_cluster_size,
            min_samples=self.config.min_samples,
            cluster_selection_method=self.config.cluster_selection_method,
            cluster_selection_epsilon=self.config.cluster_selection_epsilon,
        ).fit(fused)
        result = model.result_
        assert result is not None
        return (result.labels, result.probabilities, result.outlier_scores, "builtin")

    # -- public API ------------------------------------------------------------ #
    def fit(
        self,
        embeddings: np.ndarray,
        latitudes: Sequence[float],
        longitudes: Sequence[float],
        day_offsets: Sequence[float],
    ) -> ClusteringOutcome:
        distance = build_fused_distance(
            embeddings, latitudes, longitudes, day_offsets, self.config
        )
        labels, probabilities, outliers, backend = self._run_backend(distance.fused)
        labels = np.asarray(labels, dtype=int)
        n_clusters = int(labels.max()) + 1 if labels.size and labels.max() >= 0 else 0
        LOGGER.info(
            "fused clustering (%s): %d clusters, %.1f%% noise, weights=%s",
            backend, n_clusters, 100 * float(np.mean(labels == -1)), distance.weights,
        )
        return ClusteringOutcome(
            labels=labels,
            probabilities=np.asarray(probabilities, dtype=float),
            outlier_scores=np.asarray(outliers, dtype=float),
            backend=backend,
            n_clusters=n_clusters,
            noise_fraction=float(np.mean(labels == -1)) if labels.size else 0.0,
            distance=distance,
        )
