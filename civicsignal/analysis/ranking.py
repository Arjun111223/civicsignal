# -*- coding: utf-8 -*-
"""The Persistence Index Score (PIS): ranking problems for administrators.

A municipal officer can act on perhaps fifteen things this week.  Volume alone
is the wrong ordering - a busy market road generates complaints forever, while a
street light that has failed four times after four repairs generates few but
represents a real institutional failure.  PIS therefore combines six normalised
signals:

=========================  ====  =======================================================
Component                  w     What it captures
=========================  ====  =======================================================
``recurrence``             0.26  Sustained reporting: volume, distinct citizens, how
                                 many weeks of the span were active.
``repeat_failure``         0.24  Relapse after official closure, plus closures filed
                                 while complaints were still arriving.
``unresolved_time``        0.20  Accumulated open-complaint days and the oldest ticket.
``severity``               0.16  Harm if it stays broken, from the severity model.
``spatial_concentration``  0.07  A tight cluster is one actionable site; a diffuse one
                                 is a ward-wide programme.
``trend``                  0.07  Whether it is getting worse right now.
=========================  ====  =======================================================

Each component is mapped into ``[0, 1]`` with saturating transforms rather than
min-max scaling over the current batch, so a score means the same thing from one
week's run to the next - essential if the dashboard is to be trusted over time.
Components and weights are returned alongside the score so every ranking is
explainable and auditable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from ..config import RankingConfig


def _saturate(value: float, scale: float) -> float:
    """Diminishing-returns transform: ``0 -> 0``, ``scale -> ~0.63``, ``inf -> 1``."""
    if scale <= 0:
        return 0.0
    return float(1.0 - np.exp(-max(value, 0.0) / scale))


@dataclass
class PersistenceScore:
    total: float
    components: Dict[str, float]
    weights: Dict[str, float]

    def to_dict(self) -> Dict[str, object]:
        return {
            "persistence_index": round(self.total, 4),
            "components": {k: round(v, 4) for k, v in self.components.items()},
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
        }

    def top_drivers(self, n: int = 3) -> list:
        """The components contributing most to the score, for the summary text."""
        contributions = {
            key: self.components.get(key, 0.0) * self.weights.get(key, 0.0)
            for key in self.weights
        }
        return sorted(contributions.items(), key=lambda kv: -kv[1])[:n]


def compute_persistence_index(
    *,
    size: int,
    distinct_citizens: int,
    active_week_fraction: float,
    span_days: float,
    n_episodes: int,
    repeat_failure_rate: float,
    false_closure_rate: float,
    citizen_recurrence_mentions: int,
    open_days_total: float,
    oldest_open_days: float,
    stale_fraction: float,
    severity_score: float,
    radius_m: float,
    trend_slope: float,
    recency_days: float,
    config: RankingConfig,
) -> PersistenceScore:
    """Compute PIS from one cluster's measured features."""
    # --- recurrence: is this being reported persistently, by many people? ---
    recurrence = float(
        np.clip(
            0.45 * _saturate(size, 14.0)
            + 0.30 * _saturate(distinct_citizens, 8.0)
            + 0.25 * min(active_week_fraction * 1.25, 1.0),
            0.0, 1.0,
        )
    )

    # --- repeat failure: did closure fail to hold? --------------------------
    repeat_failure = float(
        np.clip(
            0.45 * _saturate(n_episodes, 1.6)
            + 0.30 * min(repeat_failure_rate, 1.0)
            + 0.15 * min(false_closure_rate, 1.0)
            + 0.10 * _saturate(citizen_recurrence_mentions, 6.0),
            0.0, 1.0,
        )
    )

    # --- unresolved time: accumulated municipal debt ------------------------
    unresolved = float(
        np.clip(
            0.50 * _saturate(open_days_total, 220.0)
            + 0.30 * _saturate(oldest_open_days, 45.0)
            + 0.20 * min(stale_fraction, 1.0),
            0.0, 1.0,
        )
    )

    # --- spatial concentration: one site, or a whole ward? ------------------
    concentration = float(np.clip(1.0 - _saturate(max(radius_m, 0.0), 450.0), 0.0, 1.0))

    # --- trend: worsening right now, discounted if it has gone quiet --------
    trend_component = float(np.clip(0.5 + 0.5 * np.tanh(trend_slope * 3.0), 0.0, 1.0))
    recency_discount = float(np.clip(1.0 - _saturate(max(recency_days - 14.0, 0.0), 60.0), 0.0, 1.0))
    trend_component *= recency_discount

    components = {
        "recurrence": recurrence,
        "repeat_failure": repeat_failure,
        "unresolved_time": unresolved,
        "severity": float(np.clip(severity_score, 0.0, 1.0)),
        "spatial_concentration": concentration,
        "trend": trend_component,
    }
    raw_weights = {
        "recurrence": config.w_recurrence,
        "repeat_failure": config.w_repeat_failure,
        "unresolved_time": config.w_unresolved_time,
        "severity": config.w_severity,
        "spatial_concentration": config.w_spatial_concentration,
        "trend": config.w_trend,
    }
    total_weight = sum(raw_weights.values()) or 1.0
    weights = {k: v / total_weight for k, v in raw_weights.items()}
    total = sum(components[k] * weights[k] for k in weights)
    return PersistenceScore(total=float(total), components=components, weights=weights)


def rank(scores: Sequence[PersistenceScore]) -> list:
    """Indices of ``scores`` ordered from most to least persistent."""
    return list(np.argsort([-s.total for s in scores]))
