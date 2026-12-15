# -*- coding: utf-8 -*-
"""Temporal pattern detection inside a complaint cluster.

Once complaints are grouped into a candidate problem, *time* is what separates a
one-off incident from a chronic failure.  For each cluster we compute:

``inter_arrival_days``
    Mean gap between consecutive complaints.  A chronic problem produces a
    steady trickle; a one-off produces a single spike and then silence.
``burst_count``
    Number of fixed-width windows whose complaint count is more than
    ``burst_z_threshold`` standard deviations above this cluster's own mean.
    Bursts are how a persistent problem announces each relapse.
``trend_slope``
    Ordinary-least-squares slope of weekly complaint counts, normalised by mean
    weekly volume, so it is comparable across clusters of different sizes.
``recency_days``
    Days since the most recent complaint.  A problem nobody has complained about
    for two months is not the administrator's most urgent item, however ugly its
    history.
``active_week_fraction``
    Share of weeks in the cluster's span that saw at least one complaint.  Over a
    comparable span this is the cleanest single discriminator between "chronic"
    (reports most weeks) and "episodic" (a burst, silence, another burst).  It
    says nothing on its own for a cluster whose whole span is under a week.
``seasonality_lag_weeks``
    Lag (in weeks) of the strongest autocorrelation peak, when the span is long
    enough to support the estimate.  Monsoon-driven problems show up here.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import RecurrenceConfig


@dataclass
class TemporalProfile:
    """Temporal fingerprint of one cluster."""

    n_events: int
    first_seen: datetime
    last_seen: datetime
    span_days: float
    recency_days: float
    inter_arrival_days: float
    inter_arrival_cv: float
    burst_count: int
    burst_peaks: List[str]
    trend_slope: float
    active_week_fraction: float
    seasonality_lag_weeks: Optional[int]
    weekly_counts: List[int]

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_events": self.n_events,
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "span_days": round(self.span_days, 2),
            "recency_days": round(self.recency_days, 2),
            "inter_arrival_days": round(self.inter_arrival_days, 2),
            "inter_arrival_cv": round(self.inter_arrival_cv, 3),
            "burst_count": self.burst_count,
            "burst_peaks": self.burst_peaks,
            "trend_slope": round(self.trend_slope, 4),
            "active_week_fraction": round(self.active_week_fraction, 3),
            "seasonality_lag_weeks": self.seasonality_lag_weeks,
            "weekly_counts": self.weekly_counts,
        }


def _weekly_counts(timestamps: Sequence[datetime], span_days: float) -> np.ndarray:
    if not len(timestamps):
        return np.zeros(0, dtype=int)
    base = min(timestamps)
    n_weeks = max(1, int(np.ceil(max(span_days, 1e-6) / 7.0)))
    counts = np.zeros(n_weeks, dtype=int)
    for ts in timestamps:
        index = int(((ts - base).total_seconds() / 86400.0) // 7)
        counts[min(index, n_weeks - 1)] += 1
    return counts


def _trend_slope(counts: np.ndarray) -> float:
    """Normalised OLS slope of the weekly series (+1 ~ doubling per week)."""
    if counts.size < 3:
        return 0.0
    x = np.arange(counts.size, dtype=float)
    x -= x.mean()
    denominator = float((x**2).sum())
    if denominator <= 0:
        return 0.0
    slope = float((x * (counts - counts.mean())).sum() / denominator)
    mean = float(counts.mean())
    return slope / mean if mean > 0 else 0.0


def _seasonality_lag(counts: np.ndarray, min_weeks: int) -> Optional[int]:
    """Lag of the strongest autocorrelation peak, or ``None`` if inconclusive."""
    if counts.size < max(8, min_weeks):
        return None
    series = counts.astype(float) - counts.mean()
    denominator = float((series**2).sum())
    if denominator <= 0:
        return None
    max_lag = min(counts.size // 2, 16)
    best_lag, best_value = None, 0.30  # require a reasonably strong peak
    for lag in range(2, max_lag + 1):
        value = float((series[:-lag] * series[lag:]).sum() / denominator)
        if value > best_value:
            best_lag, best_value = lag, value
    return best_lag


def profile_timeline(
    timestamps: Sequence[datetime],
    config: RecurrenceConfig,
    *,
    as_of: Optional[datetime] = None,
) -> TemporalProfile:
    """Compute the temporal fingerprint of a sorted or unsorted timestamp list."""
    if not len(timestamps):
        raise ValueError("profile_timeline needs at least one timestamp")
    ordered = sorted(timestamps)
    first, last = ordered[0], ordered[-1]
    reference = as_of or last
    span_days = (last - first).total_seconds() / 86400.0

    if len(ordered) > 1:
        gaps = np.asarray(
            [(b - a).total_seconds() / 86400.0 for a, b in zip(ordered, ordered[1:])],
            dtype=float,
        )
        mean_gap = float(gaps.mean())
        cv = float(gaps.std() / mean_gap) if mean_gap > 0 else 0.0
    else:
        mean_gap, cv = span_days, 0.0

    # Burst detection over fixed windows, judged against the cluster's own rate.
    window = max(1.0, config.burst_window_days)
    n_windows = max(1, int(np.ceil(max(span_days, window) / window)))
    window_counts = np.zeros(n_windows, dtype=int)
    for ts in ordered:
        index = int(((ts - first).total_seconds() / 86400.0) // window)
        window_counts[min(index, n_windows - 1)] += 1
    burst_peaks: List[str] = []
    burst_count = 0
    if n_windows >= 3 and window_counts.std() > 0:
        z = (window_counts - window_counts.mean()) / window_counts.std()
        for index in np.flatnonzero(z >= config.burst_z_threshold):
            burst_count += 1
            peak_start = first.fromordinal(
                first.toordinal() + int(index * window)
            )
            burst_peaks.append(peak_start.date().isoformat())

    weekly = _weekly_counts(ordered, span_days)
    active_fraction = float(np.mean(weekly > 0)) if weekly.size else 1.0

    return TemporalProfile(
        n_events=len(ordered),
        first_seen=first,
        last_seen=last,
        span_days=span_days,
        recency_days=(reference - last).total_seconds() / 86400.0,
        inter_arrival_days=mean_gap,
        inter_arrival_cv=cv,
        burst_count=burst_count,
        burst_peaks=burst_peaks,
        trend_slope=_trend_slope(weekly),
        active_week_fraction=active_fraction,
        seasonality_lag_weeks=_seasonality_lag(
            weekly, int(config.seasonality_min_span_days // 7)
        ),
        weekly_counts=[int(v) for v in weekly],
    )
