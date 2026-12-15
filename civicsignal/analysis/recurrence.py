# -*- coding: utf-8 -*-
"""Repeat-failure detection: did a *closed* problem come back?

This is the feature that separates CivicSignal from ordinary grievance
analytics.  Classification tells an administrator what a complaint is about;
this module tells them that the thing they already paid to fix is broken again.

Definition used here
--------------------
Given a cluster's interleaved stream of complaints and official resolutions, a
**recurrence episode** is recorded when all of the following hold:

1. The cluster had an official closure at time ``R``.
2. No complaint arrived during the grace period ``(R, R + grace_period_days]``.
   The quiet gap is what makes the closure credible; complaints that keep
   arriving the next day mean the ticket was closed on paper only, which is a
   *different* failure mode and is tracked separately as ``false_closures``.
3. A new complaint arrives at ``t`` with
   ``R + grace_period_days < t <= R + recurrence_window_days``.

A repeat arriving *after* the recurrence window is treated as a new, causally
unrelated problem rather than a relapse - this is exactly what prevents the
``temporal_split`` confounder in the evaluation corpus from being scored as a
recurring problem.

Two derived indicators matter to administrators:

``repeat_failure_rate``
    Fraction of this cluster's closures that were followed by a relapse.  A rate
    near 1.0 is a contractor or root-cause problem, not a workload problem.
``false_closure_rate``
    Fraction of closures where complaints never even paused - the ticket was
    marked resolved while the problem was still live.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import RecurrenceConfig
from ..schema import Complaint, RecurrenceEpisode


@dataclass
class RecurrenceReport:
    """Everything the ranking and summary layers need to know about relapses."""

    episodes: List[RecurrenceEpisode] = field(default_factory=list)
    n_closures: int = 0
    n_false_closures: int = 0
    n_late_returns: int = 0
    repeat_failure_rate: float = 0.0
    false_closure_rate: float = 0.0
    mean_days_to_recur: Optional[float] = None
    min_days_to_recur: Optional[float] = None
    citizen_recurrence_mentions: int = 0
    distinct_repeat_reporters: int = 0

    @property
    def is_recurring(self) -> bool:
        return bool(self.episodes)

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_episodes": len(self.episodes),
            "n_closures": self.n_closures,
            "n_false_closures": self.n_false_closures,
            "n_late_returns": self.n_late_returns,
            "repeat_failure_rate": round(self.repeat_failure_rate, 3),
            "false_closure_rate": round(self.false_closure_rate, 3),
            "mean_days_to_recur": (
                round(self.mean_days_to_recur, 2) if self.mean_days_to_recur is not None else None
            ),
            "min_days_to_recur": (
                round(self.min_days_to_recur, 2) if self.min_days_to_recur is not None else None
            ),
            "citizen_recurrence_mentions": self.citizen_recurrence_mentions,
            "distinct_repeat_reporters": self.distinct_repeat_reporters,
            "episodes": [e.to_dict() for e in self.episodes],
        }


def _closure_times(complaints: Sequence[Complaint]) -> List[datetime]:
    """Distinct closure moments in a cluster, collapsed to the day."""
    seen: Dict[str, datetime] = {}
    for complaint in complaints:
        if complaint.resolved_at is None:
            continue
        key = complaint.resolved_at.date().isoformat()
        current = seen.get(key)
        if current is None or complaint.resolved_at < current:
            seen[key] = complaint.resolved_at
    return sorted(seen.values())


def detect_recurrence(
    complaints: Sequence[Complaint],
    config: RecurrenceConfig,
    *,
    extra_closures: Optional[Sequence[datetime]] = None,
) -> RecurrenceReport:
    """Find repeat-failure episodes in one cluster's complaint stream."""
    report = RecurrenceReport()
    if not complaints:
        return report

    ordered = sorted(complaints, key=lambda c: c.created_at)
    arrival_times = [c.created_at for c in ordered]
    closures = _closure_times(ordered)
    if extra_closures:
        closures = sorted(set(closures) | set(extra_closures))
    report.n_closures = len(closures)

    grace = timedelta(days=config.grace_period_days)
    window = timedelta(days=config.recurrence_window_days)

    episode_index = 0
    for closure in closures:
        quiet_end = closure + grace
        deadline = closure + window
        # Complaints that arrived during the grace period -> closure not credible.
        during_grace = [t for t in arrival_times if closure < t <= quiet_end]
        if during_grace:
            report.n_false_closures += 1
            continue
        repeats = [c for c in ordered if quiet_end < c.created_at <= deadline]
        if not repeats:
            # Did it come back, but too late to call it a relapse?
            if any(t > deadline for t in arrival_times):
                report.n_late_returns += 1
            continue
        if len(repeats) < config.min_reports_per_episode:
            continue
        episode_index += 1
        first_repeat = repeats[0].created_at
        report.episodes.append(
            RecurrenceEpisode(
                episode_index=episode_index,
                resolved_at=closure,
                first_repeat_at=first_repeat,
                days_to_recur=(first_repeat - closure).total_seconds() / 86400.0,
                repeat_complaint_ids=[c.complaint_id for c in repeats],
            )
        )

    if report.n_closures:
        report.repeat_failure_rate = len(report.episodes) / report.n_closures
        report.false_closure_rate = report.n_false_closures / report.n_closures
    if report.episodes:
        gaps = [e.days_to_recur for e in report.episodes]
        report.mean_days_to_recur = float(np.mean(gaps))
        report.min_days_to_recur = float(np.min(gaps))
        repeat_ids = {cid for e in report.episodes for cid in e.repeat_complaint_ids}
        reporters = {
            c.citizen_id for c in ordered if c.complaint_id in repeat_ids and c.citizen_id
        }
        report.distinct_repeat_reporters = len(reporters)

    # Citizens often state the relapse explicitly; count it as corroboration.
    report.citizen_recurrence_mentions = sum(
        1
        for c in ordered
        if c.entities and (c.entities.get("recurrence_cue") or c.entities.get("prior_complaint"))
    )
    return report


def unresolved_load(
    complaints: Sequence[Complaint], config: RecurrenceConfig, as_of: datetime
) -> Dict[str, float]:
    """How much *currently open* pain a cluster carries.

    ``open_days_total`` is the integral of unresolved complaints over time - the
    quantity a municipality is actually accountable for - while
    ``oldest_open_days`` is the single worst ticket.
    """
    open_states = {"open", "in_progress", "reopened"}
    open_complaints = [c for c in complaints if c.status in open_states]
    if not open_complaints:
        return {
            "n_open": 0, "oldest_open_days": 0.0, "open_days_total": 0.0,
            "n_stale": 0, "stale_fraction": 0.0, "mean_open_days": 0.0,
        }
    ages = np.asarray(
        [(as_of - c.created_at).total_seconds() / 86400.0 for c in open_complaints],
        dtype=float,
    )
    stale = int((ages > config.stale_after_days).sum())
    return {
        "n_open": len(open_complaints),
        "oldest_open_days": float(ages.max()),
        "open_days_total": float(ages.sum()),
        "n_stale": stale,
        "stale_fraction": stale / len(open_complaints),
        "mean_open_days": float(ages.mean()),
    }


def resolution_effectiveness(
    complaints: Sequence[Complaint], report: RecurrenceReport
) -> Tuple[str, str]:
    """A plain-language verdict on how well this problem is being handled."""
    if report.n_closures == 0:
        return ("never_closed", "No closure has ever been recorded for this location.")
    if report.repeat_failure_rate >= 0.6:
        return (
            "repair_not_durable",
            f"{len(report.episodes)} of {report.n_closures} closures were followed by the "
            f"problem returning within "
            f"{report.mean_days_to_recur:.0f} days on average.",
        )
    if report.false_closure_rate >= 0.5:
        return (
            "closed_on_paper",
            f"{report.n_false_closures} of {report.n_closures} closures were filed while "
            "complaints were still arriving, suggesting the ticket was closed without work.",
        )
    if report.episodes:
        return (
            "partially_effective",
            f"Repairs hold for a while but the problem has returned {len(report.episodes)} "
            "time(s).",
        )
    return ("effective", "Closures at this location have held so far.")
