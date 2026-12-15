# -*- coding: utf-8 -*-
"""Evidence-backed summaries of a discovered persistent problem.

Design rule: **every sentence must be traceable to a measurement or a quoted
complaint.**  Nothing here paraphrases or embellishes.  An administrator acting
on a CivicSignal brief has to be able to defend it in a review meeting, so the
summary is assembled from measured quantities and verbatim citizen text, and
each quote is labelled with its complaint id, date and language.

Evidence selection is deliberately diversified rather than "top 3 by score":

* the **first report**, which establishes when the problem began;
* a **report filed after an official closure**, which is the direct evidence of
  repeat failure;
* the **most recent report**, which shows it is still live;
* and additional **cluster-representative** complaints - the ones closest to the
  centre of the cluster - chosen to cover languages the first three missed, so the
  brief shows the problem is reported across communities rather than by one
  persistent complainant.

Fringe complaints (high outlier score) are never quoted, because a mis-grouped
report quoted as evidence destroys trust in the whole brief.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..analysis.ranking import PersistenceScore
from ..analysis.recurrence import RecurrenceReport, resolution_effectiveness
from ..analysis.temporal import TemporalProfile
from ..data.geography import canonical_landmark
from ..schema import DEPARTMENT_BY_CATEGORY, Complaint
from ..text.normalize import strip_for_display

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}

#: Phrases are written without an article, because they are used both as the
#: head of a headline ("Recurring sewage overflow near ...") and inside a
#: sentence ("... complaints describe sewage overflow near ..."). An article
#: would make the first reading ungrammatical.
CATEGORY_PHRASES: Dict[str, str] = {
    "garbage_collection": "uncollected garbage",
    "illegal_dumping": "illegal dumping",
    "sewage_overflow": "sewage overflow",
    "drainage_waterlogging": "drainage failure and water-logging",
    "water_supply": "water supply failure",
    "water_leakage": "water pipeline leakage",
    "street_light": "non-functional street lighting",
    "road_pothole": "road damage and potholes",
    "stray_animals": "stray animal hazards",
    "public_toilet": "public toilet failures",
    "tree_hazard": "dangerous tree branches",
    "noise_construction": "construction noise violations",
}

RECOMMENDED_ACTIONS: Dict[str, str] = {
    "never_closed": (
        "No closure has ever been filed here. Assign an owner and set a dated "
        "commitment before the next review."
    ),
    "repair_not_durable": (
        "Repeated repairs are not holding. Order a root-cause inspection rather than "
        "another repeat of the same remedy, and review the contractor's warranty "
        "obligation for this site."
    ),
    "closed_on_paper": (
        "Closures were filed while complaints were still arriving. Audit these closure "
        "records and require photographic proof of work for this location."
    ),
    "partially_effective": (
        "Repairs work temporarily. Schedule preventive maintenance at an interval "
        "shorter than the observed relapse time."
    ),
    "effective": (
        "Closures have held so far. Keep monitoring; no escalation needed this cycle."
    ),
}


#: Landmark phrases already begin with their own preposition ("near the bus
#: stop", "in Lane 5"), so a headline must not prepend another one.
_PREPOSITIONS = ("near ", "beside ", "opposite ", "behind ", "in ", "at ",
                 "outside ", "on ", "by ")


def _starts_with_preposition(place: str) -> bool:
    lowered = place.lower()
    return any(lowered.startswith(word) for word in _PREPOSITIONS)


def _format_place(localities: Sequence[str], landmarks: Sequence[str], wards: Sequence[str]) -> str:
    place = canonical_landmark(landmarks[0]) if landmarks else ""
    locality = localities[0] if localities else ""
    ward = wards[0] if wards else ""
    parts = [part for part in (place, locality) if part]
    label = ", ".join(parts) if parts else (ward or "unmapped location")
    if ward and ward not in label:
        label += f" ({ward} ward)"
    return label


def select_evidence(
    complaints: Sequence[Complaint],
    *,
    recurrence: RecurrenceReport,
    outlier_scores: Optional[Sequence[float]] = None,
    max_items: int = 5,
    preferred_category: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Choose the quotes that justify the brief (see module docstring).

    ``preferred_category`` restricts the candidate pool to complaints of the
    cluster's dominant category.  Without it, a cluster that merged a pothole
    into a water-supply problem could be headlined "water supply failure" and
    then quote three complaints about potholes - which reads as a system that
    cannot be trusted, even though the grouping was only partly wrong.
    """
    if not complaints:
        return []
    ordered = sorted(complaints, key=lambda c: c.created_at)
    scores = {
        c.complaint_id: float(outlier_scores[i]) if outlier_scores is not None else 0.0
        for i, c in enumerate(complaints)
    }
    trustworthy = [c for c in ordered if scores.get(c.complaint_id, 0.0) < 0.75] or ordered
    if preferred_category:
        on_topic = [c for c in trustworthy if c.predicted_category == preferred_category]
        # Only narrow the pool if enough on-topic complaints remain to fill it.
        if len(on_topic) >= min(3, len(trustworthy)):
            trustworthy = on_topic

    picked: List[Complaint] = []
    reasons: Dict[str, str] = {}

    def add(complaint: Optional[Complaint], reason: str) -> None:
        if complaint is None:
            return
        if any(c.complaint_id == complaint.complaint_id for c in picked):
            return
        picked.append(complaint)
        reasons[complaint.complaint_id] = reason

    add(trustworthy[0], "first report at this location")

    repeat_ids = [cid for e in recurrence.episodes for cid in e.repeat_complaint_ids]
    if repeat_ids:
        lookup = {c.complaint_id: c for c in trustworthy}
        for cid in repeat_ids:
            if cid in lookup:
                add(lookup[cid], "filed after the problem was officially closed")
                break

    add(trustworthy[-1], "most recent report")

    # Remaining slots are filled from the *centre* of the cluster outwards.
    # Ordering the fill by outlier score matters: the complaints at the fringe of
    # a cluster are the ones most likely to have been grouped wrongly, and a
    # mis-grouped complaint quoted as corroboration discredits the whole brief.
    central = sorted(trustworthy, key=lambda c: scores.get(c.complaint_id, 0.0))

    covered = {c.language for c in picked}
    for complaint in central:
        if len(picked) >= max_items:
            break
        if complaint.language not in covered:
            add(
                complaint,
                "independent report in "
                f"{LANGUAGE_NAMES.get(complaint.language, complaint.language)}",
            )
            covered.add(complaint.language)

    for complaint in central:
        if len(picked) >= max_items:
            break
        add(complaint, "corroborating report")

    evidence: List[Dict[str, object]] = []
    for complaint in sorted(picked, key=lambda c: c.created_at):
        evidence.append(
            {
                "complaint_id": complaint.complaint_id,
                "date": complaint.created_at.date().isoformat(),
                "language": LANGUAGE_NAMES.get(complaint.language, complaint.language),
                "language_code": complaint.language,
                "status": complaint.status,
                "channel": complaint.channel,
                "locality": complaint.reported_locality,
                "text": strip_for_display(complaint.text, 240),
                "why_included": reasons[complaint.complaint_id],
            }
        )
    return evidence


def build_headline(
    *, category: str, localities: Sequence[str], landmarks: Sequence[str],
    wards: Sequence[str], recurrence: RecurrenceReport, n_open: int,
) -> str:
    phrase = CATEGORY_PHRASES.get(category, category.replace("_", " "))
    place = _format_place(localities, landmarks, wards)
    if recurrence.episodes:
        prefix = f"Recurring {phrase}"
    elif n_open > 0:
        prefix = f"Unresolved {phrase}"
    else:
        prefix = f"{phrase.capitalize()}"
    joiner = "" if _starts_with_preposition(place) else "at "
    return f"{prefix} {joiner}{place}"


def build_summary(
    *,
    complaints: Sequence[Complaint],
    category: str,
    localities: Sequence[str],
    landmarks: Sequence[str],
    wards: Sequence[str],
    languages: Dict[str, int],
    distinct_citizens: int,
    temporal: TemporalProfile,
    recurrence: RecurrenceReport,
    unresolved: Dict[str, float],
    score: PersistenceScore,
    radius_m: float,
    cohesion: float,
    category_mix: Optional[Dict[str, int]] = None,
    anomaly_reasons: Sequence[str] = (),
    as_of: Optional[datetime] = None,
) -> Dict[str, object]:
    """Assemble the full administrator brief for one problem cluster."""
    verdict, verdict_text = resolution_effectiveness(complaints, recurrence)
    place = _format_place(localities, landmarks, wards)
    language_phrase = ", ".join(
        f"{LANGUAGE_NAMES.get(code, code)} {count}"
        for code, count in sorted(languages.items(), key=lambda kv: -kv[1])
    )

    sentences: List[str] = []
    sentences.append(
        f"{len(complaints)} complaints from {distinct_citizens} distinct citizens describe "
        f"{CATEGORY_PHRASES.get(category, category.replace('_', ' '))} "
        f"{'' if _starts_with_preposition(place) else 'at '}{place}, "
        f"reported between {temporal.first_seen.date()} and {temporal.last_seen.date()} "
        f"({temporal.span_days:.0f} days)."
    )
    if radius_m <= 300:
        sentences.append(
            f"The reports arrive in more than one language ({language_phrase}) and fall within "
            f"{radius_m:.0f} m of one another, which is why they are treated as one problem "
            f"rather than {len(complaints)} separate tickets."
        )
    else:
        sentences.append(
            f"The reports arrive in more than one language ({language_phrase}) and describe the "
            f"same failure across a {radius_m:.0f} m stretch, so this is one corridor-level "
            f"problem rather than {len(complaints)} separate tickets - but the work order will "
            f"need to cover the whole stretch, not a single point."
        )
    if recurrence.episodes:
        sentences.append(
            f"The location has been officially closed {recurrence.n_closures} time(s) and the "
            f"problem returned after {len(recurrence.episodes)} of those closures, on average "
            f"{recurrence.mean_days_to_recur:.0f} days later "
            f"(fastest relapse: {recurrence.min_days_to_recur:.0f} days)."
        )
    elif recurrence.n_false_closures:
        sentences.append(
            f"{recurrence.n_false_closures} closure(s) were filed while complaints were still "
            f"arriving, so the resolution record for this location is not reliable."
        )
    elif recurrence.n_closures == 0:
        sentences.append("No closure has ever been recorded against this location.")

    if unresolved.get("n_open"):
        sentences.append(
            f"{int(unresolved['n_open'])} complaints are still open, the oldest for "
            f"{unresolved['oldest_open_days']:.0f} days, accumulating "
            f"{unresolved['open_days_total']:.0f} unresolved complaint-days."
        )
    if temporal.burst_count:
        sentences.append(
            f"Reporting comes in {temporal.burst_count} distinct burst(s), with "
            f"{temporal.active_week_fraction * 100:.0f}% of the weeks in this period active."
        )
    if temporal.seasonality_lag_weeks:
        sentences.append(
            f"Complaint volume repeats on a roughly {temporal.seasonality_lag_weeks}-week cycle, "
            f"suggesting a seasonal or scheduled driver."
        )
    if temporal.trend_slope > 0.08:
        sentences.append("Complaint volume is currently rising.")
    elif temporal.trend_slope < -0.08:
        sentences.append("Complaint volume is currently falling.")
    # Be explicit when the group is not clean: a merged cluster is a real outcome
    # and hiding it would let an officer act on a brief that is partly wrong.
    if category_mix:
        total = sum(category_mix.values())
        others = [
            (name, count) for name, count in sorted(category_mix.items(), key=lambda kv: -kv[1])
            if name != category and count >= max(2, int(0.08 * total))
        ]
        if others and total:
            share = category_mix.get(category, 0) / total
            if share < 0.85:
                described = ", ".join(
                    f"{count} about {CATEGORY_PHRASES.get(name, name.replace('_', ' '))}"
                    for name, count in others[:2]
                )
                sentences.append(
                    f"This location is not reported for one thing only: {described}. "
                    f"Treat the brief as covering the site, and check whether separate work "
                    f"orders are needed."
                )
    if anomaly_reasons:
        sentences.append(
            "Compared with other problems in the city, " + "; ".join(anomaly_reasons) + "."
        )

    drivers = ", ".join(
        f"{name.replace('_', ' ')} ({contribution:.2f})" for name, contribution in score.top_drivers(3)
    )
    sentences.append(f"Priority score {score.total:.2f}, driven mainly by {drivers}.")

    return {
        "headline": build_headline(
            category=category, localities=localities, landmarks=landmarks, wards=wards,
            recurrence=recurrence, n_open=int(unresolved.get("n_open", 0)),
        ),
        "narrative": " ".join(sentences),
        "verdict": verdict,
        "verdict_text": verdict_text,
        "recommended_action": RECOMMENDED_ACTIONS[verdict],
        "department": DEPARTMENT_BY_CATEGORY.get(category, "General Administration"),
        "cohesion": round(float(cohesion), 3),
        "generated_at": (as_of or datetime.now()).isoformat(timespec="seconds"),
    }
