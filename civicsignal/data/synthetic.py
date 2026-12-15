# -*- coding: utf-8 -*-
"""Generation of a labelled, multilingual civic-complaint corpus.

Real grievance exports cannot be redistributed and almost never carry the label
CivicSignal actually needs - *which complaints describe the same underlying
persistent problem*.  This module synthesises a corpus that does, so the system
can be evaluated quantitatively rather than by eyeballing clusters.

Problem archetypes
------------------
``recurring``
    A real persistent failure: several complaint bursts, each followed by an
    official resolution, each followed by the problem coming back.  These are
    the positives the whole system exists to find.
``unresolved``
    A continuously reported problem that was never closed at all.  Also a
    positive, but with a different temporal signature (no reopen cycle).
``one_off``
    A genuine cluster of complaints about a single event that got fixed and
    stayed fixed.  A *negative*: it must not be ranked as persistent.

Deliberate confounders
----------------------
The research question is whether semantics, geography and time *together*
separate a genuinely recurring problem from a pile of unrelated complaints.  To
make that question non-trivial the generator injects three adversarial patterns:

``category_confounder``
    Two different problems, same category, overlapping in time, far apart in the
    city (e.g. garbage in Kothrud and garbage in Wagholi the same week).
    Semantics + time alone merge them; only geography separates them.
``colocation_confounder``
    Two different problems at the *same* street corner in the same weeks
    (e.g. a pothole and a dead street light at one chowk).  Geography alone
    merges them; only semantics separates them.
``temporal_split``
    Same place, same category, but two causally unrelated episodes separated by
    months with a clean closure in between.  Semantics + geography alone merge
    them; only time separates them.

Every complaint carries ``gt_problem_id``/``gt_is_persistent``, so clustering
quality and persistence detection can both be scored.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import DataConfig
from ..schema import DEPARTMENT_BY_CATEGORY, ISSUE_CATEGORIES, Complaint, ResolutionEvent
from .geography import LANDMARKS, LOCALITIES, Locality, offset_point
from .templates import (
    BASE_SEVERITY,
    CHANNELS,
    DURATION_CLAUSES,
    DURATION_UNITS,
    IMPACT_CLAUSES,
    NO_ACTION_CLAUSES,
    NOISE_TEMPLATES,
    RECURRENCE_CLAUSES,
    SINGULAR_DURATION_CLAUSES,
    TEMPLATES,
    URGENCY_CLAUSES,
)

LOGGER = logging.getLogger(__name__)

_TIDY_RE = re.compile(r"\s+([,.;:।])")
_SPACE_RE = re.compile(r"[ 	]{2,}")
_COMMA_RE = re.compile(r",\s*,")


def _tidy(text: str) -> str:
    """Collapse the artefacts of template slot filling."""
    out = _SPACE_RE.sub(" ", text)
    out = _TIDY_RE.sub(r"\g<1>", out)
    out = _COMMA_RE.sub(",", out)
    return out.strip()

SEVERITY_ORDER = ("low", "moderate", "high", "critical")


@dataclass
class ProblemSpec:
    """Blueprint of one ground-truth problem before complaints are sampled."""

    problem_id: str
    category: str
    locality: Locality
    anchor_lat: float
    anchor_lon: float
    spread_m: float
    archetype: str  # recurring | unresolved | one_off
    start_day: float
    span_days: float
    n_complaints: int
    n_episodes: int
    confounder_role: str = ""
    #: Identifies the two problems that form one planted adversarial pair.
    #: Partners are *not* adjacent in problem-id order, so the evaluation must
    #: reconstruct pairs from this id rather than by position.
    confounder_pair_id: str = ""

    @property
    def is_persistent(self) -> bool:
        return self.archetype in {"recurring", "unresolved"}


@dataclass
class Corpus:
    """Generated corpus plus its metadata."""

    complaints: List[Complaint]
    resolutions: List[ResolutionEvent]
    problems: List[ProblemSpec]
    config: DataConfig
    stats: Dict[str, object] = field(default_factory=dict)

    # -- convenience ------------------------------------------------------- #
    @property
    def texts(self) -> List[str]:
        return [c.text for c in self.complaints]

    def ground_truth_labels(self) -> np.ndarray:
        """Integer labels per complaint; ``-1`` for one-off noise complaints."""
        mapping: Dict[str, int] = {}
        labels: List[int] = []
        for complaint in self.complaints:
            pid = complaint.gt_problem_id
            if pid is None:
                labels.append(-1)
            else:
                labels.append(mapping.setdefault(pid, len(mapping)))
        return np.asarray(labels, dtype=int)

    def persistent_problem_ids(self) -> List[str]:
        return [p.problem_id for p in self.problems if p.is_persistent]

    def save(self, directory: str | Path) -> Dict[str, Path]:
        import pandas as pd

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths: Dict[str, Path] = {}

        complaints = pd.DataFrame([c.to_dict() for c in self.complaints])
        complaints = complaints.drop(columns=["entities"], errors="ignore")
        paths["complaints"] = directory / "complaints.csv"
        complaints.to_csv(paths["complaints"], index=False, encoding="utf-8-sig")

        resolutions = pd.DataFrame([r.to_dict() for r in self.resolutions])
        paths["resolutions"] = directory / "resolution_events.csv"
        resolutions.to_csv(paths["resolutions"], index=False, encoding="utf-8-sig")

        problems = pd.DataFrame(
            [
                {
                    "problem_id": p.problem_id,
                    "category": p.category,
                    "locality": p.locality.name,
                    "ward": p.locality.ward,
                    "anchor_lat": round(p.anchor_lat, 6),
                    "anchor_lon": round(p.anchor_lon, 6),
                    "spread_m": round(p.spread_m, 1),
                    "archetype": p.archetype,
                    "is_persistent": p.is_persistent,
                    "n_complaints": p.n_complaints,
                    "n_episodes": p.n_episodes,
                    "confounder_role": p.confounder_role,
                    "confounder_pair_id": p.confounder_pair_id,
                }
                for p in self.problems
            ]
        )
        paths["problems"] = directory / "ground_truth_problems.csv"
        problems.to_csv(paths["problems"], index=False, encoding="utf-8-sig")
        LOGGER.info("corpus written to %s", directory)
        return paths


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #


class ComplaintGenerator:
    """Samples a :class:`Corpus` from a :class:`~civicsignal.config.DataConfig`."""

    def __init__(self, config: Optional[DataConfig] = None):
        self.config = config or DataConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.origin = datetime(2025, 3, 1, 7, 0, 0)
        self._languages = list(self.config.language_mix.keys())
        probs = np.asarray([self.config.language_mix[k] for k in self._languages], dtype=float)
        self._language_probs = probs / probs.sum()

    # -- problem blueprints -------------------------------------------------- #
    def _build_hotspots(self, count: int) -> List[Tuple[Locality, float, float]]:
        """Pick the micro-locations that problems will be anchored to."""
        spots: List[Tuple[Locality, float, float]] = []
        for _ in range(count):
            locality = LOCALITIES[int(self.rng.integers(len(LOCALITIES)))]
            lat, lon = self._draw_anchor(locality)
            spots.append((locality, lat, lon))
        return spots

    def _assign_hotspots(self, n_problems: int, n_hotspots: int) -> List[int]:
        """Assign problems to hotspots, guaranteeing genuine co-location.

        Every hotspot is used at least once; the surplus problems are dealt out
        at random, which is what creates locations hosting two to four distinct
        problems simultaneously.
        """
        assignment = list(range(min(n_problems, n_hotspots)))
        while len(assignment) < n_problems:
            assignment.append(int(self.rng.integers(n_hotspots)))
        self.rng.shuffle(assignment)
        return assignment

    def _draw_anchor(self, locality: Locality) -> Tuple[float, float]:
        """A micro-location inside a locality (up to ~1.2 km from its centroid)."""
        north = float(self.rng.normal(0, 420))
        east = float(self.rng.normal(0, 420))
        return offset_point(locality.lat, locality.lon, north, east)

    def _build_problem_specs(self) -> List[ProblemSpec]:
        cfg = self.config
        n = cfg.n_problems
        n_recurring = max(1, int(round(0.42 * n)))
        n_unresolved = max(1, int(round(0.20 * n)))
        n_one_off = max(1, n - n_recurring - n_unresolved)
        archetypes = (
            ["recurring"] * n_recurring + ["unresolved"] * n_unresolved + ["one_off"] * n_one_off
        )
        self.rng.shuffle(archetypes)

        # Problems are placed on shared *hotspots*, not on unique coordinates.
        # A busy chowk really does host uncollected garbage, a dead street light
        # and a pothole at the same time, so geography alone must not be able to
        # separate problems - otherwise the evaluation would reward a system that
        # ignores what the complaint actually says.
        hotspots = self._build_hotspots(max(6, int(round(n * 0.55))))
        assignment = self._assign_hotspots(n, len(hotspots))
        categories_per_hotspot: Dict[int, set] = {}

        specs: List[ProblemSpec] = []
        for i, archetype in enumerate(archetypes):
            spot_index = assignment[i]
            locality, lat, lon = hotspots[spot_index]
            taken = categories_per_hotspot.setdefault(spot_index, set())
            category = ISSUE_CATEGORIES[int(self.rng.integers(len(ISSUE_CATEGORIES)))]
            for _ in range(12):  # co-located problems should differ in kind
                if category not in taken:
                    break
                category = ISSUE_CATEGORIES[int(self.rng.integers(len(ISSUE_CATEGORIES)))]
            taken.add(category)
            # Jitter the exact anchor so co-located problems are not identical
            # points, just indistinguishable at ward or street scale.
            lat, lon = offset_point(lat, lon, float(self.rng.normal(0, 55)),
                                    float(self.rng.normal(0, 55)))

            if archetype == "recurring":
                span = float(self.rng.uniform(70, min(185, cfg.horizon_days - 15)))
                episodes = int(self.rng.integers(3, 6))
                size = int(self.rng.integers(16, 44))
            elif archetype == "unresolved":
                span = float(self.rng.uniform(35, min(130, cfg.horizon_days - 15)))
                episodes = 1
                size = int(self.rng.integers(11, 30))
            else:
                span = float(self.rng.uniform(1.5, 11))
                episodes = 1
                size = int(self.rng.integers(4, 10))

            start = float(self.rng.uniform(0, max(1.0, cfg.horizon_days - span - 2)))
            specs.append(
                ProblemSpec(
                    problem_id=f"P{i + 1:03d}",
                    category=category,
                    locality=locality,
                    anchor_lat=lat,
                    anchor_lon=lon,
                    spread_m=float(self.rng.uniform(45, 150)),
                    archetype=archetype,
                    start_day=start,
                    span_days=span,
                    n_complaints=size,
                    n_episodes=episodes,
                )
            )
        specs = self._inject_confounders(specs)
        return self._rescale_to_budget(specs)

    def _rescale_to_budget(self, specs: List[ProblemSpec]) -> List[ProblemSpec]:
        """Scale per-problem complaint counts so the corpus hits ``n_complaints``."""
        target = self.config.n_complaints * (1.0 - self.config.noise_ratio)
        current = sum(s.n_complaints for s in specs)
        if current <= 0:
            return specs
        factor = target / current
        for spec in specs:
            floor = 4 if spec.archetype == "one_off" else 8
            spec.n_complaints = max(floor, int(round(spec.n_complaints * factor)))
        return specs

    def _inject_confounders(self, specs: List[ProblemSpec]) -> List[ProblemSpec]:
        """Rewrite a few specs into the three adversarial patterns."""
        by_id = {s.problem_id: s for s in specs}
        order = list(by_id)
        self.rng.shuffle(order)
        pool = iter(order)

        def take(k: int) -> List[ProblemSpec]:
            picked: List[ProblemSpec] = []
            while len(picked) < k:
                try:
                    candidate = by_id[next(pool)]
                except StopIteration:
                    break
                if not candidate.confounder_role:
                    picked.append(candidate)
            return picked

        # Enough pairs of each kind that a separation *rate* is meaningful.
        n_pairs = max(3, len(specs) // 6)

        # (1) same category + overlapping time, different part of the city.
        for pair_index in range(n_pairs):
            pair = take(2)
            if len(pair) < 2:
                break
            a, b = pair
            b.category = a.category
            b.start_day = float(np.clip(a.start_day + self.rng.uniform(-6, 6), 0,
                                        self.config.horizon_days - b.span_days - 2))
            while b.locality.ward == a.locality.ward:
                b.locality = LOCALITIES[int(self.rng.integers(len(LOCALITIES)))]
            b.anchor_lat, b.anchor_lon = self._draw_anchor(b.locality)
            a.confounder_role = b.confounder_role = "category_confounder"
            a.confounder_pair_id = b.confounder_pair_id = f"category-{pair_index}"

        # (2) same micro-location, different category, overlapping time.
        for pair_index in range(n_pairs):
            pair = take(2)
            if len(pair) < 2:
                break
            a, b = pair
            b.locality = a.locality
            b.anchor_lat, b.anchor_lon = offset_point(
                a.anchor_lat, a.anchor_lon, float(self.rng.normal(0, 25)),
                float(self.rng.normal(0, 25)),
            )
            while b.category == a.category:
                b.category = ISSUE_CATEGORIES[int(self.rng.integers(len(ISSUE_CATEGORIES)))]
            b.start_day = float(np.clip(a.start_day + self.rng.uniform(-8, 8), 0,
                                        self.config.horizon_days - b.span_days - 2))
            a.confounder_role = b.confounder_role = "colocation_confounder"
            a.confounder_pair_id = b.confounder_pair_id = f"colocation-{pair_index}"

        # (3) same place + same category, separated by months (unrelated causes).
        # Fewer of these: each one costs the corpus a persistent problem, since
        # both halves are rewritten into short, properly-closed incidents.
        for pair_index in range(max(4, n_pairs // 2)):
            pair = take(2)
            if len(pair) < 2:
                break
            a, b = pair
            a.archetype, b.archetype = "one_off", "one_off"
            a.span_days, b.span_days = min(a.span_days, 9.0), min(b.span_days, 9.0)
            a.n_episodes = b.n_episodes = 1
            b.category = a.category
            b.locality = a.locality
            b.anchor_lat, b.anchor_lon = offset_point(
                a.anchor_lat, a.anchor_lon, float(self.rng.normal(0, 18)),
                float(self.rng.normal(0, 18)),
            )
            a.start_day = float(self.rng.uniform(0, 25))
            b.start_day = float(
                min(self.config.horizon_days - b.span_days - 2, a.start_day + self.rng.uniform(115, 160))
            )
            a.confounder_role = b.confounder_role = "temporal_split"
            a.confounder_pair_id = b.confounder_pair_id = f"temporal-{pair_index}"

        return specs

    # -- text synthesis ------------------------------------------------------- #
    def _duration_phrase(self, lang: str, days: float) -> str:
        if days >= 60:
            quantity, unit = max(2, int(round(days / 30))), "month"
        elif days >= 13:
            quantity, unit = max(2, int(round(days / 7))), "week"
        else:
            quantity, unit = max(1, int(round(days))), "day"

        if quantity == 1:
            # All three languages need singular verb agreement here.
            singular = SINGULAR_DURATION_CLAUSES[lang]
            return singular[int(self.rng.integers(len(singular)))]

        pool = DURATION_CLAUSES[lang]
        template, case = pool[int(self.rng.integers(len(pool)))]
        if not template:
            return ""
        return template.format(n=quantity, unit=DURATION_UNITS[lang][case][unit])

    def _compose(
        self,
        *,
        category: str,
        lang: str,
        locality: Locality,
        age_days: float,
        episode_index: int,
        severity: str,
    ) -> Tuple[str, Dict[str, bool]]:
        landmarks = LANDMARKS[lang]
        place = landmarks[int(self.rng.integers(len(landmarks)))]
        locality_name = locality.name if lang == "en" else (
            locality.aliases[0] if locality.aliases else locality.name
        )
        cores = TEMPLATES[category][lang]
        core = cores[int(self.rng.integers(len(cores)))].format(
            place=place, locality=locality_name
        )
        core = _tidy(core)

        parts: List[str] = []
        if age_days >= 1 and self.rng.random() < 0.72:
            parts.append(self._duration_phrase(lang, age_days))
        prefix = "".join(parts)
        if prefix:
            if lang == "en" and not core[:3].isupper():
                core = prefix + core[0].lower() + core[1:]
            else:
                core = prefix + core

        text = core
        flags = {"recurrence": False, "no_action": False, "impact": False, "urgency": False}
        if episode_index > 0 and self.rng.random() < 0.78:
            pool = RECURRENCE_CLAUSES[lang]
            text += pool[int(self.rng.integers(len(pool)))]
            flags["recurrence"] = True
        if episode_index > 0 and self.rng.random() < 0.55:
            pool = NO_ACTION_CLAUSES[lang]
            text += pool[int(self.rng.integers(len(pool)))]
            flags["no_action"] = True
        if self.rng.random() < (0.55 if severity in ("high", "critical") else 0.25):
            pool = IMPACT_CLAUSES[lang]
            clause = pool[int(self.rng.integers(len(pool)))]
            text += clause
            flags["impact"] = bool(clause.strip())
        if self.rng.random() < (0.55 if severity in ("high", "critical") else 0.25):
            pool = URGENCY_CLAUSES[lang]
            clause = pool[int(self.rng.integers(len(pool)))]
            text += clause
            flags["urgency"] = bool(clause.strip())
        return _tidy(text), flags

    def _severity_for(self, category: str, episode_index: int) -> str:
        """Provisional severity, used only to bias which clauses get added."""
        base = SEVERITY_ORDER.index(BASE_SEVERITY[category])
        shift = 1 if (episode_index > 0 and self.rng.random() < 0.6) else 0
        return SEVERITY_ORDER[int(np.clip(base + shift, 0, len(SEVERITY_ORDER) - 1))]

    def _final_severity(self, category: str, flags: Dict[str, bool]) -> str:
        """Severity as a function of what the complaint text actually states.

        Ground-truth severity must be recoverable from the text, otherwise the
        supervised head is being asked to learn noise.  The escalation rules
        mirror the lexical scorer in
        :mod:`civicsignal.analysis.classification`: stated impact on people
        escalates, an explicit urgency request escalates further, and a stated
        relapse adds pressure.  A 10% label-noise rate is kept deliberately, as
        a stand-in for genuine disagreement between human annotators.
        """
        level = SEVERITY_ORDER.index(BASE_SEVERITY[category])
        if flags.get("impact"):
            level += 1
        if flags.get("impact") and flags.get("urgency"):
            level += 1
        if flags.get("recurrence") or flags.get("no_action"):
            level += 1 if self.rng.random() < 0.5 else 0
        if self.rng.random() < 0.10:
            level += int(self.rng.integers(-1, 2))
        return SEVERITY_ORDER[int(np.clip(level, 0, len(SEVERITY_ORDER) - 1))]

    # -- timeline synthesis ---------------------------------------------------- #
    def _episode_windows(self, spec: ProblemSpec) -> List[Tuple[float, float]]:
        """Split a problem's span into bursts separated by repair-and-relapse gaps."""
        if spec.n_episodes <= 1:
            return [(spec.start_day, spec.start_day + spec.span_days)]
        # Alternate active bursts and quiet (supposedly fixed) gaps.
        weights = self.rng.uniform(0.6, 1.4, size=spec.n_episodes)
        active_total = spec.span_days * float(self.rng.uniform(0.45, 0.65))
        gap_total = spec.span_days - active_total
        active = active_total * weights / weights.sum()
        gap_weights = self.rng.uniform(0.6, 1.4, size=spec.n_episodes - 1)
        gaps = gap_total * gap_weights / gap_weights.sum()

        windows: List[Tuple[float, float]] = []
        cursor = spec.start_day
        for i, length in enumerate(active):
            length = max(1.0, float(length))
            windows.append((cursor, cursor + length))
            cursor += length
            if i < len(gaps):
                cursor += max(4.0, float(gaps[i]))
        return windows

    def _allocate(self, total: int, buckets: int) -> List[int]:
        if buckets == 1:
            return [total]
        weights = self.rng.uniform(0.7, 1.5, size=buckets)
        raw = np.maximum(1, np.round(total * weights / weights.sum())).astype(int)
        return [int(x) for x in raw]

    # -- main entry point ------------------------------------------------------- #
    def generate(self) -> Corpus:
        cfg = self.config
        specs = self._build_problem_specs()

        complaints: List[Complaint] = []
        resolutions: List[ResolutionEvent] = []
        counter = 0

        for spec in specs:
            windows = self._episode_windows(spec)
            per_episode = self._allocate(spec.n_complaints, len(windows))
            # A small pool of locals does most of the reporting.
            pool_size = max(3, int(spec.n_complaints * 0.55))
            citizen_pool = [
                f"CTZ{int(self.rng.integers(100000, 999999))}" for _ in range(pool_size)
            ]

            episode_complaints: List[List[Complaint]] = []
            for ep_index, (win_start, win_end) in enumerate(windows):
                this_episode: List[Complaint] = []
                for _ in range(per_episode[ep_index]):
                    counter += 1
                    offset = float(self.rng.uniform(win_start, win_end))
                    created = self.origin + timedelta(days=offset, hours=float(self.rng.uniform(0, 14)))
                    lang = str(self.rng.choice(self._languages, p=self._language_probs))
                    severity = self._severity_for(spec.category, ep_index)
                    age = offset - win_start + (0 if ep_index == 0 else 0.0)
                    text, flags = self._compose(
                        category=spec.category, lang=lang, locality=spec.locality,
                        age_days=age, episode_index=ep_index, severity=severity,
                    )
                    severity = self._final_severity(spec.category, flags)
                    north = float(self.rng.normal(0, spec.spread_m))
                    east = float(self.rng.normal(0, spec.spread_m))
                    lat, lon = offset_point(spec.anchor_lat, spec.anchor_lon, north, east)
                    complaint = Complaint(
                        complaint_id=f"C{counter:05d}",
                        text=text,
                        language=lang,
                        created_at=created,
                        latitude=round(lat, 6),
                        longitude=round(lon, 6),
                        ward=spec.locality.ward,
                        reported_locality=spec.locality.name,
                        channel=str(self.rng.choice(CHANNELS)),
                        citizen_id=citizen_pool[int(self.rng.integers(len(citizen_pool)))],
                        gt_problem_id=spec.problem_id,
                        gt_category=spec.category,
                        gt_severity=severity,
                        gt_is_persistent=spec.is_persistent,
                    )
                    this_episode.append(complaint)
                this_episode.sort(key=lambda c: c.created_at)
                episode_complaints.append(this_episode)
                complaints.extend(this_episode)

            # Closure behaviour per archetype.
            for ep_index, bucket in enumerate(episode_complaints):
                if not bucket:
                    continue
                is_last = ep_index == len(episode_complaints) - 1
                if spec.archetype == "unresolved":
                    for complaint in bucket:
                        complaint.status = "in_progress" if self.rng.random() < 0.35 else "open"
                    continue
                if spec.archetype == "one_off" or not is_last:
                    closed_at = bucket[-1].created_at + timedelta(
                        days=float(self.rng.uniform(1.0, 5.0))
                    )
                    for complaint in bucket:
                        complaint.status = "resolved"
                        complaint.resolved_at = closed_at
                        resolutions.append(
                            ResolutionEvent(
                                event_id=f"R{len(resolutions) + 1:05d}",
                                complaint_id=complaint.complaint_id,
                                closed_at=closed_at,
                                action=str(
                                    self.rng.choice(
                                        [
                                            "site cleared by crew",
                                            "repair carried out",
                                            "contractor instructed",
                                            "temporary patch applied",
                                            "closed after inspection",
                                        ]
                                    )
                                ),
                                crew=f"CREW-{int(self.rng.integers(1, 24)):02d}",
                            )
                        )
                else:
                    for complaint in bucket:
                        complaint.status = "reopened" if ep_index > 0 else "open"

        # ---- unrelated one-off noise complaints ---------------------------- #
        n_noise = int(round(cfg.n_complaints * cfg.noise_ratio))
        for _ in range(n_noise):
            counter += 1
            locality = LOCALITIES[int(self.rng.integers(len(LOCALITIES)))]
            lang = str(self.rng.choice(self._languages, p=self._language_probs))
            pool = NOISE_TEMPLATES[lang]
            text = pool[int(self.rng.integers(len(pool)))]
            offset = float(self.rng.uniform(0, cfg.horizon_days))
            created = self.origin + timedelta(days=offset, hours=float(self.rng.uniform(0, 16)))
            lat, lon = offset_point(
                locality.lat, locality.lon, float(self.rng.normal(0, 600)),
                float(self.rng.normal(0, 600)),
            )
            resolved = self.rng.random() < 0.6
            complaints.append(
                Complaint(
                    complaint_id=f"C{counter:05d}",
                    text=text,
                    language=lang,
                    created_at=created,
                    latitude=round(lat, 6),
                    longitude=round(lon, 6),
                    ward=locality.ward,
                    reported_locality=locality.name,
                    channel=str(self.rng.choice(CHANNELS)),
                    citizen_id=f"CTZ{int(self.rng.integers(100000, 999999))}",
                    status="resolved" if resolved else "open",
                    resolved_at=created + timedelta(days=float(self.rng.uniform(2, 20)))
                    if resolved
                    else None,
                    gt_problem_id=None,
                    gt_category=None,
                    gt_severity="low",
                    gt_is_persistent=False,
                )
            )

        complaints.sort(key=lambda c: c.created_at)
        stats = self._summarise(complaints, specs)
        LOGGER.info(
            "generated %d complaints across %d ground-truth problems (%d persistent)",
            len(complaints), len(specs), sum(1 for s in specs if s.is_persistent),
        )
        return Corpus(
            complaints=complaints, resolutions=resolutions, problems=specs,
            config=cfg, stats=stats,
        )

    @staticmethod
    def _summarise(complaints: Sequence[Complaint], specs: Sequence[ProblemSpec]) -> Dict[str, object]:
        languages: Dict[str, int] = {}
        categories: Dict[str, int] = {}
        for complaint in complaints:
            languages[complaint.language] = languages.get(complaint.language, 0) + 1
            if complaint.gt_category:
                categories[complaint.gt_category] = categories.get(complaint.gt_category, 0) + 1
        confounders: Dict[str, int] = {}
        for spec in specs:
            if spec.confounder_role:
                confounders[spec.confounder_role] = confounders.get(spec.confounder_role, 0) + 1
        return {
            "n_complaints": len(complaints),
            "n_problems": len(specs),
            "n_persistent_problems": sum(1 for s in specs if s.is_persistent),
            "n_noise_complaints": sum(1 for c in complaints if c.gt_problem_id is None),
            "languages": languages,
            "categories": categories,
            "archetypes": {
                a: sum(1 for s in specs if s.archetype == a)
                for a in ("recurring", "unresolved", "one_off")
            },
            "confounder_problems": confounders,
            "departments": sorted(set(DEPARTMENT_BY_CATEGORY.values())),
        }


def generate_corpus(config: Optional[DataConfig] = None) -> Corpus:
    """Convenience wrapper around :class:`ComplaintGenerator`."""
    return ComplaintGenerator(config).generate()
