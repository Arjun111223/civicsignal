# -*- coding: utf-8 -*-
"""Civic Named Entity Recognition for English / Hindi / Marathi complaints.

A transformer NER model trained on news text is close to useless on municipal
complaints: the entities that matter are not PERSON/ORG but *locality*,
*landmark*, *infrastructure asset*, *how long it has been going on* and *who is
affected*.  CivicSignal therefore uses a gazetteer + rule hybrid, which is
fully multilingual (the gazetteer carries Devanagari aliases) and, critically,
returns the **duration** and **prior-complaint** entities that drive
repeat-failure detection downstream.

Entity types
------------
``LOCALITY``       resolved against the city gazetteer
``LANDMARK``       micro-location phrase ("near the bus stop", "बस थांब्याजवळ")
``INFRASTRUCTURE`` the physical asset being complained about
``DURATION``       normalised to days
``IMPACT``         vulnerable groups / sensitive sites nearby
``PRIOR_COMPLAINT``explicit mention of an earlier, unresolved complaint
``RECURRENCE_CUE`` "again", "still", "no action taken"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..data.geography import LANDMARKS, LOCALITY_SURFACE_FORMS
from .lexicon import SURFACE_FORMS_BY_LENGTH, concept_of
from .normalize import normalize_text, tokenize

# --------------------------------------------------------------------------- #
# Concept groupings
# --------------------------------------------------------------------------- #

INFRASTRUCTURE_CONCEPTS = {
    "garbage", "sewage", "drain", "water", "street_light", "pothole", "road",
    "public_toilet", "tree", "construction",
}
IMPACT_CONCEPTS = {"children", "school", "hospital", "bus_stop", "market", "elderly", "disease"}
RECURRENCE_CONCEPTS = {"again", "still", "no_action"}
PRIOR_COMPLAINT_CONCEPTS = {"complaint", "no_action"}

_NUMBER_WORDS: Dict[str, float] = {
    # English
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "fifteen": 15, "twenty": 20, "couple": 2, "few": 3, "several": 4,
    # Hindi
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5, "छह": 6, "छः": 6,
    "सात": 7, "आठ": 8, "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12, "पंद्रह": 15,
    "बीस": 20, "कई": 4,
    # Marathi
    "दोन": 2, "पाच": 5, "सहा": 6, "नऊ": 9, "दहा": 10, "अकरा": 11, "बारा": 12,
    "पंधरा": 15, "वीस": 20, "अनेक": 4,
}

_UNIT_PREFIXES: Tuple[Tuple[Tuple[str, ...], float], ...] = (
    (("month", "months", "महीन", "महिन", "माह"), 30.0),
    (("week", "weeks", "fortnight", "हफ्त", "सप्ताह", "आठवड"), 7.0),
    (("day", "days", "दिन", "दिवस"), 1.0),
)

_LANDMARK_FORMS: List[str] = sorted(
    {phrase for phrases in LANDMARKS.values() for phrase in phrases},
    key=lambda s: (-len(s), s),
)


def _unit_multiplier(token: str) -> Optional[float]:
    for prefixes, multiplier in _UNIT_PREFIXES:
        for prefix in prefixes:
            if token.startswith(prefix):
                return multiplier
    return None


def parse_duration_days(text: str) -> Optional[float]:
    """Return the longest explicitly stated duration in the text, in days.

    Handles ``"3 days"``, ``"तीन दिनों से"``, ``"दोन आठवड्यांपासून"``,
    ``"since last month"`` and ``"a fortnight"``.
    """
    tokens = tokenize(text)
    best: Optional[float] = None
    for i, token in enumerate(tokens):
        quantity: Optional[float] = None
        if token.isdigit():
            quantity = float(token)
        elif token in _NUMBER_WORDS:
            quantity = _NUMBER_WORDS[token]
        elif token in {"last", "past", "पिछले", "गेल्या", "मागील"}:
            quantity = 1.0
        if quantity is None:
            continue
        for offset in (1, 2):
            if i + offset >= len(tokens):
                break
            multiplier = _unit_multiplier(tokens[i + offset])
            if multiplier is not None:
                if tokens[i + offset].startswith("fortnight"):
                    multiplier = 14.0
                    quantity = 1.0
                value = quantity * multiplier
                best = value if best is None else max(best, value)
                break
    # Bare "fortnight" / unit with no quantity at all.
    if best is None:
        for token in tokens:
            if token.startswith("fortnight"):
                best = 14.0
                break
    return best


def _greedy_match(text: str, forms: Sequence[str]) -> List[str]:
    haystack = f" {text.lower()} "
    hits: List[str] = []
    for form in forms:
        idx = haystack.find(form.lower())
        if idx != -1 and "\x00" not in haystack[idx : idx + len(form)]:
            hits.append(form)
            haystack = haystack[:idx] + "\x00" * len(form) + haystack[idx + len(form) :]
    return hits


@dataclass
class ComplaintEntities:
    """Structured entities extracted from one complaint."""

    locality: List[str] = field(default_factory=list)
    landmark: List[str] = field(default_factory=list)
    infrastructure: List[str] = field(default_factory=list)
    impact: List[str] = field(default_factory=list)
    recurrence_cue: List[str] = field(default_factory=list)
    prior_complaint: List[str] = field(default_factory=list)
    duration_days: Optional[float] = None
    concepts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, List[str]]:
        payload: Dict[str, List[str]] = {
            "locality": self.locality,
            "landmark": self.landmark,
            "infrastructure": self.infrastructure,
            "impact": self.impact,
            "recurrence_cue": self.recurrence_cue,
            "prior_complaint": self.prior_complaint,
            "concepts": self.concepts,
        }
        if self.duration_days is not None:
            payload["duration_days"] = [str(round(self.duration_days, 1))]
        return {k: v for k, v in payload.items() if v}

    @property
    def mentions_recurrence(self) -> bool:
        return bool(self.recurrence_cue or self.prior_complaint)


class CivicNER:
    """Extract civic entities from complaint text."""

    def extract(self, text: str) -> ComplaintEntities:
        clean = normalize_text(text)
        lowered = f" {clean.lower()} "

        entities = ComplaintEntities()
        entities.duration_days = parse_duration_days(clean)
        entities.landmark = _greedy_match(clean, _LANDMARK_FORMS)

        # Localities: gazetteer lookup (English + Devanagari aliases).
        seen_localities: List[str] = []
        for surface, canonical in LOCALITY_SURFACE_FORMS.items():
            if surface in lowered and canonical not in seen_localities:
                seen_localities.append(canonical)
        entities.locality = seen_localities

        # Concept-driven entity buckets.
        remaining = lowered
        for form in SURFACE_FORMS_BY_LENGTH:
            idx = remaining.find(form.lower())
            if idx == -1 or "\x00" in remaining[idx : idx + len(form)]:
                continue
            concept = concept_of(form)
            if concept is None:
                continue
            remaining = remaining[:idx] + "\x00" * len(form) + remaining[idx + len(form) :]
            entities.concepts.append(concept)
            if concept in INFRASTRUCTURE_CONCEPTS:
                entities.infrastructure.append(form)
            if concept in IMPACT_CONCEPTS:
                entities.impact.append(form)
            if concept in RECURRENCE_CONCEPTS:
                entities.recurrence_cue.append(form)
            if concept in PRIOR_COMPLAINT_CONCEPTS:
                entities.prior_complaint.append(form)

        # Explicit ticket references are strong prior-complaint evidence.
        if re.search(r"<ticket>", clean):
            entities.prior_complaint.append("<ticket>")

        for name in ("infrastructure", "impact", "recurrence_cue", "prior_complaint", "concepts"):
            values = getattr(entities, name)
            setattr(entities, name, list(dict.fromkeys(values)))
        return entities

    def extract_many(self, texts: Sequence[str]) -> List[ComplaintEntities]:
        return [self.extract(t) for t in texts]
