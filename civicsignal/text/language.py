# -*- coding: utf-8 -*-
"""Language identification for English / Hindi / Marathi complaints.

Hindi and Marathi share the Devanagari script, so a script check alone cannot
separate them.  We use a two-stage decision:

1. **Script share** - if a text has little Devanagari it is English (possibly
   Romanised Hindi/Marathi, which we still treat as ``en`` for the encoder
   because the fallback encoder maps Roman civic words via the lexicon anyway).
2. **Function-word vote** - Hindi and Marathi differ sharply in their
   high-frequency grammatical words (``है``/``नहीं`` vs ``आहे``/``नाही``), which
   makes a simple weighted vote accurate on short, noisy complaint text.
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
LATIN_RE = re.compile(r"[A-Za-z]")

#: Marathi-only (or strongly Marathi-leaning) function words.
MARATHI_MARKERS: Dict[str, float] = {
    "आहे": 3.0, "आहेत": 3.0, "नाही": 3.0, "नाहीत": 3.0, "झाले": 2.0, "झाली": 2.0,
    "झाला": 2.0, "येत": 1.5, "मध्ये": 1.2, "च्या": 1.5, "ची": 1.2, "चे": 1.2,
    "ला": 0.8, "वर": 0.8, "येथे": 1.5, "जवळ": 1.2, "करावी": 2.0, "करा": 1.2,
    "पुन्हा": 1.5, "तरीही": 1.5, "असून": 2.0, "होत": 1.0, "कृपया": 0.4,
    "तक्रार": 2.0, "अजूनही": 2.0, "आजही": 1.5, "परत": 1.0, "दिवसांपासून": 2.0,
}

#: Hindi-only (or strongly Hindi-leaning) function words.
HINDI_MARKERS: Dict[str, float] = {
    "है": 3.0, "हैं": 3.0, "नहीं": 3.0, "रहा": 2.0, "रही": 2.0, "गया": 2.0,
    "गई": 2.0, "में": 1.2, "का": 1.0, "की": 1.0, "के": 1.0, "को": 1.0,
    "से": 0.8, "पर": 0.8, "यहाँ": 1.5, "हुआ": 1.5, "किया": 1.5, "करें": 1.5,
    "दिया": 1.5, "लेकिन": 1.5, "फिर": 1.0, "शिकायत": 2.0, "अभी": 1.0,
    "दिनों": 1.5, "कृपया": 0.4, "हो": 0.6, "था": 1.5, "थी": 1.5,
}


def devanagari_share(text: str) -> float:
    """Fraction of alphabetic characters that are Devanagari."""
    dev = len(DEVANAGARI_RE.findall(text))
    lat = len(LATIN_RE.findall(text))
    total = dev + lat
    return dev / total if total else 0.0


def detect_language(text: str) -> str:
    """Return ``"en"``, ``"hi"`` or ``"mr"``."""
    return detect_language_with_scores(text)[0]


def detect_language_with_scores(text: str) -> Tuple[str, Dict[str, float]]:
    """Return the predicted language plus the raw evidence used."""
    share = devanagari_share(text)
    tokens = re.findall(r"[ऀ-ॿ]+|[A-Za-z']+", text)
    hi_score = sum(HINDI_MARKERS.get(tok, 0.0) for tok in tokens)
    mr_score = sum(MARATHI_MARKERS.get(tok, 0.0) for tok in tokens)
    scores = {"devanagari_share": round(share, 3), "hi": hi_score, "mr": mr_score}

    if share < 0.25:
        return "en", scores
    if mr_score == hi_score == 0.0:
        # Devanagari but no decisive grammar words: Marathi suffix heuristics.
        if any(tok.endswith(("ाची", "ाचे", "ांना", "ावर", "ात")) for tok in tokens):
            return "mr", scores
        return "hi", scores
    return ("mr", scores) if mr_score > hi_score else ("hi", scores)
