# -*- coding: utf-8 -*-
"""Normalisation of raw complaint text.

Citizen complaints arrive with inconsistent spacing, mixed scripts, phone
numbers, ticket ids and Devanagari digits.  Normalising before embedding and
NER materially improves cluster cohesion.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

#: Characters that differ across keyboards but mean the same thing.
_CHAR_FIXES: Dict[str, str] = {
    "​": "", "‌": "", "‍": "", "﻿": "",
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "।": ".", "॥": ".",
}

PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9](?:[\s-]?\d){9}(?!\d)")
TICKET_RE = re.compile(r"\b(?:ticket|complaint|ref|grievance)[\s#:-]*([A-Z]{0,4}\d{3,})\b", re.I)
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
MULTISPACE_RE = re.compile(r"\s+")
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
PUNCT_RUN_RE = re.compile(r"([!?.,;:])\1+")


def normalize_text(text: str, *, keep_punctuation: bool = True) -> str:
    """Return a canonical form of ``text`` suitable for embedding and matching."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    for bad, good in _CHAR_FIXES.items():
        out = out.replace(bad, good)
    out = out.translate(DEVANAGARI_DIGITS)
    out = URL_RE.sub(" ", out)
    out = EMAIL_RE.sub(" ", out)
    out = PHONE_RE.sub(" <phone> ", out)
    out = TICKET_RE.sub(" <ticket> ", out)
    out = REPEAT_CHAR_RE.sub(r"\1\1", out)       # "pleaseeeee" -> "pleasee"
    out = PUNCT_RUN_RE.sub(r"\1", out)            # "!!!" -> "!"
    if not keep_punctuation:
        out = re.sub(r"[^\w\sऀ-ॿ<>]", " ", out)
    out = MULTISPACE_RE.sub(" ", out).strip()
    return out


def tokenize(text: str) -> list[str]:
    """Script-aware word tokeniser (Devanagari runs, Latin words, numbers)."""
    return re.findall(r"[ऀ-ॿ]+|[A-Za-z']+|\d+", text.lower())


def strip_for_display(text: str, limit: int = 180) -> str:
    """Shorten a complaint for use as dashboard evidence."""
    clean = MULTISPACE_RE.sub(" ", text).strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"
