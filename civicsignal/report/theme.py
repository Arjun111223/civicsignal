# -*- coding: utf-8 -*-
"""Shared visual language for every CivicSignal figure and dashboard.

The categorical hues and the sequential ramp below are a validated palette:
adjacent pairs clear the colour-vision-deficiency separation gate in both light
and dark mode, and the first three slots clear it for *all* pairs, which is why
no figure in this project uses more than three categorical series at once.
Anything that would need a fourth series is faceted instead.

Both themes are explicitly chosen - the dark values are the same hues re-stepped
for a dark surface, not an automatic inversion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    surface_alt: str
    grid: str
    text_primary: str
    text_secondary: str
    series: Tuple[str, ...]
    sequential: Tuple[str, ...]
    good: str
    warning: str
    serious: str
    critical: str

    @property
    def series_names(self) -> List[str]:
        return list(self.series)


LIGHT = Theme(
    name="light",
    surface="#ffffff",
    surface_alt="#f7f7f8",
    grid="#e3e3e6",
    text_primary="#191919",
    text_secondary="#666666",
    # Slots 1-3 only: these three validate on *all* pairs, not just adjacent ones.
    series=("#257de0", "#f47230", "#00b894"),
    sequential=(
        "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1",
        "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#0f4a96",
    ),
    good="#008a17",
    warning="#f2a600",
    serious="#f47230",
    critical="#d13438",
)

DARK = Theme(
    name="dark",
    surface="#191919",
    surface_alt="#242424",
    grid="#383838",
    text_primary="#efefef",
    text_secondary="#9c9c9c",
    series=("#338ced", "#e76624", "#00a888"),
    sequential=(
        "#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd",
        "#257de0", "#338ced", "#519ced", "#6aabf1", "#84b9f3", "#9dc8f7",
    ),
    good="#0aac23",
    warning="#d28e05",
    serious="#e76624",
    critical="#eb6263",
)

THEMES: Dict[str, Theme] = {"light": LIGHT, "dark": DARK}

#: Verdict -> status colour role, so the dashboard never signals by colour alone
#: (each badge also carries its label text).
VERDICT_STATUS: Dict[str, str] = {
    "effective": "good",
    "partially_effective": "warning",
    "closed_on_paper": "serious",
    "repair_not_durable": "critical",
    "never_closed": "critical",
}

VERDICT_LABEL: Dict[str, str] = {
    "effective": "Closures holding",
    "partially_effective": "Partially effective",
    "closed_on_paper": "Closed on paper",
    "repair_not_durable": "Repairs not durable",
    "never_closed": "Never closed",
}


def status_color(theme: Theme, verdict: str) -> str:
    return getattr(theme, VERDICT_STATUS.get(verdict, "warning"))


def sequential_color(theme: Theme, value: float, low: float = 0.0, high: float = 1.0) -> str:
    """Pick a step from the single-hue sequential ramp for a normalised value."""
    if high <= low:
        return theme.sequential[len(theme.sequential) // 2]
    position = (value - low) / (high - low)
    index = int(round(max(0.0, min(1.0, position)) * (len(theme.sequential) - 1)))
    return theme.sequential[index]
