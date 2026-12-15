# -*- coding: utf-8 -*-
"""Figures for the CivicSignal report.

Every figure follows the same rules:

* at most **three** categorical series, because only the first three slots of the
  palette clear the colour-vision gate on all pairs;
* colour is never the only encoding - each series also carries a direct label
  and its own marker or line style, which is what makes the set safe for
  tritanopia and for greyscale printing;
* magnitude is encoded with a single-hue sequential ramp, never a rainbow;
* every figure has a CSV companion written by
  :mod:`civicsignal.evaluation.experiment`, so there is always a table view;
* both a light and a dark version are rendered, each stepped for its own
  surface rather than inverted.
"""
from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from .theme import DARK, LIGHT, Theme, status_color  # noqa: E402

LOGGER = logging.getLogger(__name__)

__all__ = ["render_all_figures"]


# --------------------------------------------------------------------------- #
# Styling helpers
# --------------------------------------------------------------------------- #


def _style(ax, theme: Theme, *, xlabel: str = "", ylabel: str = "", title: str = "",
           subtitle: str = "", grid_axis: str = "x",
           title_y: float = 1.10, subtitle_y: float = 1.035) -> None:
    ax.set_facecolor(theme.surface)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(theme.grid)
        ax.spines[spine].set_linewidth(1.0)
    ax.tick_params(colors=theme.text_secondary, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=theme.grid, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=theme.text_secondary, fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=theme.text_secondary, fontsize=9.5)
    if title:
        ax.set_title("", pad=2)
        ax.text(0.0, title_y, title, transform=ax.transAxes, color=theme.text_primary,
                fontsize=13, fontweight="600", va="bottom")
    if subtitle:
        ax.text(0.0, subtitle_y, subtitle, transform=ax.transAxes, color=theme.text_secondary,
                fontsize=9.5, va="bottom")


def _new_figure(theme: Theme, width: float, height: float):
    figure, ax = plt.subplots(figsize=(width, height))
    figure.patch.set_facecolor(theme.surface)
    return figure, ax


def _system_label(system: str) -> str:
    """Human-readable axis label for an ablation or baseline row."""
    label = system.replace(" [CivicSignal]", "")
    if label.startswith("baseline: "):
        label = "baseline: " + label[len("baseline: "):].replace("_", " ")
    return label


def _save(figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170, bbox_inches="tight",
                   facecolor=figure.get_facecolor(), edgecolor="none")
    plt.close(figure)
    return path


# --------------------------------------------------------------------------- #
# Figure 1: ablation and baselines
# --------------------------------------------------------------------------- #


def figure_ablation(rows: Sequence[Dict[str, object]], theme: Theme, path: Path) -> Path:
    """Horizontal bars of pair-F1, with the shipped configuration highlighted.

    One measure, many systems -> ranked horizontal bars.  Two colours carry one
    bit of meaning (shipped configuration vs. everything else) and both are
    named in the legend, with every bar directly labelled with its value.
    """
    data = sorted(rows, key=lambda r: float(r["pair_f1"]))
    labels = [_system_label(str(r["system"])) for r in data]
    values = [float(r["pair_f1"]) for r in data]
    shipped = [bool("[CivicSignal]" in str(r["system"])) for r in data]

    figure, ax = _new_figure(theme, 9.4, 0.42 * len(data) + 1.9)
    positions = np.arange(len(data))
    colors = [theme.series[1] if flag else theme.series[0] for flag in shipped]
    bars = ax.barh(positions, values, height=0.62, color=colors, linewidth=0)
    for bar in bars:
        # 4px rounded data-end, anchored at the baseline.
        bar.set_joinstyle("round")
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=9.5, color=theme.text_primary)
    ax.set_xlim(0, max(values + [0.1]) * 1.18)
    for position, value in zip(positions, values):
        ax.text(value + 0.012, position, f"{value:.3f}", va="center",
                fontsize=9, color=theme.text_primary)
    _style(
        ax, theme,
        xlabel="Pair-level F1 (higher is better)",
        title="Which signals are needed to group complaints into problems?",
        subtitle="Pair-F1 on the held-out evaluation corpus; tuned on separate "
                 "development corpora.",
    )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=theme.series[1]),
        plt.Rectangle((0, 0), 1, 1, color=theme.series[0]),
    ]
    legend = ax.legend(handles, ["CivicSignal configuration", "Ablation / baseline"],
                       loc="lower right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(theme.text_secondary)
    return _save(figure, path)


# --------------------------------------------------------------------------- #
# Figure 2: the weight surface
# --------------------------------------------------------------------------- #


def figure_weight_surface(
    rows: Sequence[Dict[str, object]], theme: Theme, path: Path,
    *, gate: Optional[float] = None, metric: str = "pair_f1",
    selected: Optional[Dict[str, float]] = None,
) -> Path:
    """Heatmap of the development pair-F1 over the geographic/temporal weights.

    Continuous magnitude -> one-hue sequential ramp, light to dark, with every
    cell numerically annotated so the figure is readable without the colour.
    """
    if gate is None and selected is not None and "time_gate_days" in selected:
        gate = float(selected["time_gate_days"])
    if gate is None:
        gates = sorted({float(r.get("time_gate_days", 0.0)) for r in rows})
        best_by_gate = {
            g: max(
                (float(r[metric]) for r in rows if float(r.get("time_gate_days", 0.0)) == g),
                default=0.0,
            )
            for g in gates
        }
        gate = max(best_by_gate, key=lambda g: best_by_gate[g]) if gates else 0.0

    selected = [r for r in rows if float(r.get("time_gate_days", 0.0)) == gate]
    betas = sorted({float(r["beta_geo"]) for r in selected})
    gammas = sorted({float(r["gamma_time"]) for r in selected})
    grid = np.full((len(betas), len(gammas)), np.nan)
    aggregate: Dict[tuple, List[float]] = {}
    for row in selected:
        key = (float(row["beta_geo"]), float(row["gamma_time"]))
        aggregate.setdefault(key, []).append(float(row[metric]))
    for i, beta in enumerate(betas):
        for j, gamma in enumerate(gammas):
            values = aggregate.get((beta, gamma))
            if values:
                grid[i, j] = float(np.mean(values))

    figure, ax = _new_figure(theme, 7.6, 5.4)
    cmap = ListedColormap(list(theme.sequential))
    image = ax.imshow(grid, cmap=cmap, aspect="auto", origin="lower",
                      vmin=np.nanmin(grid), vmax=np.nanmax(grid))
    ax.set_xticks(range(len(gammas)))
    ax.set_xticklabels([f"{g:g}" for g in gammas])
    ax.set_yticks(range(len(betas)))
    ax.set_yticklabels([f"{b:g}" for b in betas])
    midpoint = (np.nanmin(grid) + np.nanmax(grid)) / 2.0
    for i in range(len(betas)):
        for j in range(len(gammas)):
            if np.isnan(grid[i, j]):
                continue
            # Text ink, not series colour: light on dark cells, dark on light.
            ink = theme.surface if grid[i, j] > midpoint else theme.text_primary
            if theme.name == "dark":
                ink = theme.text_primary if grid[i, j] > midpoint else theme.text_secondary
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                    fontsize=8.5, color=ink)
    if selected is not None and "beta_geo" in selected and "gamma_time" in selected:
        try:
            best_index = (betas.index(float(selected["beta_geo"])),
                          gammas.index(float(selected["gamma_time"])))
        except ValueError:
            best_index = np.unravel_index(np.nanargmax(grid), grid.shape)
    else:
        best_index = np.unravel_index(np.nanargmax(grid), grid.shape)
    ax.add_patch(
        plt.Rectangle(
            (best_index[1] - 0.5, best_index[0] - 0.5), 1, 1,
            fill=False, edgecolor=theme.series[1], linewidth=2.4,
        )
    )
    _style(
        ax, theme,
        xlabel="Temporal weight  γ", ylabel="Geographic weight  β",
        title="Where the fused metric works best",
        subtitle=f"Mean development pair-F1, temporal gate = {gate:.0f} days. "
                 f"Orange outline marks the selected operating point.",
        grid_axis="both",
    )
    ax.grid(False)
    bar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=theme.text_secondary, labelsize=8.5, length=0)
    bar.set_label("pair-F1", color=theme.text_secondary, fontsize=9)
    return _save(figure, path)


# --------------------------------------------------------------------------- #
# Figure 3: confounder separation
# --------------------------------------------------------------------------- #


def figure_confounders(rows: Sequence[Dict[str, object]], theme: Theme, path: Path) -> Path:
    """Grouped bars: which signal is *required* to resolve each trap.

    Exactly three series, each also distinguished by a hatch texture, so the
    chart survives colour-vision deficiency, greyscale printing and
    forced-colours mode.  Only the bars that fall short of a perfect 1.00 are
    labelled - labelling every bar would be twenty-nine repetitions of "1.00"
    obscuring the three numbers that carry the finding.
    """
    roles = [
        ("category_confounder_rate", "Same issue, far apart (needs geography)", ""),
        ("colocation_confounder_rate", "Same corner, different issue (needs semantics)", "///"),
        ("temporal_split_rate", "Same corner & issue, months apart (needs time)", "..."),
    ]
    systems = [_system_label(str(r["system"])) for r in rows]
    figure, ax = _new_figure(theme, 11.4, 6.4)
    positions = np.arange(len(systems))
    width = 0.26
    for index, (key, label, hatch) in enumerate(roles):
        raw = [float(r.get(key, float("nan"))) for r in rows]
        values = [0.0 if np.isnan(v) else v for v in raw]
        offset = (index - 1) * width
        ax.bar(positions + offset, values, width=width * 0.9,
               color=theme.series[index], label=label, linewidth=0,
               hatch=hatch, edgecolor=theme.surface)
        for position, value, original in zip(positions, values, raw):
            if np.isnan(original):
                # No pair of this kind was recovered well enough to judge.
                ax.text(position + offset, 0.03, "n/a", ha="center", rotation=90,
                        fontsize=7.6, color=theme.text_secondary)
                continue
            if value >= 0.999:
                continue  # selective labels: only the imperfect bars
            if value <= 0.001:
                # A zero bar has no height to label against, and three adjacent
                # zeros would overprint - set these upright instead.
                ax.text(position + offset, 0.03, "0.00", ha="center", rotation=90,
                        fontsize=7.6, color=theme.text_primary)
                continue
            ax.text(position + offset, value + 0.022, f"{value:.2f}", ha="center",
                    fontsize=8.4, color=theme.text_primary)
    ax.set_xticks(positions)
    ax.set_xticklabels(systems, rotation=26, ha="right", fontsize=8.6,
                       color=theme.text_primary)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    _style(
        ax, theme, ylabel="Fraction of planted pairs kept apart",
        grid_axis="y",
    )
    ax.text(0.0, 1.30, "Each signal resolves a trap the others cannot",
            transform=ax.transAxes, color=theme.text_primary, fontsize=13,
            fontweight="600", va="bottom")
    ax.text(0.0, 1.235,
            "Adversarial problem pairs planted in the evaluation corpus. Unlabelled bars "
            "reach 1.00 - every pair kept separate.",
            transform=ax.transAxes, color=theme.text_secondary, fontsize=9.2, va="bottom")
    legend = ax.legend(loc="lower left", frameon=False, fontsize=8.8, ncols=1,
                       bbox_to_anchor=(0.0, 1.015), handlelength=1.6)
    for text in legend.get_texts():
        text.set_color(theme.text_secondary)
    figure.subplots_adjust(top=0.70)
    return _save(figure, path)


# --------------------------------------------------------------------------- #
# Figure 4: persistence threshold sweep
# --------------------------------------------------------------------------- #


def figure_threshold_sweep(
    rows: Sequence[Dict[str, object]], theme: Theme, path: Path,
    *, rule: str = "is_recurring OR PIS>=tau",
) -> Path:
    """Precision / recall / F1 of persistent-problem detection vs the threshold."""
    selected = sorted(
        (r for r in rows if r.get("rule") == rule), key=lambda r: float(r["threshold"])
    )
    thresholds = [float(r["threshold"]) for r in selected]
    series = [
        ("persistence_precision", "Precision", "o", "-"),
        ("persistence_recall", "Recall", "s", "--"),
        ("persistence_f1", "F1", "D", "-."),
    ]
    figure, ax = _new_figure(theme, 8.2, 5.0)
    for index, (key, label, marker, linestyle) in enumerate(series):
        values = [float(r[key]) for r in selected]
        ax.plot(thresholds, values, color=theme.series[index], linewidth=2.0,
                marker=marker, markersize=6.5, linestyle=linestyle,
                markeredgecolor=theme.surface, markeredgewidth=1.4, label=label)
        # Direct label at the right-hand end, so identity is never colour-alone.
        ax.annotate(label, (thresholds[-1], values[-1]),
                    textcoords="offset points", xytext=(8, 0), va="center",
                    fontsize=9, color=theme.text_primary)
    best = max(selected, key=lambda r: float(r["persistence_f1"]))
    ax.axvline(float(best["threshold"]), color=theme.text_secondary, linewidth=1.0,
               linestyle=":", alpha=0.8)
    ax.annotate(
        f"operating point τ = {float(best['threshold']):.2f}",
        (float(best["threshold"]), 0.06), textcoords="offset points", xytext=(6, 0),
        fontsize=8.8, color=theme.text_secondary,
    )
    ax.set_xlim(min(thresholds) - 0.02, max(thresholds) + 0.16)
    ax.set_ylim(0, 1.05)
    _style(
        ax, theme, xlabel="Persistence Index threshold  τ",
        ylabel="Score",
        title="Finding the problems that really keep coming back",
        subtitle="A cluster is flagged when repeat failure is observed, or its Persistence "
                 "Index reaches τ.",
        grid_axis="both",
    )
    legend = ax.legend(loc="lower left", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(theme.text_secondary)
    return _save(figure, path)


# --------------------------------------------------------------------------- #
# Figure 5: the life of one persistent problem
# --------------------------------------------------------------------------- #


def figure_problem_timeline(problem, complaints_by_id: Dict[str, object],
                            theme: Theme, path: Path,
                            subtitle: Optional[str] = None) -> Path:
    """Weekly complaint volume for one problem, with closures and relapses marked.

    This is the figure that makes the concept concrete: bars are reports, the
    vertical rules are moments the municipality declared the matter closed, and
    the markers are the first complaint that arrived afterwards.
    """
    members = [complaints_by_id[cid] for cid in problem.complaint_ids if cid in complaints_by_id]
    if not members:
        raise ValueError("no complaints available for this problem")
    times = sorted(c.created_at for c in members)
    start = times[0]
    span_days = max(1.0, (times[-1] - start).total_seconds() / 86400.0)
    n_weeks = int(span_days // 7) + 1
    counts = np.zeros(n_weeks, dtype=int)
    for moment in times:
        counts[min(n_weeks - 1, int((moment - start).total_seconds() / 86400.0 // 7))] += 1

    figure, ax = _new_figure(theme, 10.0, 4.8)
    peak = int(max(counts)) if len(counts) else 1
    # Reserve a clear band above the bars for the closure / relapse annotations,
    # so no marker or label is ever drawn on top of the data.
    band = peak * 1.14
    ax.set_ylim(0, peak * 1.34)
    ax.bar(np.arange(n_weeks), counts, width=0.74, color=theme.series[0], linewidth=0,
           label="Complaints received")

    for index, episode in enumerate(problem.episodes):
        closed_week = (episode.resolved_at - start).total_seconds() / 86400.0 / 7.0
        repeat_week = (episode.first_repeat_at - start).total_seconds() / 86400.0 / 7.0
        ax.axvline(closed_week, color=status_color(theme, "effective"), linewidth=1.5,
                   linestyle="--", alpha=0.85,
                   label="Officially closed" if index == 0 else None)
        ax.plot([repeat_week], [band], marker="v", markersize=9,
                color=status_color(theme, "repair_not_durable"),
                markeredgecolor=theme.surface, markeredgewidth=1.4,
                label="Problem returned" if index == 0 else None)
        # Stagger: relapses often fall within a week of one another.
        lift = 11 + 12 * (index % 2)
        ax.annotate(
            f"+{episode.days_to_recur:.0f}d",
            (repeat_week, band), textcoords="offset points",
            xytext=(0, lift), ha="center", fontsize=8.2, color=theme.text_secondary,
        )

    tick_weeks = np.arange(0, n_weeks, max(1, n_weeks // 10))
    ax.set_xticks(tick_weeks)
    ax.set_xticklabels(
        [(start + timedelta(days=int(week) * 7)).strftime("%d %b") for week in tick_weeks],
        fontsize=8.6, color=theme.text_secondary,
    )
    _style(
        ax, theme, ylabel="Complaints per week",
        title=problem.label,
        subtitle=subtitle or (
            f"{problem.size} complaints · {problem.distinct_citizens} citizens · "
            f"{len(problem.episodes)} relapse(s) after {problem.n_resolutions} closure(s) "
            f"· Persistence Index {problem.persistence_index:.2f}"
        ),
        grid_axis="y",
        title_y=1.20,
        subtitle_y=1.135,
    )
    # Above the axes, not over the data: the relapse band occupies the top of
    # the plot, so an in-plot legend would hide exactly what the figure is for.
    legend = ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.005), ncols=3,
                       frameon=False, fontsize=9, handlelength=1.8)
    for text in legend.get_texts():
        text.set_color(theme.text_secondary)
    return _save(figure, path)


# --------------------------------------------------------------------------- #
# Figure 6: corpus composition
# --------------------------------------------------------------------------- #


def figure_corpus_overview(stats: Dict[str, object], theme: Theme, path: Path) -> Path:
    """Three small multiples describing the evaluation corpus."""
    languages = dict(stats.get("languages", {}))  # type: ignore[arg-type]
    categories = dict(stats.get("categories", {}))  # type: ignore[arg-type]
    archetypes = dict(stats.get("archetypes", {}))  # type: ignore[arg-type]
    language_names = {"en": "English", "hi": "Hindi", "mr": "Marathi"}
    archetype_names = {
        "recurring": "Recurring\n(persistent)",
        "unresolved": "Never closed\n(persistent)",
        "one_off": "One-off\n(not persistent)",
    }

    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.4),
                               gridspec_kw={"width_ratios": [1, 1.9, 1]})
    figure.patch.set_facecolor(theme.surface)

    ax = axes[0]
    keys = sorted(languages, key=lambda k: -languages[k])
    ax.bar([language_names.get(k, k) for k in keys], [languages[k] for k in keys],
           color=theme.series[0], width=0.6, linewidth=0)
    for index, key in enumerate(keys):
        ax.text(index, languages[key], f"{languages[key]}", ha="center", va="bottom",
                fontsize=9, color=theme.text_primary)
    _style(ax, theme, title="Languages", ylabel="Complaints", grid_axis="y")

    ax = axes[1]
    keys = sorted(categories, key=lambda k: -categories[k])
    ax.barh([k.replace("_", " ") for k in keys][::-1],
            [categories[k] for k in keys][::-1],
            color=theme.series[0], height=0.66, linewidth=0)
    for index, key in enumerate(keys[::-1]):
        ax.text(categories[key] + 2, index, f"{categories[key]}", va="center",
                fontsize=8.6, color=theme.text_primary)
    _style(ax, theme, title="Issue categories", grid_axis="x")
    ax.tick_params(labelsize=8.8)

    ax = axes[2]
    keys = ["recurring", "unresolved", "one_off"]
    values = [archetypes.get(k, 0) for k in keys]
    ax.bar([archetype_names[k] for k in keys], values, color=theme.series[0],
           width=0.6, linewidth=0)
    for index, value in enumerate(values):
        ax.text(index, value, f"{value}", ha="center", va="bottom", fontsize=9,
                color=theme.text_primary)
    _style(ax, theme, title="Ground-truth problems", ylabel="Problems", grid_axis="y")
    ax.tick_params(labelsize=8.6)

    figure.suptitle("")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(figure, path)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def render_all_figures(
    experiment_outputs,
    result,
    output_dir: str | Path = "outputs/figures",
    *,
    themes: Sequence[Theme] = (LIGHT, DARK),
) -> Dict[str, List[Path]]:
    """Render every figure in every theme; returns ``{figure_name: [paths]}``."""
    directory = Path(output_dir)
    produced: Dict[str, List[Path]] = {}
    complaints_by_id = {c.complaint_id: c for c in result.complaints}
    # Illustrate the mechanism with a *coherent* recurring problem: among the
    # highest-ranked ones that actually relapsed, take the tightest cluster, so
    # the figure shows repeat failure rather than the messiness of a merge. The
    # subtitle states its rank, so the choice is visible rather than flattering.
    ranked = result.ranked_problems
    candidates = [(i, p) for i, p in enumerate(ranked[:8], start=1) if p.episodes]
    if candidates:
        rank, top = max(candidates, key=lambda item: item[1].cohesion)
    elif ranked:
        rank, top = 1, ranked[0]
    else:
        rank, top = 0, None
    timeline_subtitle = None
    if top is not None:
        timeline_subtitle = (
            f"Ranked #{rank} · {top.size} complaints · "
            f"{top.distinct_citizens} citizens · {len(top.episodes)} relapse(s) after "
            f"{top.n_resolutions} closure(s) · Persistence Index "
            f"{top.persistence_index:.2f}"
        )

    for theme in themes:
        folder = directory if theme.name == "light" else directory / "dark"
        jobs = [
            ("ablation", lambda p: figure_ablation(experiment_outputs.ablation, theme, p)),
            ("weight_surface",
             lambda p: figure_weight_surface(
                 experiment_outputs.weight_sweep, theme, p,
                 selected=(experiment_outputs.environment or {}).get(
                     "selected_hyperparameters"
                 ),
             )),
            ("confounder_separation",
             lambda p: figure_confounders(experiment_outputs.confounders, theme, p)),
            ("persistence_thresholds",
             lambda p: figure_threshold_sweep(experiment_outputs.threshold_sweep, theme, p)),
            ("corpus_overview",
             lambda p: figure_corpus_overview(experiment_outputs.corpus_stats, theme, p)),
        ]
        if top is not None:
            jobs.append(
                ("problem_timeline",
                 lambda p: figure_problem_timeline(top, complaints_by_id, theme, p,
                                                   subtitle=timeline_subtitle))
            )
        for name, builder in jobs:
            try:
                path = builder(folder / f"{name}.png")
                produced.setdefault(name, []).append(path)
            except Exception as exc:  # a figure must never break a pipeline run
                LOGGER.warning("could not render figure %s (%s): %s", name, theme.name, exc)
    LOGGER.info("rendered %d figures into %s", sum(len(v) for v in produced.values()), directory)
    return produced
