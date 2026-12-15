# -*- coding: utf-8 -*-
"""A self-contained HTML brief for municipal administrators.

The dashboard is written as one static file with no build step and no external
requests, because the realistic delivery channel for a municipal office is "a
file someone emails you" rather than a hosted app.

Design decisions that matter:

* **The ranking leads, the data supports it.**  The first thing on the page is a
  ranked list of problems with their evidence, not a chart of complaint volume.
* **Every claim is traceable.**  Each problem card carries verbatim citizen
  quotes with complaint ids, dates and languages, so a claim can be checked
  against the source record.
* **Status is never colour alone.**  Each verdict badge carries its label text
  and an icon-like glyph, which keeps it readable under colour-vision
  deficiency, greyscale printing and forced-colours mode.
* **A table view always exists.**  Light-mode series colours sit below the 3:1
  contrast threshold, so the obligation is to make every encoded value readable
  as text - the sparkline bars carry ``title`` tooltips and the ranked table
  repeats every number.
* **Dark mode is selected, not inverted** - the same hues re-stepped for the
  dark surface, via the shared palette in :mod:`civicsignal.report.theme`.
"""
from __future__ import annotations

import html
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Sequence

from ..schema import ProblemCluster
from .theme import DARK, LIGHT, VERDICT_LABEL, VERDICT_STATUS

LOGGER = logging.getLogger(__name__)

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}

VERDICT_GLYPH = {
    "effective": "✓",
    "partially_effective": "◑",
    "closed_on_paper": "⊘",
    "repair_not_durable": "↻",
    "never_closed": "●",
}


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _css() -> str:
    light, dark = LIGHT, DARK
    return f"""
:root {{
  color-scheme: light dark;
  --surface-1: {light.surface};
  --surface-2: {light.surface_alt};
  --border: {light.grid};
  --text-1: {light.text_primary};
  --text-2: {light.text_secondary};
  --series-1: {light.series[0]};
  --series-2: {light.series[1]};
  --series-3: {light.series[2]};
  --good: {light.good};
  --warning: {light.warning};
  --serious: {light.serious};
  --critical: {light.critical};
  --radius: 10px;
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) {{
    --surface-1: {dark.surface};
    --surface-2: {dark.surface_alt};
    --border: {dark.grid};
    --text-1: {dark.text_primary};
    --text-2: {dark.text_secondary};
    --series-1: {dark.series[0]};
    --series-2: {dark.series[1]};
    --series-3: {dark.series[2]};
    --good: {dark.good};
    --warning: {dark.warning};
    --serious: {dark.serious};
    --critical: {dark.critical};
  }}
}}
:root[data-theme="dark"] {{
  --surface-1: {dark.surface};
  --surface-2: {dark.surface_alt};
  --border: {dark.grid};
  --text-1: {dark.text_primary};
  --text-2: {dark.text_secondary};
  --series-1: {dark.series[0]};
  --series-2: {dark.series[1]};
  --series-3: {dark.series[2]};
  --good: {dark.good};
  --warning: {dark.warning};
  --serious: {dark.serious};
  --critical: {dark.critical};
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 0 20px 72px;
  background: var(--surface-1); color: var(--text-1);
  font: 15px/1.55 -apple-system, "Segoe UI", Roboto, "Noto Sans Devanagari", sans-serif;
}}
.wrap {{ max-width: 1120px; margin: 0 auto; }}
header.masthead {{ padding: 40px 0 18px; border-bottom: 1px solid var(--border); }}
h1 {{ font-size: 29px; margin: 0 0 6px; letter-spacing: -0.01em; }}
.sub {{ color: var(--text-2); font-size: 14.5px; margin: 0; }}
.controls {{ display: flex; gap: 10px; align-items: center; margin: 18px 0 0; flex-wrap: wrap; }}
button, select {{
  font: inherit; font-size: 13.5px; padding: 7px 13px; cursor: pointer;
  background: var(--surface-2); color: var(--text-1);
  border: 1px solid var(--border); border-radius: 8px;
}}
button[aria-pressed="true"] {{ border-color: var(--series-1); color: var(--series-1); }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(168px, 1fr)); gap: 12px; margin: 26px 0 8px; }}
.kpi {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 16px; }}
.kpi .n {{ font-size: 27px; font-weight: 650; letter-spacing: -0.02em; }}
.kpi .l {{ color: var(--text-2); font-size: 12.5px; margin-top: 2px; }}
h2 {{ font-size: 19px; margin: 36px 0 4px; }}
h2 + .sub {{ margin-bottom: 14px; }}
.card {{
  background: var(--surface-2); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 18px 20px; margin: 0 0 14px;
}}
.card h3 {{ margin: 0 0 3px; font-size: 17px; line-height: 1.35; }}
.rank {{
  display: inline-block; min-width: 26px; margin-right: 8px; text-align: center;
  color: var(--text-2); font-variant-numeric: tabular-nums; font-weight: 650;
}}
.meta {{ color: var(--text-2); font-size: 13px; margin: 4px 0 10px; }}
.badges {{ display: flex; gap: 7px; flex-wrap: wrap; margin: 0 0 12px; }}
.badge {{
  font-size: 12px; padding: 3px 9px; border-radius: 999px;
  border: 1px solid currentColor; white-space: nowrap;
}}
.badge .g {{ margin-right: 5px; font-weight: 700; }}
.badge.good {{ color: var(--good); }}
.badge.warning {{ color: var(--warning); }}
.badge.serious {{ color: var(--serious); }}
.badge.critical {{ color: var(--critical); }}
.badge.neutral {{ color: var(--text-2); }}
.narrative {{ margin: 0 0 14px; }}
.bars {{ display: flex; align-items: flex-end; gap: 2px; height: 42px; margin: 2px 0 10px; }}
.bars i {{ display: block; width: 7px; background: var(--series-1); border-radius: 2px 2px 0 0; min-height: 2px; }}
.components {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px 18px; margin: 0 0 14px; }}
.comp {{ font-size: 12.5px; color: var(--text-2); }}
.comp b {{ color: var(--text-1); font-weight: 600; font-variant-numeric: tabular-nums; }}
.track {{ height: 5px; background: var(--border); border-radius: 3px; margin-top: 3px; overflow: hidden; }}
.track span {{ display: block; height: 100%; background: var(--series-1); border-radius: 3px; }}
blockquote {{
  margin: 0 0 9px; padding: 9px 13px; border-left: 3px solid var(--series-1);
  background: var(--surface-1); border-radius: 0 7px 7px 0; font-size: 14px;
}}
blockquote .q {{ display: block; margin-bottom: 4px; }}
blockquote cite {{ color: var(--text-2); font-size: 12px; font-style: normal; }}
.action {{
  border-left: 3px solid var(--series-2); background: var(--surface-1);
  padding: 10px 13px; border-radius: 0 7px 7px 0; font-size: 14px;
}}
details {{ margin-top: 12px; }}
summary {{ cursor: pointer; color: var(--text-2); font-size: 13px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 10px; }}
th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); }}
th {{ color: var(--text-2); font-weight: 600; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
footer {{ margin-top: 44px; padding-top: 18px; border-top: 1px solid var(--border);
          color: var(--text-2); font-size: 12.5px; }}
.hidden {{ display: none !important; }}
@media print {{ .controls {{ display: none; }} .card {{ break-inside: avoid; }} }}
"""


def _sparkline(weekly: Sequence[int], first_seen: str) -> str:
    if not weekly:
        return ""
    peak = max(weekly) or 1
    bars = "".join(
        f'<i style="height:{max(2, round(100 * value / peak))}%" '
        f'title="Week {index + 1}: {value} complaint(s)"></i>'
        for index, value in enumerate(weekly)
    )
    return (
        f'<div class="bars" role="img" aria-label="Weekly complaint counts from {_esc(first_seen)}: '
        f'{_esc(", ".join(str(v) for v in weekly))}">{bars}</div>'
    )


def _badge(text: str, status: str = "neutral", glyph: str = "") -> str:
    mark = f'<span class="g" aria-hidden="true">{_esc(glyph)}</span>' if glyph else ""
    return f'<span class="badge {status}">{mark}{_esc(text)}</span>'


def _problem_card(index: int, problem: ProblemCluster) -> str:
    brief: Dict[str, object] = problem.__dict__.get("brief", {})  # type: ignore[assignment]
    verdict = str(brief.get("verdict", "effective"))
    temporal: Dict[str, object] = brief.get("temporal", {})  # type: ignore[assignment]
    weights: Dict[str, float] = problem.component_weights

    badges = [
        _badge(VERDICT_LABEL.get(verdict, verdict), VERDICT_STATUS.get(verdict, "warning"),
               VERDICT_GLYPH.get(verdict, "")),
        _badge(problem.department),
        _badge(f"{problem.size} complaints"),
        _badge(f"{problem.distinct_citizens} citizens"),
        _badge(
            " / ".join(
                f"{LANGUAGE_NAMES.get(code, code)} {count}"
                for code, count in sorted(problem.languages.items(), key=lambda kv: -kv[1])
            )
        ),
    ]
    if problem.episodes:
        badges.append(
            _badge(f"{len(problem.episodes)} relapse(s) after closure", "critical", "↻")
        )
    if problem.n_open:
        badges.append(_badge(f"{problem.n_open} still open", "serious", "●"))
    if problem.anomaly_score >= 0.85:
        badges.append(_badge("Unusual behaviour", "warning", "⚠"))

    components = "".join(
        f'<div class="comp">{_esc(name.replace("_", " ").title())} '
        f'<b>{value:.2f}</b> <span>(weight {weights.get(name, 0):.2f})</span>'
        f'<div class="track"><span style="width:{max(0, min(100, round(value * 100)))}%"></span></div></div>'
        for name, value in problem.component_scores.items()
    )

    quotes = "".join(
        f"<blockquote><span class=\"q\">{_esc(item['text'])}</span>"
        f"<cite>{_esc(item['complaint_id'])} · {_esc(item['date'])} · "
        f"{_esc(item['language'])} · via {_esc(item['channel'])} · "
        f"{_esc(item['why_included'])}</cite></blockquote>"
        for item in problem.evidence
    )

    episode_rows = "".join(
        f"<tr><td class=\"num\">{e.episode_index}</td>"
        f"<td>{_esc(e.resolved_at.date())}</td>"
        f"<td>{_esc(e.first_repeat_at.date())}</td>"
        f"<td class=\"num\">{e.days_to_recur:.0f}</td>"
        f"<td class=\"num\">{len(e.repeat_complaint_ids)}</td></tr>"
        for e in problem.episodes
    )
    episode_table = (
        '<details><summary>Closure and relapse history</summary><table>'
        '<thead><tr><th class="num">#</th><th>Closed on</th><th>Came back on</th>'
        '<th class="num">Days</th><th class="num">Repeat reports</th></tr></thead>'
        f"<tbody>{episode_rows}</tbody></table></details>"
        if episode_rows else ""
    )

    return f"""
<article class="card" data-department="{_esc(problem.department)}"
         data-persistent="{str(problem.is_persistent_problem).lower()}"
         data-recurring="{str(problem.is_recurring).lower()}">
  <h3><span class="rank">{index}</span>{_esc(problem.label)}</h3>
  <p class="meta">Persistence Index <b>{problem.persistence_index:.2f}</b>
     &nbsp;·&nbsp; {_esc(problem.first_seen.date())} to {_esc(problem.last_seen.date())}
     ({problem.span_days:.0f} days) &nbsp;·&nbsp; radius {problem.radius_m:.0f} m
     &nbsp;·&nbsp; cluster #{problem.cluster_id}</p>
  <div class="badges">{''.join(badges)}</div>
  {_sparkline(temporal.get("weekly_counts", []), str(problem.first_seen.date()))}
  <p class="narrative">{_esc(problem.summary)}</p>
  <div class="components">{components}</div>
  <h4 style="margin:4px 0 8px;font-size:14px">Evidence from citizen complaints</h4>
  {quotes}
  <p class="action"><b>Recommended action.</b> {_esc(brief.get('recommended_action', ''))}</p>
  {episode_table}
</article>
"""


def _ranked_table(problems: Sequence[ProblemCluster]) -> str:
    rows = "".join(
        f"<tr><td class=\"num\">{index}</td><td>{_esc(p.label)}</td>"
        f"<td>{_esc(p.department)}</td>"
        f"<td class=\"num\">{p.persistence_index:.3f}</td>"
        f"<td class=\"num\">{p.size}</td><td class=\"num\">{p.distinct_citizens}</td>"
        f"<td class=\"num\">{p.n_resolutions}</td><td class=\"num\">{len(p.episodes)}</td>"
        f"<td class=\"num\">{p.n_open}</td>"
        f"<td class=\"num\">{p.oldest_open_days:.0f}</td>"
        f"<td class=\"num\">{p.span_days:.0f}</td>"
        f"<td class=\"num\">{p.radius_m:.0f}</td></tr>"
        for index, p in enumerate(problems, start=1)
    )
    return f"""
<table>
<thead><tr><th class="num">#</th><th>Problem</th><th>Department</th>
<th class="num">PIS</th><th class="num">Reports</th><th class="num">Citizens</th>
<th class="num">Closures</th><th class="num">Relapses</th><th class="num">Open</th>
<th class="num">Oldest (d)</th><th class="num">Span (d)</th>
<th class="num">Radius (m)</th></tr></thead>
<tbody>{rows}</tbody></table>
"""


def render_dashboard(
    result,
    output_path: str | Path = "outputs/dashboard.html",
    *,
    top_k: Optional[int] = None,
    experiment_summary: Optional[Dict[str, object]] = None,
) -> Path:
    """Write the administrator dashboard for one pipeline run."""
    problems = result.ranked_problems
    shown = problems[: (top_k or result.config.ranking.top_k)]
    report = result.to_run_report()
    stats = result.corpus.stats

    departments = sorted({p.department for p in shown})
    options = "".join(f'<option value="{_esc(d)}">{_esc(d)}</option>' for d in departments)

    kpis = [
        (f"{report['clustering']['n_clusters']}", "problem clusters discovered"),
        (f"{report['n_persistent_problems_reported']}", "reported as persistent"),
        (f"{report['n_recurring_problems']}", "with repeat failure after closure"),
        (f"{int(stats.get('n_complaints', 0))}", "complaints analysed"),
        (f"{len(stats.get('languages', {}))}", "languages understood"),
        (f"{int(sum(p.n_open for p in problems))}", "complaints still open"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="n">{_esc(n)}</div><div class="l">{_esc(l)}</div></div>'
        for n, l in kpis
    )

    evaluation_note = ""
    if experiment_summary:
        shipped = experiment_summary.get("rule_shipped_default", {})
        at_k = experiment_summary.get("precision_at_k", {})
        if shipped:
            evaluation_note = f"""
<h2>How much to trust this list</h2>
<p class="sub">Measured on a held-out evaluation corpus with known ground truth.
Hyper-parameters were selected on separate development corpora.</p>
<div class="card">
  <div class="components">
    <div class="comp">Persistence precision <b>{float(shipped.get('persistence_precision', 0)):.2f}</b>
      <span>- when flagged, how often it is really persistent</span></div>
    <div class="comp">Persistence recall <b>{float(shipped.get('persistence_recall', 0)):.2f}</b>
      <span>- share of genuinely persistent problems found</span></div>
    <div class="comp">Precision@10 <b>{float(at_k.get('precision_at_10', 0)):.2f}</b>
      <span>- accuracy of the top of this very ranking</span></div>
  </div>
</div>
"""

    cards = "".join(_problem_card(i, p) for i, p in enumerate(shown, start=1))
    generated = datetime.fromisoformat(report["generated_at"]).strftime("%d %B %Y, %H:%M")
    data_through = datetime.fromisoformat(report["as_of_data_date"]).strftime("%d %B %Y")

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CivicSignal - persistent civic problems</title>
<style>{_css()}</style>
</head>
<body>
<div class="wrap">
<header class="masthead">
  <h1>Persistent civic problems</h1>
  <p class="sub">{_esc(result.config.data.city)} &nbsp;·&nbsp; complaints through {_esc(data_through)}
     &nbsp;·&nbsp; generated {_esc(generated)}</p>
  <div class="controls">
    <button id="theme" aria-pressed="false">Dark mode</button>
    <button id="only-persistent" aria-pressed="false">Only persistent</button>
    <button id="only-recurring" aria-pressed="false">Only repeat failures</button>
    <select id="department"><option value="">All departments</option>{options}</select>
    <button id="toggle-table" aria-pressed="false">Table view</button>
  </div>
</header>

<div class="kpis">{kpi_html}</div>

<h2>Ranked problems</h2>
<p class="sub">Ordered by Persistence Index: recurrence, repeat failure after closure, time
   unresolved, severity, spatial concentration and current trend. Showing
   <span id="shown-count">{len(shown)}</span> of {len(problems)} discovered problems.</p>
<div id="cards">{cards}</div>

<section id="table-view" class="hidden">
  <h2>All discovered problems</h2>
  <p class="sub">Every value shown on the cards above, as text.</p>
  {_ranked_table(problems)}
</section>

{evaluation_note}

<footer>
  <p><b>How these groups were formed.</b> Complaints in English, Hindi and Marathi were
  embedded in a shared multilingual space, then clustered with HDBSCAN on a fused
  distance combining meaning (weight {result.config.cluster.alpha_semantic:g}),
  geographic proximity (weight {result.config.cluster.beta_geo:g}, hard limit
  {result.config.cluster.geo_gate_km:g} km) and time (weight
  {result.config.cluster.gamma_time:g}, hard limit
  {result.config.cluster.time_gate_days:g} days). Repeat failure was then detected inside
  each group by comparing complaint arrivals against official closure records, with a
  {result.config.recurrence.grace_period_days:g}-day grace period and a
  {result.config.recurrence.recurrence_window_days:g}-day relapse window.</p>
  <p>Embedding backend: {_esc(result.diagnostics.get('embedding', {}).get('backend', 'n/a'))}
     &nbsp;·&nbsp; clustering backend: {_esc(result.clustering.backend)}
     &nbsp;·&nbsp; language identification agreement:
     {float(result.diagnostics.get('language_id_agreement', 0)) * 100:.1f}%</p>
  <p>Generated by CivicSignal. Quotes are verbatim citizen complaint text; complaint ids
     refer to the source grievance records.</p>
</footer>
</div>
<script>
(function () {{
  var root = document.documentElement;
  var themeBtn = document.getElementById('theme');
  themeBtn.addEventListener('click', function () {{
    var dark = root.getAttribute('data-theme') === 'dark';
    root.setAttribute('data-theme', dark ? 'light' : 'dark');
    themeBtn.setAttribute('aria-pressed', String(!dark));
    themeBtn.textContent = dark ? 'Dark mode' : 'Light mode';
  }});

  var recurringBtn = document.getElementById('only-recurring');
  var persistentBtn = document.getElementById('only-persistent');
  var departmentSel = document.getElementById('department');
  var shownCount = document.getElementById('shown-count');
  function applyFilters() {{
    var onlyRecurring = recurringBtn.getAttribute('aria-pressed') === 'true';
    var onlyPersistent = persistentBtn.getAttribute('aria-pressed') === 'true';
    var department = departmentSel.value;
    var shown = 0;
    document.querySelectorAll('#cards .card').forEach(function (card) {{
      var ok = (!onlyRecurring || card.dataset.recurring === 'true')
            && (!onlyPersistent || card.dataset.persistent === 'true')
            && (!department || card.dataset.department === department);
      card.classList.toggle('hidden', !ok);
      if (ok) shown += 1;
    }});
    shownCount.textContent = String(shown);
  }}
  [recurringBtn, persistentBtn].forEach(function (button) {{
    button.addEventListener('click', function () {{
      var on = button.getAttribute('aria-pressed') === 'true';
      button.setAttribute('aria-pressed', String(!on));
      applyFilters();
    }});
  }});
  departmentSel.addEventListener('change', applyFilters);

  var tableBtn = document.getElementById('toggle-table');
  tableBtn.addEventListener('click', function () {{
    var view = document.getElementById('table-view');
    var on = tableBtn.getAttribute('aria-pressed') === 'true';
    tableBtn.setAttribute('aria-pressed', String(!on));
    view.classList.toggle('hidden', on);
    if (!on) view.scrollIntoView({{ behavior: 'smooth' }});
  }});
}})();
</script>
</body>
</html>
"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    LOGGER.info("dashboard written to %s", path)
    return path
