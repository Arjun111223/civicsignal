# CivicSignal

**Finding the civic problems a city keeps failing to fix.**

A conventional grievance system treats 50 complaints about the same overflowing
garbage point as 50 tickets. It classifies each one, routes it, closes it, and
reports a healthy resolution rate. What it never says is that the same corner has
been "resolved" four times this year and is broken again.

CivicSignal turns a stream of free-text citizen complaints in **English, Hindi and
Marathi** into a ranked map of *persistent problems*: where the same failure keeps
coming back, how often repairs fail to hold, and which closures were filed while
complaints were still arriving.

![One discovered problem: three complaint bursts, each followed by an official closure, each followed by the problem returning after 15, then 9, then 6 days](outputs/figures/problem_timeline.png)

*One problem CivicSignal found. Three bursts of complaints, three official
closures, three relapses - and the gap before each relapse is shrinking. A
per-ticket system records this as three successful resolutions.*

```
complaints (en/hi/mr)
  -> normalise + language ID + civic NER
  -> multilingual sentence embeddings
  -> category & severity classification
  -> fused semantic + geographic + temporal clustering (HDBSCAN)   [problem identity]
  -> temporal profiling + repeat-failure detection                 [persistence]
  -> cluster anomaly detection
  -> Persistence Index Score + ranking
  -> evidence-backed administrator briefs + HTML dashboard
```

---

## Quick start

```bash
pip install -r requirements.txt
python run_pipeline.py                 # generate, analyse, evaluate, report
```

Or use the CLI directly:

```bash
python -m civicsignal info             # what this installation can do
python -m civicsignal generate         # write a labelled multilingual corpus
python -m civicsignal run              # discover problems, write briefs + dashboard
python -m civicsignal experiment       # the full research evaluation + figures
python -m civicsignal all              # everything, in order
```

Useful flags (accepted before or after the sub-command):

| Flag | Effect |
|---|---|
| `--complaints 4000 --problems 120` | a bigger corpus |
| `--seed 99` | a different corpus draw |
| `--embedding-backend sentence-transformers` | force real transformer embeddings |
| `--cluster-backend hdbscan` | use the reference HDBSCAN library |
| `-o results/` | write somewhere else |
| `-q` | quiet |

Open **`outputs/dashboard.html`** when it finishes. On Windows, set
`PYTHONIOENCODING=utf-8` if your console cannot print Devanagari.

### It runs with no heavy dependencies

Only numpy, scipy, scikit-learn, pandas and matplotlib are required. Two components
that normally need large optional packages are implemented in this repository:

* **HDBSCAN** - `civicsignal/cluster/hdbscan_impl.py` implements the full
  algorithm (core distances, mutual reachability, single-linkage hierarchy,
  condensed tree, excess-of-mass selection, membership probabilities, GLOSH-style
  outlier scores) over a *precomputed custom metric*. It is validated against
  scikit-learn's reference HDBSCAN in `tests/test_cluster.py` (ARI agreement
  > 0.85, identical cluster counts).
* **Multilingual embeddings** - `civicsignal/text/embeddings.py` prefers
  `sentence-transformers` (LaBSE) when installed, and otherwise falls back to a
  *lexicon-bridged encoder* that projects all three languages onto shared concept
  axes. Install `sentence-transformers` and everything downstream improves with no
  code change.

---

## What makes this more than complaint classification

| Capability | What it answers |
|---|---|
| Multilingual grouping | Are "garbage not collected", "कचरा नहीं उठाया गया" and "कचरा उचलला नाही" the same problem? |
| Fused spatio-semantic clustering | Is this one problem, or two problems that merely sound alike? |
| **Repeat-failure detection** | Was this fixed, and did it break again? How many days did the repair hold? |
| **False-closure detection** | Was the ticket closed while complaints were still arriving? |
| Persistence Index Score | Of 80 discovered problems, which 15 should be acted on this week? |
| Evidence-backed briefs | Can the officer check every claim against a source complaint? |
| Cluster anomaly detection | Which problems behave unlike anything else in the city? |

The repeat-failure and false-closure signals are the point. Everything upstream
exists to make them computable.

---

## Outputs

| Path | Contents |
|---|---|
| `outputs/dashboard.html` | The administrator dashboard: ranked problems, evidence, recommended actions, filters, dark mode, table view |
| `outputs/ranked_problems.csv` | One row per discovered problem with every measured quantity |
| `outputs/problems.json` | Full briefs including evidence quotes and relapse histories |
| `outputs/complaints_enriched.csv` | Every complaint with its language, entities, category, severity and cluster |
| `outputs/run_report.json` | Configuration, corpus stats, clustering diagnostics, classifier scores |
| `outputs/corpus/` | The labelled synthetic corpus and its ground truth |
| `outputs/experiments/` | Ablation, baselines, weight sweep, confounder analysis, threshold sweep (JSON + CSV) |
| `outputs/figures/` | Report figures, light and dark |

---

## Research contribution

> Can combining semantic similarity, geographic proximity and time distinguish a
> genuinely recurring civic problem from a pile of unrelated complaints?

**Yes, and the experiments show precisely which signal does which job.** Full
numbers, method and limitations: **[`docs/RESEARCH.md`](docs/RESEARCH.md)**.
Headline results on a held-out evaluation corpus, with hyper-parameters selected
on separate development corpora:

* Semantics alone is almost useless for *grouping* (pair-F1 **0.16**) - every
  garbage complaint in the city looks alike, even though the same embedding
  classifies issue category at 0.89 accuracy.
* Geography alone does better (**0.46**) but merges the pothole and the dead street
  light at the same corner.
* The tuned fusion reaches **0.72**, beating the ward x category grouping municipal
  dashboards use today (**0.54**), k-means given the true number of problems
  (**0.20**), and exact text matching (**0.00** - no two citizens write the same
  sentence).
* **Leave-one-out shows all three signals are load-bearing**: removing geography
  costs 0.50 pair-F1, semantics 0.24, time 0.10. And each removal breaks precisely
  the adversarial case that signal was meant to resolve, dropping that separation
  rate to **0.00**.
* End-to-end persistent-problem detection: precision **0.77**, recall **0.84**, and
  **Precision@15 of 0.93** on the ranking an administrator actually reads.

A finding worth stating plainly, because it contradicted the original design
hypothesis: a **hard temporal gate** ("complaints more than 60 days apart are never
the same incident") outperforms a large soft temporal weight, which fragments
long-running problems - the exact failure the system exists to avoid.

---

## Evaluation data

Real grievance exports cannot be redistributed and, more importantly, do not carry
the label this project needs: *which complaints describe the same underlying
persistent problem*. `civicsignal/data/synthetic.py` therefore generates a labelled
corpus with three problem archetypes (recurring, never-closed, one-off) and three
**deliberate confounders** designed so that each can only be resolved by one
specific signal. See [`docs/DATA.md`](docs/DATA.md) for the generative model and
[`docs/RESEARCH.md`](docs/RESEARCH.md#threats-to-validity) for what synthetic
evaluation can and cannot establish.

---

## Project layout

```
civicsignal/
  config.py              every tunable parameter, JSON-serialisable
  schema.py              Complaint, ResolutionEvent, ProblemCluster
  pipeline.py            the end-to-end pipeline
  cli.py                 command line interface
  data/
    geography.py         Pune wards, localities, Devanagari aliases, landmarks
    templates.py         complaint phrasing banks for en/hi/mr
    synthetic.py         labelled corpus generator with planted confounders
  text/
    lexicon.py           cross-lingual civic concept lexicon + salience weights
    language.py          en/hi/mr identification (Devanagari is shared!)
    normalize.py         script-aware normalisation
    embeddings.py        transformer or lexicon-bridged encoder
    ner.py               locality / landmark / duration / impact / recurrence NER
  cluster/
    geo.py               haversine, centroids, spread
    hdbscan_impl.py      HDBSCAN from scratch over a precomputed metric
    fusion.py            the fused distance + the clusterer
  analysis/
    temporal.py          bursts, trend, seasonality, inter-arrival
    recurrence.py        repeat-failure and false-closure detection
    classification.py    category + severity, lexical and supervised
    anomaly.py           cluster-level Isolation Forest
    ranking.py           the Persistence Index Score
  report/
    summarize.py         evidence-backed administrator briefs
    theme.py             validated colour palette, light and dark
    plots.py             report figures
    dashboard.py         the static HTML dashboard
  evaluation/
    metrics.py           grouping and persistence-detection metrics
    baselines.py         five baselines, two with oracle k
    experiment.py        the four-part experiment suite
tests/                   77 tests
docs/                    RESEARCH.md, DATA.md, DESIGN.md
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations

Stated plainly, because they bound what the numbers mean:

1. **Evaluation is on synthetic data.** The generative process is informed by real
   municipal complaint patterns but is not a sample of them. The confounders are
   planted by the same code that is being tested, so they establish *that a signal
   is necessary*, not *how often that situation arises in Pune*.
2. **The fallback encoder is lexical, not neural.** Its cross-lingual alignment
   comes from a hand-built concept lexicon, so it generalises only to vocabulary
   the lexicon covers. Reported numbers are therefore a floor; install
   `sentence-transformers` for the intended configuration.
3. **Resolution records are assumed honest about timing.** False-closure detection
   infers dishonesty from complaint arrivals, which works only where closure
   timestamps are recorded at all.
4. **No geocoding.** Complaints are assumed to carry coordinates. Deriving them
   from free text is a real and separate problem.
