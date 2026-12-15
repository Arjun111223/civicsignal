# Design notes

Why the system is built the way it is, including the decisions that turned out to
be wrong.

---

## 1. The unit of output is a *problem*, not a ticket

Everything follows from this. A grievance platform's unit is the complaint; it
classifies, routes and closes each one. CivicSignal's unit is the
`ProblemCluster` - a place, a failure mode, a history of closures and relapses, a
priority score and a set of quotes that justify it. Complaints are evidence.

This is also why the output metrics are problem-level (`fragmentation`, `merging`,
`detection_rate`, persistence precision/recall) rather than only complaint-level
indices: two systems can have identical ARI while one splits a chronic problem
into five briefs and the other merges five problems into one.

## 2. Two stages: identity, then persistence

```
identity     = semantics + geography (+ a light temporal term and a hard gate)
persistence  = temporal analysis WITHIN each identified cluster
```

The separation matters because the two questions have different shapes. "Are these
the same problem?" is a similarity question answered over pairs. "Does this problem
keep coming back?" is a question about a *sequence* - the interleaving of complaint
arrivals and official closures - and cannot be expressed as a pairwise distance at
all. Trying to make clustering answer both is what produces the fragmentation
reported in [RESEARCH.md](RESEARCH.md).

## 3. Why HDBSCAN, and why it is implemented here

Requirements, in order of how binding they are:

1. **The number of problems is unknown.** Rules out k-means and any method that
   takes `k`. (The experiments include two oracle-`k` baselines anyway, and the
   fused approach beats both.)
2. **Noise must be a first-class outcome.** 18% of complaints are genuinely
   unrelated one-offs; a method that must assign every point is wrong by
   construction.
3. **Densities vary enormously.** A well-known chowk produces 60 reports; a back
   lane produces 7. A single global `eps` (DBSCAN) cannot serve both.
4. **The metric is custom.** The distance is a weighted fusion with hard gates,
   so the method must accept a precomputed matrix.

HDBSCAN satisfies all four. It is implemented in
`civicsignal/cluster/hdbscan_impl.py` rather than imported because the reference
package needs a C/C++ toolchain that is frequently unavailable, and because the
project should be able to show the mechanism rather than call it. The
implementation follows Campello, Moulavi and Sander (2013) - core distances,
mutual reachability, single-linkage hierarchy, condensed tree, excess-of-mass
selection, membership probabilities, GLOSH-style outlier scores - and is validated
against scikit-learn's HDBSCAN in the test suite.

SciPy's `linkage(..., method="single")` is used for the hierarchy step. This is
exact, not an approximation: single linkage *is* the minimum-spanning-tree merge
order on the mutual-reachability metric.

## 4. Gates versus weights

A weighted average can always be overridden. Two complaints with identical wording
sit at semantic distance ~0, so with any finite geographic weight a pair 40 km
apart can still end up closer than a genuinely related pair with different wording.
A **gate** cannot be outvoted:

```python
fused[geo_km > geo_gate_km] = 1.0
fused[time_days > time_gate_days] = 1.0
```

Gates encode categorical claims - "these cannot be the same incident" - which is a
different kind of statement from "this counts somewhat against them being the
same". The experiments show the distinction is not cosmetic: a hard 60-day temporal
gate beats a large soft temporal weight, because the gate separates the unrelated
pairs without penalising everything in between.

## 5. Concept salience: the fix that mattered most

The fallback encoder initially separated categories poorly (mean cosine gap 0.109
between same-category and different-category pairs). The cause was that every
complaint, regardless of category, contains the same modifier clauses - urgency,
duration, stated impact on children or the elderly - and those dominated the
representation.

The fix was to weight each concept by how much it says about *what kind of problem
this is*: topical concepts (`pothole`, `sewage`, `street_light`) at full weight,
universal modifier concepts at 0.18. The gap roughly doubled, to **0.219**, with
no loss of cross-lingual alignment.

Two things are worth noting about this. First, the weights come from the domain
lexicon, not from corpus labels, so it is not supervision leaking into the encoder.
Second, the same concepts that are *noise for grouping* are *signal for severity* -
they are down-weighted in `embeddings.py` and up-weighted in
`classification.py`. A concept's usefulness depends on the question.

## 6. Severity and category: two estimators, deliberately

Each task has a lexical estimator and a supervised head.

The lexical estimator needs no training data, works on day one of a deployment,
handles a brand-new category with no labelled history, and can be explained to an
administrator ("flagged critical because the text mentions *children* and
*accident*"). The supervised head is more accurate where labels exist. The pipeline
uses the head when it is confident and falls back to the lexical score otherwise.

Both are reported with held-out scores rather than asserted.

## 7. The Persistence Index uses saturating transforms, not min-max

Min-max scaling over the current batch would make a score mean something different
every week - a problem's priority would change because *other* problems changed.
Each component instead uses `1 - exp(-x/scale)`, so the mapping from measurement to
score is fixed and a dashboard can be trusted across runs. Components and weights
are returned with every score, so a ranking can always be explained.

The recency discount deserves a note: a problem nobody has complained about for two
months has its trend component discounted, because "getting worse" is only
actionable if it is still happening.

## 8. Evidence selection is diversified, not top-3

A brief quotes the **first** report (when it began), a report filed **after an
official closure** (the direct evidence of repeat failure), the **most recent**
report (that it is still live), and then fills remaining slots with languages not
yet represented - because a problem reported in three languages is a shared public
nuisance rather than one society's private grievance.

Complaints with a high outlier score are never quoted. A mis-grouped complaint
quoted as evidence destroys trust in the entire brief, which costs far more than
the marginal quote is worth.

## 9. Visual decisions

- At most **three** categorical series per figure, because only the first three
  slots of the palette clear the colour-vision separation gate on all pairs.
  Anything needing a fourth is faceted.
- Colour is never the only encoding: each series also carries a direct label and
  its own marker, line style or hatch.
- Magnitude uses a single-hue sequential ramp, never a rainbow.
- Dark mode is **selected**, not inverted - the same hues re-stepped for the dark
  surface.
- Every figure has a CSV companion, and the dashboard has a table view, because
  several light-mode series colours sit below the 3:1 contrast threshold and the
  obligation that creates is to make every encoded value readable as text.

## 10. Decisions that were wrong

Kept here because the reasoning is the useful part.

**"Keep time out of the identity metric."** The original hypothesis was that since
a persistent problem is by definition spread over time, any temporal term would
fragment it. Measurement contradicted this: a small weight (γ=0.10) plus a hard
60-day gate beats having no temporal signal by 0.095 pair-F1. The hypothesis was
right about *large* weights - at γ=0.60 the ability to separate two different
problems at one street corner collapses from 0.75 to 0.14 - but wrong about small
ones, and wrong to treat a gate and a weight as the same mechanism. The defaults
follow the measurements, and `cluster/fusion.py` documents the correction.

**Letting ablation rows inherit the active configuration.** The first version of
the experiment suite applied each ablation as a partial override of the *tuned*
config, so rows labelled "no time" silently inherited the tuned 60-day temporal
gate. Every temporal conclusion drawn from that table was meaningless. Ablation
configurations now state all five metric knobs explicitly and are merged onto an
all-zero default.

**Pairing planted confounders by position.** Confounder partners are drawn from a
shuffled pool, so they are not adjacent in problem-id order - but the first
evaluation reconstructed pairs by adjacency, and was therefore testing problems
that had never been planted together. Pairs now carry an explicit
`confounder_pair_id`.

**Letting a system earn confounder credit by abstaining.** A configuration that
dissolves both members of a pair into noise was scored as having "separated" them.
Pairs are now evaluable only when both problems were actually recovered, which is
what exposed `time only` as recovering almost nothing (0 of 8 pairs evaluable).

**Unique coordinates per problem.** The first corpus gave every problem its own
anchor, and geography alone then scored ARI 0.92 - the evaluation was rewarding a
system that need not read the complaint. The corpus was wrong, not the method.
Hotspots fixed it.

**Random severity jitter.** Ground-truth severity initially carried ±1 random
jitter, and the supervised head scored 0.50 because it was learning noise. Severity
is now recoverable from the text, with a stated 10% annotator-disagreement rate.

**Tuning on the evaluation corpus.** The first experiment run selected β and γ on
the same corpus it reported. That makes every number optimistic. Hyper-parameters
are now selected on separate development corpora, generated before the evaluation
corpus exists.
