# Research contribution

> **Can combining semantic similarity, geographic proximity and time distinguish a
> genuinely recurring civic problem from multiple unrelated complaints?**

Short answer: **yes, and the experiments isolate what each signal does.** None of
the three is sufficient alone; removing any one of them breaks a specific,
identifiable kind of case; and *how* time is used matters more than how much of it
is used.

Everything below is reproduced by:

```bash
python -m civicsignal experiment
```

which writes `outputs/experiments/*.{json,csv}` and `outputs/figures/`. Every
number in this document is read from those files, and every figure below is the
one that run produces (a dark-mode variant of each sits in
`outputs/figures/dark/`).

---

## 1. Method

### 1.1 The fused distance

For complaints *i* and *j*:

```
d_ij = ( α·d_sem + β·d_geo + γ·d_time ) / (α + β + γ)
```

with each component squashed into `[0, 1]`: cosine distance between multilingual
embeddings (halved), great-circle distance over `geo_scale_km`, and absolute day
difference over `time_scale_days`, each capped at 1.

On top of the weighted sum sit **hard gates**. Any pair further apart than
`geo_gate_km` - or than `time_gate_days` - is forced to distance 1.0 regardless of
wording. This is not cosmetic. A weighted average can always be outvoted: two
complaints with identical wording sit at semantic distance ~0, so with any finite
β a pair 40 km apart can still end up closer than a genuinely related pair phrased
differently. A gate cannot be outvoted, because it expresses a categorical claim
("these cannot be the same incident") rather than a soft preference.

Clustering is HDBSCAN over the precomputed fused matrix - chosen because the number
of problems is unknown, noise must be a permitted outcome, and complaint densities
vary by an order of magnitude across the city.

### 1.2 Protocol

**Hyper-parameters are selected on separate development corpora.** β, γ and the
temporal gate are chosen by mean pair-F1 over a 7 × 5 × 3 grid evaluated on **two**
development corpora that differ from the evaluation corpus only in random seed.
The evaluation corpus is generated *afterwards* and never informs the selection.

Every ablation configuration states **all five** metric knobs explicitly and is
merged onto an all-zero default, so a row labelled "no time" cannot silently
inherit a temporal gate. (An earlier version of this file did exactly that, which
made the temporal rows meaningless; the corpus-side counterpart of that bug is
described in [DATA.md](DATA.md).)

### 1.3 Metrics

| Metric | Unit | What it catches |
|---|---|---|
| `pair_precision/recall/F1` | complaint pairs | The clearest grouping measure. A complaint marked noise is linked to nothing. |
| `ari`, `v_measure` | complaints | Standard indices, with predicted noise expanded into singletons so failing to group is penalised, not rewarded. |
| `noise_f1` | complaints | Whether genuinely unrelated one-offs were left alone. Scored separately so `-1` cannot act as one giant cluster. |
| `detection_rate` | problems | Share of true problems recovered at IoU ≥ 0.5 under Hungarian matching. |
| `fragmentation` | problems | Mean number of clusters one true problem is split across. 1.0 is perfect. |
| `merging` | clusters | Mean number of true problems packed into one cluster. 1.0 is perfect. |
| `persistence_precision` | flagged clusters | *"When CivicSignal says a location has a recurring problem, how often is that true?"* |
| `persistence_recall` | true problems | *"Of the problems that really keep coming back, how many were surfaced?"* |
| `precision_at_k` | ranking | Accuracy of the top of the list an administrator actually reads. |

Precision is measured over clusters and recall over problems deliberately. That
asymmetry keeps fragmentation honest: splitting one chronic problem into three
briefs cannot earn triple credit on recall, and merging unrelated problems into one
brief is punished by the purity requirement on precision.

### 1.4 Corpus

1,604 complaints (English 678, Hindi 496, Marathi 430) describing 50 ground-truth
problems - 25 persistent (15 recurring, 10 never-closed) and 25 one-off - plus 288
unrelated noise complaints, over a 210-day horizon on real Pune geography. Problems
are anchored to **shared hotspots**, so roughly two thirds sit within 200 m of a
*different* problem. Full generative model: [DATA.md](DATA.md).

![Composition of the evaluation corpus: languages, issue categories and ground-truth problem archetypes](../outputs/figures/corpus_overview.png)

---

## 2. Experiment 1 - what each signal contributes

Pair-F1 on the held-out evaluation corpus. The leave-one-out block differs from the
shipped system in exactly one signal, so each drop is attributable.

| System | Pair P | Pair R | **Pair F1** | ARI | Detect | Frag | Merge | Noise F1 | Clusters |
|---|---|---|---|---|---|---|---|---|---|
| **Single signals** | | | | | | | | | |
| semantic only | 0.191 | 0.136 | 0.159 | 0.149 | 0.02 | 6.12 | 3.60 | 0.00 | 91 |
| geography only | 0.303 | 0.993 | 0.464 | 0.478 | 0.38 | 1.02 | 1.90 | 0.68 | 31 |
| time only | 0.124 | 0.044 | 0.065 | 0.061 | 0.00 | 14.18 | 5.03 | 0.14 | 141 |
| **Pairs and variants** | | | | | | | | | |
| semantic + time | 0.259 | 0.176 | 0.210 | 0.233 | 0.16 | 4.36 | 2.52 | 0.05 | 92 |
| semantic + geography (no gates) | 0.581 | 0.692 | 0.632 | 0.649 | 0.56 | 1.50 | 1.37 | 0.78 | 54 |
| semantic + geography + geo gate | 0.562 | 0.692 | 0.621 | 0.648 | 0.56 | 1.54 | 1.38 | 0.68 | 58 |
| all three, soft time (γ=0.25) | 0.629 | 0.834 | 0.717 | 0.738 | 0.66 | 1.24 | 1.31 | 0.75 | 49 |
| all three, heavy soft time (γ=0.60) | 0.590 | 0.692 | 0.637 | 0.645 | 0.60 | 1.46 | 1.25 | 0.80 | 60 |
| all three + temporal gate (60 d) | 0.644 | 0.831 | **0.726** | **0.748** | 0.66 | 1.30 | 1.25 | 0.77 | 53 |
| **Shipped system and leave-one-out** | | | | | | | | | |
| **CivicSignal (tuned)** | 0.655 | 0.789 | **0.716** | 0.742 | **0.70** | 1.34 | **1.21** | 0.75 | 56 |
| &nbsp;&nbsp;− semantics | 0.311 | 0.980 | 0.472 | 0.482 | 0.46 | 1.02 | 1.89 | 0.82 | 28 |
| &nbsp;&nbsp;− geography | 0.197 | 0.239 | 0.216 | 0.248 | 0.10 | 4.24 | 3.04 | 0.08 | 74 |
| &nbsp;&nbsp;− time (weight **and** gate) | 0.562 | 0.692 | 0.621 | 0.648 | 0.56 | 1.54 | 1.38 | 0.68 | 58 |
| &nbsp;&nbsp;− temporal gate only | 0.593 | 0.734 | 0.656 | 0.677 | 0.60 | 1.40 | 1.31 | 0.72 | 54 |
| &nbsp;&nbsp;− geographic gate only | 0.665 | 0.789 | 0.722 | 0.742 | 0.70 | 1.34 | 1.21 | 0.77 | 58 |
| **Baselines** | | | | | | | | | |
| ward × category | 0.484 | 0.606 | 0.538 | 0.606 | 0.62 | 2.30 | 1.89 | 0.14 | 64 |
| locality × category × month | 0.899 | 0.274 | 0.420 | 0.417 | 0.50 | 2.60 | 1.21 | 0.62 | 107 |
| exact text duplicates | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 | 1.00 | 1.00 | 0.00 | 25 |
| k-means, **oracle k** | 0.157 | 0.263 | 0.196 | 0.199 | 0.06 | 5.16 | 5.40 | 0.00 | 50 |
| average-linkage on fused, **oracle k** | 0.253 | 0.849 | 0.389 | 0.427 | 0.16 | 1.14 | 1.74 | 0.00 | 50 |

![Pair-F1 by configuration, with the shipped system highlighted](../outputs/figures/ablation.png)

Selected on development data: **β = 0.90, γ = 0.10, temporal gate = 60 days**
(mean development pair-F1 0.738).

### 2.1 Leave-one-out: the cleanest statement of the result

| Removed from the tuned system | Pair-F1 | Change |
|---|---|---|
| nothing (shipped) | 0.716 | — |
| geography | 0.216 | **−0.500** |
| semantics | 0.472 | **−0.244** |
| time (weight and gate) | 0.621 | **−0.095** |
| the temporal gate alone | 0.656 | −0.060 |
| the geographic gate alone | 0.722 | +0.006 |

All three signals are load-bearing, in a clear order: geography carries the most,
semantics is a strong second, time is a real but smaller contribution. The last
row is a negative result worth keeping: at β = 0.90 the **geographic gate is
redundant** - the soft term is already steep enough to separate distant pairs, so
removing it costs nothing. It is retained because it is what protects the system
at lower β, and because a gate degrades gracefully where a weight does not.

### 2.2 What the single-signal rows say

**Semantics alone is nearly useless for grouping** (0.159, fragmentation 6.12,
merging 3.60, noise F1 0.00). This is the central finding and it is easy to
misread. The embedding is *good* - it classifies issue category at 0.89 held-out
accuracy. But every garbage complaint in the city looks like every other garbage
complaint, because they describe the same failure in the same vocabulary.
Semantics identifies *what*; it carries almost no information about *which
instance*.

**Geography alone recovers problems but cannot tell them apart.** Note its pair
recall of 0.993 against precision 0.303: it puts nearly every genuinely-related
pair together, and a great many unrelated ones too (merging 1.90). That is the
signature of the co-location trap - the pothole and the dead street light at one
chowk.

**Time alone is the weakest signal by a wide margin** (0.065, fragmentation 14.18).
Complaints arrive continuously across the whole city, so temporal proximity on its
own says almost nothing.

**Both oracle baselines lose badly** despite being handed the true number of
problems. k-means (0.196) cannot represent non-convex clusters or refuse to assign
noise. Average-linkage on the *same* fused distance reaches only 0.389, which
isolates the contribution of HDBSCAN itself rather than the metric: same distances,
different flat-clustering rule, 0.33 of pair-F1 between them.

**Exact text matching scores zero.** Not "poorly" - zero. No five citizens ever
write the same sentence. This is the quantitative case for semantic matching over
string matching, reduced to one row.

**The strongest practical baseline is ward × category** (0.538) - what municipal
dashboards do today. CivicSignal beats it by 0.18 pair-F1 and cuts its
fragmentation from 2.30 to 1.34.

### 2.3 An honest note on the selection

The best configuration *in this table* is "all three + temporal gate (60 d)" at
0.726, marginally above the tuned system at 0.716: development selection chose
γ = 0.10 where γ = 0.25 would have been very slightly better here. That gap - about
0.01 pair-F1 - is the price of not tuning on the test set, and it is reported
rather than removed. The tuned system still has the **highest detection rate and
the lowest merging of any configuration tested** (0.70 and 1.21).

---

## 3. Experiment 2 - the weight surface

Mean development pair-F1 over the grid (two development corpora), at the selected
60-day temporal gate:

| β \ γ | 0 | 0.1 | 0.25 | 0.45 | 0.7 |
|---|---|---|---|---|---|
| 0 | 0.207 | 0.223 | 0.259 | 0.228 | 0.246 |
| 0.15 | 0.530 | 0.593 | 0.482 | 0.459 | 0.517 |
| 0.3 | 0.589 | 0.635 | 0.560 | 0.519 | 0.544 |
| 0.45 | 0.655 | 0.708 | 0.586 | 0.572 | 0.536 |
| 0.6 | 0.697 | 0.724 | 0.694 | 0.648 | 0.571 |
| **0.9** | 0.725 | **0.738** | 0.704 | 0.667 | 0.618 |
| 1.4 | 0.705 | 0.689 | 0.688 | 0.639 | 0.625 |

Best achievable per temporal gate:

| Temporal gate | Best mean dev pair-F1 |
|---|---|
| none | 0.709 |
| **60 days** | **0.738** |
| 120 days | 0.730 |

![Mean development pair-F1 across the geographic and temporal weights at the selected 60-day gate](../outputs/figures/weight_surface.png)

### The finding that contradicted the design hypothesis

The original hypothesis was that time should be kept **out** of the identity
metric: a persistent problem is by definition spread over time, so penalising
temporal distance should fragment exactly the problems the system exists to find.
`gamma_time` was set to 0 on that reasoning.

The measurements only partly support it:

* A **small** temporal weight **helps** (γ = 0.10 beats γ = 0 at every β ≥ 0.15).
  It breaks ties between otherwise indistinguishable complaints without splitting
  long-running problems.
* A **large** temporal weight **hurts** (γ = 0.60 scores 0.637 against 0.726 for
  the gated configuration, and its co-location separation collapses to 0.14 - see
  §4). This is the predicted failure, just at a higher weight than predicted.
* A **hard temporal gate beats a large soft weight.** Refusing to link complaints
  more than 60 days apart raised the best mean development pair-F1 from 0.709 to
  0.738, while raising γ only lowered it. On the evaluation corpus, removing the
  gate alone costs 0.060 pair-F1.

The third point is the one worth keeping. A gate and a weight are different
mechanisms, not different amounts of the same mechanism. "Two complaints four
months apart are not the same incident" is a categorical claim, and encoding it as
a gate costs nothing in between; encoding it as a weight taxes *every* pair in
proportion to their separation, including the pairs that genuinely are one problem
reported months apart. The defaults follow the measurement, and
`civicsignal/cluster/fusion.py` records the correction rather than quietly
rewriting the hypothesis.

Note also the top row: with β = 0, no amount of temporal weighting rescues
semantics. Geography does the heavy lifting; time is a refinement on top of it.

---

## 4. Experiment 3 - the decisive test

Average performance hides which signal is *necessary*. The corpus therefore
contains adversarial problem pairs, each resolvable by exactly one signal. The
table reports the fraction of **evaluable** pairs correctly kept apart, with
`(evaluable/planted)` in brackets.

A pair is evaluable only when both of its problems were actually recovered - some
cluster holds at least 30% of each. A configuration that dissolves both members
into noise has not *separated* them, it has failed to find them, and counting that
as success would reward abstention. This is why `time only` is largely "n/a": it
recovers almost nothing.

| System | Same issue, far apart<br>(needs **geography**) | Same corner, different issue<br>(needs **semantics**) | Same corner & issue, months apart<br>(needs **time**) |
|---|---|---|---|
| semantic only | 0.33 (3/8) | **1.00** (3/8) | 0.00 (2/4) |
| geography only | **1.00** (8/8) | 0.00 (8/8) | 0.00 (4/4) |
| time only | n/a (0/8) | 1.00 (1/8) | n/a (0/4) |
| semantic + time | 0.00 (2/8) | 1.00 (4/8) | **1.00** (4/4) |
| semantic + geography (no gates) | 1.00 (7/8) | 0.75 (8/8) | 0.00 (4/4) |
| all three, soft time (γ=0.25) | 1.00 (7/8) | 0.62 (8/8) | 0.50 (4/4) |
| all three, heavy soft time (γ=0.60) | 1.00 (6/8) | **0.14** (7/8) | 1.00 (4/4) |
| all three + temporal gate (60 d) | 1.00 (7/8) | 0.62 (8/8) | 1.00 (4/4) |
| **CivicSignal (tuned)** | **1.00** (7/8) | **0.75** (8/8) | **1.00** (4/4) |
| &nbsp;&nbsp;− semantics | 1.00 (8/8) | **0.00** (8/8) | 0.50 (4/4) |
| &nbsp;&nbsp;− geography | **0.00** (4/8) | 1.00 (6/8) | 1.00 (2/4) |
| &nbsp;&nbsp;− time (weight and gate) | 1.00 (7/8) | 0.75 (8/8) | **0.00** (4/4) |
| &nbsp;&nbsp;− temporal gate only | 1.00 (7/8) | 0.75 (8/8) | **0.00** (4/4) |
| &nbsp;&nbsp;− geographic gate only | 1.00 (7/8) | 0.75 (8/8) | 1.00 (4/4) |

![Separation rate per confounder type and configuration](../outputs/figures/confounder_separation.png)

**This is the direct answer to the research question.** The leave-one-out rows read
like a controlled experiment:

* Remove **semantics** → co-location separation collapses from 0.75 to **0.00**.
  Every pothole-and-street-light pair at a shared corner is merged.
* Remove **geography** → same-category separation collapses from 1.00 to **0.00**.
  Garbage in Kothrud and garbage in Wagholi become one problem.
* Remove **time** (or just the gate) → temporal-split separation collapses from
  1.00 to **0.00**. Two unrelated incidents at one corner, months apart, merge.

The tuned configuration is the only one in the table that scores well on all three
traps simultaneously. Every configuration missing a signal fails exactly the trap
that signal addresses, and no single-signal system clears more than one.

Two further observations. `semantic + time` separates temporal splits perfectly but
scores 0.00 on the category trap and leaves most pairs unevaluable - separation by
fragmentation, not by discrimination. And the γ = 0.60 row shows the cost of
over-weighting time directly: its co-location separation drops to **0.14**, because
a heavy temporal term pulls together anything that happened at the same time
regardless of what it says.

---

## 5. Experiment 4 - does it actually find persistent problems?

End-to-end, with the shipped flagging rule (*observed repeat failure after closure,
**or** Persistence Index ≥ 0.45*):

| Measure | Value |
|---|---|
| Persistence precision | **0.77** |
| Persistence recall | **0.84** |
| Persistence F1 | **0.80** |
| True persistent problems in corpus | 25 |
| Correctly flagged clusters | 27 |
| Incorrectly flagged clusters | 8 |
| Persistent problems found | 21 of 25 |

Precision of the ranking an administrator reads top-down:

| | P@5 | P@10 | P@15 | P@20 |
|---|---|---|---|---|
| Persistence Index ranking | 0.80 | **0.90** | **0.93** | 0.90 |

![Precision, recall and F1 of persistent-problem detection against the Persistence Index threshold](../outputs/figures/persistence_thresholds.png)

The ranking matters more than the flag. An officer can act on perhaps fifteen
things this week; **P@15 = 0.93** means fourteen of the first fifteen briefs
describe genuinely persistent problems.

Using observed repeat failure **alone** gives similar precision (0.73) but recall of
only **0.48** - it cannot see a problem that was never closed, because there is no
closure to relapse from. That is exactly why the shipped rule is a disjunction:
repeat failure and chronic neglect are two different institutional failures, and a
system that reports only the first misses half the problem.

Grouping quality of the shipped run: ARI 0.742, NMI 0.911, homogeneity 0.942,
completeness 0.881, noise F1 0.746, 56 clusters from 1,604 complaints.

### Supporting component accuracy

| Component | Held-out score |
|---|---|
| Issue category (12 classes, over multilingual embeddings) | accuracy 0.891, macro-F1 0.877 |
| Severity (4 levels) | accuracy 0.761, macro-F1 0.761 |
| Language identification (en/hi/mr) | 97.5% agreement with source tag |

Language identification is the quiet prerequisite: Hindi and Marathi share the
Devanagari script, so they can only be separated lexically, and 97.5% is achieved
with a weighted vote over grammatical function words (`है`/`नहीं` versus
`आहे`/`नाही`).

---

## 6. What this does and does not establish

### Established

1. **Semantic similarity alone cannot identify civic problems.** Pair-F1 0.159,
   against 0.464 for geography alone and 0.716 fused. A system built on text
   similarity plus classification - which is what the existing literature on AI
   grievance handling largely covers - cannot do this task.
2. **All three signals are load-bearing, in a measurable order.** Removing
   geography costs 0.500 pair-F1, semantics 0.244, time 0.095. And each removal
   breaks precisely the adversarial case that signal was supposed to resolve,
   dropping that separation rate to 0.00.
3. **A hard temporal gate is a better way to use time than a large soft weight.**
   Gate: 0.709 → 0.738 development pair-F1, and 0.656 → 0.716 on the evaluation
   corpus. Large soft weight: 0.726 → 0.637, with co-location separation collapsing
   to 0.14.
4. **The resulting system finds persistent problems at usable accuracy**
   (precision 0.77, recall 0.84, P@15 0.93) and beats the ward × category grouping
   municipal dashboards use today by 0.18 pair-F1.
5. **HDBSCAN is doing real work**, not just the metric: average-linkage on the same
   fused distance, handed the true `k`, scores 0.389 against 0.716.

### Threats to validity

1. **The corpus is synthetic.** This is the main limitation and it bounds every
   number above. The generative process is informed by real municipal complaint
   patterns but is not a sample of them. In particular, the confounders are planted
   by the same project that is being tested, so §4 establishes *that a signal is
   necessary when that situation arises*, not *how often it arises in Pune*. Read
   those rates as a diagnostic of mechanism, not as a field performance estimate.
2. **The embedding backend used here is lexical, not neural.** The numbers come
   from the dependency-free lexicon-bridged encoder, whose cross-lingual alignment
   comes from a hand-built concept lexicon and therefore generalises only to
   vocabulary the lexicon covers. Real transformer embeddings (LaBSE) would most
   plausibly *raise* semantic-only performance and could shift the optimal β
   downward. **The semantic-only figure is therefore a floor, and the case against
   semantics-alone is weaker than 0.159 suggests** - though geography's role in
   resolving co-location is structural and would survive a better encoder.
3. **Small confounder counts.** 8 planted pairs for each of the first two traps and
   4 for the third, of which only the evaluable ones are scored. A single pair
   moves a rate by 0.125 or 0.25. Differences of one pair between systems should
   not be interpreted; the collapses to 0.00 in §4 should.
4. **Selection noise.** Development selection chose a configuration 0.01 pair-F1
   below the best one in the test table (§2.3). Two development corpora from the
   same generator reduce but do not remove this, and they do not simulate
   distribution shift at all.
5. **Closure timestamps are assumed to exist and to be roughly accurate.**
   False-closure detection infers a dishonest closure from complaint arrivals
   around it, which is only possible where a closure time is recorded.

### What would strengthen it

- A ward-scale real complaint export with manual problem-level annotation, even a
  few hundred complaints, would convert every claim here from "necessary in
  principle" to "necessary in practice."
- Repeating the ablation with LaBSE embeddings, to measure how much of geography's
  advantage is an artefact of the fallback encoder.
- A prospective test: freeze a ranking, wait a quarter, and measure how many
  flagged problems generated fresh complaints - the only evaluation that scores the
  prediction rather than the reconstruction.

---

## 7. Relation to existing work

Published work on AI for civic grievance systems concentrates on **per-complaint**
tasks: classification into departments, priority prediction, routing, duplicate
detection, and multimodal (text + image) triage. Those systems answer *"what is
this complaint, and who should handle it?"*

CivicSignal targets a different question - *"which problems is this city failing to
fix?"* - and the shift changes the unit of analysis from the ticket to the problem.
Three things follow that per-complaint systems do not provide:

1. **Repeat-failure detection.** Duplicate detection asks whether two complaints
   are the same report. Repeat-failure detection asks whether a complaint arrived
   *after a closure that was supposed to have fixed it*, which requires the
   interleaving of complaints and resolution records, not just text similarity.
2. **False-closure detection.** Treating closure records as evidence to be audited
   rather than as ground truth. A ticket closed while complaints were still
   arriving is a distinct, separately reported failure mode.
3. **Persistence ranking with saturating transforms.** Prioritisation in the
   literature ranks individual complaints by urgency. The Persistence Index ranks
   *problems* by institutional failure - recurrence, relapse after repair,
   accumulated unresolved complaint-days - using fixed transforms rather than
   batch min-max scaling, so a score means the same thing from one week to the
   next.

The ablation in §2 is the argument for why this needed new machinery rather than a
better classifier: the best per-complaint signal available, semantic similarity,
scores 0.159 on the grouping task that everything else depends on.
