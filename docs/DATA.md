# The evaluation corpus

## Why it is synthetic

CivicSignal needs a label that no real grievance export contains: **which
complaints describe the same underlying persistent problem**. Municipal systems
record a category, a ward and a status per ticket. They do not record that
ticket #4471 and ticket #9120, filed eleven weeks apart in two different
languages, are the same broken drain - that is precisely the thing this project
is trying to infer, so it cannot also be the thing it is given.

Real exports also cannot be redistributed, which would make every number in this
report unreproducible.

So the corpus is generated, and generated *adversarially* - the goal is a test the
system can fail. See [RESEARCH.md § Threats to validity](RESEARCH.md#threats-to-validity)
for what this does and does not license us to claim.

## Generative model

`civicsignal/data/synthetic.py`. Defaults: 1,600 complaints, 50 ground-truth
problems, a 210-day horizon, 18% unrelated noise complaints, Pune geography.

### 1. Hotspots, not unique coordinates

Problems are anchored to a shared pool of **hotspots** - roughly 0.55 hotspots per
problem - so that two to four distinct problems occupy one street corner. This is
realistic (a busy chowk genuinely has uncollected garbage, a dead street light and
a pothole at the same time) and it is methodologically essential: if every problem
had its own unique coordinates, geography alone would solve the task and the
evaluation would reward a system that ignores what the complaint says. With
hotspots, about **two thirds of problems sit within 200 m of another problem**.

Co-located problems are forced to differ in category, and each complaint is placed
with a Gaussian scatter of 45-150 m around its problem's anchor.

### 2. Problem archetypes

| Archetype | Share | Timeline | Closures | Persistent? |
|---|---|---|---|---|
| `recurring` | ~42% | 70-185 days, 3-5 bursts separated by quiet gaps | after every burst but the last | **yes** |
| `unresolved` | ~20% | 35-130 days, continuous | none - stays open or in progress | **yes** |
| `one_off` | ~38% | 1-11 days, single burst | closed once, stays closed | no |

`recurring` problems are the positives the whole system exists to find: a burst of
complaints, an official closure, a quiet period, then the problem returns.
`one_off` clusters are the hard negatives - real clusters of real complaints that
must *not* be ranked as persistent.

### 3. Planted confounders

Each adversarial pair is solvable by exactly one signal, which is what lets the
ablation attribute credit rather than just rank configurations.

| Confounder | Construction | Only separable by |
|---|---|---|
| `category_confounder` | Two problems, **same category**, overlapping in time, in different wards (garbage in Kothrud and garbage in Wagholi the same week) | **geography** |
| `colocation_confounder` | Two problems at the **same corner**, overlapping in time, different categories (a pothole and a dead street light at one chowk) | **semantics** |
| `temporal_split` | **Same corner, same category**, two short properly-closed incidents separated by 115-160 days (a road dug up twice for unrelated reasons) | **time** |

Defaults plant 8 pairs of each of the first two and 4 pairs of the third. The
third is kept rarer because rewriting both halves into short closed incidents costs
the corpus a persistent problem.

Partners are drawn from a shuffled pool, so the two members of a pair are **not**
adjacent in problem-id order. Each pair therefore carries a `confounder_pair_id`,
and the evaluation reconstructs pairs from it. (An earlier version paired by
position and was silently testing problems that had never been planted together -
worth stating, because the confounder experiment is meaningless if the pairs are
wrong.)

### 4. Complaint text

A complaint is assembled from independent pools so that two reports of one problem
rarely share surface form:

```
[duration clause] + core sentence + [relapse clause] + [no-action clause]
                  + [impact clause] + [urgency clause]
```

Only the core sentence is category-specific - 4-5 distinct phrasings per category
per language. Everything else varies freely across all categories, which is exactly
the nuisance variation a real intake channel produces, and is why the embedding has
to work to separate categories at all.

Language mix: 42% English, 30% Hindi, 28% Marathi, sampled per complaint - so one
problem is typically reported in all three.

Realistic textual details are included deliberately: Devanagari digits, mixed
scripts, phone numbers, ticket references, repeated punctuation, and occasional
verbatim duplicate complaints (two neighbours filing the same sentence).

### 5. Severity labels are recoverable from the text

Ground-truth severity is a deterministic function of the category prior plus the
clauses the complaint actually contains - stated impact on people escalates, an
explicit urgency request escalates further, a stated relapse adds pressure - with
**10% label noise** standing in for genuine disagreement between human annotators.

This was a correction during development. Severity was initially drawn with random
jitter, and the supervised head scored 0.50 accuracy because it was being asked to
learn noise. Making severity a function of what the text says raised it to **0.77**
and, more importantly, made the label mean something.

### 6. Noise complaints

18% of complaints are unrelated one-offs - property tax receipts, birth
certificates, requests for a new bus shelter, a rude clerk. A system that forces
these into clusters has destroyed the signal, so noise handling is scored
separately (`noise_precision` / `noise_recall` in
`civicsignal/evaluation/metrics.py`) rather than being allowed to inflate the
clustering indices.

## Ground truth written to disk

`python -m civicsignal generate` writes:

| File | Contents |
|---|---|
| `complaints.csv` | Every complaint, with `gt_problem_id`, `gt_category`, `gt_severity`, `gt_is_persistent` |
| `resolution_events.csv` | Official closures: when, what action, which crew |
| `ground_truth_problems.csv` | One row per planted problem: archetype, anchor, spread, confounder role and `confounder_pair_id` |

## Using real data instead

The pipeline consumes `civicsignal.schema.Complaint` objects. To run on a real
export, build that list - `complaint_id`, `text`, `language` (or let
`detect_language` infer it), `created_at`, `latitude`, `longitude`, `ward`,
`reported_locality`, `status`, `resolved_at` - and pass a `Corpus` to
`CivicSignalPipeline.run()`. The ground-truth fields are optional; without them the
pipeline still produces briefs and the dashboard, and only the evaluation suite is
unavailable. The supervised classifier heads degrade gracefully to the lexical
estimators when no labels are present.

The city gazetteer in `civicsignal/data/geography.py` is the one component that
must be replaced for another city: localities, wards, coordinates and Devanagari
aliases.
