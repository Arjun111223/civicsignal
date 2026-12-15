# -*- coding: utf-8 -*-
"""The CivicSignal experiment suite.

Research question
-----------------
*Can combining semantic similarity, geographic proximity and time distinguish a
genuinely recurring civic problem from a pile of unrelated complaints?*

The suite answers it in four parts:

1. :meth:`ExperimentSuite.run_ablation` - grouping quality for each combination
   of the three signals, plus five baselines including two oracle-``k`` ones.
2. :meth:`ExperimentSuite.run_weight_sweep` - a grid over the geographic weight
   ``beta``, the temporal weight ``gamma`` and the temporal *gate*, which locates
   the operating point and separates two different ways of using time.
3. :meth:`ExperimentSuite.run_confounder_analysis` - the decisive test.  Each
   adversarial pair planted in the corpus can only be resolved by one specific
   signal, so this measures what each signal *uniquely* contributes rather than
   what it contributes on average.
4. :meth:`ExperimentSuite.run_persistence_evaluation` - end-to-end: precision,
   recall and F1 for actually identifying the persistent problems, plus
   Precision@K for the ranking an administrator reads, and a threshold sweep.

Everything is written to ``outputs/experiments`` as JSON and CSV so the numbers
in the report are reproducible rather than quoted.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..cluster.fusion import FusedClusterer, build_fused_distance, days_since_epoch
from ..config import PipelineConfig
from ..data.synthetic import Corpus, generate_corpus
from ..pipeline import CivicSignalPipeline, PipelineResult
from ..schema import Complaint
from . import baselines as baseline_module
from .metrics import (
    clustering_scores,
    match_problems,
    pair_prf,
    persistence_detection,
    precision_at_k,
    summarise_all,
)

LOGGER = logging.getLogger(__name__)


def ground_truth_labels_and_map(corpus: Corpus) -> Tuple[np.ndarray, Dict[str, int]]:
    """Integer labels per complaint plus ``problem_id -> label``."""
    mapping: Dict[str, int] = {}
    labels: List[int] = []
    for complaint in corpus.complaints:
        if complaint.gt_problem_id is None:
            labels.append(-1)
        else:
            labels.append(mapping.setdefault(complaint.gt_problem_id, len(mapping)))
    return np.asarray(labels, dtype=int), mapping


#: Every knob of the fused metric.  Ablation entries are merged onto these, so a
#: configuration can never silently inherit a signal it is supposed to lack -
#: an earlier version of this file did exactly that, and quietly gave every
#: "no time" row the tuned 60-day temporal gate.
METRIC_DEFAULTS: Dict[str, float] = {
    "alpha_semantic": 0.0,
    "beta_geo": 0.0,
    "gamma_time": 0.0,
    "geo_gate_km": 0.0,
    "time_gate_days": 0.0,
}

#: Fixed reference configurations, each fully specified.
ABLATION_CONFIGS: Dict[str, Dict[str, float]] = {
    "semantic only": {"alpha_semantic": 1.0},
    "geography only": {"beta_geo": 1.0},
    "time only": {"gamma_time": 1.0},
    "semantic + time": {"alpha_semantic": 1.0, "gamma_time": 0.45},
    "semantic + geography (no gates)": {"alpha_semantic": 1.0, "beta_geo": 0.9},
    "semantic + geography + geo gate": {
        "alpha_semantic": 1.0, "beta_geo": 0.9, "geo_gate_km": 2.5,
    },
    "all three, soft time only (g=0.25)": {
        "alpha_semantic": 1.0, "beta_geo": 0.9, "gamma_time": 0.25, "geo_gate_km": 2.5,
    },
    "all three, heavy soft time (g=0.60)": {
        "alpha_semantic": 1.0, "beta_geo": 0.9, "gamma_time": 0.60, "geo_gate_km": 2.5,
    },
    "all three + temporal gate (60d)": {
        "alpha_semantic": 1.0, "beta_geo": 0.9, "gamma_time": 0.25,
        "geo_gate_km": 2.5, "time_gate_days": 60.0,
    },
}


def leave_one_out_configs(selected: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    """Build a leave-one-out study around the tuned configuration.

    This is the cleanest form of the ablation: every row differs from the
    shipped system in exactly one signal, so the drop is attributable.
    """
    full = {
        "alpha_semantic": 1.0,
        "beta_geo": float(selected["beta_geo"]),
        "gamma_time": float(selected["gamma_time"]),
        "geo_gate_km": 2.5,
        "time_gate_days": float(selected["time_gate_days"]),
    }
    return {
        "CivicSignal (tuned) [CivicSignal]": dict(full),
        "tuned minus semantics": {**full, "alpha_semantic": 0.0},
        "tuned minus geography": {**full, "beta_geo": 0.0, "geo_gate_km": 0.0},
        "tuned minus time (weight and gate)": {
            **full, "gamma_time": 0.0, "time_gate_days": 0.0,
        },
        "tuned minus temporal gate": {**full, "time_gate_days": 0.0},
        "tuned minus geographic gate": {**full, "geo_gate_km": 0.0},
    }


@dataclass
class ExperimentOutputs:
    """Everything the suite produced."""

    ablation: List[Dict[str, object]] = field(default_factory=list)
    weight_sweep: List[Dict[str, object]] = field(default_factory=list)
    confounders: List[Dict[str, object]] = field(default_factory=list)
    persistence: Dict[str, object] = field(default_factory=dict)
    threshold_sweep: List[Dict[str, object]] = field(default_factory=list)
    corpus_stats: Dict[str, object] = field(default_factory=dict)
    environment: Dict[str, object] = field(default_factory=dict)
    pipeline_result: Optional[PipelineResult] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "corpus_stats": self.corpus_stats,
            "environment": self.environment,
            "ablation": self.ablation,
            "weight_sweep": self.weight_sweep,
            "confounder_analysis": self.confounders,
            "persistence_evaluation": self.persistence,
            "threshold_sweep": self.threshold_sweep,
        }


class ExperimentSuite:
    """Runs every experiment on one shared corpus and embedding space."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.pipeline = CivicSignalPipeline(self.config)
        self.corpus: Optional[Corpus] = None
        self.embeddings: Optional[np.ndarray] = None
        self.truth: Optional[np.ndarray] = None
        self.problem_to_label: Dict[str, int] = {}

    # -- shared setup --------------------------------------------------------- #
    def prepare(self, corpus: Optional[Corpus] = None) -> None:
        """Generate the corpus and embed it once; every experiment reuses this."""
        self.corpus = corpus or generate_corpus(self.config.data)
        LOGGER.info("preparing experiment corpus: %d complaints", len(self.corpus.complaints))
        self.pipeline.enrich(self.corpus.complaints)
        self.embeddings = self.pipeline.embedder.fit_transform(
            [c.text for c in self.corpus.complaints]
        )
        # Baselines need a category per complaint; use the lexical estimator so
        # the baselines do not depend on the supervised head.
        from ..analysis.classification import lexical_category

        for complaint in self.corpus.complaints:
            concepts = (complaint.entities or {}).get("concepts", [])
            complaint.predicted_category = lexical_category(
                complaint.normalized_text, concepts
            )[0]
        self.truth, self.problem_to_label = ground_truth_labels_and_map(self.corpus)

    def _coords(self) -> Tuple[List[float], List[float], np.ndarray]:
        assert self.corpus is not None
        latitudes = [c.latitude for c in self.corpus.complaints]
        longitudes = [c.longitude for c in self.corpus.complaints]
        offsets = days_since_epoch([c.created_at for c in self.corpus.complaints])
        return latitudes, longitudes, offsets

    def _cluster_with(
        self, overrides: Dict[str, float], *, complete: bool = False
    ) -> np.ndarray:
        """Cluster the shared corpus with an overridden fused metric.

        ``complete=True`` merges the overrides onto :data:`METRIC_DEFAULTS`, so
        every metric knob is stated explicitly and nothing is inherited from the
        currently active configuration.  Ablations must always use it.
        """
        assert self.embeddings is not None
        settings = {**METRIC_DEFAULTS, **overrides} if complete else dict(overrides)
        cluster_config = replace(self.config.cluster, **settings)
        latitudes, longitudes, offsets = self._coords()
        outcome = FusedClusterer(cluster_config).fit(
            self.embeddings, latitudes, longitudes, offsets
        )
        return outcome.labels

    # -- experiment 1: ablation + baselines ------------------------------------ #
    def run_ablation(self) -> List[Dict[str, object]]:
        assert self.corpus is not None and self.truth is not None and self.embeddings is not None
        rows: List[Dict[str, object]] = []

        for name, overrides in self.ablation_configs().items():
            settings = {**METRIC_DEFAULTS, **overrides}
            labels = self._cluster_with(overrides, complete=True)
            metrics = summarise_all(self.truth, labels)
            rows.append({"system": name, "family": "fused-hdbscan", **metrics, **settings})
            LOGGER.info(
                "ablation %-38s pairF1=%.3f ARI=%.3f detect=%.2f frag=%.2f merge=%.2f",
                name, metrics["pair_f1"], metrics["ari"],
                metrics["detection_rate"], metrics["fragmentation"], metrics["merging"],
            )

        n_problems = len(self.corpus.problems)
        latitudes, longitudes, offsets = self._coords()
        fused = build_fused_distance(
            self.embeddings, latitudes, longitudes, offsets, self.config.cluster
        ).fused

        baseline_labels = {
            "ward_category": baseline_module.ward_category(
                self.corpus.complaints, self.config.cluster.min_cluster_size
            ),
            "locality_category_month": baseline_module.locality_category_month(
                self.corpus.complaints, self.config.cluster.min_cluster_size
            ),
            "exact_text_dedup": baseline_module.exact_text_dedup(
                self.corpus.complaints, self.config.cluster.min_cluster_size
            ),
            "kmeans_oracle_k": baseline_module.kmeans_oracle_k(
                self.embeddings, n_problems, seed=self.config.random_state
            ),
            "agglomerative_oracle_k": baseline_module.agglomerative_on_fused(fused, n_problems),
        }
        for name, labels in baseline_labels.items():
            metrics = summarise_all(self.truth, np.asarray(labels))
            rows.append(
                {
                    "system": f"baseline: {name}",
                    "family": "baseline",
                    "description": baseline_module.BASELINES[name],
                    **metrics,
                }
            )
            LOGGER.info("baseline  %-38s pairF1=%.3f ARI=%.3f", name,
                        metrics["pair_f1"], metrics["ari"])
        self._ablation_rows = rows
        return rows

    # -- experiment 2: weight sweep --------------------------------------------- #
    def run_weight_sweep(
        self,
        betas: Sequence[float] = (0.0, 0.15, 0.3, 0.45, 0.6, 0.9, 1.4),
        gammas: Sequence[float] = (0.0, 0.1, 0.25, 0.45, 0.7),
        time_gates: Sequence[float] = (0.0, 60.0, 120.0),
    ) -> List[Dict[str, object]]:
        """Grid over the geographic weight, temporal weight and temporal gate.

        The third axis matters: a *gate* ("two complaints more than N days apart
        are never the same problem") and a *soft weight* ("being far apart in
        time counts a little against being the same problem") are different
        mechanisms, and the experiment shows they behave very differently.
        """
        assert self.truth is not None and self.corpus is not None
        rows: List[Dict[str, object]] = []
        for beta in betas:
            for gamma in gammas:
                for gate in time_gates:
                    labels = self._cluster_with(
                        {"beta_geo": beta, "gamma_time": gamma, "time_gate_days": gate}
                    )
                    metrics: Dict[str, float] = {}
                    metrics.update(clustering_scores(self.truth, labels))
                    metrics.update(pair_prf(self.truth, labels))
                    matching = match_problems(self.truth, labels)
                    rows.append(
                        {
                            "corpus_seed": int(self.corpus.config.seed),
                            "beta_geo": beta,
                            "gamma_time": gamma,
                            "time_gate_days": gate,
                            "pair_f1": metrics["pair_f1"],
                            "pair_precision": metrics["pair_precision"],
                            "pair_recall": metrics["pair_recall"],
                            "ari": metrics["ari"],
                            "v_measure": metrics["v_measure"],
                            "detection_rate": matching.detection_rate,
                            "fragmentation": matching.fragmentation,
                            "merging": matching.merging,
                            "n_clusters": float(len({int(x) for x in labels if x >= 0})),
                        }
                    )
        best = max(rows, key=lambda r: r["pair_f1"])
        LOGGER.info(
            "sweep best on this corpus: beta=%.2f gamma=%.2f gate=%.0fd -> pairF1=%.3f",
            best["beta_geo"], best["gamma_time"], best["time_gate_days"], best["pair_f1"],
        )
        self._sweep_rows = rows
        return rows

    # -- experiment 3: confounders ------------------------------------------------ #
    def _confounder_pairs(self) -> Dict[str, List[Tuple[int, int]]]:
        """Group the planted adversarial problems into their true pairs.

        Partners are assigned from a shuffled pool when the corpus is built, so
        they are *not* adjacent in problem-id order; pairs are reconstructed from
        ``confounder_pair_id``.  Doing this by position - as an earlier version
        did - silently tests pairs that were never planted together.
        """
        assert self.corpus is not None
        by_pair: Dict[str, List[int]] = {}
        role_of_pair: Dict[str, str] = {}
        for spec in self.corpus.problems:
            if not spec.confounder_pair_id:
                continue
            label = self.problem_to_label.get(spec.problem_id)
            if label is None:
                continue
            by_pair.setdefault(spec.confounder_pair_id, []).append(label)
            role_of_pair[spec.confounder_pair_id] = spec.confounder_role

        pairs: Dict[str, List[Tuple[int, int]]] = {}
        for pair_id, labels in by_pair.items():
            if len(labels) != 2:
                continue  # a member was overwritten by a later confounder
            pairs.setdefault(role_of_pair[pair_id], []).append((labels[0], labels[1]))
        return pairs

    @staticmethod
    def _dominant_cluster(labels: np.ndarray, truth: np.ndarray, problem: int,
                          min_coverage: float = 0.3) -> Optional[int]:
        """The cluster holding most of a problem, if it holds enough of it.

        Returns ``None`` when the problem was largely left as noise or scattered,
        which means this configuration never really recovered it.
        """
        members = labels[truth == problem]
        if members.size == 0:
            return None
        assigned = members[members >= 0]
        if assigned.size == 0:
            return None
        values, counts = np.unique(assigned, return_counts=True)
        best = int(values[int(np.argmax(counts))])
        return best if counts.max() / members.size >= min_coverage else None

    def _separation_verdict(
        self, labels: np.ndarray, truth: np.ndarray, a: int, b: int
    ) -> Optional[bool]:
        """``True`` separated, ``False`` wrongly merged, ``None`` not evaluable.

        A configuration that dissolves both problems into noise has not
        *separated* them, it has failed to find them - counting that as a success
        would reward abstention.  Such pairs are excluded and reported as
        non-evaluable instead.
        """
        cluster_a = self._dominant_cluster(labels, truth, a)
        cluster_b = self._dominant_cluster(labels, truth, b)
        if cluster_a is None or cluster_b is None:
            return None
        return cluster_a != cluster_b

    def run_confounder_analysis(self) -> List[Dict[str, object]]:
        assert self.truth is not None
        pairs = self._confounder_pairs()
        rows: List[Dict[str, object]] = []
        for name, overrides in self.ablation_configs().items():
            labels = self._cluster_with(overrides, complete=True)
            row: Dict[str, object] = {"system": name}
            for role, role_pairs in pairs.items():
                if not role_pairs:
                    continue
                verdicts = [
                    self._separation_verdict(labels, self.truth, a, b) for a, b in role_pairs
                ]
                evaluable = [v for v in verdicts if v is not None]
                separated = sum(1 for v in evaluable if v)
                row[f"{role}_separated"] = separated
                row[f"{role}_evaluable"] = len(evaluable)
                row[f"{role}_total"] = len(role_pairs)
                row[f"{role}_rate"] = separated / len(evaluable) if evaluable else float("nan")
            rows.append(row)
            LOGGER.info("confounders %-38s %s", name,
                        {k: v for k, v in row.items() if k.endswith("_rate")})
        self._confounder_rows = rows
        return rows

    # -- experiment 4: persistence detection ---------------------------------------- #
    def run_persistence_evaluation(
        self, thresholds: Sequence[float] = tuple(np.round(np.arange(0.30, 0.86, 0.05), 2))
    ) -> Tuple[Dict[str, object], List[Dict[str, object]], PipelineResult]:
        assert self.corpus is not None and self.truth is not None
        result = self.pipeline.run(self.corpus)

        gt_persistent = {
            self.problem_to_label[spec.problem_id]: spec.is_persistent
            for spec in self.corpus.problems
            if spec.problem_id in self.problem_to_label
        }
        labels = result.clustering.labels
        ranked = [p.cluster_id for p in result.ranked_problems]

        flagged_recurring = {p.cluster_id: p.is_recurring for p in result.problems}
        flagged_shipped = {p.cluster_id: p.is_persistent_problem for p in result.problems}
        headline = persistence_detection(
            self.truth, labels,
            gt_persistent_by_label=gt_persistent,
            predicted_persistent_by_cluster=flagged_recurring,
        )
        shipped = persistence_detection(
            self.truth, labels,
            gt_persistent_by_label=gt_persistent,
            predicted_persistent_by_cluster=flagged_shipped,
        )
        at_k = precision_at_k(ranked, self.truth, labels, gt_persistent, k_values=(5, 10, 15, 20))

        sweep: List[Dict[str, object]] = []
        for tau in thresholds:
            flagged = {
                p.cluster_id: bool(p.is_recurring or p.persistence_index >= tau)
                for p in result.problems
            }
            scores = persistence_detection(
                self.truth, labels,
                gt_persistent_by_label=gt_persistent,
                predicted_persistent_by_cluster=flagged,
            )
            sweep.append({"threshold": float(tau), "rule": "is_recurring OR PIS>=tau", **scores})
            flagged_pis_only = {
                p.cluster_id: bool(p.persistence_index >= tau) for p in result.problems
            }
            scores_pis = persistence_detection(
                self.truth, labels,
                gt_persistent_by_label=gt_persistent,
                predicted_persistent_by_cluster=flagged_pis_only,
            )
            sweep.append({"threshold": float(tau), "rule": "PIS>=tau", **scores_pis})

        best = max(
            (row for row in sweep if row["rule"] == "is_recurring OR PIS>=tau"),
            key=lambda r: r["persistence_f1"],
        )
        persistence = {
            "rule_shipped_default": shipped,
            "rule_is_recurring_only": headline,
            "precision_at_k": at_k,
            "best_combined_rule": best,
            "n_true_persistent": int(sum(1 for v in gt_persistent.values() if v)),
            "cluster_config": {
                "alpha_semantic": self.config.cluster.alpha_semantic,
                "beta_geo": self.config.cluster.beta_geo,
                "gamma_time": self.config.cluster.gamma_time,
                "geo_gate_km": self.config.cluster.geo_gate_km,
                "time_gate_days": self.config.cluster.time_gate_days,
            },
            "n_predicted_clusters": int(len(result.problems)),
            "n_flagged_recurring": int(sum(1 for v in flagged_recurring.values() if v)),
            "grouping": summarise_all(self.truth, labels),
        }
        LOGGER.info(
            "persistence detection (shipped rule): P=%.3f R=%.3f F1=%.3f | P@10=%.2f",
            shipped["persistence_precision"], shipped["persistence_recall"],
            shipped["persistence_f1"], at_k.get("precision_at_10", 0.0),
        )
        self._persistence = persistence
        self._threshold_rows = sweep
        return persistence, sweep, result

    # -- orchestration ------------------------------------------------------------- #
    def tune_on_development_corpus(
        self,
        betas: Sequence[float] = (0.0, 0.15, 0.3, 0.45, 0.6, 0.9, 1.4),
        gammas: Sequence[float] = (0.0, 0.1, 0.25, 0.45, 0.7),
        time_gates: Sequence[float] = (0.0, 60.0, 120.0),
        n_dev_corpora: int = 2,
    ) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
        """Select the fused metric on *separate* development corpora.

        Tuning and reporting on the same data would make every number in the
        report optimistic.  Each development corpus differs from the evaluation
        corpus only in its random seed, so they come from the same generative
        process but share no complaints, problems or hotspots.  Averaging over
        more than one development corpus keeps a single lucky seed from choosing
        the operating point.
        """
        rows: List[Dict[str, object]] = []
        for index in range(max(1, n_dev_corpora)):
            seed = self.config.data.seed + 7717 + 1013 * index
            development = generate_corpus(replace(self.config.data, seed=seed))
            LOGGER.info("development corpus %d/%d: %d complaints (seed %d)",
                        index + 1, n_dev_corpora, len(development.complaints), seed)
            tuner = ExperimentSuite(self.config)
            tuner.prepare(development)
            rows.extend(tuner.run_weight_sweep(betas, gammas, time_gates))

        aggregated: Dict[Tuple[float, float, float], List[Dict[str, object]]] = {}
        for row in rows:
            key = (
                float(row["beta_geo"]), float(row["gamma_time"]), float(row["time_gate_days"])
            )
            aggregated.setdefault(key, []).append(row)
        averaged = [
            {
                "beta_geo": key[0],
                "gamma_time": key[1],
                "time_gate_days": key[2],
                "pair_f1": float(np.mean([r["pair_f1"] for r in group])),
                "detection_rate": float(np.mean([r["detection_rate"] for r in group])),
                "ari": float(np.mean([r["ari"] for r in group])),
                "n_dev_corpora": len(group),
            }
            for key, group in aggregated.items()
        ]
        best = max(averaged, key=lambda r: r["pair_f1"])
        selected = {
            "beta_geo": float(best["beta_geo"]),
            "gamma_time": float(best["gamma_time"]),
            "time_gate_days": float(best["time_gate_days"]),
            "dev_pair_f1": float(best["pair_f1"]),
            "dev_detection_rate": float(best["detection_rate"]),
            "n_dev_corpora": int(best["n_dev_corpora"]),
        }
        LOGGER.info(
            "selected on development data: beta=%.2f gamma=%.2f gate=%.0fd (mean dev pair-F1 %.3f)",
            selected["beta_geo"], selected["gamma_time"],
            selected["time_gate_days"], selected["dev_pair_f1"],
        )
        self._dev_sweep_averaged = averaged
        return selected, rows

    def ablation_configs(self) -> Dict[str, Dict[str, float]]:
        """Fixed reference configurations plus any tuned leave-one-out rows."""
        return {**ABLATION_CONFIGS, **getattr(self, "_extra_configs", {})}

    def apply_cluster_overrides(self, overrides: Dict[str, float]) -> None:
        """Adopt a tuned fused metric for every subsequent experiment."""
        self.config = replace(self.config, cluster=replace(self.config.cluster, **overrides))
        self.pipeline = CivicSignalPipeline(self.config)

    def run_all(
        self, output_dir: str | Path = "outputs/experiments", *, tune: bool = True
    ) -> ExperimentOutputs:
        import pandas as pd

        selected: Dict[str, float] = {}
        sweep: List[Dict[str, object]] = []
        if tune:
            LOGGER.info("=== stage A: hyper-parameter selection on development data ===")
            selected, sweep = self.tune_on_development_corpus()
            self.apply_cluster_overrides(
                {
                    "beta_geo": selected["beta_geo"],
                    "gamma_time": selected["gamma_time"],
                    "time_gate_days": selected["time_gate_days"],
                }
            )
            self._extra_configs = leave_one_out_configs(selected)

        # The evaluation corpus is generated *after* tuning and never informs it.
        self.corpus = None
        self.prepare()
        assert self.corpus is not None

        LOGGER.info("=== experiment 1/4: ablation and baselines (evaluation corpus) ===")
        ablation = self.run_ablation()
        if not sweep:
            LOGGER.info("=== experiment 2/4: weight sweep ===")
            sweep = self.run_weight_sweep()
        LOGGER.info("=== experiment 3/4: confounder analysis ===")
        confounders = self.run_confounder_analysis()
        LOGGER.info("=== experiment 4/4: persistence detection ===")
        persistence, thresholds, result = self.run_persistence_evaluation()
        persistence["selected_hyperparameters"] = selected

        outputs = ExperimentOutputs(
            ablation=ablation,
            weight_sweep=sweep,
            confounders=confounders,
            persistence=persistence,
            threshold_sweep=thresholds,
            corpus_stats=dict(self.corpus.stats),
            environment={
                "embedding": self.pipeline.embedder.describe(),
                "clustering_backend": result.clustering.backend,
                "selected_hyperparameters": selected,
                "tuning_protocol": (
                    "beta and gamma selected by pair-F1 on a development corpus with a "
                    "different random seed; all reported numbers come from the evaluation "
                    "corpus, which was generated afterwards."
                ),
                "config": self.config.to_dict(),
            },
            pipeline_result=result,
        )

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "experiment_results.json").write_text(
            json.dumps(outputs.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        pd.DataFrame(ablation).to_csv(
            directory / "ablation_and_baselines.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(sweep).to_csv(
            directory / "weight_sweep.csv", index=False, encoding="utf-8-sig"
        )
        if getattr(self, "_dev_sweep_averaged", None):
            pd.DataFrame(self._dev_sweep_averaged).to_csv(
                directory / "weight_sweep_averaged.csv", index=False, encoding="utf-8-sig"
            )
        pd.DataFrame(confounders).to_csv(
            directory / "confounder_separation.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(thresholds).to_csv(
            directory / "persistence_threshold_sweep.csv", index=False, encoding="utf-8-sig"
        )
        LOGGER.info("experiment artefacts written to %s", directory)
        return outputs
