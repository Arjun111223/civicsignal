# -*- coding: utf-8 -*-
"""End-to-end CivicSignal pipeline.

::

    complaints (en/hi/mr)
        -> normalise + language ID + civic NER
        -> multilingual embeddings
        -> category & severity classification
        -> fused semantic+geographic clustering  (problem identity)
        -> temporal profiling + repeat-failure detection  (persistence)
        -> cluster anomaly detection
        -> Persistence Index Score + ranking
        -> evidence-backed administrator briefs

The two-stage split is the project's main design claim: *identity* is
established mainly by semantics and geography, and *persistence* is established
by analysing time **inside** each identified cluster.  Time still contributes a
light term plus a hard 60-day gate to the identity metric - a weight selected on
development corpora, not assumed.  Pushing that weight higher measurably
fragments the long-running problems the system exists to find; see
:mod:`civicsignal.cluster.fusion` and :mod:`civicsignal.evaluation`.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .analysis.anomaly import explain_anomaly, language_entropy, score_cluster_anomalies
from .analysis.classification import classify_corpus, severity_to_score
from .analysis.ranking import PersistenceScore, compute_persistence_index
from .analysis.recurrence import RecurrenceReport, detect_recurrence, unresolved_load
from .analysis.temporal import TemporalProfile, profile_timeline
from .cluster.fusion import ClusteringOutcome, FusedClusterer, days_since_epoch
from .cluster.geo import spread_metrics
from .config import PipelineConfig
from .data.synthetic import Corpus, generate_corpus
from .report.summarize import build_summary, select_evidence
from .schema import DEPARTMENT_BY_CATEGORY, Complaint, ProblemCluster
from .text.embeddings import MultilingualEmbedder
from .text.language import detect_language
from .text.ner import CivicNER
from .text.normalize import normalize_text

LOGGER = logging.getLogger(__name__)

OPEN_STATES = {"open", "in_progress", "reopened"}


@dataclass
class PipelineResult:
    """Everything one run produced."""

    config: PipelineConfig
    corpus: Corpus
    complaints: List[Complaint]
    embeddings: np.ndarray
    clustering: ClusteringOutcome
    problems: List[ProblemCluster]
    classification_reports: Dict[str, object] = field(default_factory=dict)
    anomaly: Dict[str, object] = field(default_factory=dict)
    diagnostics: Dict[str, object] = field(default_factory=dict)
    as_of: datetime = field(default_factory=datetime.now)

    @property
    def ranked_problems(self) -> List[ProblemCluster]:
        return sorted(self.problems, key=lambda p: -p.persistence_index)

    def top(self, k: Optional[int] = None) -> List[ProblemCluster]:
        k = k or self.config.ranking.top_k
        return self.ranked_problems[:k]

    def to_run_report(self) -> Dict[str, object]:
        recurring = [p for p in self.problems if p.is_recurring]
        persistent = [p for p in self.problems if p.is_persistent_problem]
        return {
            "generated_at": self.as_of.isoformat(timespec="seconds"),
            "as_of_data_date": max(c.created_at for c in self.complaints).isoformat(),
            "config": self.config.to_dict(),
            "corpus_stats": self.corpus.stats,
            "clustering": self.clustering.summary(),
            "n_problem_clusters": len(self.problems),
            "n_recurring_problems": len(recurring),
            "n_persistent_problems_reported": len(persistent),
            "persistence_threshold": self.config.ranking.persistence_threshold,
            "n_complaints_in_problems": int(sum(p.size for p in self.problems)),
            "classification": {
                key: (value.to_dict() if hasattr(value, "to_dict") else value)
                for key, value in self.classification_reports.items()
            },
            "anomaly": {k: v for k, v in self.anomaly.items() if k != "scores"},
            "diagnostics": self.diagnostics,
            "top_problems": [
                {
                    "rank": i + 1,
                    "cluster_id": p.cluster_id,
                    "headline": p.label,
                    "persistence_index": round(p.persistence_index, 4),
                    "size": p.size,
                    "department": p.department,
                    "is_recurring": p.is_recurring,
                    "is_persistent_problem": p.is_persistent_problem,
                    "n_episodes": len(p.episodes),
                }
                for i, p in enumerate(self.top())
            ],
        }


class CivicSignalPipeline:
    """Runs every stage and assembles :class:`ProblemCluster` objects."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.ner = CivicNER()
        self.embedder = MultilingualEmbedder(self.config.embedding)

    # -- stage 1: enrichment -------------------------------------------------- #
    def enrich(self, complaints: Sequence[Complaint]) -> List[List[str]]:
        """Normalise text, detect language and attach civic entities in place."""
        concepts: List[List[str]] = []
        language_agreement = 0
        for complaint in complaints:
            complaint.normalized_text = normalize_text(complaint.text)
            detected = detect_language(complaint.normalized_text)
            if detected == complaint.language:
                language_agreement += 1
            entities = self.ner.extract(complaint.normalized_text)
            complaint.entities = entities.to_dict()
            concepts.append(entities.concepts)
        self._language_accuracy = language_agreement / max(1, len(complaints))
        LOGGER.info("language identification agrees with source tag on %.1f%% of complaints",
                    100 * self._language_accuracy)
        return concepts

    # -- stage 2: clustering --------------------------------------------------- #
    def cluster(self, complaints: Sequence[Complaint], embeddings: np.ndarray) -> ClusteringOutcome:
        latitudes = [c.latitude for c in complaints]
        longitudes = [c.longitude for c in complaints]
        offsets = days_since_epoch([c.created_at for c in complaints])
        outcome = FusedClusterer(self.config.cluster).fit(
            embeddings, latitudes, longitudes, offsets
        )
        for complaint, label in zip(complaints, outcome.labels):
            complaint.cluster_id = int(label) if label >= 0 else None
        return outcome

    # -- stage 3: per-cluster assembly ------------------------------------------ #
    def _assemble_cluster(
        self,
        cluster_id: int,
        members: Sequence[Complaint],
        outcome: ClusteringOutcome,
        member_indices: Sequence[int],
        as_of: datetime,
    ) -> Dict[str, object]:
        rcfg = self.config.recurrence
        geo = spread_metrics([c.latitude for c in members], [c.longitude for c in members])
        temporal = profile_timeline([c.created_at for c in members], rcfg, as_of=as_of)
        recurrence = detect_recurrence(members, rcfg)
        unresolved = unresolved_load(members, rcfg, as_of)

        categories = Counter(c.predicted_category for c in members if c.predicted_category)
        category = categories.most_common(1)[0][0] if categories else "garbage_collection"
        category_mix = dict(categories)
        severity_counts = Counter(c.predicted_severity for c in members if c.predicted_severity)
        severity_score = float(
            np.mean([severity_to_score(c.predicted_severity or "moderate") for c in members])
        )
        languages = Counter(c.language for c in members)
        localities = [name for name, _ in Counter(c.reported_locality for c in members).most_common(3)]
        wards = [name for name, _ in Counter(c.ward for c in members).most_common(2)]
        landmark_counter: Counter = Counter()
        for complaint in members:
            for landmark in (complaint.entities or {}).get("landmark", []):
                landmark_counter[landmark] += 1
        landmarks = [name for name, _ in landmark_counter.most_common(2)]
        distinct_citizens = len({c.citizen_id for c in members if c.citizen_id})

        features = {
            "size": len(members),
            "span_days": temporal.span_days,
            "inter_arrival_days": temporal.inter_arrival_days,
            "burst_count": temporal.burst_count,
            "trend_slope": temporal.trend_slope,
            "repeat_failure_rate": recurrence.repeat_failure_rate,
            "false_closure_rate": recurrence.false_closure_rate,
            "radius_m": geo["radius_m"],
            "distinct_citizens_per_complaint": distinct_citizens / max(1, len(members)),
            "language_entropy": language_entropy(dict(languages)),
            "open_fraction": unresolved["n_open"] / max(1, len(members)),
            "severity_score": severity_score,
        }
        return {
            "cluster_id": cluster_id,
            "members": list(members),
            "member_indices": list(member_indices),
            "geo": geo,
            "temporal": temporal,
            "recurrence": recurrence,
            "unresolved": unresolved,
            "category": category,
            "category_mix": category_mix,
            "severity_counts": dict(severity_counts),
            "severity_score": severity_score,
            "languages": dict(languages),
            "localities": localities,
            "wards": wards,
            "landmarks": landmarks,
            "distinct_citizens": distinct_citizens,
            "features": features,
            "cohesion": outcome.cohesion(cluster_id),
        }

    # -- main entry point --------------------------------------------------------- #
    def run(self, corpus: Optional[Corpus] = None) -> PipelineResult:
        cfg = self.config
        corpus = corpus or generate_corpus(cfg.data)
        complaints = corpus.complaints
        as_of = max(c.created_at for c in complaints) + timedelta(days=1)

        LOGGER.info("stage 1/6: normalising, language ID and NER on %d complaints", len(complaints))
        concepts = self.enrich(complaints)

        LOGGER.info("stage 2/6: multilingual embeddings (%s)", self.embedder.backend)
        embeddings = self.embedder.fit_transform([c.text for c in complaints])

        LOGGER.info("stage 3/6: category and severity classification")
        classification = classify_corpus(
            embeddings,
            [c.normalized_text for c in complaints],
            concepts,
            category_targets=[c.gt_category for c in complaints],
            severity_targets=[c.gt_severity for c in complaints],
            config=cfg.severity,
            seed=cfg.random_state,
        )
        for complaint, category, severity in zip(
            complaints, classification["categories"], classification["severities"]
        ):
            complaint.predicted_category = category
            complaint.predicted_severity = severity

        LOGGER.info("stage 4/6: fused semantic + geospatial clustering")
        outcome = self.cluster(complaints, embeddings)

        LOGGER.info("stage 5/6: temporal profiling, repeat-failure detection, anomalies")
        bundles: List[Dict[str, object]] = []
        for cluster_id in range(outcome.n_clusters):
            indices = np.flatnonzero(outcome.labels == cluster_id)
            if indices.size == 0:
                continue
            members = [complaints[i] for i in indices]
            bundles.append(
                self._assemble_cluster(cluster_id, members, outcome, indices.tolist(), as_of)
            )

        feature_records = [bundle["features"] for bundle in bundles]  # type: ignore[index]
        anomaly = score_cluster_anomalies(feature_records, seed=cfg.random_state)

        LOGGER.info("stage 6/6: persistence ranking and administrator briefs")
        problems: List[ProblemCluster] = []
        for position, bundle in enumerate(bundles):
            problems.append(
                self._finalise(bundle, anomaly, feature_records, position, outcome, as_of)
            )

        diagnostics = {
            "embedding": self.embedder.describe(),
            "language_id_agreement": round(getattr(self, "_language_accuracy", 0.0), 4),
            "clusters_with_recurrence": sum(1 for p in problems if p.is_recurring),
            "mean_cluster_cohesion": round(
                float(np.mean([p.cohesion for p in problems])) if problems else 0.0, 4
            ),
            "complaints_as_noise": int((outcome.labels == -1).sum()),
        }
        result = PipelineResult(
            config=cfg, corpus=corpus, complaints=complaints, embeddings=embeddings,
            clustering=outcome, problems=problems,
            classification_reports={
                "category": classification["category_report"],
                "severity": classification["severity_report"],
            },
            anomaly=anomaly, diagnostics=diagnostics, as_of=datetime.now(),
        )
        LOGGER.info(
            "pipeline complete: %d problem clusters, %d with confirmed repeat failure",
            len(problems), diagnostics["clusters_with_recurrence"],
        )
        return result

    # -- cluster -> ProblemCluster -------------------------------------------------- #
    def _finalise(
        self,
        bundle: Dict[str, object],
        anomaly: Dict[str, object],
        feature_records: Sequence[Dict[str, float]],
        position: int,
        outcome: ClusteringOutcome,
        as_of: datetime,
    ) -> ProblemCluster:
        members: List[Complaint] = bundle["members"]  # type: ignore[assignment]
        temporal: TemporalProfile = bundle["temporal"]  # type: ignore[assignment]
        recurrence: RecurrenceReport = bundle["recurrence"]  # type: ignore[assignment]
        unresolved: Dict[str, float] = bundle["unresolved"]  # type: ignore[assignment]
        geo: Dict[str, float] = bundle["geo"]  # type: ignore[assignment]
        features: Dict[str, float] = bundle["features"]  # type: ignore[assignment]
        category = str(bundle["category"])

        score: PersistenceScore = compute_persistence_index(
            size=len(members),
            distinct_citizens=int(bundle["distinct_citizens"]),  # type: ignore[arg-type]
            active_week_fraction=temporal.active_week_fraction,
            span_days=temporal.span_days,
            n_episodes=len(recurrence.episodes),
            repeat_failure_rate=recurrence.repeat_failure_rate,
            false_closure_rate=recurrence.false_closure_rate,
            citizen_recurrence_mentions=recurrence.citizen_recurrence_mentions,
            open_days_total=unresolved["open_days_total"],
            oldest_open_days=unresolved["oldest_open_days"],
            stale_fraction=unresolved["stale_fraction"],
            severity_score=float(bundle["severity_score"]),  # type: ignore[arg-type]
            radius_m=geo["radius_m"],
            trend_slope=temporal.trend_slope,
            recency_days=temporal.recency_days,
            config=self.config.ranking,
        )

        anomaly_scores = anomaly.get("scores") or []
        anomaly_score = float(anomaly_scores[position]) if position < len(anomaly_scores) else 0.0
        anomaly_reasons = (
            explain_anomaly(features, feature_records)
            if position in (anomaly.get("flagged") or [])
            else []
        )

        member_indices: List[int] = bundle["member_indices"]  # type: ignore[assignment]
        outlier_scores = [float(outcome.outlier_scores[i]) for i in member_indices]
        evidence = select_evidence(
            members, recurrence=recurrence, outlier_scores=outlier_scores, max_items=5,
            preferred_category=category,
        )
        summary = build_summary(
            complaints=members,
            category=category,
            localities=bundle["localities"],  # type: ignore[arg-type]
            landmarks=bundle["landmarks"],  # type: ignore[arg-type]
            wards=bundle["wards"],  # type: ignore[arg-type]
            languages=bundle["languages"],  # type: ignore[arg-type]
            distinct_citizens=int(bundle["distinct_citizens"]),  # type: ignore[arg-type]
            temporal=temporal,
            recurrence=recurrence,
            unresolved=unresolved,
            score=score,
            radius_m=geo["radius_m"],
            cohesion=float(bundle["cohesion"]),  # type: ignore[arg-type]
            category_mix=dict(bundle["category_mix"]),  # type: ignore[arg-type]
            anomaly_reasons=anomaly_reasons,
            as_of=as_of,
        )

        problem = ProblemCluster(
            cluster_id=int(bundle["cluster_id"]),  # type: ignore[arg-type]
            label=str(summary["headline"]),
            category=category,
            department=DEPARTMENT_BY_CATEGORY.get(category, "General Administration"),
            complaint_ids=[c.complaint_id for c in members],
            size=len(members),
            centroid_lat=geo["centroid_lat"],
            centroid_lon=geo["centroid_lon"],
            radius_m=geo["radius_m"],
            wards=list(bundle["wards"]),  # type: ignore[arg-type]
            localities=list(bundle["localities"]),  # type: ignore[arg-type]
            languages=dict(bundle["languages"]),  # type: ignore[arg-type]
            first_seen=temporal.first_seen,
            last_seen=temporal.last_seen,
            span_days=temporal.span_days,
            distinct_citizens=int(bundle["distinct_citizens"]),  # type: ignore[arg-type]
            n_resolutions=recurrence.n_closures,
            n_open=int(unresolved["n_open"]),
            oldest_open_days=unresolved["oldest_open_days"],
            open_days_total=unresolved["open_days_total"],
            severity_mix=dict(bundle["severity_counts"]),  # type: ignore[arg-type]
            severity_score=float(bundle["severity_score"]),  # type: ignore[arg-type]
            episodes=list(recurrence.episodes),
            repeat_failure_rate=recurrence.repeat_failure_rate,
            mean_days_to_recur=recurrence.mean_days_to_recur,
            inter_arrival_days=temporal.inter_arrival_days,
            burst_count=temporal.burst_count,
            trend_slope=temporal.trend_slope,
            is_recurring=recurrence.is_recurring,
            is_persistent_problem=bool(
                recurrence.is_recurring
                or score.total >= self.config.ranking.persistence_threshold
            ),
            anomaly_score=anomaly_score,
            persistence_index=score.total,
            component_scores=score.components,
            component_weights=score.weights,
            summary=str(summary["narrative"]),
            evidence=evidence,
            cohesion=float(bundle["cohesion"]),  # type: ignore[arg-type]
        )
        problem.__dict__["brief"] = {
            **summary,
            "temporal": temporal.to_dict(),
            "recurrence": recurrence.to_dict(),
            "unresolved": {k: round(float(v), 2) for k, v in unresolved.items()},
            "anomaly_score": round(anomaly_score, 4),
            "anomaly_reasons": anomaly_reasons,
            "score": score.to_dict(),
        }
        return problem


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #


def save_results(result: PipelineResult, output_dir: str | Path) -> Dict[str, Path]:
    """Write every artefact of a run to ``output_dir``."""
    import pandas as pd

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    payload = [
        {**problem.to_dict(), "brief": problem.__dict__.get("brief", {})}
        for problem in result.ranked_problems
    ]
    paths["problems_json"] = directory / "problems.json"
    paths["problems_json"].write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    rows = []
    for position, problem in enumerate(result.ranked_problems, start=1):
        rows.append(
            {
                "rank": position,
                "cluster_id": problem.cluster_id,
                "headline": problem.label,
                "category": problem.category,
                "department": problem.department,
                "persistence_index": round(problem.persistence_index, 4),
                "size": problem.size,
                "distinct_citizens": problem.distinct_citizens,
                "languages": "/".join(f"{k}:{v}" for k, v in problem.languages.items()),
                "wards": "; ".join(problem.wards),
                "localities": "; ".join(problem.localities),
                "first_seen": problem.first_seen.date().isoformat(),
                "last_seen": problem.last_seen.date().isoformat(),
                "span_days": round(problem.span_days, 1),
                "radius_m": round(problem.radius_m, 1),
                "n_closures": problem.n_resolutions,
                "n_recurrence_episodes": len(problem.episodes),
                "repeat_failure_rate": round(problem.repeat_failure_rate, 3),
                "mean_days_to_recur": (
                    round(problem.mean_days_to_recur, 1)
                    if problem.mean_days_to_recur is not None else ""
                ),
                "n_open": problem.n_open,
                "oldest_open_days": round(problem.oldest_open_days, 1),
                "severity_score": round(problem.severity_score, 3),
                "burst_count": problem.burst_count,
                "trend_slope": round(problem.trend_slope, 3),
                "anomaly_score": round(problem.anomaly_score, 3),
                "is_recurring": problem.is_recurring,
                "is_persistent_problem": problem.is_persistent_problem,
                "cohesion": round(problem.cohesion, 3),
            }
        )
    paths["problems_csv"] = directory / "ranked_problems.csv"
    pd.DataFrame(rows).to_csv(paths["problems_csv"], index=False, encoding="utf-8-sig")

    enriched = pd.DataFrame(
        [
            {
                "complaint_id": c.complaint_id,
                "created_at": c.created_at.isoformat(),
                "language": c.language,
                "text": c.text,
                "ward": c.ward,
                "locality": c.reported_locality,
                "latitude": c.latitude,
                "longitude": c.longitude,
                "status": c.status,
                "predicted_category": c.predicted_category,
                "predicted_severity": c.predicted_severity,
                "cluster_id": c.cluster_id if c.cluster_id is not None else -1,
                "gt_problem_id": c.gt_problem_id or "",
                "entities": json.dumps(c.entities, ensure_ascii=False),
            }
            for c in result.complaints
        ]
    )
    paths["complaints_csv"] = directory / "complaints_enriched.csv"
    enriched.to_csv(paths["complaints_csv"], index=False, encoding="utf-8-sig")

    paths["run_report"] = directory / "run_report.json"
    paths["run_report"].write_text(
        json.dumps(result.to_run_report(), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    LOGGER.info("results written to %s", directory)
    return paths
