"""Central configuration for the CivicSignal pipeline.

All tunable knobs live here so that experiments (and the ablation study in
``civicsignal.evaluation``) can vary one dimension at a time.  Configs are
plain dataclasses, JSON-serialisable via :meth:`PipelineConfig.to_dict`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Optional

# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #


@dataclass
class EmbeddingConfig:
    """How complaint text becomes a vector.

    ``backend`` is advisory: ``"auto"`` prefers a real multilingual transformer
    and silently falls back to the dependency-free lexicon-bridged encoder.
    """

    backend: str = "auto"  # auto | sentence-transformers | lexicon
    model_name: str = "sentence-transformers/LaBSE"
    fallback_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    dim: int = 256  # dimensionality of the lexicon fallback encoder
    char_ngram_range: tuple = (3, 5)
    concept_weight: float = 4.0  # how strongly cross-lingual concept tokens count
    char_block_weight: float = 0.5  # character n-grams: paraphrase within a language
    word_block_weight: float = 0.7  # word n-grams: exact term overlap
    use_concept_idf: bool = True
    cache_dir: Optional[str] = "outputs/cache"
    batch_size: int = 64


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #


@dataclass
class ClusterConfig:
    """Fused distance metric + HDBSCAN parameters.

    The fused distance between complaints *i* and *j* is

        d = (a * d_sem + b * d_geo + c * d_time) / (a + b + c)

    with every component normalised to ``[0, 1]`` and a hard *gate*: pairs
    further apart than ``geo_gate_km`` (or ``time_gate_days``) are pushed to the
    maximum distance so they can never be linked, regardless of wording.
    """

    # Defaults are the operating point selected on development corpora; see
    # docs/RESEARCH.md and outputs/experiments/weight_sweep_averaged.csv.
    alpha_semantic: float = 1.0
    beta_geo: float = 0.90
    gamma_time: float = 0.10
    geo_scale_km: float = 0.8  # distance at which the geo term saturates
    geo_gate_km: float = 2.5  # hard barrier
    time_scale_days: float = 45.0
    time_gate_days: float = 60.0  # hard temporal barrier; 0 disables it
    min_cluster_size: int = 5
    min_samples: int = 3
    cluster_selection_method: str = "eom"  # eom | leaf
    cluster_selection_epsilon: float = 0.0
    backend: str = "auto"  # auto | builtin | hdbscan
    semantic_metric: str = "cosine"


# --------------------------------------------------------------------------- #
# Temporal / recurrence analysis
# --------------------------------------------------------------------------- #


@dataclass
class RecurrenceConfig:
    """Rules that turn a timeline of complaints into repeat-failure episodes."""

    grace_period_days: float = 3.0  # quiet period that must follow a resolution
    recurrence_window_days: float = 45.0  # how long after closure a repeat counts
    min_reports_per_episode: int = 1
    burst_window_days: float = 7.0
    burst_z_threshold: float = 2.0
    stale_after_days: float = 14.0  # an open complaint older than this is "stale"
    seasonality_min_span_days: float = 120.0


@dataclass
class SeverityConfig:
    """Severity model: lexical priors + a supervised head over embeddings."""

    levels: tuple = ("low", "moderate", "high", "critical")
    weights: Dict[str, float] = field(
        default_factory=lambda: {"low": 0.25, "moderate": 0.5, "high": 0.8, "critical": 1.0}
    )
    train_supervised_head: bool = True
    test_size: float = 0.25


@dataclass
class RankingConfig:
    """Weights of the Persistence Index Score (PIS).

    Weights are normalised internally, so they can be edited freely.
    """

    w_recurrence: float = 0.26
    w_repeat_failure: float = 0.24
    w_unresolved_time: float = 0.20
    w_severity: float = 0.16
    w_spatial_concentration: float = 0.07
    w_trend: float = 0.07
    top_k: int = 15
    #: A cluster is reported as a persistent problem when repeat failure was
    #: observed, or its Persistence Index reaches this threshold.  0.45 was
    #: selected on the threshold sweep (see docs/RESEARCH.md).
    persistence_threshold: float = 0.45


@dataclass
class DataConfig:
    """Synthetic corpus generation."""

    n_complaints: int = 1600
    n_problems: int = 50
    noise_ratio: float = 0.18  # share of one-off, non-persistent complaints
    horizon_days: int = 210
    seed: int = 20251214
    city: str = "Pune"
    language_mix: Dict[str, float] = field(
        default_factory=lambda: {"en": 0.42, "hi": 0.3, "mr": 0.28}
    )


@dataclass
class PipelineConfig:
    """Everything the pipeline needs, in one object."""

    data: DataConfig = field(default_factory=DataConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    recurrence: RecurrenceConfig = field(default_factory=RecurrenceConfig)
    severity: SeverityConfig = field(default_factory=SeverityConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    output_dir: str = "outputs"
    random_state: int = 20251214

    # -- (de)serialisation -------------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PipelineConfig":
        cfg = cls()
        section_types = {
            "data": DataConfig,
            "embedding": EmbeddingConfig,
            "cluster": ClusterConfig,
            "recurrence": RecurrenceConfig,
            "severity": SeverityConfig,
            "ranking": RankingConfig,
        }
        for key, value in payload.items():
            if key in section_types and isinstance(value, dict):
                current = getattr(cfg, key)
                known = {f: v for f, v in value.items() if hasattr(current, f)}
                cfg = replace(cfg, **{key: replace(current, **known)})
            elif hasattr(cfg, key):
                cfg = replace(cfg, **{key: value})
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def with_cluster(self, **kwargs: Any) -> "PipelineConfig":
        """Return a copy with overridden clustering parameters."""
        return replace(self, cluster=replace(self.cluster, **kwargs))
