# -*- coding: utf-8 -*-
"""Issue-category and severity classification.

Two complementary estimators are provided for each task:

**Lexical** - a transparent, language-independent score built from the
cross-lingual concept lexicon.  It needs no training data, works on day one of a
deployment, and its reasoning can be shown to an administrator ("flagged as
critical because the text mentions *children* and *accident*").

**Supervised head** - multinomial logistic regression over the multilingual
embeddings.  In this project it is trained on the corpus labels; in a real
deployment it would be trained on the municipality's own historical labels.  It
is reported with a held-out macro-F1 so the accuracy claim is checkable.

The pipeline uses the supervised head where it is available and confident, and
falls back to the lexical score otherwise - which also keeps the system usable
for a brand-new category that has no labelled history yet.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from ..config import SeverityConfig
from ..schema import ISSUE_CATEGORIES
from ..text.lexicon import (
    CATEGORY_CONCEPT_PRIORS,
    SEVERITY_CONCEPT_WEIGHTS,
    extract_concepts,
)
from ..data.templates import BASE_SEVERITY

LOGGER = logging.getLogger(__name__)

SEVERITY_LEVELS: Tuple[str, ...] = ("low", "moderate", "high", "critical")
_SEVERITY_BANDS = ((0.34, "low"), (0.55, "moderate"), (0.78, "high"))


# --------------------------------------------------------------------------- #
# Lexical estimators
# --------------------------------------------------------------------------- #


def lexical_category(text: str, concepts: Optional[Sequence[str]] = None) -> Tuple[str, float]:
    """Best-matching issue category and a normalised confidence in ``[0, 1]``."""
    present = list(concepts) if concepts is not None else extract_concepts(text)
    if not present:
        return "garbage_collection", 0.0
    scores: Dict[str, float] = {}
    for category, priors in CATEGORY_CONCEPT_PRIORS.items():
        scores[category] = sum(priors.get(concept, 0.0) for concept in present)
    best = max(scores, key=lambda key: scores[key])
    total = sum(scores.values())
    confidence = scores[best] / total if total > 0 else 0.0
    return (best, float(confidence)) if scores[best] > 0 else ("garbage_collection", 0.0)


def lexical_severity_score(
    text: str,
    *,
    category: Optional[str] = None,
    concepts: Optional[Sequence[str]] = None,
) -> float:
    """Severity in ``[0, 1]`` from a category prior plus escalating concepts."""
    present = list(concepts) if concepts is not None else extract_concepts(text)
    base_level = BASE_SEVERITY.get(category or "", "moderate")
    score = 0.2 + 0.18 * SEVERITY_LEVELS.index(base_level)
    for concept in set(present):
        score += SEVERITY_CONCEPT_WEIGHTS.get(concept, 0.0)
    return float(np.clip(score, 0.0, 1.0))


def severity_label(score: float) -> str:
    """Bucket a continuous severity score into the four reporting levels."""
    for threshold, level in _SEVERITY_BANDS:
        if score < threshold:
            return level
    return "critical"


def severity_to_score(level: str) -> float:
    mapping = {"low": 0.25, "moderate": 0.5, "high": 0.8, "critical": 1.0}
    return mapping.get(level, 0.5)


# --------------------------------------------------------------------------- #
# Supervised heads
# --------------------------------------------------------------------------- #


@dataclass
class ClassifierReport:
    """Held-out performance of a supervised head."""

    task: str
    n_train: int
    n_test: int
    accuracy: float
    macro_f1: float
    per_class: Dict[str, Dict[str, float]] = field(default_factory=dict)
    trained: bool = True
    note: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "task": self.task, "trained": self.trained, "n_train": self.n_train,
            "n_test": self.n_test, "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4), "note": self.note,
            "per_class": {
                k: {m: round(v, 4) for m, v in metrics.items()}
                for k, metrics in self.per_class.items()
            },
        }


class EmbeddingClassifier:
    """Logistic-regression head over multilingual embeddings."""

    def __init__(self, task: str, labels: Sequence[str], test_size: float = 0.25, seed: int = 0):
        self.task = task
        self.labels = list(labels)
        self.test_size = test_size
        self.seed = seed
        self.model: Optional[LogisticRegression] = None
        self.report: Optional[ClassifierReport] = None

    def fit(self, embeddings: np.ndarray, targets: Sequence[Optional[str]]) -> "ClassifierReport":
        mask = np.asarray([t is not None for t in targets])
        X = np.asarray(embeddings)[mask]
        y = np.asarray([t for t in targets if t is not None])
        distinct = sorted(set(y.tolist()))
        if X.shape[0] < 40 or len(distinct) < 2:
            self.report = ClassifierReport(
                task=self.task, n_train=int(X.shape[0]), n_test=0, accuracy=0.0,
                macro_f1=0.0, trained=False,
                note="not enough labelled data; lexical estimator used instead",
            )
            return self.report

        counts = {label: int((y == label).sum()) for label in distinct}
        stratify = y if min(counts.values()) >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.seed, stratify=stratify
        )
        model = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        raw = classification_report(y_test, predictions, output_dict=True, zero_division=0)
        per_class = {
            str(label): {
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1-score"]),
                "support": float(metrics["support"]),
            }
            for label, metrics in raw.items()
            if isinstance(metrics, dict) and label not in {"accuracy", "macro avg", "weighted avg"}
        }
        self.model = model
        self.report = ClassifierReport(
            task=self.task,
            n_train=int(X_train.shape[0]),
            n_test=int(X_test.shape[0]),
            accuracy=float((predictions == y_test).mean()),
            macro_f1=float(f1_score(y_test, predictions, average="macro", zero_division=0)),
            per_class=per_class,
        )
        LOGGER.info(
            "%s head: accuracy=%.3f macro-F1=%.3f on %d held-out complaints",
            self.task, self.report.accuracy, self.report.macro_f1, self.report.n_test,
        )
        return self.report

    def predict(self, embeddings: np.ndarray) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        return self.model.predict(np.asarray(embeddings))

    def predict_confidence(self, embeddings: np.ndarray) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        return self.model.predict_proba(np.asarray(embeddings)).max(axis=1)


def classify_corpus(
    embeddings: np.ndarray,
    texts: Sequence[str],
    concepts_per_text: Sequence[Sequence[str]],
    *,
    category_targets: Optional[Sequence[Optional[str]]] = None,
    severity_targets: Optional[Sequence[Optional[str]]] = None,
    config: Optional[SeverityConfig] = None,
    seed: int = 0,
) -> Dict[str, object]:
    """Predict a category and severity for every complaint.

    Returns predictions plus the held-out reports, so the pipeline can publish
    verifiable accuracy numbers rather than asserting them.
    """
    config = config or SeverityConfig()
    n = len(texts)

    lexical_categories: List[str] = []
    lexical_scores: List[float] = []
    for text, concepts in zip(texts, concepts_per_text):
        category, _confidence = lexical_category(text, concepts)
        lexical_categories.append(category)
        lexical_scores.append(lexical_severity_score(text, category=category, concepts=concepts))

    categories = list(lexical_categories)
    category_report: Optional[ClassifierReport] = None
    if category_targets is not None:
        head = EmbeddingClassifier("category", ISSUE_CATEGORIES, config.test_size, seed)
        category_report = head.fit(embeddings, category_targets)
        predicted = head.predict(embeddings)
        if predicted is not None:
            confidence = head.predict_confidence(embeddings)
            categories = [
                str(predicted[i]) if confidence is None or confidence[i] >= 0.35
                else lexical_categories[i]
                for i in range(n)
            ]

    severities = [severity_label(score) for score in lexical_scores]
    severity_report: Optional[ClassifierReport] = None
    if severity_targets is not None and config.train_supervised_head:
        head = EmbeddingClassifier("severity", SEVERITY_LEVELS, config.test_size, seed)
        severity_report = head.fit(embeddings, severity_targets)
        predicted = head.predict(embeddings)
        if predicted is not None:
            severities = [str(value) for value in predicted]

    return {
        "categories": categories,
        "lexical_categories": lexical_categories,
        "severities": severities,
        "severity_scores": lexical_scores,
        "category_report": category_report,
        "severity_report": severity_report,
    }
