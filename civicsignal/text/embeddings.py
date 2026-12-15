# -*- coding: utf-8 -*-
"""Multilingual sentence embeddings for civic complaints.

Two interchangeable backends share one interface:

``sentence-transformers``
    A genuine multilingual transformer (LaBSE by default, which covers English,
    Hindi and Marathi).  Used automatically when the package and model weights
    are available.

``lexicon`` (always available, zero extra dependencies)
    A *lexicon-bridged lexical encoder*.  Each complaint is represented by three
    blocks - a cross-lingual concept vector built from
    :mod:`civicsignal.text.lexicon`, a character n-gram TF-IDF block and a word
    TF-IDF block - which are individually L2-normalised, weighted, concatenated
    and reduced with truncated SVD.

    The concept block is what provides cross-lingual alignment: "garbage is not
    collected", "कचरा नहीं उठाया गया" and "कचरा उचलला नाही" all project onto the
    same ``garbage`` + ``not_collected`` axes, so they land in the same region of
    the space even though they share no characters.

Both backends return L2-normalised float32 vectors, so cosine distance is simply
``1 - X @ X.T``.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..config import EmbeddingConfig
from .lexicon import (
    CONCEPT_INDEX,
    CONCEPT_SALIENCE_VECTOR,
    CONCEPTS,
    extract_concepts,
)
from .normalize import normalize_text

LOGGER = logging.getLogger(__name__)

__all__ = ["MultilingualEmbedder", "cosine_distance_matrix", "available_backends"]


def available_backends() -> List[str]:
    """Report which embedding backends this installation can actually use."""
    backends = ["lexicon"]
    try:  # pragma: no cover - depends on the environment
        import sentence_transformers  # noqa: F401

        backends.insert(0, "sentence-transformers")
    except Exception:
        pass
    return backends


def cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance for L2-normalised rows, clipped to ``[0, 2]``."""
    sim = embeddings @ embeddings.T
    np.clip(sim, -1.0, 1.0, out=sim)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    np.maximum(dist, 0.0, out=dist)
    return dist


# --------------------------------------------------------------------------- #
# Lexicon-bridged fallback encoder
# --------------------------------------------------------------------------- #


class LexiconBridgedEncoder:
    """Dependency-free cross-lingual encoder (see module docstring)."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._char_vec: Optional[TfidfVectorizer] = None
        self._word_vec: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self._concept_idf: Optional[np.ndarray] = None
        self._salience = np.asarray(CONCEPT_SALIENCE_VECTOR, dtype=np.float64)
        self._fitted = False
        self.effective_dim: int = config.dim

    # -- feature blocks ----------------------------------------------------- #
    def _concept_block(self, texts: Sequence[str], fit: bool) -> sparse.csr_matrix:
        """Cross-lingual concept vector, weighted by salience and IDF.

        Salience (from the domain lexicon) suppresses concepts that every kind of
        complaint contains - urgency, duration, stated impact - so that grouping
        is driven by what is broken rather than by how politely it was reported.
        IDF then adapts to the particular city's complaint mix.
        """
        rows, cols, vals = [], [], []
        for i, text in enumerate(texts):
            counts: dict[int, float] = {}
            for concept in extract_concepts(text):
                counts[CONCEPT_INDEX[concept]] = counts.get(CONCEPT_INDEX[concept], 0.0) + 1.0
            for col, val in counts.items():
                rows.append(i)
                cols.append(col)
                # Sub-linear count scaling: a word repeated 5x is not 5x the signal.
                vals.append(1.0 + np.log(val))
        block = sparse.csr_matrix(
            (vals, (rows, cols)), shape=(len(texts), len(CONCEPTS)), dtype=np.float64
        )
        if fit and self.config.use_concept_idf:
            document_frequency = np.asarray((block > 0).sum(axis=0)).ravel()
            self._concept_idf = (
                np.log((1.0 + block.shape[0]) / (1.0 + document_frequency)) + 1.0
            )
        weights = self._salience.copy()
        if self.config.use_concept_idf and self._concept_idf is not None:
            weights = weights * self._concept_idf
        block = block.multiply(sparse.csr_matrix(weights.reshape(1, -1))).tocsr()
        return normalize(block, norm="l2", copy=False)

    def _text_blocks(self, texts: Sequence[str], fit: bool) -> List[sparse.csr_matrix]:
        if fit:
            lo, hi = self.config.char_ngram_range
            self._char_vec = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(lo, hi), min_df=2,
                max_features=60000, sublinear_tf=True,
            )
            self._word_vec = TfidfVectorizer(
                analyzer="word", token_pattern=r"[ऀ-ॿ]+|[A-Za-z']+",
                ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True,
            )
            char = self._char_vec.fit_transform(texts)
            word = self._word_vec.fit_transform(texts)
        else:
            assert self._char_vec is not None and self._word_vec is not None
            char = self._char_vec.transform(texts)
            word = self._word_vec.transform(texts)
        return [normalize(char, norm="l2"), normalize(word, norm="l2")]

    def _assemble(self, texts: Sequence[str], fit: bool) -> sparse.csr_matrix:
        concept = self._concept_block(texts, fit=fit) * self.config.concept_weight
        char, word = self._text_blocks(texts, fit=fit)
        return sparse.hstack(
            [
                concept,
                char * self.config.char_block_weight,
                word * self.config.word_block_weight,
            ],
            format="csr",
        )

    # -- public API ---------------------------------------------------------- #
    def fit(self, texts: Sequence[str]) -> "LexiconBridgedEncoder":
        matrix = self._assemble(texts, fit=True)
        n_components = int(min(self.config.dim, max(2, min(matrix.shape) - 1)))
        self._svd = TruncatedSVD(n_components=n_components, random_state=0)
        self._svd.fit(matrix)
        self.effective_dim = n_components
        self._fitted = True
        LOGGER.info(
            "lexicon encoder fitted: %d docs, %d raw features -> %d dims (%.1f%% variance)",
            matrix.shape[0], matrix.shape[1], n_components,
            100 * float(self._svd.explained_variance_ratio_.sum()),
        )
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LexiconBridgedEncoder.fit() must be called first")
        matrix = self._assemble(texts, fit=False)
        dense = self._svd.transform(matrix)  # type: ignore[union-attr]
        return normalize(dense.astype(np.float32), norm="l2")


# --------------------------------------------------------------------------- #
# Unified front-end
# --------------------------------------------------------------------------- #


class MultilingualEmbedder:
    """Backend-agnostic embedder with on-disk caching."""

    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig()
        self.backend: str = "lexicon"
        self._st_model = None
        self._lexicon = LexiconBridgedEncoder(self.config)
        self._resolve_backend()

    def _resolve_backend(self) -> None:
        wanted = self.config.backend
        if wanted == "lexicon":
            self.backend = "lexicon"
            return
        try:  # pragma: no cover - environment dependent
            from sentence_transformers import SentenceTransformer

            try:
                self._st_model = SentenceTransformer(self.config.model_name)
            except Exception:
                LOGGER.warning("could not load %s, trying %s",
                               self.config.model_name, self.config.fallback_model_name)
                self._st_model = SentenceTransformer(self.config.fallback_model_name)
            self.backend = "sentence-transformers"
            LOGGER.info("using transformer backend: %s", self.config.model_name)
            return
        except Exception as exc:
            if wanted == "sentence-transformers":
                raise RuntimeError(
                    "backend='sentence-transformers' requested but unavailable; "
                    "pip install sentence-transformers"
                ) from exc
            LOGGER.info("sentence-transformers unavailable (%s); using lexicon encoder", exc)
            self.backend = "lexicon"

    # -- caching -------------------------------------------------------------- #
    def _cache_path(self, texts: Sequence[str]) -> Optional[Path]:
        if not self.config.cache_dir:
            return None
        digest = hashlib.sha1()
        digest.update(self.backend.encode())
        digest.update(str(self.config.dim).encode())
        for value in (self.config.concept_weight, self.config.char_block_weight,
                      self.config.word_block_weight, self.config.use_concept_idf):
            digest.update(str(value).encode())
        for text in texts:
            digest.update(text.encode("utf-8", "ignore"))
            digest.update(b"\x1f")
        directory = Path(self.config.cache_dir)
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"emb_{digest.hexdigest()[:20]}.npy"

    # -- main entry point ------------------------------------------------------ #
    def fit_transform(self, texts: Sequence[str], *, use_cache: bool = True) -> np.ndarray:
        """Normalise, (fit and) encode ``texts`` into an ``(n, d)`` matrix."""
        prepared = [normalize_text(t) for t in texts]
        cache = self._cache_path(prepared) if use_cache else None
        if cache is not None and cache.exists():
            LOGGER.info("loaded cached embeddings from %s", cache)
            return np.load(cache)

        if self.backend == "sentence-transformers":  # pragma: no cover
            vectors = self._st_model.encode(  # type: ignore[union-attr]
                list(prepared),
                batch_size=self.config.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
        else:
            vectors = self._lexicon.fit(prepared).encode(prepared)

        if cache is not None:
            np.save(cache, vectors)
        return vectors

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode new text with an already-fitted encoder."""
        prepared = [normalize_text(t) for t in texts]
        if self.backend == "sentence-transformers":  # pragma: no cover
            return self._st_model.encode(  # type: ignore[union-attr]
                list(prepared), convert_to_numpy=True, normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
        return self._lexicon.encode(prepared)

    def describe(self) -> dict:
        return {
            "backend": self.backend,
            "model": self.config.model_name if self.backend != "lexicon" else "lexicon-bridged-svd",
            "dim": self._lexicon.effective_dim if self.backend == "lexicon" else "model-defined",
            "concept_axes": len(CONCEPTS),
            "available_backends": available_backends(),
        }
