"""CivicSignal - discovery of recurring, unresolved civic problems.

CivicSignal ingests free-text citizen complaints written in English, Hindi and
Marathi and turns them into a ranked map of *persistent problems* rather than a
list of individually classified tickets.

The package is organised as a pipeline:

    data        synthetic multilingual complaint corpus with ground truth
    text        normalisation, multilingual embeddings, civic NER
    cluster     fused semantic + geospatial clustering (HDBSCAN from scratch)
    analysis    temporal patterns, repeat-failure detection, severity, ranking
    report      evidence-backed administrator summaries + HTML dashboard
    evaluation  ablation study for the research contribution

Everything runs with only numpy / scipy / scikit-learn / pandas installed and
transparently upgrades to `sentence-transformers` and `hdbscan` when present.
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
