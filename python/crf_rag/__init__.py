"""CRF-RAG — Coherence Relevance Field retrieval."""
from .crf import CRFConfig, CRFRetriever
from .metrics import compute_metrics, is_relevant, total_score
from .semantic_chunker import chunk_semantic, split_sentences

__version__ = "1.0.0"
__all__ = [
    "CRFRetriever",
    "CRFConfig",
    "compute_metrics",
    "total_score",
    "is_relevant",
    "chunk_semantic",
    "split_sentences",
]
