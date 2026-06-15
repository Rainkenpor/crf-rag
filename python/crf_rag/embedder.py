"""Embedder basado en sentence-transformers.

Carga el modelo una vez y normaliza los embeddings. Para modelos E5 añade los
prefijos "query:" / "passage:" automáticamente.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

_model_cache: dict[str, SentenceTransformer] = {}


def _load_model(model_id: str) -> SentenceTransformer:
    if model_id not in _model_cache:
        # jina-embeddings-v2 requiere trust_remote_code=True
        _model_cache[model_id] = SentenceTransformer(model_id, trust_remote_code=True)
    return _model_cache[model_id]


def embed_batch(texts: list[str], model_id: str, batch_size: int = 16) -> np.ndarray:
    """Devuelve una matriz (n, dim) de embeddings normalizados."""
    model = _load_model(model_id)
    is_e5 = "e5" in model_id
    payload = [f"passage: {t}" if is_e5 else t for t in texts]
    emb = model.encode(
        payload,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return emb.astype(np.float32)


def embed_query(text: str, model_id: str) -> np.ndarray:
    model = _load_model(model_id)
    is_e5 = "e5" in model_id
    payload = f"query: {text}" if is_e5 else text
    emb = model.encode([payload], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return emb[0].astype(np.float32)
