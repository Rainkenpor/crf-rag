"""CRF-RAG — Coherence Relevance Field.

Modela el documento como un CAMPO CONTINUO de relevancia sobre la secuencia de
unidades (chunks semánticos). En vez de rankear chunks aislados:

  1. Score crudo por unidad   — cos(embed[i], embed[query]).
  2. Relevance Diffusion Field — difunde el score con un kernel gaussiano 1-D y lo
     mezcla con la señal cruda:  field = (1-λ)·raw + λ·(raw ⊛ gauss(σ)).
     `raw` da precisión al top-1; el campo difuso aporta coherencia (recall).
  3. Peak detection + Non-Maximum Suppression — picos separados ≥ min_sep.
  4. Elastic Window Extraction — ventana de ancho adaptativo alrededor de cada pico.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import numpy as np

from .embedder import embed_batch, embed_query
from .semantic_chunker import build_sentence_units, chunk_semantic


@dataclass
class CRFConfig:
    unit: str = "chunk"        # 'chunk' (recomendado) o 'sentence'
    target: int = 320          # tamaño objetivo del chunk (chars), modo 'chunk'
    sigma: float = 1.0         # ancho del kernel gaussiano (en nº de unidades)
    blend: float = 0.55        # mezcla raw↔campo difuso (0 = solo raw, 1 = solo campo)
    elastic_thr: float = 0.50  # umbral relativo al pico para expandir la ventana
    min_sep: int = 3           # separación mínima entre picos (non-max suppression)
    max_half: int = 3          # semiancho máximo de la ventana elástica (unidades)


def _gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3 * sigma)))
    offs = np.arange(-radius, radius + 1)
    w = np.exp(-(offs ** 2) / (2 * sigma * sigma))
    return w / w.sum()


class CRFRetriever:
    """Retriever CRF-RAG. Construye el índice una vez y consulta muchas veces."""

    def __init__(
        self,
        model_id: str = "jinaai/jina-embeddings-v2-base-es",
        config: CRFConfig | None = None,
    ) -> None:
        self.model_id = model_id
        self.config = config or CRFConfig()
        self._units: list[str] | None = None
        self._embeddings: np.ndarray | None = None

    def build_index(self, text: str) -> None:
        """Trocea el documento y calcula los embeddings de cada unidad (paso caro)."""
        cfg = self.config
        if cfg.unit == "chunk":
            units = [c.text for c in chunk_semantic(text, cfg.target, 1)]
        else:
            units = build_sentence_units(text)
        self._units = units
        self._embeddings = embed_batch(units, self.model_id)

    def query(self, query_text: str, top_k: int = 5, **override) -> list[str]:
        """Recupera los `top_k` pasajes más relevantes para la consulta."""
        if self._units is None or self._embeddings is None:
            raise RuntimeError("Llama a build_index() antes de query().")
        cfg = CRFConfig(**{**self.config.__dict__, **override})
        units = self._units
        emb = self._embeddings
        n = len(units)

        # 1. Score crudo por unidad (embeddings ya normalizados → dot = coseno)
        q = embed_query(query_text, self.model_id)
        raw = emb @ q  # (n,)

        # 2. Campo de relevancia difuso + mezcla con la señal cruda
        if cfg.blend > 0:
            kernel = _gaussian_kernel(cfg.sigma)
            # convolución 'same' con renormalización en los bordes
            diff = np.convolve(raw, kernel, mode="same")
            norm = np.convolve(np.ones(n), kernel, mode="same")
            diff = diff / np.maximum(norm, 1e-9)
            fld = (1 - cfg.blend) * raw + cfg.blend * diff
        else:
            fld = raw.copy()

        # 3. Peak detection con non-maximum suppression
        order = np.argsort(-fld)
        peaks: list[int] = []
        for i in order:
            if len(peaks) >= top_k:
                break
            if all(abs(p - int(i)) >= cfg.min_sep for p in peaks):
                peaks.append(int(i))

        # 4. Elastic window extraction
        passages: list[str] = []
        for peak in peaks:
            thr = cfg.elastic_thr * fld[peak]
            left = right = peak
            while left - 1 >= 0 and peak - (left - 1) <= cfg.max_half and fld[left - 1] >= thr:
                left -= 1
            while right + 1 < n and (right + 1) - peak <= cfg.max_half and fld[right + 1] >= thr:
                right += 1
            passages.append(" ".join(units[left : right + 1]))
        return passages
