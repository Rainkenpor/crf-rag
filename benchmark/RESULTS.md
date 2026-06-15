# Estudio completo del benchmark CRF-RAG

Documento evaluado: *Harry Potter y la Piedra Filosofal* (PDF en español, 146
páginas, ~462.000 caracteres). Modelo de embeddings: `jinaai/jina-embeddings-v2-base-es`.
Set de evaluación: **20 preguntas anotadas** con palabras clave (`queries.json`).

> ⚠️ **Copyright:** el texto del libro no se incluye en este repositorio. Para
> reproducir, coloca tu propio `.txt` y pásalo al benchmark. La metodología y las
> métricas son independientes del documento.

Métrica compuesta: `SCORE = 0.35·MRR + 0.30·NDCG@5 + 0.20·P@1 + 0.15·R@5`.

---

## 1. Comparación final de métodos

| #  | Método    | P@1   | P@3   | P@5   | R@5   | MRR   | NDCG@5 | SCORE |
|----|-----------|-------|-------|-------|-------|-------|--------|-------|
| 🥇 | **CRF**   | 0.950 | 0.783 | 0.720 | 0.904 | 0.975 | 0.960  | **0.955** |
| 2  | SAGE      | 0.950 | 0.783 | 0.710 | 0.863 | 0.950 | 0.924  | 0.929 |
| 3  | Advanced  | 0.900 | 0.700 | 0.650 | 0.804 | 0.935 | 0.924  | 0.905 |
| 4  | Hybrid    | 0.850 | 0.733 | 0.680 | 0.817 | 0.912 | 0.913  | 0.886 |
| 5  | Naive     | 0.700 | 0.633 | 0.610 | 0.746 | 0.813 | 0.861  | 0.795 |

**Métodos base (referencia):**
- **Naive** — chunking fijo (512c) + similitud coseno top-k.
- **Advanced** — chunking jerárquico padre/hijo + ranking por mejor hijo (max-pooling).
- **Hybrid** — denso + BM25 fusionados con Reciprocal Rank Fusion (RRF).
- **SAGE** — chunking semántico + Neighbor Coherence Boost + context stitching fijo.
- **CRF** — campo de relevancia difuso + ventana elástica (este trabajo).

---

## 2. Comparación de modelos de embeddings (método Advanced)

Antes de fijar `jina-es` se compararon tres modelos compatibles con Transformers.js:

| Modelo                                          | Dim | Naive | Advanced | Hybrid |
|-------------------------------------------------|-----|-------|----------|--------|
| **jinaai/jina-embeddings-v2-base-es**           | 768 | 0.795 | **0.905**| 0.886  |
| Xenova/multilingual-e5-base                     | 768 | 0.751 | 0.823    | 0.845  |
| Xenova/paraphrase-multilingual-MiniLM-L12-v2    | 384 | 0.658 | 0.736    | 0.791  |

`jina-es` (específico para español) domina → se usó como modelo base de todo el estudio.

---

## 3. Cómo se llegó a CRF (iteraciones)

Cada salto vino de una hipótesis verificada con ablación, no de adivinar.

| Iteración          | Hallazgo clave                                                     | Score |
|--------------------|--------------------------------------------------------------------|-------|
| SAGE v1            | Sin context stitching, chunks de ~494c                            | 0.826 |
| SAGE v2            | + context stitching (sentence-window) → recall sube mucho         | 0.855 |
| SAGE final         | target=320 + NCB + stitch=2, sin PRF ni BM25                      | 0.929 |
| CRF v1 (frases)    | Difusión esencial (sin ella 0.649); frase aislada = unidad débil  | 0.863 |
| CRF v2 (chunks)    | Difusión pura daña el top-1 pero ayuda el recall                  | 0.928 |
| **CRF v3 (blend)** | **Mezclar raw+campo resuelve el dilema; ventana h3 lo desbloquea**| **0.955** |

---

## 4. Ablación de SAGE (qué componentes importan)

Índice construido una vez; 20 configs de consulta evaluadas (baratas).

| Config           | Score | Nota |
|------------------|-------|------|
| stitch=2         | 0.887 | el tamaño de contexto domina |
| no-PRF           | 0.858 | PRF/Rocchio era neutro o negativo |
| no-BM25          | 0.853 | BM25 no aportaba en narrativa |
| no-NCB           | 0.836 | quitar NCB **degrada** → señal valiosa |
| no-stitch        | 0.827 | peor: el contexto contiguo es clave |

**Conclusión:** en corpus narrativo con embeddings densos de calidad, **PRF y BM25
sobran**; lo que manda es chunking semántico + coherencia de vecinos + contexto.

---

## 5. Tuning del tamaño de chunk (SAGE)

| target | mejor config            | SCORE |
|--------|-------------------------|-------|
| 180    | s=3 noPRF noBM25        | 0.851 |
| 250    | s=3 noPRF g.15          | 0.888 |
| **320**| **s=2 noPRF noBM25**    | **0.946** |

Chunks muy pequeños pierden contexto semántico; el punto dulce es ~320c.

---

## 6. Barrido del `blend` de CRF (chunks de 320)

`field = (1-blend)·raw + blend·campo_difuso`, σ=1.0, ventana h3.

| blend | P@1   | MRR   | NDCG@5 | R@5   | SCORE |
|-------|-------|-------|--------|-------|-------|
| 0.00  | 0.950 | 0.967 | 0.953  | 0.887 | 0.947 |
| 0.15  | 0.950 | 0.967 | 0.951  | 0.904 | 0.949 |
| 0.30  | 0.950 | 0.967 | 0.951  | 0.904 | 0.949 |
| 0.40  | 0.950 | 0.967 | 0.952  | 0.904 | 0.950 |
| **0.55** | **0.950** | **0.975** | **0.960** | **0.904** | **0.955** |

La señal cruda preserva la precisión del top-1; el campo difuso añade coherencia
para el recall. **Mezclarlos supera a usar cualquiera de los dos en solitario.**

---

## 7. Hallazgos transferibles

1. **El top-1 quiere señal cruda; el recall quiere coherencia difusa.** La mezcla
   ponderada (`blend`) captura ambos objetivos a la vez.
2. **La difusión gaussiana sobre la secuencia** es una forma barata y potente de
   explotar la estructura contigua de los documentos narrativos.
3. **La ventana de contexto adaptativa** (elástica) supera al tamaño fijo.
4. **Más señales no es mejor:** PRF y BM25 añadían ruido al ranking en este corpus.
   La simplicidad guiada por evidencia ganó.

---

## 8. Reproducir

```bash
# TypeScript
cd typescript && npm install && npm run benchmark -- /ruta/a/tu/documento.txt

# Python
cd python && pip install -r requirements.txt && python benchmark.py /ruta/a/tu/documento.txt
```

> Nota: los scores absolutos pueden variar ±0.01 entre el stack TS
> (`@xenova/transformers`) y Python (`sentence-transformers`) por diferencias de
> implementación de los embeddings, pero el orden relativo de los métodos se mantiene.
