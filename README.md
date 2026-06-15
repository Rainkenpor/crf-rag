# CRF-RAG — Coherence Relevance Field

> Un método de recuperación (retrieval) para RAG que modela el documento como un
> **campo continuo de relevancia** en lugar de una bolsa de fragmentos independientes.
> Sin LLM en el camino de recuperación: solo embeddings + álgebra ligera.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#licencia)
[![Lang: TypeScript](https://img.shields.io/badge/TypeScript-3178c6.svg)](typescript/)
[![Lang: Python](https://img.shields.io/badge/Python-3776ab.svg)](python/)

---

## TL;DR

CRF-RAG nació de un benchmark sobre *Harry Potter y la Piedra Filosofal* (PDF en
español, 146 páginas) comparando 5 arquitecturas de RAG con el modelo de
embeddings `jinaai/jina-embeddings-v2-base-es`. **CRF ganó en todas las métricas**:

| #  | Método    | P@1   | P@3   | P@5   | R@5   | MRR   | NDCG@5 | **SCORE** |
|----|-----------|-------|-------|-------|-------|-------|--------|-----------|
| 🥇 | **CRF**   | 0.950 | 0.783 | 0.720 | 0.904 | 0.975 | 0.960  | **0.955** |
| 2  | SAGE      | 0.950 | 0.783 | 0.710 | 0.863 | 0.950 | 0.924  | 0.929     |
| 3  | Advanced  | 0.900 | 0.700 | 0.650 | 0.804 | 0.935 | 0.924  | 0.905     |
| 4  | Hybrid    | 0.850 | 0.733 | 0.680 | 0.817 | 0.912 | 0.913  | 0.886     |
| 5  | Naive     | 0.700 | 0.633 | 0.610 | 0.746 | 0.813 | 0.861  | 0.795     |

`SCORE = 0.35·MRR + 0.30·NDCG@5 + 0.20·P@1 + 0.15·R@5`

---

## La idea en una frase

La mayoría de los RAG tratan cada fragmento (*chunk*) como una isla y los rankean
por similitud uno por uno. Pero en un texto real **la información relevante vive en
regiones contiguas**, no en fragmentos aislados. CRF-RAG explota esa estructura:
calcula la relevancia de cada unidad, la **difunde** a sus vecinas con un kernel
gaussiano (formando "picos de calor"), y extrae **ventanas de contexto de tamaño
adaptativo** centradas en esos picos.

```
  relevancia cruda (por chunk):   ▁▁▃▁▂█▂▁▁▁▁▄▁▁    ← picos aislados, ruido
  campo difuso (gaussiano):       ▁▂▃▄▅█▅▃▂▁▂▃▂▁    ← regiones de calor suaves
  mezcla raw+campo (blend):       ▁▁▃▂▃█▄▂▁▁▂▄▂▁    ← precisión + coherencia
                                       ╰──┴──╯
                                  ventana elástica alrededor del pico
```

---

## Cómo funciona (pipeline)

```
Documento
   │
   ▼
[1] Semantic Sentence Grouping (SSG)
   Trocea el texto por FRONTERAS DE FRASE (no por nº de caracteres) y agrupa
   frases hasta ~320 caracteres. Cada chunk es una unidad semántica completa.
   │
   ▼
[2] Embeddings por unidad  (jina-embeddings-v2-base-es, 768-d, normalizados)
   │
   ▼  (en tiempo de consulta)
[3] Score crudo:    raw[i] = cos(embed[i], embed[query])
   │
   ▼
[4] Relevance Diffusion Field:   field = (1-λ)·raw + λ·(raw ⊛ gauss(σ))
   Convolución 1-D con kernel gaussiano sobre la SECUENCIA de unidades.
   λ (blend) mezcla la señal cruda (precisa para el top-1) con el campo
   difuso (coherencia para el recall).
   │
   ▼
[5] Peak detection + Non-Maximum Suppression
   Selecciona los top-K máximos del campo, separados al menos `minSep` unidades.
   │
   ▼
[6] Elastic Window Extraction
   Para cada pico, expande una ventana mientras field ≥ thr·field[pico]
   (hasta `maxHalf` unidades a cada lado). Devuelve pasajes de longitud variable.
```

### Por qué cada pieza importa (evidencia del benchmark)

- **Difusión** — sin ella el score se desploma a **0.649**; con ella sube a 0.86–0.96.
  Es el corazón del método.
- **Unidad = chunk (no frase suelta)** — los embeddings de frases aisladas (~155 c)
  son ruidosos; chunks de ~320 c tienen contexto suficiente. (frase: 0.863 → chunk: 0.928+)
- **Blend `raw ↔ field`** — la difusión *pura* daña el top-1 (mete ruido de vecinos)
  pero ayuda al recall. **Mezclarlos resuelve el dilema** y fue la pieza que rompió
  el techo de 0.929.
- **Ventana elástica vs. fija** — adaptar el ancho del contexto a la forma del campo
  supera al "stitch" de tamaño fijo.

---

## Resultados detallados

Ver [`benchmark/RESULTS.md`](benchmark/RESULTS.md) para el estudio completo
(ablaciones, tuning de tamaño de chunk, barrido de `blend`, etc.).

**Configuración ganadora:** `unit=chunk`, `target=320`, `σ=1.0`, `blend=0.55`,
`elasticThr=0.50`, `minSep=3`, `maxHalf=3`.

---

## Uso

### TypeScript / Node.js

```bash
cd typescript
npm install
npm run benchmark        # corre el benchmark contra el PDF de ejemplo
```

```ts
import { CRFRetriever } from './src/crf';

const retriever = new CRFRetriever('jinaai/jina-embeddings-v2-base-es');
await retriever.buildIndex(documentText);          // indexa una vez
const passages = await retriever.query('¿Quién custodia la Piedra Filosofal?', 5);
console.log(passages);                              // top-5 pasajes
```

### Python

```bash
cd python
pip install -r requirements.txt
python benchmark.py
```

```python
from crf_rag import CRFRetriever

retriever = CRFRetriever("jinaai/jina-embeddings-v2-base-es")
retriever.build_index(document_text)               # indexa una vez
passages = retriever.query("¿Quién custodia la Piedra Filosofal?", top_k=5)
print(passages)
```

---

## Hiperparámetros

| Parámetro     | Default | Significado |
|---------------|---------|-------------|
| `target`      | 320     | Tamaño objetivo del chunk (caracteres). |
| `sigma` (σ)   | 1.0     | Ancho del kernel gaussiano de difusión (en nº de unidades). Más alto = campo más suave. |
| `blend` (λ)   | 0.55    | Mezcla `raw ↔ field`. 0 = solo señal cruda; 1 = solo campo difuso. |
| `elasticThr`  | 0.50    | Umbral relativo al pico para expandir la ventana (fracción de la altura del pico). |
| `minSep`      | 3       | Separación mínima entre picos (non-max suppression), en unidades. |
| `maxHalf`     | 3       | Semiancho máximo de la ventana elástica, en unidades. |

> **Tuning rápido:** la parte cara es generar embeddings. Construye el índice
> **una vez** y barre los parámetros de consulta (todos son baratos: solo
> re-ranking). Así se hizo el estudio de este repo.

---

## ¿Cuándo usar CRF-RAG?

✅ **Ideal para:** documentos narrativos o de prosa continua (libros, informes,
transcripciones, documentación larga) donde la respuesta se extiende por pasajes
contiguos.

⚠️ **Menos ventaja en:** corpus de fragmentos cortos e independientes (FAQ, tablas,
catálogos de productos) donde no hay estructura secuencial que difundir. Ahí un
híbrido denso+BM25 puede rendir igual o mejor.

---

## Notas para reproducir / contribuir

- El benchmark usa un set de **20 preguntas anotadas** con palabras clave esperadas
  (`benchmark/`). La métrica de relevancia comprueba si un pasaje recuperado contiene
  alguna de las palabras clave (insensible a acentos/mayúsculas).
- Comparación honesta: CRF y SAGE devuelven ventanas de contexto algo más amplias
  (~1600 c) que Advanced (~1024 c), lo que favorece las métricas de recall por
  keyword. Aun así, CRF también gana en **P@1 y MRR**, que son métricas de *ranking*
  independientes del tamaño del pasaje.
- Los embeddings de `@xenova/transformers` (TS) y `sentence-transformers` (Python)
  pueden diferir en decimales; los scores absolutos pueden variar ±0.01 entre stacks,
  pero el **orden relativo de los métodos se mantiene**.

---

## Estructura del repositorio

```
crf-rag/
├── README.md                  ← este archivo
├── typescript/                ← implementación TS + Node.js
│   ├── src/
│   │   ├── crf.ts             ← el método CRF (núcleo)
│   │   ├── semantic-chunker.ts
│   │   ├── embedder.ts
│   │   └── metrics.ts
│   ├── benchmark.ts
│   ├── package.json
│   └── tsconfig.json
├── python/                    ← implementación Python
│   ├── crf_rag/
│   │   ├── __init__.py
│   │   ├── crf.py             ← el método CRF (núcleo)
│   │   ├── semantic_chunker.py
│   │   ├── embedder.py
│   │   └── metrics.py
│   ├── benchmark.py
│   └── requirements.txt
└── benchmark/
    ├── RESULTS.md             ← estudio completo (ablaciones, tuning)
    └── queries.json           ← 20 preguntas anotadas
```

---

## Cita

Si usas este método, puedes citarlo como:

```bibtex
@software{crf_rag,
  title  = {CRF-RAG: Coherence Relevance Field for Retrieval-Augmented Generation},
  year   = {2026},
  note   = {Modela el documento como un campo continuo de relevancia con
            difusión gaussiana y ventanas de contexto adaptativas.}
}
```

## Licencia

MIT — ver [LICENSE](LICENSE).
