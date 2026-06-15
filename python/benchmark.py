"""Benchmark de CRF-RAG sobre un documento de texto.

Uso:
    python benchmark.py [ruta/al/documento.txt]

Si no se pasa ruta, busca ../benchmark/sample.txt
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from crf_rag import CRFConfig, CRFRetriever, compute_metrics, total_score

MODEL = "jinaai/jina-embeddings-v2-base-es"
TOP_K = 5


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    doc_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "benchmark" / "sample.txt"
    queries_path = root / "benchmark" / "queries.json"

    if not doc_path.exists():
        print(f"No se encontró el documento: {doc_path}")
        print("Pasa la ruta de un .txt:  python benchmark.py mi-documento.txt")
        sys.exit(1)

    text = doc_path.read_text(encoding="utf-8")
    queries = json.loads(queries_path.read_text(encoding="utf-8"))

    print("\nCRF-RAG benchmark")
    print(f"Documento: {doc_path.name} ({len(text):,} chars)")
    print(f"Consultas: {len(queries)}\n")

    retriever = CRFRetriever(MODEL, CRFConfig(unit="chunk", target=320))
    print("Indexando (embeddings)...")
    t0 = time.time()
    retriever.build_index(text)
    print(f"Índice listo en {time.time() - t0:.1f}s\n")

    results = []
    for q in queries:
        retrieved = retriever.query(q["query"], TOP_K)
        results.append((retrieved, q["relevantKeywords"]))

    m = compute_metrics(results)
    print("Resultados CRF-RAG:")
    print(f"  P@1={m['p1']:.3f}  P@3={m['p3']:.3f}  P@5={m['p5']:.3f}  R@5={m['r5']:.3f}")
    print(f"  MRR={m['mrr']:.3f}  NDCG@5={m['ndcg5']:.3f}")
    print(f"  SCORE = {total_score(m):.3f}\n")


if __name__ == "__main__":
    main()
