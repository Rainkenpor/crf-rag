"""Métricas de recuperación: P@k, R@k, MRR, NDCG@k."""
from __future__ import annotations

import math
import unicodedata


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c))


def is_relevant(passage: str, keywords: list[str]) -> bool:
    """Un pasaje es relevante si contiene alguna de las palabras clave esperadas."""
    p = _fold(passage)
    return any(_fold(kw) in p for kw in keywords)


def _precision_at_k(retrieved: list[str], keywords: list[str], k: int) -> float:
    top = retrieved[:k]
    return sum(1 for c in top if is_relevant(c, keywords)) / k


def _recall_at_k(retrieved: list[str], keywords: list[str], k: int) -> float:
    top = retrieved[:k]
    hits = [kw for kw in keywords if any(is_relevant(c, [kw]) for c in top)]
    return len(hits) / len(keywords)


def _mrr(retrieved: list[str], keywords: list[str]) -> float:
    for i, c in enumerate(retrieved):
        if is_relevant(c, keywords):
            return 1 / (i + 1)
    return 0.0


def _ndcg_at_k(retrieved: list[str], keywords: list[str], k: int) -> float:
    top = retrieved[:k]
    relevant_count = sum(1 for c in top if is_relevant(c, keywords))
    dcg = idcg = 0.0
    for i in range(k):
        gain = 1 / math.log2(i + 2)
        if i < relevant_count:
            idcg += gain
        if i < len(top) and is_relevant(top[i], keywords):
            dcg += gain
    return 0.0 if idcg == 0 else min(1.0, dcg / idcg)


def compute_metrics(results: list[tuple[list[str], list[str]]]) -> dict[str, float]:
    """results: lista de (pasajes_recuperados, palabras_clave_relevantes)."""
    n = len(results)
    acc = {"p1": 0.0, "p3": 0.0, "p5": 0.0, "r5": 0.0, "mrr": 0.0, "ndcg5": 0.0}
    for retrieved, kws in results:
        acc["p1"] += _precision_at_k(retrieved, kws, 1)
        acc["p3"] += _precision_at_k(retrieved, kws, 3)
        acc["p5"] += _precision_at_k(retrieved, kws, 5)
        acc["r5"] += _recall_at_k(retrieved, kws, 5)
        acc["mrr"] += _mrr(retrieved, kws)
        acc["ndcg5"] += _ndcg_at_k(retrieved, kws, 5)
    return {k: v / n for k, v in acc.items()}


def total_score(m: dict[str, float]) -> float:
    return m["mrr"] * 0.35 + m["ndcg5"] * 0.30 + m["p1"] * 0.20 + m["r5"] * 0.15
