/** Métricas de recuperación: P@k, R@k, MRR, NDCG@k. */

const ACCENTS = /[̀-ͯ]/g;

function fold(s: string): string {
  return s.toLowerCase().normalize('NFD').replace(ACCENTS, '');
}

/** Un pasaje es relevante si contiene alguna de las palabras clave esperadas. */
export function isRelevant(passage: string, keywords: string[]): boolean {
  const p = fold(passage);
  return keywords.some((kw) => p.includes(fold(kw)));
}

export interface EvalQuery {
  query: string;
  relevantKeywords: string[];
}

export interface Metrics {
  p1: number; p3: number; p5: number; r5: number; mrr: number; ndcg5: number;
}

function precisionAtK(retrieved: string[], q: EvalQuery, k: number): number {
  const top = retrieved.slice(0, k);
  return top.filter((c) => isRelevant(c, q.relevantKeywords)).length / k;
}

function recallAtK(retrieved: string[], q: EvalQuery, k: number): number {
  const top = retrieved.slice(0, k);
  const hits = q.relevantKeywords.filter((kw) => top.some((c) => isRelevant(c, [kw])));
  return hits.length / q.relevantKeywords.length;
}

function mrr(retrieved: string[], q: EvalQuery): number {
  for (let i = 0; i < retrieved.length; i++) {
    if (isRelevant(retrieved[i], q.relevantKeywords)) return 1 / (i + 1);
  }
  return 0;
}

function ndcgAtK(retrieved: string[], q: EvalQuery, k: number): number {
  const top = retrieved.slice(0, k);
  const relevantCount = top.filter((c) => isRelevant(c, q.relevantKeywords)).length;
  let dcg = 0, idcg = 0;
  for (let i = 0; i < k; i++) {
    const gain = 1 / Math.log2(i + 2);
    if (i < relevantCount) idcg += gain;
    if (i < top.length && isRelevant(top[i], q.relevantKeywords)) dcg += gain;
  }
  return idcg === 0 ? 0 : Math.min(1, dcg / idcg);
}

export function computeMetrics(results: { retrieved: string[]; query: EvalQuery }[]): Metrics {
  const n = results.length;
  const acc = { p1: 0, p3: 0, p5: 0, r5: 0, mrr: 0, ndcg5: 0 };
  for (const { retrieved, query } of results) {
    acc.p1 += precisionAtK(retrieved, query, 1);
    acc.p3 += precisionAtK(retrieved, query, 3);
    acc.p5 += precisionAtK(retrieved, query, 5);
    acc.r5 += recallAtK(retrieved, query, 5);
    acc.mrr += mrr(retrieved, query);
    acc.ndcg5 += ndcgAtK(retrieved, query, 5);
  }
  return {
    p1: acc.p1 / n, p3: acc.p3 / n, p5: acc.p5 / n,
    r5: acc.r5 / n, mrr: acc.mrr / n, ndcg5: acc.ndcg5 / n,
  };
}

/** Score compuesto usado en el benchmark. */
export function totalScore(m: Metrics): number {
  return m.mrr * 0.35 + m.ndcg5 * 0.3 + m.p1 * 0.2 + m.r5 * 0.15;
}
