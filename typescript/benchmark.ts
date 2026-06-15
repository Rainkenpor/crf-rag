/**
 * Benchmark de CRF-RAG sobre un documento de texto.
 * Uso:  npm run benchmark -- ruta/al/documento.txt
 * (Si no se pasa ruta, busca ../benchmark/sample.txt)
 */
import * as fs from 'fs';
import * as path from 'path';
import { CRFRetriever } from './src/crf';
import { computeMetrics, totalScore, type EvalQuery } from './src/metrics';

const MODEL = 'jinaai/jina-embeddings-v2-base-es';
const TOP_K = 5;

async function main() {
  const docPath = process.argv[2] ?? path.join(__dirname, '..', 'benchmark', 'sample.txt');
  const queriesPath = path.join(__dirname, '..', 'benchmark', 'queries.json');

  if (!fs.existsSync(docPath)) {
    console.error(`No se encontró el documento: ${docPath}`);
    console.error('Pasa la ruta de un .txt:  npm run benchmark -- mi-documento.txt');
    process.exit(1);
  }

  const text = fs.readFileSync(docPath, 'utf-8');
  const queries: EvalQuery[] = JSON.parse(fs.readFileSync(queriesPath, 'utf-8'));

  console.log(`\nCRF-RAG benchmark`);
  console.log(`Documento: ${path.basename(docPath)} (${text.length.toLocaleString()} chars)`);
  console.log(`Consultas: ${queries.length}\n`);

  const retriever = new CRFRetriever(MODEL, { unit: 'chunk', target: 320 });
  console.log('Indexando (embeddings)...');
  const t0 = Date.now();
  await retriever.buildIndex(text);
  console.log(`Índice listo en ${((Date.now() - t0) / 1000).toFixed(1)}s\n`);

  const results = [];
  for (const q of queries) {
    const retrieved = await retriever.query(q.query, TOP_K);
    results.push({ retrieved, query: q });
  }

  const m = computeMetrics(results);
  const f = (x: number) => x.toFixed(3);
  console.log('Resultados CRF-RAG:');
  console.log(`  P@1=${f(m.p1)}  P@3=${f(m.p3)}  P@5=${f(m.p5)}  R@5=${f(m.r5)}`);
  console.log(`  MRR=${f(m.mrr)}  NDCG@5=${f(m.ndcg5)}`);
  console.log(`  SCORE = ${f(totalScore(m))}\n`);
}

main().catch((e) => { console.error(e); process.exit(1); });
