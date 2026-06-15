/**
 * Embedder basado en @xenova/transformers (Transformers.js).
 * Carga perezosa del modelo + caché de embeddings por texto.
 */
import { pipeline, env, type FeatureExtractionPipeline } from '@xenova/transformers';

env.allowLocalModels = false;
env.useFSCache = true;

const modelCache = new Map<string, Promise<FeatureExtractionPipeline>>();
const embeddingCache = new Map<string, number[]>();

function loadModel(modelId: string): Promise<FeatureExtractionPipeline> {
  if (!modelCache.has(modelId)) {
    modelCache.set(modelId, pipeline('feature-extraction', modelId) as Promise<FeatureExtractionPipeline>);
  }
  return modelCache.get(modelId)!;
}

export function cosineSim(a: number[], b: number[]): number {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-10);
}

function normalize(vec: number[]): number[] {
  let norm = 0;
  for (const v of vec) norm += v * v;
  norm = Math.sqrt(norm) + 1e-10;
  return vec.map((v) => v / norm);
}

/** Embebe un lote de textos (con caché). Los modelos E5 reciben el prefijo "passage: ". */
export async function embedBatch(
  texts: string[],
  modelId: string,
  batchSize = 8,
): Promise<number[][]> {
  const extractor = await loadModel(modelId);
  const results: number[][] = new Array(texts.length);
  const toCompute: { i: number; text: string }[] = [];

  for (let i = 0; i < texts.length; i++) {
    const key = `${modelId}|${texts[i]}`;
    const cached = embeddingCache.get(key);
    if (cached) results[i] = cached;
    else toCompute.push({ i, text: texts[i] });
  }

  const isE5 = modelId.includes('e5');
  for (let b = 0; b < toCompute.length; b += batchSize) {
    const batch = toCompute.slice(b, b + batchSize);
    const prefixed = batch.map((x) => (isE5 ? `passage: ${x.text}` : x.text));
    const output: any = await extractor(prefixed, { pooling: 'mean', normalize: true });
    const dim = output.dims[1];
    for (let j = 0; j < batch.length; j++) {
      const vec = normalize(Array.from(output.data.slice(j * dim, (j + 1) * dim)) as number[]);
      embeddingCache.set(`${modelId}|${batch[j].text}`, vec);
      results[batch[j].i] = vec;
    }
  }
  return results;
}

export async function embedQuery(text: string, modelId: string): Promise<number[]> {
  const extractor = await loadModel(modelId);
  const isE5 = modelId.includes('e5');
  const prefixed = isE5 ? `query: ${text}` : text;
  const output: any = await extractor([prefixed], { pooling: 'mean', normalize: true });
  return normalize(Array.from(output.data.slice(0, output.dims[1])) as number[]);
}
