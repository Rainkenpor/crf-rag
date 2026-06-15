/**
 * CRF-RAG — Coherence Relevance Field
 * ===================================
 * Modela el documento como un CAMPO CONTINUO de relevancia sobre la secuencia de
 * unidades (chunks semánticos). En vez de rankear chunks aislados:
 *
 *   1. Score crudo por unidad  — cos(embed[i], embed[query]).
 *   2. Relevance Diffusion Field — difunde el score con un kernel gaussiano 1-D
 *      y lo mezcla con la señal cruda:  field = (1-λ)·raw + λ·(raw ⊛ gauss(σ)).
 *      `raw` da precisión al top-1; el campo difuso aporta coherencia (recall).
 *   3. Peak detection + Non-Maximum Suppression — picos del campo separados ≥ minSep.
 *   4. Elastic Window Extraction — ventana de ancho adaptativo alrededor de cada pico.
 */
import { chunkSemantic, splitSentences } from './semantic-chunker';
import { embedBatch, embedQuery, cosineSim } from './embedder';

export interface CRFOptions {
  /** Granularidad de la unidad base: 'chunk' (recomendado) o 'sentence'. */
  unit?: 'chunk' | 'sentence';
  /** Tamaño objetivo del chunk en caracteres (modo 'chunk'). */
  target?: number;
  /** Ancho del kernel gaussiano de difusión (en nº de unidades). */
  sigma?: number;
  /** Mezcla raw↔campo difuso. 0 = solo raw, 1 = solo campo. */
  blend?: number;
  /** Umbral relativo al pico para expandir la ventana elástica. */
  elasticThr?: number;
  /** Separación mínima entre picos (non-max suppression), en unidades. */
  minSep?: number;
  /** Semiancho máximo de la ventana elástica, en unidades. */
  maxHalf?: number;
}

const DEFAULTS: Required<Omit<CRFOptions, 'unit' | 'target'>> = {
  sigma: 1.0,
  blend: 0.55,
  elasticThr: 0.5,
  minSep: 3,
  maxHalf: 3,
};

interface Index {
  units: string[];
  embeddings: number[][];
}

/** Construye unidades a nivel de frase, fusionando micro-frases (diálogos) hasta minChars. */
function buildSentenceUnits(text: string, minChars = 60): string[] {
  const sentences = splitSentences(text);
  const units: string[] = [];
  let buf = '';
  for (const s of sentences) {
    buf = buf ? `${buf} ${s}` : s;
    if (buf.length >= minChars) {
      units.push(buf);
      buf = '';
    }
  }
  if (buf.trim().length > 0) {
    if (units.length > 0 && buf.length < minChars) units[units.length - 1] += ` ${buf}`;
    else units.push(buf);
  }
  return units;
}

/** Pesos del kernel gaussiano para offsets -R..R (R = ceil(3σ)), normalizados. */
function gaussianKernel(sigma: number): { weights: number[]; radius: number } {
  const radius = Math.max(1, Math.ceil(3 * sigma));
  const weights: number[] = [];
  let sum = 0;
  for (let off = -radius; off <= radius; off++) {
    const val = Math.exp(-(off * off) / (2 * sigma * sigma));
    weights.push(val);
    sum += val;
  }
  return { weights: weights.map((v) => v / sum), radius };
}

export class CRFRetriever {
  private index: Index | null = null;

  constructor(
    private modelId = 'jinaai/jina-embeddings-v2-base-es',
    private opts: CRFOptions = {},
  ) {}

  /** Indexa el documento: trocea en unidades y calcula sus embeddings (paso caro, una vez). */
  async buildIndex(text: string): Promise<void> {
    const unit = this.opts.unit ?? 'chunk';
    const units =
      unit === 'chunk'
        ? chunkSemantic(text, this.opts.target ?? 320, 1).map((c) => c.text)
        : buildSentenceUnits(text);
    const embeddings = await embedBatch(units, this.modelId);
    this.index = { units, embeddings };
  }

  /** Recupera los `topK` pasajes más relevantes para la consulta. */
  async query(queryText: string, topK = 5, override: CRFOptions = {}): Promise<string[]> {
    if (!this.index) throw new Error('Llama a buildIndex() antes de query().');
    const cfg = { ...DEFAULTS, ...this.opts, ...override };
    const { units, embeddings } = this.index;
    const n = units.length;

    // 1. Score crudo por unidad
    const qVec = await embedQuery(queryText, this.modelId);
    const raw = embeddings.map((e) => cosineSim(e, qVec));

    // 2. Campo de relevancia difuso + mezcla con la señal cruda
    let field: number[];
    if (cfg.blend > 0) {
      const { weights, radius } = gaussianKernel(cfg.sigma);
      const diff = new Array<number>(n).fill(0);
      for (let i = 0; i < n; i++) {
        let acc = 0, wsum = 0;
        for (let off = -radius; off <= radius; off++) {
          const j = i + off;
          if (j < 0 || j >= n) continue;
          const w = weights[off + radius];
          acc += w * raw[j];
          wsum += w;
        }
        diff[i] = acc / (wsum || 1);
      }
      const b = cfg.blend;
      field = raw.map((r, i) => (1 - b) * r + b * diff[i]);
    } else {
      field = raw.slice();
    }

    // 3. Peak detection con non-maximum suppression
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => field[b] - field[a]);
    const peaks: number[] = [];
    for (const i of order) {
      if (peaks.length >= topK) break;
      if (peaks.every((p) => Math.abs(p - i) >= cfg.minSep)) peaks.push(i);
    }

    // 4. Elastic window extraction
    return peaks.map((peak) => {
      const thr = cfg.elasticThr * field[peak];
      let left = peak, right = peak;
      while (left - 1 >= 0 && peak - (left - 1) <= cfg.maxHalf && field[left - 1] >= thr) left--;
      while (right + 1 < n && right + 1 - peak <= cfg.maxHalf && field[right + 1] >= thr) right++;
      const parts: string[] = [];
      for (let k = left; k <= right; k++) parts.push(units[k]);
      return parts.join(' ');
    });
  }
}
