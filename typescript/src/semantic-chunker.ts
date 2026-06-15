/**
 * Semantic Sentence Grouping (SSG)
 * Trocea el texto por fronteras de frase en español (respetando abreviaturas y
 * diálogos) y agrupa frases consecutivas hasta un tamaño objetivo. Cada chunk es
 * una unidad semántica completa — nunca corta a mitad de oración.
 */

const ABBREVIATIONS = new Set([
  'sr', 'sra', 'srta', 'dr', 'dra', 'prof', 'etc', 'núm', 'pág', 'vol', 'ej',
]);

const ACCENTS = /[̀-ͯ]/g;

export function splitSentences(text: string): string[] {
  const sentences: string[] = [];
  let current = '';
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    current += ch;
    if (ch === '.' || ch === '!' || ch === '?' || ch === '…') {
      const next = text[i + 1] ?? '';
      const next2 = text[i + 2] ?? '';
      const lastWord = current
        .slice(0, -1)
        .split(/\s+/)
        .pop()!
        .toLowerCase()
        .normalize('NFD')
        .replace(ACCENTS, '');
      const isAbbrev = ch === '.' && ABBREVIATIONS.has(lastWord);
      const boundary =
        !isAbbrev &&
        (next === '' ||
          ((next === ' ' || next === '\n') &&
            (/[A-ZÁÉÍÓÚÑ«"—¿¡]/.test(next2) || next2 === '')));
      if (boundary) {
        const s = current.trim();
        if (s.length > 0) sentences.push(s);
        current = '';
      }
    }
  }
  const tail = current.trim();
  if (tail.length > 0) sentences.push(tail);
  return sentences;
}

export interface Chunk {
  text: string;
  start: number;
  end: number;
  index: number;
}

/** Agrupa frases consecutivas hasta `target` caracteres, con solape de `overlapSentences`. */
export function chunkSemantic(
  text: string,
  target = 320,
  overlapSentences = 1,
): Chunk[] {
  const sentences = splitSentences(text);
  const chunks: Chunk[] = [];
  let i = 0;
  let charPos = 0;

  while (i < sentences.length) {
    const buf: string[] = [];
    let len = 0;
    let j = i;
    while (j < sentences.length && (len < target || buf.length === 0)) {
      buf.push(sentences[j]);
      len += sentences[j].length + 1;
      j++;
    }
    const chunkText = buf.join(' ');
    chunks.push({
      text: chunkText,
      start: charPos,
      end: charPos + chunkText.length,
      index: chunks.length,
    });
    charPos += chunkText.length;
    i += Math.max(1, buf.length - overlapSentences);
  }
  return chunks;
}
