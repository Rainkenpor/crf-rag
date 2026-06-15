"""Semantic Sentence Grouping (SSG).

Trocea el texto por fronteras de frase en español (respetando abreviaturas y
diálogos) y agrupa frases consecutivas hasta un tamaño objetivo. Cada chunk es
una unidad semántica completa: nunca corta a mitad de oración.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

_ABBREVIATIONS = {
    "sr", "sra", "srta", "dr", "dra", "prof", "etc", "núm", "pág", "vol", "ej",
}


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c))


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    current = ""
    n = len(text)
    for i, ch in enumerate(text):
        current += ch
        if ch in ".!?…":
            nxt = text[i + 1] if i + 1 < n else ""
            nxt2 = text[i + 2] if i + 2 < n else ""
            last_word = _fold(current[:-1].split()[-1]) if current[:-1].split() else ""
            is_abbrev = ch == "." and last_word in _ABBREVIATIONS
            boundary = (not is_abbrev) and (
                nxt == ""
                or (nxt in (" ", "\n") and (nxt2 == "" or nxt2 in "ABCDEFGHIJKLMNOPQRSTUVWXYZÁÉÍÓÚÑ«\"—¿¡"))
            )
            if boundary:
                s = current.strip()
                if s:
                    sentences.append(s)
                current = ""
    tail = current.strip()
    if tail:
        sentences.append(tail)
    return sentences


@dataclass
class Chunk:
    text: str
    start: int
    end: int
    index: int


def chunk_semantic(text: str, target: int = 320, overlap_sentences: int = 1) -> list[Chunk]:
    """Agrupa frases consecutivas hasta `target` caracteres, con solape."""
    sentences = split_sentences(text)
    chunks: list[Chunk] = []
    i = 0
    char_pos = 0
    while i < len(sentences):
        buf: list[str] = []
        length = 0
        j = i
        while j < len(sentences) and (length < target or not buf):
            buf.append(sentences[j])
            length += len(sentences[j]) + 1
            j += 1
        chunk_text = " ".join(buf)
        chunks.append(Chunk(chunk_text, char_pos, char_pos + len(chunk_text), len(chunks)))
        char_pos += len(chunk_text)
        i += max(1, len(buf) - overlap_sentences)
    return chunks


def build_sentence_units(text: str, min_chars: int = 60) -> list[str]:
    """Unidades a nivel de frase, fusionando micro-frases (diálogos) hasta min_chars."""
    sentences = split_sentences(text)
    units: list[str] = []
    buf = ""
    for s in sentences:
        buf = f"{buf} {s}" if buf else s
        if len(buf) >= min_chars:
            units.append(buf)
            buf = ""
    if buf.strip():
        if units and len(buf) < min_chars:
            units[-1] += f" {buf}"
        else:
            units.append(buf)
    return units
