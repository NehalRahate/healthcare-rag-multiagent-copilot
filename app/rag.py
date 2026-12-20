"""Hybrid retrieval core: chunking + TF-IDF cosine + BM25-style keyword score.

Runs with no API key and no model download, so the demo and the test suite
work anywhere. The retriever sits behind a small interface
(``add_document`` / ``search``) so a dense-embedding store such as Qdrant
can replace it without touching the agents or the API layer
(see ``app/adapters.py``).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "what", "how", "when",
    "where", "who", "why", "do", "does", "did", "of", "to", "in", "on",
    "for", "and", "or", "it", "this", "that", "i", "you", "we", "they",
    "should", "can", "my", "me", "with", "after", "before", "if",
    "which", "whom", "whose", "there", "their", "them", "then", "than",
    "into", "about", "over", "under", "per", "via", "will", "would",
}


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


def chunk_text(text: str, chunk_size: int = 110, overlap: int = 25) -> list[str]:
    """Split on word boundaries; overlap keeps answers that straddle a cut."""
    words = text.split()
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("need chunk_size > overlap >= 0")
    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + chunk_size]).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(words):
            break
    return chunks


@dataclass
class Chunk:
    source: str
    index: int
    text: str
    modality: str = "text"
    tf: Counter = field(default_factory=Counter)

    @property
    def citation(self) -> str:
        return f"{self.source}#chunk-{self.index}"

    @property
    def length(self) -> int:
        return sum(self.tf.values())


@dataclass
class Hit:
    chunk: Chunk
    score: float          # hybrid score used for ranking / abstention
    tfidf_score: float
    bm25_score: float
    matched_terms: int = 0
    query_terms: int = 0

    @property
    def coverage(self) -> float:
        """Fraction of distinct query terms present in this chunk.

        Guards abstention against a single shared word producing a
        deceptively high BM25 score on an unrelated question.
        """
        return self.matched_terms / self.query_terms if self.query_terms else 0.0

    def as_dict(self) -> dict:
        return {
            "source": self.chunk.citation,
            "document": self.chunk.source,
            "modality": self.chunk.modality,
            "score": round(self.score, 4),
            "tfidf_score": round(self.tfidf_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "matched_terms": self.matched_terms,
            "query_coverage": round(self.coverage, 4),
            "text": self.chunk.text,
        }


class HybridRetriever:
    """TF-IDF cosine blended with BM25 keyword scoring (hybrid search).

    Dense/semantic retrieval catches paraphrases; BM25 catches exact terms
    that matter in healthcare text (drug names, ICD-10 codes, dosages).
    The blend is deliberately inspectable: every hit carries both scores.
    """

    def __init__(self, tfidf_weight: float = 0.6) -> None:
        self.chunks: list[Chunk] = []
        self._df: Counter = Counter()
        self.tfidf_weight = tfidf_weight

    # -- indexing ---------------------------------------------------------
    def add_document(self, source: str, text: str, modality: str = "text") -> int:
        new = [
            Chunk(source, i, piece, modality, Counter(tokenize(piece)))
            for i, piece in enumerate(chunk_text(text))
        ]
        for chunk in new:
            self._df.update(chunk.tf.keys())
        self.chunks.extend(new)
        return len(new)

    @property
    def document_count(self) -> int:
        return len({c.source for c in self.chunks})

    # -- scoring ----------------------------------------------------------
    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        return math.log((1 + n) / (1 + self._df.get(term, 0))) + 1.0

    def _tfidf_vector(self, tf: Counter) -> dict[str, float]:
        return {t: (1 + math.log(c)) * self._idf(t) for t, c in tf.items()}

    def _bm25(self, query_terms: list[str], chunk: Chunk,
              k1: float = 1.5, b: float = 0.75) -> float:
        if not self.chunks:
            return 0.0
        avg_len = sum(c.length for c in self.chunks) / len(self.chunks) or 1.0
        score = 0.0
        for term in set(query_terms):
            freq = chunk.tf.get(term, 0)
            if not freq:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1 - b + b * chunk.length / avg_len)
            score += idf * (freq * (k1 + 1)) / denom
        return score

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        q_vec = self._tfidf_vector(Counter(terms))
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        hits: list[Hit] = []
        for chunk in self.chunks:
            vec = self._tfidf_vector(chunk.tf)
            dot = sum(q_vec[t] * vec.get(t, 0.0) for t in q_vec)
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            tfidf = dot / (q_norm * norm)
            bm25 = self._bm25(terms, chunk)
            bm25_norm = bm25 / (bm25 + 4.0)  # saturating normalisation
            hybrid = self.tfidf_weight * tfidf + (1 - self.tfidf_weight) * bm25_norm
            distinct_terms = set(terms)
            matched = sum(1 for term in distinct_terms if term in chunk.tf)
            hits.append(Hit(chunk, hybrid, tfidf, bm25,
                            matched_terms=matched,
                            query_terms=len(distinct_terms)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
