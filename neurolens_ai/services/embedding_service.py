"""
FILE:      services/embedding_service.py
PURPOSE:   Convert text into real numeric vectors using
           sentence-transformers/all-MiniLM-L6-v2 (spec section 18).
INPUT:     A list of strings.
PROCESSING: Loads the sentence-transformers model once and reuses it. If
           that (torch-based) dependency is not installed in the current
           environment, falls back to a deterministic hashing + TF-IDF
           lexical vectorizer -- a real mathematical transform of the text,
           never a random vector -- and labels the result accordingly so
           nothing pretends to be richer semantics than what was computed.
OUTPUT:    An EmbeddingBatchResult(vectors, model_name, dimension, backend).
WHO CALLS IT: langchain/rag.py, graph/input_agent.py, pages/embedding_explorer.py.
WHAT IT CALLS: nothing else in this project (leaf service).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import config
import sys
from pathlib import Path
_hub = str(Path(__file__).resolve().parents[2] / "hub")
if _hub not in sys.path:
    sys.path.insert(0, _hub)
import model_client

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:
    _SENTENCE_TRANSFORMERS_AVAILABLE = False

FALLBACK_DIMENSION = 256


@dataclass
class EmbeddingBatchResult:
    vectors: np.ndarray
    model_name: str
    dimension: int
    backend: str  # "sentence_transformers" | "lexical_fallback"


def _hash_token(token: str, dimension: int) -> int:
    return int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16) % dimension


def _lexical_fallback_embed(texts: list[str], dimension: int = FALLBACK_DIMENSION) -> np.ndarray:
    """Deterministic hashing + TF-IDF bag-of-words embedding, L2-normalized."""
    tokenized = [t.lower().split() for t in texts]
    n_docs = len(tokenized)
    doc_freq = np.zeros(dimension)
    for tokens in tokenized:
        for idx in {_hash_token(tok, dimension) for tok in tokens}:
            doc_freq[idx] += 1
    idf = np.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0

    vectors = np.zeros((n_docs, dimension))
    for row, tokens in enumerate(tokenized):
        if not tokens:
            continue
        tf = np.zeros(dimension)
        for tok in tokens:
            tf[_hash_token(tok, dimension)] += 1.0
        tf /= len(tokens)
        vectors[row] = tf * idf

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    if model_name in (model_client.MODEL, "all-MiniLM-L6-v2"):
        return model_client.MiniLM(model_name)
    return SentenceTransformer(model_name)


class EmbeddingService:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.backend = "sentence_transformers" if _SENTENCE_TRANSFORMERS_AVAILABLE else "lexical_fallback"

    def embed(self, texts: list[str]) -> EmbeddingBatchResult:
        if len(texts) == 0:
            raise ValueError("texts must not be empty")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("all texts must be non-empty strings")

        if self.backend == "sentence_transformers":
            model = _load_model(self.model_name)
            vectors = np.asarray(model.encode(texts, normalize_embeddings=True), dtype=np.float64)
            return EmbeddingBatchResult(vectors=vectors, model_name=self.model_name, dimension=vectors.shape[1], backend="sentence_transformers")

        vectors = _lexical_fallback_embed(texts)
        return EmbeddingBatchResult(vectors=vectors, model_name=f"lexical-fallback-{FALLBACK_DIMENSION}d", dimension=FALLBACK_DIMENSION, backend="lexical_fallback")

    def encode_trace(self, text: str) -> dict:
        """Return the visible tokenization and vector steps for one query."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        if self.backend == "sentence_transformers":
            model = _load_model(self.model_name)
            encoded = model.tokenizer(text, truncation=True, return_tensors="pt")
            token_ids = encoded["input_ids"][0].tolist()
            tokens = model.tokenizer.convert_ids_to_tokens(token_ids)
        else:
            tokens = text.lower().split()
            token_ids = [_hash_token(token, FALLBACK_DIMENSION) for token in tokens]

        vector = self.embed([text]).vectors[0]
        return {
            "text": text,
            "tokens": tokens,
            "token_ids": token_ids,
            "vector": vector,
            "dimension": int(vector.shape[0]),
            "model_name": self.model_name if self.backend == "sentence_transformers" else f"lexical-fallback-{FALLBACK_DIMENSION}d",
            "backend": self.backend,
        }
