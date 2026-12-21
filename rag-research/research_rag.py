"""MS MARCO based Normal RAG + Research RAG retrieval core.

Normal RAG:
    Query -> Vector -> Top-K

Research RAG:
    Query -> BM25 + Vector
          -> RRF
          -> Cross-Encoder
          -> Relevance Gate
          -> final context
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import sys
_hub = str(Path(__file__).resolve().parents[1] / "hub")
if _hub not in sys.path:
    sys.path.insert(0, _hub)
import model_client


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CORPUS_PATH = BASE_DIR / os.getenv(
    "MSMARCO_CORPUS_FILE",
    "msmarco_100k.jsonl"
)

FAISS_PATH = BASE_DIR / os.getenv(
    "MSMARCO_FAISS_FILE",
    "msmarco_minilm_100k.index"
)


# ============================================================
# Models
# ============================================================

EMBED_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

CROSS_ENCODER_NAME = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# ============================================================
# Retrieval configuration
# ============================================================

NORMAL_TOP_K = 10

VECTOR_TOP_K = 100
BM25_TOP_K = 100

RRF_K = 60
RRF_CANDIDATES = 50

CROSS_ENCODER_TOP_K = 10

FINAL_CONTEXT_K = 4
RELEVANCE_GATE = 3.0

# Starting gate threshold for the demo.
# This is a code-level threshold, not a benchmark-calibrated
# probability threshold.
RELEVANCE_THRESHOLD = RELEVANCE_GATE


# ============================================================
# Tokenization
# ============================================================

STOPWORDS = {
    "a", "an", "and", "are", "as", "at",
    "be", "been", "but", "by", "can", "did",
    "do", "does", "for", "from", "had",
    "has", "have", "he", "her", "his",
    "how", "i", "if", "in", "into", "is",
    "it", "its", "of", "on", "or", "that",
    "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "was",
    "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with",
    "would", "you", "your",
}

_TOKEN_RE = re.compile(
    r"[a-z0-9]+"
)


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN_RE.findall(
            text.lower()
        )
        if token not in STOPWORDS
        and len(token) > 1
    ]


# ============================================================
# Errors
# ============================================================

class RagError(RuntimeError):
    """Readable retrieval failure."""


# ============================================================
# Store
# ============================================================

@dataclass
class Store:
    corpus: list[dict[str, Any]]
    pid_to_doc: dict[int, dict[str, Any]]
    faiss_index: faiss.Index
    bm25: BM25Okapi
    embedder: model_client.MiniLM


_STORE: Store | None = None
_CROSS_ENCODER: CrossEncoder | None = None


# ============================================================
# Load corpus
# ============================================================

def _load_corpus() -> list[dict[str, Any]]:
    if not CORPUS_PATH.exists():
        raise RagError(
            f"Corpus file not found:\n{CORPUS_PATH}"
        )

    corpus: list[dict[str, Any]] = []

    with CORPUS_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1
        ):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RagError(
                    f"Invalid JSON at line {line_number} "
                    f"in {CORPUS_PATH}"
                ) from exc

            if "pid" not in row or "text" not in row:
                raise RagError(
                    "Every corpus row must contain "
                    "'pid' and 'text'."
                )

            corpus.append(
                {
                    "pid": int(row["pid"]),
                    "text": str(row["text"]),
                }
            )

    if not corpus:
        raise RagError(
            "The MS MARCO corpus is empty."
        )

    return corpus


# ============================================================
# Build BM25 once
# ============================================================

def _build_bm25(
    corpus: list[dict[str, Any]]
) -> BM25Okapi:

    tokenized_corpus = [
        tokenize(doc["text"])
        for doc in corpus
    ]

    return BM25Okapi(
        tokenized_corpus
    )


# ============================================================
# Load everything once
# ============================================================

def get_store() -> Store:
    global _STORE

    if _STORE is not None:
        return _STORE

    if not FAISS_PATH.exists():
        raise RagError(
            f"FAISS index not found:\n{FAISS_PATH}"
        )

    corpus = _load_corpus()

    pid_to_doc = {
        int(doc["pid"]): doc
        for doc in corpus
    }

    faiss_index = faiss.read_index(
        str(FAISS_PATH)
    )

    if faiss_index.ntotal != len(corpus):
        raise RagError(
            "FAISS and corpus size do not match.\n"
            f"FAISS vectors: {faiss_index.ntotal}\n"
            f"Corpus passages: {len(corpus)}"
        )

    # Our FAISS was built using MiniLM's
    # normalized 384-dimensional embeddings.
    if faiss_index.d != 384:
        raise RagError(
            f"Expected a 384-dimensional FAISS index, "
            f"but got {faiss_index.d}."
        )

    embedder = model_client.MiniLM(
        EMBED_MODEL_NAME,
        device="cpu",
    )

    bm25 = _build_bm25(
        corpus
    )

    _STORE = Store(
        corpus=corpus,
        pid_to_doc=pid_to_doc,
        faiss_index=faiss_index,
        bm25=bm25,
        embedder=embedder,
    )

    return _STORE


# ============================================================
# Cross Encoder
# ============================================================

def get_cross_encoder() -> CrossEncoder:
    global _CROSS_ENCODER

    if _CROSS_ENCODER is None:
        _CROSS_ENCODER = CrossEncoder(
            CROSS_ENCODER_NAME,
            device="cpu",
        )

    return _CROSS_ENCODER


# ============================================================
# Vector Search
# ============================================================

def vector_search(
    query: str,
    k: int = VECTOR_TOP_K
) -> list[dict[str, Any]]:

    store = get_store()

    k = min(
        max(1, k),
        store.faiss_index.ntotal
    )

    started = time.perf_counter()

    # IMPORTANT:
    # No explicit L2 normalization here.
    # The same all-MiniLM-L6-v2 model used to
    # build the FAISS index is used for the query.
    query_embedding = store.embedder.encode(
        [query],
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(
        np.float32
    )

    scores, ids = store.faiss_index.search(
        query_embedding,
        k
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    results: list[dict[str, Any]] = []

    for rank, (
        score,
        pid
    ) in enumerate(
        zip(
            scores[0],
            ids[0]
        ),
        start=1
    ):

        pid = int(pid)

        if pid == -1:
            continue

        doc = store.pid_to_doc.get(pid)

        if doc is None:
            continue

        results.append(
            {
                "pid": pid,
                "text": doc["text"],
                "rank": rank,
                "score": float(score),
                "source": "vector",
            }
        )

    return results


# ============================================================
# BM25 Search
# ============================================================

def bm25_search(
    query: str,
    k: int = BM25_TOP_K
) -> list[dict[str, Any]]:

    store = get_store()

    q_tokens = tokenize(query)

    if not q_tokens:
        return []

    started = time.perf_counter()

    scores = store.bm25.get_scores(
        q_tokens
    )

    k = min(
        max(1, k),
        len(scores)
    )

    # Efficient top-k selection
    candidate_indices = np.argpartition(
        scores,
        -k
    )[-k:]

    candidate_indices = candidate_indices[
        np.argsort(
            scores[candidate_indices]
        )[::-1]
    ]

    results: list[dict[str, Any]] = []

    for idx in candidate_indices:

        score = float(
            scores[idx]
        )

        if score <= 0:
            continue

        pid = int(
            store.corpus[
                int(idx)
            ]["pid"]
        )

        results.append(
            {
                "pid": pid,
                "text": store.corpus[
                    int(idx)
                ]["text"],
                "rank": len(results) + 1,
                "score": score,
                "source": "bm25",
            }
        )

    return results


# ============================================================
# RRF
# ============================================================

def rrf_fuse(
    vector_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    rrf_k: int = RRF_K,
) -> list[dict[str, Any]]:

    fused: dict[int, dict[str, Any]] = {}

    # Vector contribution
    for rank, hit in enumerate(
        vector_hits,
        start=1
    ):

        pid = hit["pid"]

        if pid not in fused:
            fused[pid] = {
                "pid": pid,
                "text": hit["text"],
                "rrf_score": 0.0,
            }

        fused[pid]["rrf_score"] += (
            1.0 / (rrf_k + rank)
        )

    # BM25 contribution
    for rank, hit in enumerate(
        bm25_hits,
        start=1
    ):

        pid = hit["pid"]

        if pid not in fused:
            fused[pid] = {
                "pid": pid,
                "text": hit["text"],
                "rrf_score": 0.0,
            }

        fused[pid]["rrf_score"] += (
            1.0 / (rrf_k + rank)
        )

    ordered = sorted(
        fused.values(),
        key=lambda x: x["rrf_score"],
        reverse=True,
    )

    for rank, record in enumerate(
        ordered,
        start=1
    ):
        record["rank"] = rank

    return ordered


# ============================================================
# Cross Encoder
# ============================================================

def cross_encoder_rerank(
    query: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    if not candidates:
        return []

    model = get_cross_encoder()

    pairs = [
        (
            query,
            candidate["text"]
        )
        for candidate in candidates
    ]

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    reranked: list[dict[str, Any]] = []

    for candidate, score in zip(
        candidates,
        scores
    ):

        reranked.append(
            {
                **candidate,
                "cross_score": float(score),
            }
        )

    reranked.sort(
        key=lambda x: x["cross_score"],
        reverse=True,
    )

    for rank, record in enumerate(
        reranked,
        start=1
    ):
        record["cross_rank"] = rank

    return reranked


# ============================================================
# Normal RAG
# ============================================================

def run_normal(
    query: str
) -> dict[str, Any]:

    started = time.perf_counter()

    vector_hits = vector_search(
        query,
        k=NORMAL_TOP_K
    )

    retrieval_ms = (
        time.perf_counter() - started
    ) * 1000

    return {
        "strategy": "vector",
        "final": vector_hits,
        "chunks_retrieved": len(
            vector_hits
        ),
        "retrieval_ms": round(
            retrieval_ms,
            1
        ),
    }


# ============================================================
# Research RAG
# ============================================================

def run_research(
    query: str
) -> dict[str, Any]:

    started = time.perf_counter()

    # ----------------------------------------
    # Stage 1A: Vector
    # ----------------------------------------

    vector_hits = vector_search(
        query,
        k=VECTOR_TOP_K
    )

    # ----------------------------------------
    # Stage 1B: BM25
    # ----------------------------------------

    bm25_hits = bm25_search(
        query,
        k=BM25_TOP_K
    )

    # ----------------------------------------
    # Stage 2: RRF
    # ----------------------------------------

    rrf_candidates = rrf_fuse(
        vector_hits,
        bm25_hits,
        rrf_k=RRF_K
    )

    rrf_candidates = rrf_candidates[
        :RRF_CANDIDATES
    ]

    # ----------------------------------------
    # Stage 3: Cross Encoder
    # ----------------------------------------

    reranked = cross_encoder_rerank(
        query,
        rrf_candidates
    )

    top_score = (
        float(
            reranked[0]["cross_score"]
        )
        if reranked
        else None
    )

    # ----------------------------------------
    # Stage 4: Relevance Gate
    # ----------------------------------------

    relevant = (
        top_score is not None
        and top_score >= RELEVANCE_THRESHOLD
    )

    final = (
        reranked[
            :CROSS_ENCODER_TOP_K
        ]
        if relevant
        else []
    )

    # Only these go to the LLM.
    final = final[
        :FINAL_CONTEXT_K
    ]

    retrieval_ms = (
        time.perf_counter() - started
    ) * 1000

    return {
        "strategy": "research",
        "vector_count": len(
            vector_hits
        ),
        "bm25_count": len(
            bm25_hits
        ),
        "rrf_count": len(
            rrf_candidates
        ),
        "cross_encoder_count": len(
            reranked
        ),
        "cross_encoder_top_score": top_score,
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "relevant": relevant,

        # These are the only chunks allowed
        # to reach the LLM.
        "final": final,

        "chunks_retrieved": len(
            final
        ),

        # Useful only when gate rejects.
        "top_candidates": reranked[
            :4
        ],

        "retrieval_ms": round(
            retrieval_ms,
            1
        ),
    }


# ============================================================
# Context
# ============================================================

def build_context(
    records: list[dict[str, Any]],
    query: str
) -> str:

    if not records:
        return (
            "Context:\n"
            "(no relevant context was retrieved)\n\n"
            f"Question: {query}"
        )

    blocks = []

    for rank, record in enumerate(
        records,
        start=1
    ):
        blocks.append(
            f"[Chunk {rank}]\n"
            f"{record['text']}"
        )

    return (
        "Context:\n\n"
        + "\n\n---\n\n".join(blocks)
        + "\n\n"
        f"Question: {query}"
    )


# ============================================================
# Health
# ============================================================

def health() -> dict[str, Any]:
    return {
        "corpus_file": str(
            CORPUS_PATH
        ),
        "corpus_exists": (
            CORPUS_PATH.exists()
        ),
        "faiss_file": str(
            FAISS_PATH
        ),
        "faiss_exists": (
            FAISS_PATH.exists()
        ),
        "embedding_model": EMBED_MODEL_NAME,
        "cross_encoder": CROSS_ENCODER_NAME,
        "relevance_threshold": RELEVANCE_THRESHOLD,
    }