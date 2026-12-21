"""
FILE:      langchain/rag.py
PURPOSE:   The entire LangChain RAG pipeline in one file, per spec section 6:
           LLM init -> embedding init -> document loading -> text splitting
           -> FAISS vector store -> retriever -> prompt -> RAG chain.
INPUT:     A user question (str) via `answer_question()`.
PROCESSING: Embeds the question, retrieves the top-K most similar chunks
           from data/documents/*.txt (via FAISS when the real LangChain +
           FAISS + sentence-transformers stack is installed), builds a
           prompt with the retrieved context, and asks the LLM (Demo or
           real) to answer.
OUTPUT:    A dict: {"answer", "retrieved_documents": [{"text","score"}],
           "provider", "is_live"}.
WHO CALLS IT: graph/rag_agent.py, pages/rag_explorer.py.
WHAT IT CALLS: mathematics/cosine.py (fallback retrieval scoring),
              services/embedding_service.py (shared embedding logic).

IMPORTANT NAMING NOTE (documented in README "Known limitations"):
This project's own package is named `langchain/` (per the required project
structure), which sits directly under the project root next to app.py.
Because Python puts the running script's directory first on `sys.path`,
a plain `import langchain` from anywhere in this codebase would resolve to
OUR local package instead of the third-party `langchain` PyPI package --
silently breaking the real integration. `_safe_import_thirdparty()` below
works around this deterministically by temporarily removing the project
root from `sys.path` for the duration of the third-party import.
"""
from __future__ import annotations

import glob
import hashlib
import os
import random
import sys
import importlib
from dataclasses import dataclass, field

import numpy as np

import config
from mathematics.cosine import cosine_similarity


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _safe_import_thirdparty(module_name: str):
    """Import a third-party module while the project root is temporarily
    removed from sys.path, so `neurolens_ai/langchain/` (this very package)
    cannot shadow the real PyPI package of the same name. Returns None
    (never raises) if the module truly isn't installed, so callers can fall
    back gracefully."""
    root = _project_root()
    original_path = sys.path.copy()
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != root]
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None
    finally:
        sys.path = original_path


# Attempt the real stack once at import time. Every one of these may be
# None in an environment where the heavy ML dependencies aren't installed
# (e.g. an offline sandbox) -- the pipeline below checks for that and uses
# a documented, deterministic fallback instead of crashing or faking output.
_st_module = _safe_import_thirdparty("sentence_transformers")
_faiss_module = _safe_import_thirdparty("faiss")
_lc_openai = _safe_import_thirdparty("langchain_openai")
_lc_anthropic = _safe_import_thirdparty("langchain_anthropic")

REAL_STACK_AVAILABLE = _st_module is not None and _faiss_module is not None


@dataclass
class RetrievedChunk:
    text: str
    source_file: str
    score: float


@dataclass
class RAGResult:
    answer: str
    retrieved_documents: list[RetrievedChunk] = field(default_factory=list)
    provider: str = "demo"
    is_live: bool = False


# ---------------------------------------------------------------------------
# 1. Document loading + text splitting
# ---------------------------------------------------------------------------

def load_documents(documents_dir: str | None = None) -> list[dict]:
    """Load every .txt file in data/documents/ as one document."""
    directory = documents_dir or config.RAG_DOCUMENTS_DIR
    docs = []
    for path in sorted(glob.glob(os.path.join(directory, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            docs.append({"source_file": os.path.basename(path), "text": f.read()})
    return docs


def split_text(text: str, chunk_size: int = None, chunk_overlap: int = None) -> list[str]:
    """A simple, dependency-free recursive-ish character splitter: splits on
    paragraph boundaries first, then hard-wraps anything still too long.
    Mirrors what LangChain's RecursiveCharacterTextSplitter does for plain
    text, without requiring the package to be installed for this step."""
    chunk_size = chunk_size or config.RAG_CHUNK_SIZE
    chunk_overlap = chunk_overlap or config.RAG_CHUNK_OVERLAP

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buffer = ""
    for para in paragraphs:
        if len(buffer) + len(para) + 1 <= chunk_size:
            buffer = f"{buffer}\n{para}".strip()
        else:
            if buffer:
                chunks.append(buffer)
            # hard-wrap an overly long paragraph on its own
            while len(para) > chunk_size:
                chunks.append(para[:chunk_size])
                para = para[max(0, chunk_size - chunk_overlap):]
            buffer = para
    if buffer:
        chunks.append(buffer)
    return chunks


def build_chunk_corpus(documents_dir: str | None = None) -> list[dict]:
    """Load + split every document into {"text", "source_file"} chunks."""
    corpus = []
    for doc in load_documents(documents_dir):
        for chunk in split_text(doc["text"]):
            corpus.append({"text": chunk, "source_file": doc["source_file"]})
    return corpus


# ---------------------------------------------------------------------------
# 2. Embeddings (delegates to services/embedding_service.py to avoid a
#    second, divergent embedding implementation)
# ---------------------------------------------------------------------------

def _embed_texts(texts: list[str]) -> np.ndarray:
    from services.embedding_service import EmbeddingService  # local import avoids a circular import at module load time
    engine = EmbeddingService()
    return engine.embed(texts).vectors


# ---------------------------------------------------------------------------
# 3. Vector store + retriever (FAISS when available, NumPy cosine fallback
#    otherwise -- both are REAL nearest-neighbor search, never random)
# ---------------------------------------------------------------------------

class _VectorStore:
    """Minimal FAISS-or-fallback vector store built once and reused."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.vectors = _embed_texts(texts) if texts else np.zeros((0, 1))
        self._faiss_index = None
        if REAL_STACK_AVAILABLE and _faiss_module is not None and self.vectors.shape[0] > 0:
            dim = self.vectors.shape[1]
            index = _faiss_module.IndexFlatIP(dim)  # inner product == cosine similarity on L2-normalized vectors
            normed = self.vectors / np.maximum(np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-9)
            index.add(normed.astype("float32"))
            self._faiss_index = index

    def search(self, query_vector: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        if len(self.chunks) == 0:
            return []
        if self._faiss_index is not None:
            q = query_vector / max(float(np.linalg.norm(query_vector)), 1e-9)
            scores, indices = self._faiss_index.search(q.reshape(1, -1).astype("float32"), min(top_k, len(self.chunks)))
            return [
                RetrievedChunk(text=self.chunks[i]["text"], source_file=self.chunks[i]["source_file"], score=float(scores[0][rank]))
                for rank, i in enumerate(indices[0]) if i >= 0
            ]
        # Fallback: plain cosine similarity against every chunk vector (numpy only).
        sims = [cosine_similarity(query_vector, self.vectors[i]) for i in range(len(self.chunks))]
        ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
        return [RetrievedChunk(text=self.chunks[i]["text"], source_file=self.chunks[i]["source_file"], score=sims[i]) for i in ranked]


_vector_store_cache: _VectorStore | None = None


def _get_vector_store() -> _VectorStore:
    global _vector_store_cache
    if _vector_store_cache is None:
        _vector_store_cache = _VectorStore(build_chunk_corpus())
    return _vector_store_cache


# ---------------------------------------------------------------------------
# 4. Prompt + LLM (Demo always available; real provider only if configured)
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """You are the NeuroLens AI assistant. Answer the question using ONLY the context below.
If the context does not contain the answer, say so plainly rather than guessing.

Context:
{context}

Question: {question}

Answer:"""


def _demo_llm_answer(question: str, context_chunks: list[RetrievedChunk]) -> str:
    """Deterministic, seeded 'LLM': never calls a network API, never claims
    to be real. Picks a canned-but-context-aware answer shape so the RAG
    Explorer page still shows a coherent, reproducible response in Demo Mode."""
    seed = int(hashlib.sha256(question.encode("utf-8")).hexdigest(), 16) % (2**32)
    rng = random.Random(seed)
    if not context_chunks:
        return "I could not find relevant information in the knowledge base to answer this question."
    best = context_chunks[0]
    opener = rng.choice([
        "Based on the retrieved context,",
        "According to the knowledge base,",
        "The most relevant document explains that",
    ])
    snippet = best.text.strip().split("\n")[0][:280]
    return f"{opener} {snippet}"


def _real_llm_answer(question: str, context: str) -> tuple[str, bool]:
    """Attempts a real LLM call via LangChain's OpenAI/Anthropic
    integration. Returns (answer, is_live). Raises RuntimeError if no
    provider is configured -- callers must catch this and fall back to
    Demo, never silently mislabel a demo answer as live."""
    if config.LLM_PROVIDER != "real" or not config.LLM_API_KEY:
        raise RuntimeError("Real LLM provider not configured (set LLM_PROVIDER=real and LLM_API_KEY).")

    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    if _lc_openai is not None:
        llm = _lc_openai.ChatOpenAI(api_key=config.LLM_API_KEY, model=config.LLM_MODEL_NAME)
        response = llm.invoke(prompt)
        return response.content, True
    if _lc_anthropic is not None:
        llm = _lc_anthropic.ChatAnthropic(api_key=config.LLM_API_KEY, model=config.LLM_MODEL_NAME)
        response = llm.invoke(prompt)
        return response.content, True
    raise RuntimeError("LLM_PROVIDER=real but no supported LangChain LLM integration is installed.")


def answer_question(question: str, top_k: int | None = None) -> RAGResult:
    """The full RAG chain: embed -> retrieve -> prompt -> LLM -> answer."""
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    top_k = top_k or config.RAG_TOP_K
    store = _get_vector_store()
    query_vector = _embed_texts([question])[0]
    retrieved = store.search(query_vector, top_k)
    context = "\n\n".join(c.text for c in retrieved) if retrieved else "(no relevant documents found)"

    try:
        answer, is_live = _real_llm_answer(question, context)
        provider = "real"
    except RuntimeError:
        answer = _demo_llm_answer(question, retrieved)
        is_live = False
        provider = "demo"

    return RAGResult(answer=answer, retrieved_documents=retrieved, provider=provider, is_live=is_live)
