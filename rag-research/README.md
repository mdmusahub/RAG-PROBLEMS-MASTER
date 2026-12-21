# RAG Research Lab

A small, transparent laboratory for comparing a plain baseline against configurable
retrieval strategies. It is a research/demo tool, not a production RAG platform.

The page is **two fully independent columns**. Each has its own document upload, its
own question box and its own Generate button - nothing is shared between them. To run
a fair comparison, upload the same document and ask the same question on both sides;
the system prompt, LLM and generation settings are fixed internally so only the
retrieval strategy differs.

## Run it

Two terminals, from this folder:

```bash
uvicorn main:app --port 8000     # backend: indexes, retrieval, Groq calls
streamlit run app.py             # UI on http://localhost:8501
```

First run downloads the embedding model (~90 MB) and, the first time you use
reranking, the cross-encoder (~90 MB). Both are cached afterwards.

Install with `pip install -r requirements.txt`. Put your key in `.env` as
`GROQ_API_KEY`; it is never returned by the API or displayed in the UI.

## Files

| File | Role |
|---|---|
| `app.py` | Streamlit UI, two independent columns |
| `main.py` | FastAPI backend: `/upload`, `/normal/run`, `/research/run` |
| `research_rag.py` | extraction, chunking, embeddings, FAISS, BM25, RRF, cross-encoder |
| `grok.py` | Groq LLM wrapper |
| `sample_document.md` | optional demo document (upload it like any other file) |

Indexes live in memory in the backend process, keyed by an independent `doc_id` per
column. Restarting the backend invalidates both; the UI asks you to re-upload.

## What each side does

**Normal RAG** — a deliberately plain baseline:
`chunks -> embeddings -> cosine vector search -> Top-K -> Groq`

**Research RAG** — selectable strategy:

- **Vector Search** — bi-encoder embedding, FAISS inner-product search
- **Keyword Search (BM25)** — `BM25Okapi` over the full chunk collection
- **Hybrid (RRF)** — BM25 and vector run *independently over every chunk*, then their
  **ranks** are fused with Reciprocal Rank Fusion. Raw BM25 and cosine scores are never
  added together, because they live on incompatible scales.
- **Hybrid + Cross-Encoder** — the fused candidate set (not the corpus) is reranked by
  `cross-encoder/ms-marco-MiniLM-L-6-v2`.

## The L2 normalization experiment

Each document gets **two FAISS indexes**:

| Index | Vectors | Query-time score |
|---|---|---|
| `IndexFlatIP` over raw | un-normalized | raw dot product, magnitude-sensitive |
| `IndexFlatIP` over unit | L2-normalized | cosine similarity |

The **L2 Normalize** toggle chooses which index is searched. Original vector norms are
kept and shown, per chunk and as min/mean/max/std after indexing.

Note: `all-MiniLM-L6-v2` and `all-mpnet-base-v2` both ship with a trailing `Normalize`
layer, so `encode(normalize_embeddings=False)` still returns unit vectors and every
norm reads exactly 1.0. That layer is removed at load time, which is what makes the
comparison real rather than a no-op. Neither setting is presented as universally
better — magnitude is only used as a score when you explicitly turn normalization off.

## Embedding dimension

The dimension selector picks a model whose **native** size is that number — 384
(`all-MiniLM-L6-v2`) or 768 (`all-mpnet-base-v2`). A smaller vector is never padded up
to a larger dimension. Truncation below native (256/128/64) is a real slice of the
vector; these models are not Matryoshka-trained, so the quality loss is genuine, and
observing it is the experiment.

## Suggested demo

Upload `sample_document.md` to **both** columns and ask the same question on each
(uploads are independent, so this is a manual step):

> How long do enterprise customers have to request a refund?

The answer ("45 days") is in *Billing and Commercial Terms*, which says
"reimbursement" rather than "refund". The *Document Index* is stuffed with the words
*refund*, *window*, *enterprise* and *customers* and answers nothing. There are also
two near-miss decoys: 7 days for trial conversions and 14 days for resellers.

Observed on this corpus (23 chunks, final_k=4):

| Strategy | Chunks sent to LLM | Found the answer |
|---|---|---|
| Vector (cosine) | c1, c21, c5, c0 | yes |
| Vector (raw dot) | c1, c4, c0, c5 | yes |
| **Keyword (BM25)** | **c0, c21, c22, c1** | **no** |
| Hybrid (RRF) | c21, c1, c0, c5 | yes |
| Hybrid + Cross-Encoder | c22, c21, c5, c0 | yes |

BM25 retrieves the index, the changelog, the FAQ and the glossary — four chunks that
repeat the query's keywords and answer nothing — and the model correctly reports that
the context does not contain the answer. That is keyword pollution, visible on screen.

Your own documents will give different numbers; nothing here is precomputed.

## Honesty rules this tool follows

- Every score, latency and count comes from the actual runtime pipeline.
- A score a strategy does not compute is shown as `—`, never invented.
- The one-time cross-encoder model load is reported separately from rerank latency, so
  the first run does not look like a slow reranker.
- If the cross-encoder cannot load, the strategy is removed from the UI with the real
  error rather than simulated.
- "Context sent to LLM" shows the exact `messages` array that went to Groq.
- The two sides are structurally independent - separate documents, separate
  `/normal/run` and `/research/run` calls - so nothing can leak between them.
- The system prompt and generation settings (model, temperature, max tokens) are
  fixed internally and identical for both sides; only retrieval is configurable, so a
  same-document comparison isolates the effect of retrieval strategy.
