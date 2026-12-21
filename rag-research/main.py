"""FastAPI backend for the MS MARCO RAG demo."""

from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import grok
import research_rag as rr


app = FastAPI(
    title="RAG Research Lab",
    version="3.0.0"
)


# ============================================================
# Prompts
# ============================================================

SYSTEM_PROMPT = """
You are a precise helpful assistant.

Answer the user's question.
""".strip()


MODEL = grok.DEFAULT_MODEL

TEMPERATURE = 0.2
MAX_TOKENS = 1536


NO_ANSWER = (
    "Answer not found in the provided context."
)


# ============================================================
# Request model
# ============================================================

class QueryRequest(BaseModel):
    query: str


# ============================================================
# LLM helper
# ============================================================

def _generate(
    system_prompt: str,
    query: str,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:

    context = rr.build_context(
        chunks,
        query
    )

    result = grok.chat(
        system_prompt=system_prompt,
        user_content=context,
        model=MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )

    return result


# ============================================================
# Health
# ============================================================

@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "groq_key_present": (
            grok.api_key_present()
        ),
        "retrieval": rr.health(),
    }


# ============================================================
# Normal RAG
# ============================================================

@app.post("/normal/run")
def run_normal(
    request: QueryRequest
) -> dict[str, Any]:

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    started = time.perf_counter()

    try:
        retrieval = rr.run_normal(
            query
        )

        chunks = retrieval["final"]

        # if not chunks:
        #     return {
        #         "answer": NO_ANSWER,
        #         "chunks": [],
        #         "chunks_retrieved": 0,
        #         "latency_ms": round(
        #             (
        #                 time.perf_counter()
        #                 - started
        #             ) * 1000,
        #             1
        #         ),
        #         "usage": {
        #             "prompt_tokens": 0,
        #             "completion_tokens": 0,
        #             "total_tokens": 0,
        #         },
        #     }

        generation = _generate(
            SYSTEM_PROMPT,
            query,
            chunks
        )

    except rr.RagError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc

    except grok.GroqError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc)
        ) from exc

    total_latency_ms = (
        time.perf_counter()
        - started
    ) * 1000

    return {
        "answer": generation["answer"],
        "chunks": chunks,
        "chunks_retrieved": len(chunks),
        "latency_ms": round(
            total_latency_ms,
            1
        ),
        "retrieval_ms": retrieval[
            "retrieval_ms"
        ],
        "generation_ms": generation[
            "generation_ms"
        ],
        "usage": generation[
            "usage"
        ],
    }


# ============================================================
# Research RAG
# ============================================================

@app.post("/research/run")
def run_research(
    request: QueryRequest
) -> dict[str, Any]:

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    started = time.perf_counter()

    try:
        retrieval = rr.run_research(
            query
        )

        # ============================================
        # RELEVANCE GATE
        # ============================================

        if not retrieval["relevant"]:

            total_latency_ms = (
                time.perf_counter()
                - started
            ) * 1000

            return {
                "answer": NO_ANSWER,

                # Nothing goes to the LLM.
                "chunks": [],

                "chunks_retrieved": 0,

                # Candidates that were checked by the
                # research pipeline.
                "candidates_checked": retrieval[
                    "rrf_count"
                ],

                "gate_passed": False,

                "gate_score": retrieval[
                    "cross_encoder_top_score"
                ],

                "latency_ms": round(
                    total_latency_ms,
                    1
                ),

                "retrieval_ms": retrieval[
                    "retrieval_ms"
                ],

                "generation_ms": 0.0,

                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },

                "candidate_chunks": retrieval[
                    "top_candidates"
                ],
            }

        # ============================================
        # Gate passed -> LLM
        # ============================================

        chunks = retrieval["final"]

        generation = _generate(
            SYSTEM_PROMPT,
            query,
            chunks
        )

    except rr.RagError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc

    except grok.GroqError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc)
        ) from exc

    total_latency_ms = (
        time.perf_counter()
        - started
    ) * 1000

    return {
        "answer": generation["answer"],
        "chunks": chunks,
        "chunks_retrieved": len(chunks),
        "candidates_checked": retrieval[
            "rrf_count"
        ],
        "gate_passed": True,
        "gate_score": retrieval[
            "cross_encoder_top_score"
        ],
        "latency_ms": round(
            total_latency_ms,
            1
        ),
        "retrieval_ms": retrieval[
            "retrieval_ms"
        ],
        "generation_ms": generation[
            "generation_ms"
        ],
        "usage": generation[
            "usage"
        ],
    }


# ============================================================
# Run directly
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )