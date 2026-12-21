"""
FILE:      graph/state.py
PURPOSE:   The shared LangGraph state passed between every node
           (supervisor + agents + output gate).
INPUT:     n/a (type definition only).
PROCESSING: n/a.
OUTPUT:    The `NeuroLensState` TypedDict, per spec section 9 (extended
           slightly with `workflow`, `alerts` typed as list[str], and a
           `request_id` used to persist results against the same DB row).
WHO CALLS IT: graph/graph_builder.py, every graph/*_agent.py node.
WHAT IT CALLS: nothing (leaf module).
"""
from __future__ import annotations

from typing import Any, TypedDict


class NeuroLensState(TypedDict, total=False):
    request_id: str
    user_query: str

    workflow: str          # INPUT_ANALYSIS | RAG | OUTPUT_ANALYSIS | FULL_ANALYSIS
    intent: str

    input_data: Any
    reference_data: Any

    statistics: dict

    psi_score: float | None
    mmd_score: float | None

    cosine_similarity: float | None
    euclidean_distance: float | None

    query_embedding: Any
    retrieved_documents: list

    generated_output: str

    logprobs: Any
    perplexity: float | None

    quality_score: float | None

    gate_decision: str
    gate_reasons: list[str]

    alerts: list[str]

    final_response: str
