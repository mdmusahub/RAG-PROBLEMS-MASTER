"""
FILE:      graph/supervisor.py
PURPOSE:   Decide which workflow a user query needs (spec section 10):
           INPUT_ANALYSIS | RAG | OUTPUT_ANALYSIS | FULL_ANALYSIS.
INPUT:     `state["user_query"]`.
PROCESSING: A deterministic, explainable keyword/rule classifier -- real
           logic, not a random choice and not a hidden LLM call (so the
           routing decision is always reproducible and inspectable). Each
           category is matched against a curated keyword list; ties prefer
           FULL_ANALYSIS since that is the safest (most thorough) choice.
OUTPUT:    `state["workflow"]` set to one of the four workflow names.
WHO CALLS IT: graph/graph_builder.py (first node in the graph).
WHAT IT CALLS: nothing (leaf module).
"""
from __future__ import annotations

from graph.state import NeuroLensState

_INPUT_KEYWORDS = ["distribution", "drift", "psi", "mmd", "shift", "changed", "input", "statistics", "mean", "variance", "std"]
_RAG_KEYWORDS = ["what is", "explain", "difference between", "define", "how does", "how do"]
_OUTPUT_KEYWORDS = ["predictable", "perplexity", "logprob", "log probability", "confidence", "output quality", "reliable"]
_FULL_KEYWORDS = ["complete", "full", "overall", "health", "entire system", "everything"]

_EXPLICIT_RAG_KEYWORDS = ["what is", "difference between", "explain", "define", "how does", "how do"]


def classify_workflow(user_query: str) -> str:
    q = user_query.lower()

    if any(k in q for k in _FULL_KEYWORDS):
        return "FULL_ANALYSIS"

    scores = {
        "RAG": sum(1 for k in _RAG_KEYWORDS if k in q),
        "INPUT_ANALYSIS": sum(1 for k in _INPUT_KEYWORDS if k in q),
        "OUTPUT_ANALYSIS": sum(1 for k in _OUTPUT_KEYWORDS if k in q),
    }
    top_score = max(scores.values())
    if top_score == 0:
        # No keyword matched anything -- default to RAG, since an
        # unrecognized question is most likely a knowledge question.
        return "RAG"

    winners = [name for name, score in scores.items() if score == top_score]
    if len(winners) > 1:
        return "FULL_ANALYSIS"
    return winners[0]


def supervisor_node(state: NeuroLensState) -> NeuroLensState:
    query = state["user_query"].lower()
    if any(keyword in query for keyword in _EXPLICIT_RAG_KEYWORDS) and not any(keyword in query for keyword in _FULL_KEYWORDS):
        workflow = "RAG"
    else:
        workflow = classify_workflow(state["user_query"])
    return {**state, "workflow": workflow}
