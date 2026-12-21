"""
FILE:      graph/rag_agent.py
PURPOSE:   The RAG Agent (spec section 40): answers knowledge questions
           ("What is the difference between PSI and MMD?") using the
           LangChain RAG pipeline.
INPUT:     `state["user_query"]`.
PROCESSING: Delegates entirely to langchain/rag.py::answer_question().
OUTPUT:    `state["retrieved_documents"]`, `state["generated_output"]`.
WHO CALLS IT: graph/graph_builder.py (RAG / FULL_ANALYSIS branch).
WHAT IT CALLS: langchain/rag.py.
"""
from __future__ import annotations

from graph.state import NeuroLensState
from langchain.rag import answer_question


def rag_agent_node(state: NeuroLensState) -> NeuroLensState:
    result = answer_question(state["user_query"])
    return {
        **state,
        "retrieved_documents": [c.__dict__ for c in result.retrieved_documents],
        "generated_output": result.answer,
    }
