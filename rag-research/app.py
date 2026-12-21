"""Simple Streamlit UI for Normal RAG and Research RAG."""

from __future__ import annotations

import os
import time
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv()


# ============================================================
# Configuration
# ============================================================

BACKEND = os.getenv(
    "BACKEND_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


st.set_page_config(
    page_title="RAG Research Lab",
    page_icon="🔎",
    layout="wide",
)


# ============================================================
# API
# ============================================================

def api_post(
    path: str,
    query: str
) -> tuple[dict[str, Any] | None, str | None]:

    try:
        response = requests.post(
            f"{BACKEND}{path}",
            json={
                "query": query
            },
            timeout=600,
        )

    except requests.exceptions.ConnectionError:
        return (
            None,
            (
                f"Cannot reach backend at {BACKEND}.\n\n"
                "Start FastAPI with:\n"
                "uvicorn main:app --port 8000"
            )
        )

    except requests.exceptions.RequestException as exc:
        return (
            None,
            f"Request failed: {exc}"
        )

    if response.status_code >= 400:
        try:
            detail = response.json().get(
                "detail",
                response.text
            )
        except Exception:
            detail = response.text

        return None, str(detail)

    try:
        return response.json(), None
    except Exception as exc:
        return (
            None,
            f"Invalid backend response: {exc}"
        )


# ============================================================
# Health
# ============================================================

def check_backend() -> tuple[dict[str, Any] | None, str | None]:

    try:
        response = requests.get(
            f"{BACKEND}/health",
            timeout=2,
        )

    except requests.exceptions.RequestException as exc:
        return None, str(exc)

    if response.status_code >= 400:
        return None, response.text

    try:
        return response.json(), None
    except ValueError:
        return None, "Invalid health response"


# ============================================================
# Result renderer
# ============================================================

def render_result(
    result: dict[str, Any] | None,
    research: bool = False
) -> None:

    if result is None:
        return

    st.markdown("### Answer")

    answer = result.get(
        "answer",
        "Answer not available."
    )

    gate_passed = result.get(
        "gate_passed"
    )

    if research and gate_passed is False:
        st.info(answer)
    else:
        st.markdown(answer)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    chunks = int(
        result.get(
            "chunks_retrieved",
            0
        )
    )

    latency = float(
        result.get(
            "latency_ms",
            0
        )
    )

    usage = result.get(
        "usage",
        {}
    ) or {}

    total_tokens = int(
        usage.get(
            "total_tokens",
            0
        ) or 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Chunks",
        chunks
    )

    col2.metric(
        "Latency",
        f"{latency:.0f} ms"
    )

    col3.metric(
        "Tokens",
        total_tokens
    )

    # --------------------------------------------------------
    # Chunks
    # --------------------------------------------------------

    final_chunks = result.get(
        "chunks",
        []
    ) or []

    candidate_chunks = result.get(
        "candidate_chunks",
        []
    ) or []

    if final_chunks:

        with st.expander(
            f"Retrieved chunks ({len(final_chunks)})"
        ):

            for i, chunk in enumerate(
                final_chunks,
                start=1
            ):

                st.markdown(
                    f"**Chunk {i}**"
                )

                st.write(
                    chunk["text"]
                )

                if i < len(final_chunks):
                    st.divider()

    elif research and candidate_chunks:

        with st.expander(
            "Top candidates checked (not sent to LLM)"
        ):

            for i, chunk in enumerate(
                candidate_chunks,
                start=1
            ):

                st.markdown(
                    f"**Candidate {i}**"
                )

                st.write(
                    chunk["text"]
                )

                if i < len(candidate_chunks):
                    st.divider()


# ============================================================
# Main
# ============================================================

st.title(
    "RAG Research Lab"
)

st.caption(
    "Normal RAG vs Research RAG"
)


health, health_error = check_backend()

if health_error is not None:
    with st.spinner("Connecting to the research backend..."):
        for _ in range(10):
            time.sleep(2)
            health, health_error = check_backend()
            if health_error is None:
                break
    if health_error is not None:
        st.warning("The research backend is taking longer than expected.")
        if st.button("Retry"):
            st.rerun()
        st.stop()


tabs = st.tabs(
    [
        "Normal RAG",
        "Research RAG",
    ]
)


# ============================================================
# Normal RAG
# ============================================================

with tabs[0]:

    st.subheader(
        "Normal RAG"
    )

    st.caption(
        "Query → Vector Search → Top-K → LLM"
    )

    query = st.text_input(
        "Your question",
        key="normal_query",
        placeholder="Ask something..."
    )

    generate = st.button(
        "Generate",
        key="normal_generate",
        type="primary",
        width="stretch",
    )

    if generate:

        if not query.strip():
            st.error(
                "Please enter a question."
            )
        else:

            with st.spinner(
                "Running Normal RAG..."
            ):

                result, error = api_post(
                    "/normal/run",
                    query
                )

            if error:
                st.error(error)
            else:
                st.session_state[
                    "normal_result"
                ] = result

    render_result(
        st.session_state.get(
            "normal_result"
        )
    )


# ============================================================
# Research RAG
# ============================================================

with tabs[1]:

    st.subheader(
        "Research RAG"
    )

    st.caption(
        "Query → BM25 + Vector  → Cross-Encoder → Relevance Gate → LLM"
    )

    query = st.text_input(
        "Your question",
        key="research_query",
        placeholder="Ask something..."
    )

    generate = st.button(
        "Generate",
        key="research_generate",
        type="primary",
        width="stretch",
    )

    if generate:

        if not query.strip():
            st.error(
                "Please enter a question."
            )
        else:

            with st.spinner(
                "Running Research RAG..."
            ):

                result, error = api_post(
                    "/research/run",
                    query
                )

            if error:
                st.error(error)
            else:
                st.session_state[
                    "research_result"
                ] = result

    render_result(
        st.session_state.get(
            "research_result"
        ),
        research=True
    )