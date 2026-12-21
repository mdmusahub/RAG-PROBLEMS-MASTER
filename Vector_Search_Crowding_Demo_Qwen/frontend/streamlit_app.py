import requests
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Vector Search Bottleneck Demo",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>
.block-container {
    max-width: 1320px;
    padding-top: 3rem;
}

.stButton > button {
    border-radius: 9px;
}

.result {
    padding: 12px 14px;
    margin: 9px 0;
    background: #fafafa;
    color: #222222;
    border-left: 5px solid #ff4b4b;
    border-radius: 6px;
}

.tech {
    border-left-color: #2980b9;
}

.answer {
    margin-top: 12px;
    padding: 12px;
    background: #f2f5f8;
    color: #263238;
    border-radius: 6px;
}
</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# BACKEND URL
# ============================================================

import os

URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")


# ============================================================
# API FUNCTIONS
# ============================================================

def get(path, **params):

    response = requests.get(
        URL + path,
        params=params,
        timeout=120
    )

    response.raise_for_status()

    return response.json()


def post(path, body, timeout=300):

    response = requests.post(
        URL + path,
        json=body,
        timeout=timeout
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# RENDER RETRIEVED RESULTS
# ============================================================

def render(rows, show_answer=True):
    import html

    for x in rows:
        cls = "tech" if x.get("source") == "technical" else ""

        dataset = html.escape(str(x.get("dataset", "")))
        source = html.escape(str(x.get("source", "")))
        text = html.escape(str(x.get("text", ""))[:450])
        response = html.escape(str(x.get("response", ""))[:700])
        similarity = float(x.get("similarity", 0))

        answer_html = ""

        if show_answer:
            answer_html = (
                "<div class='answer'>"
                "<b>Retrieved answer:</b><br>"
                f"{response}"
                "</div>"
            )

        card_html = (
            f"<div class='result {cls}'>"
            f"<b>Source: {dataset} | metadata: {source}</b>"
            f"&nbsp;&nbsp; sim={similarity:.3f}"
            "<br><br>"
            f"<b>Matched text:</b> {text}"
            f"{answer_html}"
            "</div>"
        )

        st.markdown(
            card_html,
            unsafe_allow_html=True
        )

    if rows:
        if rows[0].get("source") == "technical":
            st.error(
                "Wrong for an everyday customer query: "
                "technical knowledge ranked first."
            )
        else:
            st.success(
                "Customer-support/colloquial knowledge ranked first."
            )

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Pipeline Setup")


# ------------------------------------------------------------
# Backend status
# ------------------------------------------------------------

try:

    status = get("/status")

except Exception as e:

    status = {
        "ready": False
    }

    st.sidebar.error(
        f"Backend not reachable: {e}"
    )


# ------------------------------------------------------------
# Show pipeline status
# ------------------------------------------------------------

if status.get("ready"):

    st.sidebar.success(
        f"Ready — {status['rows']} rows, "
        f"{status['n_clusters']} clusters"
    )

else:

    st.sidebar.warning(
        "Pipeline not ingested yet."
    )


# ============================================================
# INGESTION PANEL
# ============================================================

with st.sidebar.expander(
    "Ingest / re-ingest data",
    expanded=not status.get("ready")
):

    sample = st.number_input(
        "Sample size per dataset (0 = full)",
        min_value=0,
        value=0,
        step=500
    )

    cap = st.number_input(
        "Max Bitext rows per intent (0 = no cap)",
        min_value=0,
        value=0
    )

    mcs = st.number_input(
        "HDBSCAN min cluster size (0 = auto)",
        min_value=0,
        value=0,
        step=5
    )

    force = st.checkbox(
        "Force rebuild full cache",
        False
    )

    if st.button("Run ingest"):

        with st.spinner(
            "Building embeddings, UMAP, metadata and clusters. "
            "First full run can take several minutes..."
        ):

            post(
                "/ingest",
                {
                    "sample_size_per_set": sample or None,
                    "max_per_intent": cap or None,
                    "min_cluster_size": mcs or None,
                    "force_reingest": force
                },
                1800
            )

            st.rerun()


# ============================================================
# MAIN PAGE
# ============================================================

st.title(
    "Vector Search Bottleneck Demo"
)


# ============================================================
# TABS
# ============================================================

t1, t2, t3, t4, t5 = st.tabs(
    [
        "Screen 1 — Before Map",
        "Screen 2 — Broken Prompt (Naive)",
        "Screen 3 — Fixed (Metadata Filtering)",
        "Compare All 3",
        "Find Real Trap Queries"
    ]
)


# Default query
q0 = "My account has a connection error, why?"


# ============================================================
# SCREEN 1
# VECTOR SPACE VISUALIZATION
# ============================================================

with t1:

    st.subheader(
        'The "Before" Map — visualizing vector-space crowding'
    )

    st.write(
        "Both curated customer-support and technical-support "
        "texts are embedded into the same vector space. "
        "Nearby/overlapping regions show why an unrestricted "
        "nearest-neighbor search can cross domains."
    )

    if not status.get("ready"):

        st.info(
            "Run ingest from the sidebar first."
        )

    elif st.button("Load UMAP map"):

        data = pd.DataFrame(
            get("/umap-coords")
        )

        fig = px.scatter(
            data,
            x="x",
            y="y",
            color="source",
            hover_data=[
                "dataset",
                "text_preview"
            ],
            title=(
                "UMAP Projection — "
                "Colloquial vs Technical Knowledge"
            ),
            opacity=0.6
        )

        fig.update_layout(
            height=650
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ============================================================
# SCREEN 2
# NAIVE VECTOR SEARCH
# ============================================================

with t2:

    st.subheader(
        'The "Broken Prompt" Simulator — naive vector search'
    )

    st.caption(
        "No metadata filter is applied. "
        "The query searches both datasets together."
    )

    q = st.text_input(
        "Type an everyday customer query",
        q0,
        key="q2"
    )

    k = st.slider(
        "top_k",
        1,
        10,
        5,
        key="k2"
    )

    if st.button(
        "Run naive vector search",
        type="primary"
    ):

        if not status.get("ready"):

            st.error(
                "Run ingest first."
            )

        else:

            with st.spinner(
                "Retrieving context and generating Qwen answer..."
            ):

                result = post(
                    "/search",
                    {
                        "query": q,
                        "method": "naive",
                        "top_k": k,
                        "generate": True
                    },
                    600
                )

            # =================================================
            # QWEN ANSWER FIRST
            # =================================================

            st.markdown(
                "### Qwen Final Answer"
            )

            st.success(
                result.get("llm_answer")
                or "Generation disabled"
            )


            # =================================================
            # RETRIEVED ANSWERS SECOND
            # =================================================

            st.markdown(
                "#### Top Retrieved Q&A"
            )

            render(
                result["results"]
            )


            # =================================================
            # CONTEXT / PROMPT LAST
            # =================================================

            st.markdown(
                "#### Context / Prompt Sent to Qwen"
            )

            st.code(
                result["prompt"]
            )


# ============================================================
# SCREEN 3
# METADATA FILTERING
# ============================================================

with t3:

    st.subheader(
        'The "Programmatic Isolation" Fix'
    )

    st.caption(
        "Metadata filtering restricts vector search to "
        "customer-support / colloquial knowledge."
    )

    method = st.radio(
        "Fix method",
        ["filtered"],
        format_func=lambda x:
        "Metadata filtering — customer knowledge only",
        horizontal=True
    )

    q = st.text_input(
        "Type the same customer query",
        q0,
        key="q3"
    )

    k = st.slider(
        "top_k",
        1,
        10,
        5,
        key="k3"
    )

    if st.button(
        "Run FILTERED vector search",
        type="primary"
    ):

        if not status.get("ready"):

            st.error(
                "Run ingest first."
            )

        else:

            with st.spinner(
                "Searching customer knowledge and "
                "generating Qwen answer..."
            ):

                result = post(
                    "/search",
                    {
                        "query": q,
                        "method": "filtered",
                        "top_k": k,
                        "generate": True
                    },
                    600
                )


            # =================================================
            # SEARCH BOUNDARY
            # =================================================

            st.info(
                "Search boundary: "
                "CUSTOMER / COLLOQUIAL KNOWLEDGE"
            )


            # =================================================
            # QWEN ANSWER FIRST
            # =================================================

            st.markdown(
                "### Qwen Final Answer"
            )

            st.success(
                result.get("llm_answer")
                or "Generation disabled"
            )


            # =================================================
            # RETRIEVED ANSWERS SECOND
            # =================================================

            st.markdown(
                "#### Top Retrieved Q&A After Isolation"
            )

            render(
                result["results"]
            )


            # =================================================
            # CONTEXT / PROMPT LAST
            # =================================================

            st.markdown(
                "#### Context / Prompt Sent to Qwen"
            )

            st.code(
                result["prompt"]
            )


# ============================================================
# SCREEN 4
# NAIVE VS FILTERED COMPARISON
# ============================================================

with t4:

    st.subheader(
        "Naive vs filtered retrieval — side by side"
    )

    st.caption(
        "The same query is sent through unrestricted retrieval "
        "and metadata-filtered retrieval."
    )

    q = st.text_input(
        "Query",
        q0,
        key="q4"
    )

    k = st.slider(
        "top_k",
        1,
        10,
        5,
        key="k4"
    )

    if st.button(
        "Compare both methods",
        type="primary"
    ):

        if not status.get("ready"):

            st.error(
                "Run ingest first."
            )

        else:

            with st.spinner(
                "Running both retrieval methods and Qwen..."
            ):

                result = post(
                    "/compare",
                    {
                        "query": q,
                        "top_k": k,
                        "generate": True
                    },
                    600
                )


            # =================================================
            # TWO COLUMNS
            # =================================================

            naive_col, filtered_col = st.columns(2)


            # =================================================
            # NAIVE COLUMN
            # =================================================

            with naive_col:

                st.markdown(
                    "### Naive Retrieval"
                )

                st.caption(
                    "Searches customer + technical knowledge."
                )


                # ---------------------------------------------
                # QWEN FIRST
                # ---------------------------------------------

                st.markdown(
                    "#### Qwen Final Answer"
                )

                st.success(
                    result.get(
                        "naive_llm_answer"
                    )
                    or "Generation disabled"
                )


                # ---------------------------------------------
                # RETRIEVED RESULTS
                # ---------------------------------------------

                st.markdown(
                    "#### Retrieved Context"
                )

                render(
                    result["naive"]
                )


            # =================================================
            # FILTERED COLUMN
            # =================================================

            with filtered_col:

                st.markdown(
                    "### Metadata Filter"
                )

                st.caption(
                    "Searches customer-support knowledge only."
                )


                # ---------------------------------------------
                # QWEN FIRST
                # ---------------------------------------------

                st.markdown(
                    "#### Qwen Final Answer"
                )

                st.success(
                    result.get(
                        "filtered_llm_answer"
                    )
                    or "Generation disabled"
                )


                # ---------------------------------------------
                # RETRIEVED RESULTS
                # ---------------------------------------------

                st.markdown(
                    "#### Retrieved Context"
                )

                render(
                    result["filtered"]
                )


# ============================================================
# SCREEN 5
# FIND REAL COLLISIONS
# ============================================================

with t5:

    st.subheader(
        "Find real trap queries"
    )

    st.caption(
        "Finds actual Bitext questions whose closest "
        "technical ticket is closer than their closest "
        "other Bitext question."
    )

    n = st.slider(
        "Rows",
        5,
        30,
        15,
        key="n5"
    )

    if st.button(
        "Find collisions"
    ):

        if not status.get("ready"):

            st.error(
                "Run ingest first."
            )

        else:

            with st.spinner(
                "Finding vector-space collisions..."
            ):

                result = get(
                    "/collisions",
                    top_n=n
                )


            # =================================================
            # TRUE COLLISIONS
            # =================================================

            st.write(
                f"True collisions: "
                f"{len(result['true_collisions'])}"
            )

            st.dataframe(
                pd.DataFrame(
                    result["true_collisions"]
                ),
                use_container_width=True
            )


            # =================================================
            # CLOSEST CALLS
            # =================================================

            st.markdown(
                "#### Closest calls"
            )

            st.dataframe(
                pd.DataFrame(
                    result["closest_calls"]
                ),
                use_container_width=True
            )