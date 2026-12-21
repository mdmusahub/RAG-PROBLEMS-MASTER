"""
FILE:      pages/embedding_explorer.py
PURPOSE:   The Embedding Vector Space explorer (spec section 18): embed
           query text, see it plotted in an interactive 2D PCA
           projection alongside the reference/current samples, and see
           its real cosine similarity / Euclidean distance to any other
           text.
INPUT:     User-typed text(s); the bundled reference/current `query` columns.
PROCESSING: services/embedding_service.EmbeddingService for real vectors,
           visualization/embedding_3d.embedding_similarity_2d for the plot,
           mathematics/cosine.py + mathematics/euclidean.py for pairwise
           comparisons.
OUTPUT:    Streamlit UI: an interactive rotate/zoom/hover 3D scatter plus
           a pairwise comparison panel.
WHO CALLS IT: app.py.
WHAT IT CALLS: services/embedding_service.py, services/monitoring.py,
              mathematics/cosine.py, mathematics/euclidean.py,
              visualization/embedding_3d.py.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import streamlit as st

import config
from mathematics.cosine import cosine_similarity_matrix
from services import monitoring
from services.embedding_service import EmbeddingService
from visualization.charts import function_curve_chart
from visualization.embedding_3d import embedding_similarity_2d


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">🧭 Embedding Explorer</h1>', unsafe_allow_html=True)
    st.caption("Real text embeddings, projected to 3D with PCA for viewing only — never used for the actual math (that always runs on the full-dimensional vectors).")

    st.markdown(
        """
        <div style="padding: 1rem 1.2rem; border: 1px solid rgba(255,255,255,0.12); border-radius: 14px; background: linear-gradient(135deg, rgba(63,81,181,0.12), rgba(0,172,193,0.10));">
            <div style="font-size: 1.1rem; font-weight: 700; margin-bottom: 0.5rem;">How text becomes a vector</div>
            <div style="display: flex; gap: 0.6rem; flex-wrap: wrap; align-items: center;">
                <div style="padding: 0.6rem 0.8rem; border-radius: 10px; background: rgba(14, 118, 255, 0.12); border: 1px solid rgba(14,118,255,0.25);">Text</div>
                <div style="font-size: 1.3rem;">→</div>
                <div style="padding: 0.6rem 0.8rem; border-radius: 10px; background: rgba(255, 193, 7, 0.12); border: 1px solid rgba(255,193,7,0.25);">Tokenizer</div>
                <div style="font-size: 1.3rem;">→</div>
                <div style="padding: 0.6rem 0.8rem; border-radius: 10px; background: rgba(0, 184, 148, 0.12); border: 1px solid rgba(0,184,148,0.25);">Encoder</div>
                <div style="font-size: 1.3rem;">→</div>
                <div style="padding: 0.6rem 0.8rem; border-radius: 10px; background: rgba(156, 107, 255, 0.12); border: 1px solid rgba(156,107,255,0.25);">High-dimensional vector</div>
                <div style="font-size: 1.3rem;">→</div>
                <div style="padding: 0.6rem 0.8rem; border-radius: 10px; background: rgba(255, 138, 101, 0.12); border: 1px solid rgba(255,138,101,0.25);">2D/3D projection for display</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("🔧 Encoder used for these points")
    st.markdown(
        f"The configured embedding model is **`{config.EMBEDDING_MODEL}`**. Each query is tokenized into model input tokens, "
        "passed through the encoder, and pooled into one vector for the complete query. "
        "The live vector dimension and backend are shown below."
    )
    st.markdown(
        "`query text → tokenizer (token IDs + attention mask) → encoder → pooling → "
        "normalized high-dimensional vector → PCA projection for display`"
    )

    with st.expander("📖 Definitions used here", expanded=False):
        st.latex(r"\boxed{\text{cosine}(a,b) = \frac{a \cdot b}{\|a\|\|b\|}}")
        st.latex(r"\boxed{\text{euclidean}(a,b) = \|a-b\|_2}")
        st.markdown(
            "**Symbol guide:** `a` and `b` are embedding vectors for two text strings; `a · b` is the dot product; "
            "`||a||` and `||b||` are vector lengths; `||a-b||_2` is the straight-line distance between the two vectors. "
            "Cosine similarity is high when directions are similar; Euclidean distance is small when vectors are close."
        )

        st.markdown("**Formula breakdown — cosine similarity**")
        st.latex(
            r"\text{cosine}(a,b) = \frac{\overbrace{a \cdot b}^{\text{dot product}}}"
            r"{\underbrace{\|a\|}_{\text{length of }a}\ \underbrace{\|b\|}_{\text{length of }b}}"
        )
        st.markdown(
            "Dividing the dot product by both lengths **cancels out magnitude** — cosine similarity only measures "
            "the **angle** between `a` and `b`, never how long the vectors are. Two vectors pointing the same way "
            "but of very different lengths still score a perfect `1`."
        )
        st.markdown("**Worked example**")
        st.latex(r"a=[1,0],\ b=[1,1] \quad\Rightarrow\quad \cos = \frac{1\times1+0\times1}{1\times\sqrt{2}} = \frac{1}{1.4142} \approx 0.7071")
        st.info(
            "⚠️ **Common misconception:** cosine similarity is **not** a distance and does not account for "
            "magnitude — `a=[1,0]` and `b=[100,0]` are considered identical in direction (`cosine = 1`) even though "
            "`b` is 100× longer. Use Euclidean distance below when magnitude matters."
        )

        st.markdown("**Formula breakdown — Euclidean distance**")
        st.latex(
            r"\text{euclidean}(a,b) = \sqrt{\underbrace{\textstyle\sum_i (a_i-b_i)^2}_{\text{sum of squared per-dimension differences}}}"
        )
        st.markdown(
            "Unlike cosine similarity, this formula has no normalization step — it is **sensitive to magnitude**: "
            "two vectors with the same direction but different lengths will still have a nonzero Euclidean distance."
        )
        st.markdown("**Worked example**")
        st.latex(r"a=[1,2],\ b=[4,6] \quad\Rightarrow\quad d = \sqrt{(1-4)^2+(2-6)^2} = \sqrt{9+16} = \sqrt{25} = 5")
        st.info(
            "⚠️ **Common misconception:** a small Euclidean distance does not necessarily mean the texts are "
            "\"similar in meaning\" — embedding magnitude can shift for reasons unrelated to meaning (e.g. sentence "
            "length), which is exactly why this app uses **cosine** similarity, not Euclidean distance, for the "
            "Nearest Neighbors search below."
        )

        angle_deg = np.linspace(0, 180, 200)
        cosine_curve = np.cos(np.radians(angle_deg))
        st.plotly_chart(
            function_curve_chart(
                angle_deg.tolist(), cosine_curve.tolist(), "Shape of cosine similarity vs. angle between vectors",
                "angle between a and b (degrees)", "cosine similarity",
            ),
            width="stretch",
        )
        st.caption("`0°` (same direction) → similarity `1`. `90°` (unrelated directions) → similarity `0`. `180°` (opposite) → similarity `-1`.")

        distance_x = np.linspace(-15, 15, 200)
        distance_y = np.abs(distance_x)
        st.plotly_chart(
            function_curve_chart(
                distance_x.tolist(), distance_y.tolist(), "Shape of Euclidean distance (1D case): |a - b|",
                "a - b", "euclidean(a, b) = |a - b|",
            ),
            width="stretch",
        )
        st.caption("In 1 dimension, Euclidean distance is just `|a - b|` — a V shape, always `>= 0`, `0` only when `a = b`. In higher dimensions it's the same idea via `sqrt(Σ(aᵢ-bᵢ)²)`.")

    reference_df, current_df = monitoring.get_uploaded_reference_and_current(st.session_state)
    if reference_df is None or current_df is None:
        st.info("📤 Upload a Reference CSV and a Current CSV in the Input Drift Monitor section to explore embeddings here. No sample data is shown until you upload your own.")
        return

    reference_queries = reference_df["query"].astype(str).tolist()
    current_queries = current_df["query"].astype(str).tolist()
    st.caption(f"Reference: {len(reference_queries)} queries · Current: {len(current_queries)} queries — ready to encode.")

    if st.button("▶ Generate embeddings for active data", type="primary"):
        try:
            engine = EmbeddingService()
            labels = reference_queries + current_queries
            sources = ["reference"] * len(reference_queries) + ["current"] * len(current_queries)
            vectors = engine.embed(labels).vectors
        except ValueError as exc:
            st.error(f"Could not compute embeddings: {exc}")
        else:
            st.session_state["embed_explorer_vectors"] = vectors
            st.session_state["embed_explorer_labels"] = labels
            st.session_state["embed_explorer_sources"] = sources
            st.session_state["embed_explorer_model_name"] = engine.model_name
            st.session_state["embed_explorer_backend"] = engine.backend

    if "embed_explorer_vectors" not in st.session_state:
        st.info("Click **Generate embeddings for active data** above to encode the active Reference/Current queries — nothing is embedded automatically.")
        return

    vectors = st.session_state["embed_explorer_vectors"]
    labels = st.session_state["embed_explorer_labels"]
    sources = st.session_state["embed_explorer_sources"]
    model_name = st.session_state["embed_explorer_model_name"]
    backend = st.session_state["embed_explorer_backend"]

    st.dataframe([
        {"dataset": "Reference", "query rows": len(reference_queries), "input": "all Reference query values", "vector shape": str((len(reference_queries), vectors.shape[1]))},
        {"dataset": "Current", "query rows": len(current_queries), "input": "all Current query values", "vector shape": str((len(current_queries), vectors.shape[1]))},
    ], width="stretch", hide_index=True)
    st.info(
        f"Model: `{model_name}` · Backend: `{backend}` · Total queries encoded: `{len(labels)}` · "
        f"Full vector dimensions: `{vectors.shape[1]}`. No manually added query or point sampling is used."
    )
    if backend == "lexical_fallback":
        st.warning("sentence-transformers is unavailable; the deterministic 256-dimensional lexical fallback is being used.")

    st.subheader("🔍 Nearest neighbors — search by meaning")
    st.markdown(
        "Pick any query from the active dataset and find its real cosine-similarity nearest neighbors — "
        "the same idea behind embedding space: texts with similar meaning end up close together, "
        "and the direction/distance between points is meaningful, not random."
    )
    neighbor_index = st.selectbox(
        "Choose a query to find its neighbors",
        options=list(range(len(labels))),
        format_func=lambda i: f"[{sources[i]}] {labels[i]}",
        key="embed_explorer_neighbor_query",
    )
    max_k = max(1, min(10, len(labels) - 1))
    top_k = st.slider("How many neighbors to show", min_value=1, max_value=max_k, value=min(5, max_k), key="embed_explorer_neighbor_k")
    if st.button("Find nearest neighbors", key="embed_explorer_neighbor_btn"):
        query_vector = vectors[neighbor_index]
        similarities = cosine_similarity_matrix([query_vector], vectors)[0]
        ranked = sorted(
            ((i, similarities[i]) for i in range(len(labels)) if i != neighbor_index),
            key=lambda pair: pair[1],
            reverse=True,
        )[:top_k]

        st.markdown(f"**Searched query:** `{labels[neighbor_index]}` (`{sources[neighbor_index]}`)")
        neighbor_rows = [
            {"rank": rank + 1, "query": labels[i], "source": sources[i], "cosine similarity": round(float(sim), 4)}
            for rank, (i, sim) in enumerate(ranked)
        ]
        st.dataframe(neighbor_rows, width="stretch", hide_index=True)
        st.caption(f"cosine(a,b) = (a · b) / (‖a‖‖b‖), computed on the full `{vectors.shape[1]}`-dimensional vectors — not the 2D projection below.")

        focus_labels = [labels[neighbor_index]] + [labels[i] for i, _ in ranked]
        st.plotly_chart(
            embedding_similarity_2d(
                vectors, labels, sources, focus_labels=focus_labels,
                title=f"Nearest neighbors of: “{labels[neighbor_index][:50]}”",
            ),
            width="stretch",
        )
        st.caption("Arrows mark the searched query and its nearest neighbors on the same real PCA projection used throughout this page.")

    st.subheader("🧪 Trace one user query")
    user_query = st.text_input(
        "Enter a query to see tokenization, encoding, vector values, and PCA placement",
        placeholder="Example: Where is my order?",
    )
    if st.button("Encode and show steps", type="primary"):
        try:
            engine = EmbeddingService()
            trace = engine.encode_trace(user_query)
        except ValueError as exc:
            st.error(f"Could not encode query: {exc}")
        else:
            trace_columns = []
            for position, (token, token_id) in enumerate(zip(trace["tokens"], trace["token_ids"])):
                trace_columns.append({"position": position, "token": token, "token ID": token_id})
            st.markdown("**Step 1 — Tokenization**")
            st.dataframe(trace_columns, width="stretch", hide_index=True)
            st.markdown(
                f"**Step 2 — Encoding:** `{len(trace['tokens'])}` tokens are passed to `{trace['model_name']}` "
                f"using backend `{trace['backend']}`. The encoder returns one `{trace['dimension']}`-dimensional vector."
            )
            vector_preview = [
                {"dimension": index + 1, "value": float(value)}
                for index, value in enumerate(trace["vector"][: min(32, trace["dimension"])])
            ]
            st.markdown(f"**Step 3 — Vector values:** showing first `{min(32, trace['dimension'])}` of `{trace['dimension']}` dimensions.")
            st.dataframe(vector_preview, width="stretch", hide_index=True)
            trace_frame = pd.DataFrame([trace["vector"].tolist()], columns=[f"embedding_{i + 1}" for i in range(trace["dimension"])])
            st.download_button(
                "Download this query vector",
                data=trace_frame.to_csv(index=False),
                file_name="user_query_embedding.csv",
                mime="text/csv",
            )
            query_vectors = vectors.tolist() + [trace["vector"]]
            query_labels = labels + [trace["text"]]
            query_sources = sources + ["query"]
            st.markdown("**Step 4 — PCA placement:** the user query is added as a gold `query` point for visualization only.")
            st.plotly_chart(
                embedding_similarity_2d(
                    query_vectors,
                    query_labels,
                    query_sources,
                    title="Reference, Current, and user query — PCA 2D projection",
                ),
                width="stretch",
            )
            st.info("2D PCA is used because this browser does not support WebGL-based 3D charts.")

    st.subheader("📦 Encoded query vectors")
    st.markdown(
        "The input comes from the `query` column of the active Reference and Current files. "
        "Each query becomes one vector row; download the complete encoded vector file below."
    )
    vector_columns = ["dataset", "query"] + [f"embedding_{index + 1}" for index in range(vectors.shape[1])]
    vector_rows = []
    for row_index, (source, query) in enumerate(zip(sources, labels)):
        vector_rows.append([source, query, *vectors[row_index].tolist()])
    vector_frame = pd.DataFrame(vector_rows, columns=vector_columns)
    vector_buffer = io.StringIO()
    vector_frame.to_csv(vector_buffer, index=False)
    st.download_button(
        "Download query embeddings CSV",
        data=vector_buffer.getvalue(),
        file_name="query_embeddings.csv",
        mime="text/csv",
        type="primary",
    )
    st.caption(f"File columns: dataset, query, then embedding_1 through embedding_{vectors.shape[1]}.")

    st.subheader("📐 PCA projection for visualization")
    st.markdown(
        f"The encoder returns `{vectors.shape[1]}`-dimensional vectors. PCA compresses them to PC1, PC2, and PC3 "
        "only for the chart; MMD always uses the original full-dimensional vectors."
    )
    st.latex(r"PCA: X_{high\text{-}dimensional} \rightarrow (PC1, PC2, PC3)")
    try:
        st.plotly_chart(
            embedding_similarity_2d(vectors, labels, sources, title="Reference and Current queries in projected 2D space"),
            width="stretch",
        )
        st.info("2D PCA projection is active. The browser reports that WebGL is unavailable, so the broken 3D chart is disabled.")
    except ValueError as exc:
        st.error(f"PCA projection could not be created: {exc}")
    st.markdown("**Important:** the PCA coordinates are for display only; MMD and similarity calculations use the original embeddings.")
