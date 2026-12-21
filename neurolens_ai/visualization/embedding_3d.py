"""
FILE:      visualization/embedding_3d.py
PURPOSE:   Interactive 3D scatter of text embeddings (spec section 18's
           Embedding Explorer / Embedding Vector Space page).
INPUT:     A 2D array of embedding vectors (any dimension, e.g. 384-dim
           sentence-transformer output or the lexical-fallback vectors)
           plus their source labels ("reference"/"current"/"query") and
           the original text for hover labels.
PROCESSING: Projects the (possibly high-dimensional) vectors down to 3
           dimensions with PCA (`sklearn.decomposition.PCA`) purely for
           display -- explicitly NEVER used for PSI/MMD/cosine/Euclidean
           math, which always run on the original vectors (spec section
           17; enforced structurally since mathematics/mmd.py has no
           import of this module).
OUTPUT:    A `plotly.graph_objects.Figure` with rotate/zoom/hover (Plotly
           3D scatter is interactive by default).
WHO CALLS IT: pages/embedding_explorer.py, pages/rag_explorer.py.
WHAT IT CALLS: sklearn.decomposition.PCA.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from visualization.charts import COLOR_GRID, COLOR_PRIMARY, COLOR_SECONDARY, COLOR_WARNING, _LAYOUT_DEFAULTS

_SOURCE_COLORS = {"reference": COLOR_SECONDARY, "current": COLOR_PRIMARY, "query": COLOR_WARNING, "document": "#00B894"}


def project_to_3d(vectors: np.ndarray) -> np.ndarray:
    """PCA projection to exactly 3 components, for visualization only.

    Raises:
        ValueError: if fewer than 2 vectors are given (PCA needs >= 2
        samples) or the input isn't 2D.
    """
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("vectors must be a 2D array (n_samples, n_dimensions)")
    if arr.shape[0] < 2:
        raise ValueError("need at least 2 vectors to project to 3D with PCA")

    n_components = min(3, arr.shape[0], arr.shape[1])
    projected = PCA(n_components=n_components, random_state=42).fit_transform(arr)
    if n_components < 3:
        # Pad with zeros so the caller can always plot x/y/z (e.g. exactly
        # 2 input vectors only supports a 2-component PCA).
        projected = np.pad(projected, ((0, 0), (0, 3 - n_components)))
    return projected


def embedding_scatter_3d(vectors: np.ndarray, labels: list[str], sources: list[str], title: str = "Embedding space (PCA projection)") -> go.Figure:
    """3D scatter, one point per text, colored by source group."""
    coords = project_to_3d(vectors)
    fig = go.Figure()
    for source in sorted(set(sources)):
        idx = [i for i, s in enumerate(sources) if s == source]
        fig.add_trace(go.Scatter3d(
            x=coords[idx, 0], y=coords[idx, 1], z=coords[idx, 2],
            mode="markers", name=source,
            text=[labels[i] for i in idx], hovertemplate="%{text}<extra>%{fullData.name}</extra>",
            marker=dict(size=6, color=_SOURCE_COLORS.get(source, COLOR_PRIMARY), opacity=0.85,
                        line=dict(width=0.5, color="rgba(255,255,255,0.3)")),
        ))
    fig.update_layout(
        title=title, height=560, scene=dict(
            xaxis=dict(title="PC1", gridcolor=COLOR_GRID, backgroundcolor=_LAYOUT_DEFAULTS["paper_bgcolor"]),
            yaxis=dict(title="PC2", gridcolor=COLOR_GRID, backgroundcolor=_LAYOUT_DEFAULTS["paper_bgcolor"]),
            zaxis=dict(title="PC3", gridcolor=COLOR_GRID, backgroundcolor=_LAYOUT_DEFAULTS["paper_bgcolor"]),
        ),
        legend=dict(orientation="h", y=1.05), **{k: v for k, v in _LAYOUT_DEFAULTS.items() if k != "margin"},
    )
    return fig


def embedding_similarity_2d(vectors: np.ndarray, labels: list[str], sources: list[str], focus_labels: list[str] | None = None,
                           title: str = "Embedding space: text similarity view") -> go.Figure:
    """2D projection that highlights the query-like texts and their relative spacing in vector space."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("vectors must be a 2D array of shape (n_samples, n_dimensions)")
    if arr.shape[0] < 2:
        raise ValueError("need at least 2 vectors to project to 2D")

    projected = PCA(n_components=min(2, arr.shape[0], arr.shape[1]), random_state=42).fit_transform(arr)
    if projected.shape[1] < 2:
        projected = np.pad(projected, ((0, 0), (0, 2 - projected.shape[1])))

    focus = set((focus_labels or []))
    fig = go.Figure()
    for source in sorted(set(sources)):
        idx = [i for i, s in enumerate(sources) if s == source]
        marker_color = _SOURCE_COLORS.get(source, COLOR_PRIMARY)
        fig.add_trace(go.Scatter(
            x=projected[idx, 0], y=projected[idx, 1],
            mode="markers",
            name=source,
            text=[labels[i] for i in idx],
            hovertemplate="%{text}<extra>%{fullData.name}</extra>",
            marker=dict(size=13, color=marker_color, opacity=0.75,
                        line=dict(width=1.2, color="rgba(255,255,255,0.6)")),
        ))

    query_idx = [i for i, label in enumerate(labels) if label in focus]
    if query_idx:
        for idx in query_idx:
            fig.add_annotation(
                x=projected[idx, 0], y=projected[idx, 1],
                text=labels[idx], showarrow=True,
                arrowhead=2, arrowcolor=COLOR_WARNING,
                font=dict(color="white", size=11),
                bgcolor="rgba(18,18,18,0.7)",
                bordercolor="rgba(255,255,255,0.2)",
                borderwidth=1,
                align="center",
                ax=0, ay=-30,
            )

    if len(query_idx) >= 2:
        x0, y0 = projected[query_idx[0], 0], projected[query_idx[0], 1]
        x1, y1 = projected[query_idx[1], 0], projected[query_idx[1], 1]
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1],
            mode="lines+markers",
            line=dict(color="rgba(255, 193, 7, 1)", width=3),
            marker=dict(size=10, color=COLOR_WARNING),
            hoverinfo="skip",
            showlegend=False,
        ))

    fig.update_layout(
        title=title,
        height=480,
        xaxis=dict(title="Projected axis 1", gridcolor=COLOR_GRID),
        yaxis=dict(title="Projected axis 2", gridcolor=COLOR_GRID),
        plot_bgcolor=_LAYOUT_DEFAULTS["paper_bgcolor"],
        paper_bgcolor=_LAYOUT_DEFAULTS["paper_bgcolor"],
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig
