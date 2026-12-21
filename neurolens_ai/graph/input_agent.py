"""
FILE:      graph/input_agent.py
PURPOSE:   The Input Analysis Agent (spec section 11): probability,
           descriptive statistics, Euclidean distance, cosine similarity,
           PSI, and MMD between the reference and current datasets.
INPUT:     `state["reference_data"]` / `state["input_data"]` (pandas
           DataFrames); falls back to the bundled sample CSVs when absent.
PROCESSING: Delegates every calculation to mathematics/*.py and
           services/monitoring.py -- this file only orchestrates them and
           writes the results into the shared graph state.
OUTPUT:    `state["statistics"]`, `state["psi_score"]`, `state["mmd_score"]`,
           `state["cosine_similarity"]`, `state["euclidean_distance"]`.
WHO CALLS IT: graph/graph_builder.py (INPUT_ANALYSIS / FULL_ANALYSIS branch).
WHAT IT CALLS: mathematics/statistics.py, mathematics/euclidean.py,
              mathematics/cosine.py, services/monitoring.py,
              services/embedding_service.py.
"""
from __future__ import annotations

from graph.state import NeuroLensState
from mathematics import statistics as stats_engine
from mathematics.euclidean import euclidean_distance
from mathematics.cosine import cosine_similarity
from services.embedding_service import EmbeddingService
from services import monitoring


def input_agent_node(state: NeuroLensState) -> NeuroLensState:
    reference_df = state.get("reference_data")
    current_df = state.get("input_data")
    if reference_df is None or current_df is None:
        reference_df, current_df = monitoring.load_reference_and_current()

    # Statistics on the numeric `value` column.
    stats_result = stats_engine.calculate_statistics(current_df["value"].tolist())

    # Euclidean distance + cosine similarity between the two samples'
    # *mean* embedding vectors (a compact single-number summary suitable
    # for the graph state; per-pair values are shown on
    # pages/embedding_explorer.py).
    engine = EmbeddingService()
    ref_vectors = engine.embed(reference_df["query"].tolist()).vectors
    cur_vectors = engine.embed(current_df["query"].tolist()).vectors
    ref_centroid = ref_vectors.mean(axis=0)
    cur_centroid = cur_vectors.mean(axis=0)

    euclid = euclidean_distance(ref_centroid, cur_centroid)
    cosine = cosine_similarity(ref_centroid, cur_centroid)

    drift = monitoring.run_drift_analysis(reference_df, current_df, persist=True, raise_alerts=True)

    return {
        **state,
        "reference_data": reference_df,
        "input_data": current_df,
        "statistics": stats_result.__dict__,
        "psi_score": drift["psi_result"].psi,
        "mmd_score": drift["mmd_result"].mmd,
        "cosine_similarity": cosine,
        "euclidean_distance": euclid,
        "alerts": state.get("alerts", []) + drift["alerts_raised"],
    }
