"""
FILE:      pages/overview.py
           PURPOSE:   The landing dashboard with headline metrics and live
           Reference/Current PSI and MMD calculations.
INPUT:     Aggregates from database/repository.py; the bundled sample CSVs.
           PROCESSING: `repository.dashboard_summary()` for the KPI row and
           `services.monitoring` for the active dataset drift breakdown.
OUTPUT:    Streamlit UI.
WHO CALLS IT: app.py.
           WHAT IT CALLS: database/repository.py, services/monitoring.py,
           visualization/charts.py.
"""
from __future__ import annotations

import streamlit as st

from database import repository
from services import monitoring
from visualization.charts import metric_card


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">NeuroLens AI — Overview</h1>', unsafe_allow_html=True)
    st.caption("Black Box AI Debugging & Distribution Monitoring Platform")

    try:
        summary = repository.dashboard_summary()
    except Exception as exc:
        st.error(f"Could not load dashboard summary from the database: {exc}")
        summary = {"total_requests": 0, "requests_today": 0, "avg_psi": 0.0, "avg_mmd": 0.0,
                   "avg_perplexity": 0.0, "blocked_outputs": 0, "rag_queries": 0, "active_alerts": 0}

    cols = st.columns(4)
    cards = [
        ("Total Requests", str(summary["total_requests"]), f"{summary['requests_today']} today"),
        ("Avg PSI", f"{summary['avg_psi']:.4f}", "population stability index"),
        ("Avg MMD", f"{summary['avg_mmd']:.4f}", "distribution discrepancy"),
        ("Active Alerts", str(summary["active_alerts"]), f"{summary['blocked_outputs']} outputs blocked"),
    ]
    for col, (label, value, sub) in zip(cols, cards):
        with col:
            st.markdown(metric_card(label, value, sub), unsafe_allow_html=True)

    _render_live_drift_breakdown()

    st.markdown("---")
    st.caption(
        "Every number on this page comes from a real calculation in mathematics/*.py or a real row in the "
        "SQLite database — nothing here is a hard-coded placeholder."
    )


def _render_live_drift_breakdown() -> None:
    """Show the active dataset inputs and the substituted PSI/MMD formulas."""
    st.markdown("---")
    st.subheader("📊 Live Reference vs Current calculation")
    try:
        reference_df, current_df = monitoring.load_reference_and_current()
        reference_df, current_df = _resolve_active_datasets(reference_df, current_df)
        drift = monitoring.run_drift_analysis(reference_df, current_df, persist=False, raise_alerts=False)
    except Exception as exc:
        st.warning(f"Live drift calculation is unavailable: {exc}")
        return

    st.caption(
        f"Reference: {len(reference_df)} rows · Current: {len(current_df)} rows · "
        f"Columns: {', '.join(reference_df.columns)} · Data source: active Drift Monitor datasets"
    )

    psi_result = drift["psi_result"]
    mmd_result = drift["mmd_result"]
    category_rows = []
    for item in psi_result.bins:
        category_rows.append({
            "category": item.bin_label,
            "reference count": int(item.reference_count),
            "reference %": round(item.reference_pct, 4),
            "current count": int(item.current_count),
            "current %": round(item.current_pct, 4),
            "PSI contribution": round(item.psi_contribution, 6),
        })
    st.dataframe(category_rows, width="stretch", hide_index=True)

    st.markdown("### 🧮 PSI: category-by-category calculation")
    st.markdown(
        "**Step 1:** Har category ka percentage us category ki rows ko total rows se divide karke milta hai. "
        "**Step 2:** Dono percentages ko PSI formula mein put karte hain. "
        "**Step 3:** Sab category contributions ko add karke total PSI milta hai."
    )
    st.latex(r"PSI = \sum_i (Current\%_i - Reference\%_i) \times \ln(Current\%_i / Reference\%_i)")
    for item in psi_result.bins:
        st.markdown(
            f"**{item.bin_label} input:** Current = `{int(item.current_count)} / {len(current_df)} = "
            f"{item.current_pct:.4f}`; Reference = `{int(item.reference_count)} / {len(reference_df)} = "
            f"{item.reference_pct:.4f}`"
        )
        st.markdown(
            f"`{item.bin_label}`: ({item.current_pct:.4f} - {item.reference_pct:.4f}) * "
            f"ln({item.current_pct:.4f} / {item.reference_pct:.4f}) = {item.psi_contribution:.6f}"
        )
    psi_terms = " + ".join(f"{item.psi_contribution:.6f}" for item in psi_result.bins)
    st.markdown(f"**PSI total:** `{psi_terms} = {psi_result.psi:.6f}` ({psi_result.risk_level})")

    st.markdown("### 🧮 MMD: embedding-kernel calculation")
    st.markdown(
        f"**Step 1:** Reference ki {len(reference_df)} aur Current ki {len(current_df)} `query` sentences ko "
        "embedding vectors mein badla jata hai. **Step 2:** Har vector pair ki similarity RBF kernel se nikalti hai. "
        "**Step 3:** Reference ke andar, Current ke andar, aur dono groups ke beech ki average similarity combine hoti hai."
    )
    st.latex(r"k(x,y) = exp(-\gamma \times ||x-y||^2)")
    st.latex(r"MMD^2 = within\_reference + within\_current - 2 \times between\_samples")
    st.markdown(
        f"`{mmd_result.within_reference:.6f} + {mmd_result.within_current:.6f} - "
        f"2 * {mmd_result.between_samples:.6f} = {mmd_result.mmd_squared:.6f}`"
    )
    st.markdown(
        f"**MMD:** `sqrt({mmd_result.mmd_squared:.6f}) = {mmd_result.mmd:.6f}` "
        f"(gamma `{mmd_result.gamma:.6f}`, status **{mmd_result.drift_status}**)."
    )


def _resolve_active_datasets(bundled_reference_df, bundled_current_df):
    """Prefer datasets uploaded in Drift Monitor for the dashboard calculation."""
    reference_df = st.session_state.get("drift_reference_df", bundled_reference_df)
    current_df = st.session_state.get("drift_current_df", bundled_current_df)
    return reference_df, current_df
