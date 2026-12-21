"""
FILE:      pages/psi_analyzer.py
PURPOSE:   A dedicated deep-dive into PSI (spec section 16): shows the
           full per-bin table, the formula, a worked example, and lets the
           user try their own two comma-separated category lists.
INPUT:     The bundled `category` columns, or user-typed category lists.
PROCESSING: mathematics/psi.calculate_psi_categorical (or _from_counts).
OUTPUT:    Streamlit UI with the formula, a worked example, the live
           result, and history from previous runs (database/repository).
WHO CALLS IT: app.py.
WHAT IT CALLS: mathematics/psi.py, database/repository.py,
              visualization/charts.py, visualization/distributions.py.
"""
from __future__ import annotations

import streamlit as st

import config
from database import repository
from mathematics.psi import calculate_psi_categorical
from services import monitoring
from visualization.charts import animated_gauge, animated_metric_history, formula_result_card, threshold_band_cards
from visualization.distributions import psi_bin_distribution, psi_contribution_waterfall

_DYNAMIC_INPUT = "dynamic input"
_FORMULA_OPERATION = "formula / operation"
_USED_BY = "used by"


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">📐 PSI Analyzer</h1>', unsafe_allow_html=True)
    st.caption("Population Stability Index — how much has a categorical distribution shifted?")

    active_reference, active_current = monitoring.get_uploaded_reference_and_current(st.session_state)
    if active_reference is None or active_current is None:
        st.info("📤 Upload a Reference CSV and a Current CSV in the Input Drift Monitor section to see data and run PSI here. No sample data is shown until you upload your own.")
        return

    st.info("PSI applies to the `category` column. The active Reference and Current datasets below are used dynamically; `query` is used by MMD and `value` is used for descriptive statistics.")

    st.subheader("📊 Active Reference vs Current data")
    st.caption(
        f"Reference: {len(active_reference)} rows · Current: {len(active_current)} rows · "
        f"Columns: {', '.join(active_reference.columns)} · Source: uploaded in Input Drift Monitor"
    )
    st.markdown("**Column-by-column meaning and formulas**")
    st.dataframe(
        [
            {"column": "query", _DYNAMIC_INPUT: "one text query per row", _FORMULA_OPERATION: "raw text is passed to the embedding model for MMD", _USED_BY: "MMD"},
            {"column": "category", _DYNAMIC_INPUT: "category label per row", _FORMULA_OPERATION: "count(category) / total rows; then PSI contribution", _USED_BY: "PSI"},
            {"column": "value", _DYNAMIC_INPUT: "numeric value per row", _FORMULA_OPERATION: "mean = sum(value) / row count; statistics and charts", _USED_BY: "statistics"},
        ],
        width="stretch",
        hide_index=True,
    )
    st.dataframe(
        _category_summary(active_reference, active_current),
        width="stretch",
        hide_index=True,
    )
    st.markdown("**Actual Reference rows currently being analyzed**")
    st.dataframe(active_reference, width="stretch", hide_index=True)
    st.markdown("**Actual Current rows currently being analyzed**")
    st.dataframe(active_current, width="stretch", hide_index=True)

    st.markdown("### 🧮 How PSI is calculated")
    st.markdown(
        "PSI is calculated **category by category**. For each category, the app first counts rows, "
        "divides each count by that dataset's total rows to get a percentage, then applies the PSI formula. "
        "Finally, all category contributions are added."
    )
    st.latex(r"Reference\%_i = Reference\ count_i / Total\ reference\ rows")
    st.latex(r"Current\%_i = Current\ count_i / Total\ current\ rows")
    st.latex(r"\boxed{PSI = \sum_i (Current\%_i - Reference\%_i) \times \ln(Current\%_i / Reference\%_i)}")

    with st.expander("🧩 Formula breakdown", expanded=False):
        st.latex(
            r"Contribution_i = \underbrace{(Current\%_i - Reference\%_i)}_{\text{how much this category's share changed}}"
            r"\ \times\ \underbrace{\ln\!\left(\frac{Current\%_i}{Reference\%_i}\right)}_{\text{log of how many times bigger/smaller it got}}"
        )
        st.markdown(
            "Each category contributes twice: once as a plain **difference** (linear, can be positive or negative "
            "on its own) and once as a **log-ratio** (also positive or negative). Multiplying the two together always "
            "gives a **non-negative** contribution — if a category shrank, both factors are negative and cancel into "
            "a positive number; if it grew, both are positive. `PSI` just adds every category's contribution."
        )
        st.markdown("**Worked example**")
        st.latex(r"Reference\% = 0.25,\quad Current\% = 0.15")
        st.latex(r"Contribution = (0.15 - 0.25) \times \ln(0.15/0.25) = (-0.10)\times\ln(0.60) = 0.0511")
        st.info(
            "⚠️ **Common misconception:** PSI is not a simple \"percentage-point difference\" and it is not a "
            "distance metric like Euclidean distance — a category that swings from 1% to 5% (a small absolute change) "
            "can contribute more PSI than one going from 40% to 44%, because the **ratio** `Current%/Reference%` is "
            "far more extreme in the first case."
        )

    live_result = calculate_psi_categorical(
        active_reference["category"].tolist(),
        active_current["category"].tolist(),
        thresholds=config.PSI_THRESHOLDS,
    )

    st.info(
        "🧮 **Why a hand/calculator recheck can differ slightly:** the app computes every step internally in full "
        "floating-point precision (e.g. `4/30 = 0.133333...`), and only *rounds the display* to 4 decimals "
        "(`0.1333`). If you redo the calculation by hand starting from that rounded `0.1333`, your subtraction, "
        "division, and `ln` all carry a tiny bit of extra rounding error, so your final answer can land a few "
        "thousandths away from the app's number (e.g. `0.02705` by hand vs. `0.027031` here) — that is expected, "
        "not a bug. Expand any category below to see every intermediate step at full precision."
    )

    for item in live_result.bins:
        st.markdown(
            f"**{item.bin_label}:** Reference = `{int(item.reference_count)} / {len(active_reference)} = "
            f"{item.reference_pct:.4f}`; Current = `{int(item.current_count)} / {len(active_current)} = "
            f"{item.current_pct:.4f}`"
        )
        st.markdown(
            f"`({item.current_pct:.4f} - {item.reference_pct:.4f}) * "
            f"ln({item.current_pct:.4f} / {item.reference_pct:.4f}) = {item.psi_contribution:.6f}`"
        )
        with st.expander(f"🔢 {item.bin_label} — step-by-step (full precision)", expanded=False):
            st.markdown("**Step 1 — Put the values in**")
            st.latex(
                rf"({item.current_pct:.6f} - {item.reference_pct:.6f}) \times "
                rf"\ln\!\left(\frac{{{item.current_pct:.6f}}}{{{item.reference_pct:.6f}}}\right)"
            )
            st.markdown("**Step 2 — Solve the subtraction**")
            st.latex(rf"{item.current_pct:.6f} - {item.reference_pct:.6f} = {item.difference:.6f}")
            st.markdown("**Step 3 — Solve the division**")
            st.latex(rf"\frac{{{item.current_pct:.6f}}}{{{item.reference_pct:.6f}}} = {item.ratio:.6f}")
            st.markdown("**Step 4 — Solve the natural log**")
            st.latex(rf"\ln({item.ratio:.6f}) \approx {item.log_ratio:.6f}")
            st.caption("This `ln` is computed the same way a scientific calculator would — Python's `math.log`, IEEE-754 double precision.")
            st.markdown("**Step 5 — Multiply**")
            st.latex(rf"{item.difference:.6f} \times {item.log_ratio:.6f} = {item.psi_contribution:.6f}")
    live_terms = " + ".join(f"{item.psi_contribution:.6f}" for item in live_result.bins)
    st.markdown(f"**PSI total:** `{live_terms} = {live_result.psi:.6f}` ({live_result.risk_level})")

    st.plotly_chart(psi_bin_distribution(live_result), width="stretch", key="psi_bin_live")

    tab_sample, tab_custom = st.tabs(["📁 Uploaded Reference/Current data", "✍️ Try your own categories"])

    with tab_sample:
        if st.button("Compute PSI on active data", key="psi_sample_btn"):
            try:
                result = calculate_psi_categorical(active_reference["category"].tolist(), active_current["category"].tolist(), thresholds=config.PSI_THRESHOLDS)
            except ValueError as exc:
                st.error(f"Could not compute PSI: {exc}")
            else:
                repository.save_psi_result(result.psi, result.risk_level, [b.__dict__ for b in result.bins])
                _show_result(result)

    with tab_custom:
        st.caption("Enter comma-separated category labels for each sample, e.g. `a,a,b,c,c,c`")
        ref_text = st.text_area("Reference categories", "product,product,support,support,billing")
        cur_text = st.text_area("Current categories", "billing,billing,billing,support,product")
        if st.button("Compute PSI", key="psi_custom_btn"):
            ref_list = [c.strip() for c in ref_text.split(",") if c.strip()]
            cur_list = [c.strip() for c in cur_text.split(",") if c.strip()]
            try:
                result = calculate_psi_categorical(ref_list, cur_list, thresholds=config.PSI_THRESHOLDS)
            except ValueError as exc:
                st.error(f"Could not compute PSI: {exc}. Please make sure both fields have at least one category.")
            else:
                repository.save_psi_result(result.psi, result.risk_level, [b.__dict__ for b in result.bins])
                _show_result(result)

    st.markdown("---")
    st.subheader("🕒 PSI history")
    try:
        history = repository.psi_history(limit=30)
    except Exception as exc:
        st.error(f"Could not load PSI history: {exc}")
        history = []
    if history:
        st.plotly_chart(
            animated_metric_history([h["psi"] for h in history], [h["created_at"].strftime("%H:%M:%S") for h in history],
                                     "PSI over time", threshold=config.PSI_THRESHOLDS["moderate_max"]),
            width="stretch",
        )
    else:
        st.info("No PSI runs recorded yet — compute one above to start building history.")


def _show_result(result) -> None:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.plotly_chart(animated_gauge(result.psi, "PSI", config.PSI_THRESHOLDS["low_max"], config.PSI_THRESHOLDS["moderate_max"]), width="stretch")
        st.markdown(f"**Risk level:** {result.risk_level}")
        threshold_band_cards("PSI risk levels", [
            ("< 0.10 · Low", "Very small change", result.risk_level == "Low shift"),
            ("0.10–< 0.25 · Moderate", "Noticeable change", result.risk_level == "Moderate shift"),
            (">= 0.25 · Significant", "Major distribution change", result.risk_level == "Significant shift"),
        ])
    with col2:
        st.plotly_chart(psi_bin_distribution(result), width="stretch", key="psi_bin_result")

    st.plotly_chart(psi_contribution_waterfall(result), width="stretch")

    contributions = " + ".join(f"{item.psi_contribution:.6f}" for item in result.bins)
    st.markdown("### 🧮 Live PSI calculation")
    for item in result.bins:
        formula_result_card(
            item.bin_label,
            "(Current% - Reference%) * ln(Current% / Reference%)",
            f"({item.current_pct:.4f} - {item.reference_pct:.4f}) * "
            f"ln({item.current_pct:.4f} / {item.reference_pct:.4f}) = {item.psi_contribution:.6f}",
        )
    formula_result_card(
        "Total PSI",
        "PSI = sum(category contributions)",
        f"({contributions}) = {result.psi:.6f} | Risk level: {result.risk_level}",
    )

    with st.expander("🔢 Per-bin breakdown table"):
        st.caption("The first row explains how each column is calculated; the rows below contain the live values.")
        st.dataframe(_per_bin_table_rows(result), width="stretch", hide_index=True)



def _category_summary(reference_df, current_df):
    """Return dynamic category counts, percentages, and PSI contributions."""
    result = calculate_psi_categorical(
        reference_df["category"].tolist(),
        current_df["category"].tolist(),
        thresholds=config.PSI_THRESHOLDS,
    )
    return [
        {
            "category": item.bin_label,
            "reference count": int(item.reference_count),
            "reference %": round(item.reference_pct, 4),
            "current count": int(item.current_count),
            "current %": round(item.current_pct, 4),
            "PSI contribution": round(item.psi_contribution, 6),
        }
        for item in result.bins
    ]


def _per_bin_table_rows(result):
    """Add a live formula row above the per-category PSI values."""
    reference_total = int(sum(item.reference_count for item in result.bins))
    current_total = int(sum(item.current_count for item in result.bins))
    formula_row = {
        "bin_label": "FORMULA",
        "reference_count": "count(category) in Reference",
        "current_count": "count(category) in Current",
        "reference_pct": f"reference_count / {reference_total}",
        "current_pct": f"current_count / {current_total}",
        "difference": "current_pct - reference_pct",
        "ratio": "current_pct / reference_pct (epsilon if 0)",
        "log_ratio": "ln(ratio)",
        "psi_contribution": "difference * log_ratio",
    }
    value_rows = [
        {
            "bin_label": item.bin_label,
            "reference_count": f"{item.reference_count:.0f}",
            "current_count": f"{item.current_count:.0f}",
            "reference_pct": f"{item.reference_pct:.4f}",
            "current_pct": f"{item.current_pct:.4f}",
            "difference": f"{item.difference:.4f}",
            "ratio": f"{item.ratio:.4f}",
            "log_ratio": f"{item.log_ratio:.4f}",
            "psi_contribution": f"{item.psi_contribution:.4f}",
        }
        for item in result.bins
    ]
    return [formula_row, *value_rows]
