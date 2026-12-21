"""
FILE:      pages/drift_monitor.py
PURPOSE:   Input Drift Monitor (spec section 15): runs PSI + MMD together
           on the reference vs. current sample and shows the combined
           verdict, with a full descriptive-statistics breakdown of the
           numeric `value` column.
INPUT:     `data/reference.csv` / `data/current.csv` (or an uploaded CSV
           pair), via `services/monitoring.py`.
PROCESSING: `monitoring.load_reference_and_current()` + `run_drift_analysis()`
           for PSI/MMD; `mathematics.statistics.calculate_statistics()` for
           the numeric-column breakdown.
OUTPUT:    Streamlit UI: two gauges, a distribution bar chart, and the
           full statistics step-by-step table.
WHO CALLS IT: app.py.
WHAT IT CALLS: services/monitoring.py, mathematics/statistics.py,
              visualization/charts.py, visualization/distributions.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from mathematics.statistics import calculate_statistics
from services import monitoring
from visualization.charts import COLOR_GRID, COLOR_PRIMARY, COLOR_WARNING, _LAYOUT_DEFAULTS, animated_gauge, threshold_band_cards
from visualization.distributions import continuous_line_overlay


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">📊 Input Drift Monitor</h1>', unsafe_allow_html=True)
    st.caption("Runs PSI (categorical shift) and MMD (embedding-space shift) together against the same reference/current pair.")

    uploaded_ref = st.file_uploader("Upload a reference CSV (any columns — numeric, category-like, and free-text columns are auto-detected)", type="csv", key="drift_ref")
    uploaded_cur = st.file_uploader("Upload a current CSV (any columns — numeric, category-like, and free-text columns are auto-detected)", type="csv", key="drift_cur")

    try:
        if uploaded_ref is not None:
            raw_reference_df = pd.read_csv(uploaded_ref)
            new_reference_df, ref_mapping = _auto_detect_columns(raw_reference_df, "reference")
            st.session_state["drift_reference_df"] = new_reference_df
            st.session_state["drift_reference_mapping"] = ref_mapping
        if uploaded_cur is not None:
            raw_current_df = pd.read_csv(uploaded_cur)
            new_current_df, cur_mapping = _auto_detect_columns(raw_current_df, "current")
            st.session_state["drift_current_df"] = new_current_df
            st.session_state["drift_current_mapping"] = cur_mapping
    except pd.errors.ParserError:
        st.error("One of the uploaded files isn't valid CSV. Please check the file and try again.")
        return
    except ValueError as exc:
        st.error(f"Could not load the data: {exc}")
        return

    reference_df, current_df = monitoring.get_uploaded_reference_and_current(st.session_state)
    if reference_df is None or current_df is None:
        st.info("📤 Upload both a Reference CSV and a Current CSV above to run drift analysis. No sample data is shown until you upload your own.")
        return

    ref_mapping = st.session_state.get("drift_reference_mapping")
    cur_mapping = st.session_state.get("drift_current_mapping")
    if ref_mapping:
        st.caption(f"Reference columns auto-detected: `{ref_mapping['query']}` → query · `{ref_mapping['category']}` → category · `{ref_mapping['value']}` → value")
    if cur_mapping:
        st.caption(f"Current columns auto-detected: `{cur_mapping['query']}` → query · `{cur_mapping['category']}` → category · `{cur_mapping['value']}` → value")

    st.caption(f"Reference: {len(reference_df)} rows · Current: {len(current_df)} rows")

    if st.button("▶ Run drift analysis", type="primary"):
        with st.spinner("Computing PSI + MMD..."):
            try:
                drift = monitoring.run_drift_analysis(reference_df, current_df, persist=True, raise_alerts=True)
            except ValueError as exc:
                st.error(f"Could not compute drift: {exc}")
                return
            except Exception as exc:
                st.error(f"An unexpected error occurred while computing drift: {exc}")
                return

        psi_result, mmd_result = drift["psi_result"], drift["mmd_result"]
        if drift["embedding_backend"] == "lexical_fallback":
            st.info("ℹ️ sentence-transformers isn't installed in this environment, so embeddings for MMD used the "
                     "deterministic lexical fallback (still a real calculation, just a simpler one).")

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(animated_gauge(psi_result.psi, "PSI", config.PSI_THRESHOLDS["low_max"], config.PSI_THRESHOLDS["moderate_max"]), width="stretch")
            st.caption("📊 PSI is derived from the `category` column.")
            st.markdown(f"**Risk level:** {psi_result.risk_level}")
            threshold_band_cards("PSI risk levels", [
                ("< 0.10 · Low", "Very small change", psi_result.risk_level == "Low shift"),
                ("0.10–< 0.25 · Moderate", "Noticeable change", psi_result.risk_level == "Moderate shift"),
                (">= 0.25 · Significant", "Major distribution change", psi_result.risk_level == "Significant shift"),
            ])
        with col2:
            st.plotly_chart(animated_gauge(mmd_result.mmd, "MMD", config.MMD_THRESHOLDS["normal_max"], config.MMD_THRESHOLDS["warning_max"]), width="stretch")
            st.caption("📊 MMD is derived from the `query` column.")
            st.markdown(f"**Drift status:** {mmd_result.drift_status}")
            threshold_band_cards("MMD drift statuses", [
                ("< 0.05 · NORMAL", "No meaningful drift", mmd_result.drift_status == "NORMAL"),
                ("0.05–< 0.15 · WARNING", "Watch the change", mmd_result.drift_status == "WARNING"),
                (">= 0.15 · CRITICAL", "Critical drift", mmd_result.drift_status == "CRITICAL"),
            ])

        st.markdown("---")
        st.subheader("📈 Descriptive statistics — numeric `value` column")
        try:
            ref_stats = calculate_statistics(reference_df["value"].tolist())
            cur_stats = calculate_statistics(current_df["value"].tolist())
        except ValueError as exc:
            st.error(f"Could not compute statistics: {exc}")
            return

        stat_cols = st.columns(2)
        with stat_cols[0]:
            _render_statistics_panel("Reference", ref_stats)
        with stat_cols[1]:
            _render_statistics_panel("Current", cur_stats)

        st.plotly_chart(
            continuous_line_overlay(reference_df["value"].tolist(), current_df["value"].tolist(), "Value comparison — lines"),
            width="stretch",
        )
    else:
        st.info("Click **Run drift analysis** to compute real PSI/MMD numbers on the loaded data.")


def _auto_detect_columns(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """Guess which uploaded column plays each role NeuroLens needs, regardless of its
    original name: the numeric column becomes `value`, the text column with the fewest
    distinct values becomes `category` (PSI), and the more varied text column becomes
    `query` (MMD/embeddings). Returns the normalized 3-column frame plus the mapping
    used, so the UI can show the user what was detected."""
    if df.empty:
        raise ValueError(f"Your {name} CSV has no rows")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        raise ValueError(f"Your {name} CSV needs at least one numeric column (used as `value`)")
    value_col = numeric_cols[0]

    text_cols = [c for c in df.columns if c not in numeric_cols]
    if len(text_cols) < 2:
        raise ValueError(
            f"Your {name} CSV needs at least two non-numeric columns besides the numeric one — "
            f"one that repeats across rows (used as `category`) and one that varies per row "
            f"(used as `query`). Found {len(text_cols)}."
        )

    cardinality = {c: df[c].nunique() for c in text_cols}
    ranked = sorted(text_cols, key=lambda c: cardinality[c])
    category_col, query_col = ranked[0], ranked[-1]

    normalized = pd.DataFrame({
        "query": df[query_col].astype(str),
        "category": df[category_col].astype(str),
        "value": pd.to_numeric(df[value_col], errors="coerce"),
    }).dropna(subset=["value"])
    if normalized.empty:
        raise ValueError(f"Your {name} CSV's `{value_col}` column has no valid numeric values")

    return normalized, {"query": query_col, "category": category_col, "value": value_col}


def _render_statistics_panel(label: str, stats) -> None:
    """Show the computed statistics with the actual values substituted into each formula."""
    values = [float(value) for value in stats.values]
    value_list = ", ".join(f"{value:.2f}" for value in values)
    sum_expression = " + ".join(f"{value:.2f}" for value in values)
    sorted_values = sorted(values)
    sorted_expression = ", ".join(f"{value:.2f}" for value in sorted_values)
    variance_expression = " + ".join(f"({value:.2f} - {stats.mean:.4f})^2" for value in values)
    unique_values = len(set(values)) == len(values)
    if stats.n % 2 == 0:
        middle_left = sorted_values[stats.n // 2 - 1]
        middle_right = sorted_values[stats.n // 2]
        median_formula = f"({middle_left:.2f} + {middle_right:.2f}) / 2 = {stats.median:.4f}"
    else:
        middle_value = sorted_values[stats.n // 2]
        median_formula = f"middle value = {middle_value:.2f} = {stats.median:.4f}"

    st.markdown(
        f"""<div class="nl-stats-panel">
        <h4>{label}</h4>
        <div class="nl-stat-grid">
            <div class="nl-stat-card"><div class="nl-stat-label">Mean</div><div class="nl-stat-value">{stats.mean:.4f}</div></div>
            <div class="nl-stat-card"><div class="nl-stat-label">Median</div><div class="nl-stat-value">{stats.median:.4f}</div></div>
            <div class="nl-stat-card"><div class="nl-stat-label">Std. dev.</div><div class="nl-stat-value">{stats.std_dev:.4f}</div></div>
        </div>
        </div>""",
        unsafe_allow_html=True,
    )

    with st.expander(f"Show {label.lower()} values and substituted formulas", expanded=True):
        st.markdown("**Formulas used**")
        st.markdown("`Mean = sum(values) / n`\n\n`Median = middle value of sorted(values)`\n\n`Mode = most frequent value`\n\n`Range = max - min`\n\n`Variance = ∑(xᵢ − mean)² / n`\n\n`Std_dev = √Variance`")

        with st.expander("🧩 Formula breakdown for all six statistics", expanded=False):
            _mini_layout = {k: v for k, v in _LAYOUT_DEFAULTS.items() if k != "margin"}

            st.markdown("**Mean**")
            st.latex(r"\boxed{\text{Mean} = \frac{\overbrace{\textstyle\sum_i x_i}^{\text{sum of every value}}}{\underbrace{n}_{\text{count of values}}}}")
            st.latex(r"x = [2, 4, 6] \Rightarrow \text{Mean} = \frac{2+4+6}{3} = 4")
            mean_fig = go.Figure(go.Bar(x=["x₁=2", "x₂=4", "x₃=6"], y=[2, 4, 6], marker_color=COLOR_PRIMARY))
            mean_fig.add_hline(y=4, line_dash="dash", line_color=COLOR_WARNING, annotation_text="Mean = 4", annotation_position="top left")
            mean_fig.update_layout(title="Mean — the balance line across all bars", height=230, margin=dict(l=20, r=20, t=40, b=20),
                                    xaxis=dict(gridcolor=COLOR_GRID), yaxis=dict(gridcolor=COLOR_GRID), **_mini_layout)
            st.plotly_chart(mean_fig, width="stretch", key=f"mean_mini_{label}")

            st.markdown("**Median**")
            st.latex(r"\boxed{\text{Median} = \underbrace{\text{middle}}_{\text{after sorting smallest} \to \text{largest}}(x)}")
            st.markdown("**Worked example — odd `n`**")
            st.latex(r"\text{sorted}(x) = [2, 4, 6] \Rightarrow \text{Median} = 4 \quad (\text{middle rank})")
            median_fig = go.Figure()
            median_fig.add_trace(go.Scatter(x=[2, 6], y=[0, 0], mode="lines", line=dict(color=COLOR_GRID, width=3), showlegend=False, hoverinfo="skip"))
            median_fig.add_trace(go.Scatter(x=[2, 6], y=[0, 0], mode="markers+text", text=["2 (lower)", "6 (higher)"], textposition="bottom center",
                                             marker=dict(size=12, color=COLOR_PRIMARY), showlegend=False, name="values"))
            median_fig.add_trace(go.Scatter(x=[4], y=[0], mode="markers+text", text=["4 = median"], textposition="top center",
                                             marker=dict(size=16, color=COLOR_WARNING, symbol="star"), showlegend=False, name="median"))
            median_fig.update_layout(title="Median with odd n — the single middle point", height=200,
                                      margin=dict(l=20, r=20, t=40, b=20), xaxis=dict(title="value", gridcolor=COLOR_GRID),
                                      yaxis=dict(visible=False, range=[-1, 1]), **_mini_layout)
            st.plotly_chart(median_fig, width="stretch", key=f"median_mini_{label}")

            st.markdown("If `n` is even, the median is the **average of the two middle ranks**, not either one alone.")
            st.markdown("**Worked example — even `n`**")
            st.latex(r"x = [2, 4, 6, 8] \quad (n = 4, \text{ even})")
            st.latex(r"\text{sorted}(x) = [2, 4, 6, 8]")
            st.markdown(
                "With `n = 4`, there is no single middle value — ranks 2 and 3 (`4` and `6`) sit on either side of "
                "the middle, so both are averaged:"
            )
            st.latex(r"\text{Median} = \frac{\underbrace{4}_{\text{rank }2} + \underbrace{6}_{\text{rank }3}}{2} = \frac{10}{2} = 5")
            even_median_fig = go.Figure()
            even_median_fig.add_trace(go.Scatter(x=[2, 8], y=[0, 0], mode="lines", line=dict(color=COLOR_GRID, width=3), showlegend=False, hoverinfo="skip"))
            even_median_fig.add_trace(go.Scatter(
                x=[2, 4, 6, 8], y=[0, 0, 0, 0], mode="markers+text",
                text=["2", "4 (rank 2)", "6 (rank 3)", "8"], textposition="bottom center",
                marker=dict(size=12, color=COLOR_PRIMARY), showlegend=False, name="values",
            ))
            even_median_fig.add_trace(go.Scatter(
                x=[5], y=[0], mode="markers+text", text=["5 = median = (4+6)/2"], textposition="top center",
                marker=dict(size=16, color=COLOR_WARNING, symbol="star"), showlegend=False, name="median",
            ))
            even_median_fig.update_layout(
                title="Median with even n — averaging the two middle ranks (4 and 6)", height=200,
                margin=dict(l=20, r=20, t=40, b=20), xaxis=dict(title="value", gridcolor=COLOR_GRID),
                yaxis=dict(visible=False, range=[-1, 1]), **_mini_layout,
            )
            st.plotly_chart(even_median_fig, width="stretch", key=f"median_even_mini_{label}")

            st.markdown("**Mode**")
            st.latex(r"\boxed{\text{Mode} = \underbrace{\arg\max_v}_{\text{the value }v\text{ that}}\ \text{count}(v)}")
            st.latex(r"x = [2, 4, 4, 6] \Rightarrow \text{counts: } 2{\to}1,\ 4{\to}2,\ 6{\to}1 \Rightarrow \text{Mode} = 4")
            mode_fig = go.Figure(go.Bar(x=["2", "4", "6"], y=[1, 2, 1], marker_color=[COLOR_PRIMARY, COLOR_WARNING, COLOR_PRIMARY], text=[1, 2, 1], textposition="outside"))
            mode_fig.update_layout(title="Mode — the tallest bar (most repeated value)", height=200, margin=dict(l=20, r=20, t=40, b=20),
                                    xaxis=dict(title="value", gridcolor=COLOR_GRID), yaxis=dict(title="count", gridcolor=COLOR_GRID), **_mini_layout)
            st.plotly_chart(mode_fig, width="stretch", key=f"mode_mini_{label}")
            st.info(
                "⚠️ **Common misconception:** if every value in the dataset is unique (no repeats), there is **no "
                "meaningful mode**. When that happens, this app's Mode card still shows a number for consistency "
                "with the formula, but it should be read as \"no repeated value\", not as a real statistical mode."
            )

            st.markdown("**Range**")
            st.latex(r"\boxed{\text{Range} = \underbrace{\max(x)}_{\text{largest value}} - \underbrace{\min(x)}_{\text{smallest value}}}")
            st.latex(r"x = [2, 4, 6] \Rightarrow \text{Range} = 6 - 2 = 4")
            st.markdown("Range only looks at the two extremes — it says nothing about how the values in between are distributed.")
            range_fig = go.Figure()
            range_fig.add_trace(go.Scatter(x=[2, 4, 6], y=[0, 0, 0], mode="markers+text", text=["Min = 2", "", "Max = 6"], textposition="bottom center",
                                            marker=dict(size=12, color=COLOR_PRIMARY), showlegend=False))
            range_fig.add_trace(go.Scatter(x=[2, 6], y=[0, 0], mode="lines+markers", line=dict(color=COLOR_WARNING, width=4),
                                            marker=dict(size=12, color=COLOR_WARNING, symbol="line-ns-open", line=dict(width=3)),
                                            name="Range = 4", showlegend=True))
            range_fig.update_layout(title="Range — the span from min to max", height=200, margin=dict(l=20, r=20, t=40, b=20),
                                     xaxis=dict(title="value", gridcolor=COLOR_GRID), yaxis=dict(visible=False, range=[-1, 1]), **_mini_layout)
            st.plotly_chart(range_fig, width="stretch", key=f"range_mini_{label}")

            st.markdown("**Variance**")
            st.latex(
                r"\boxed{\text{Variance} = \frac{1}{\underbrace{n}_{\text{count}}}\sum_i "
                r"\underbrace{(x_i-\text{Mean})^2}_{\text{squared distance of each value from the mean}}}"
            )
            st.latex(r"x = [2, 4, 6],\ \text{Mean} = 4 \Rightarrow \text{Variance} = \frac{(2-4)^2+(4-4)^2+(6-4)^2}{3} = \frac{8}{3} \approx 2.667")
            variance_fig = go.Figure()
            variance_fig.add_hline(y=4, line_dash="dash", line_color=COLOR_WARNING, annotation_text="Mean = 4", annotation_position="top left")
            for xi, yi in zip([1, 2, 3], [2, 4, 6]):
                variance_fig.add_trace(go.Scatter(x=[xi, xi], y=[4, yi], mode="lines", line=dict(color=COLOR_GRID, width=2, dash="dot"), showlegend=False, hoverinfo="skip"))
            variance_fig.add_trace(go.Scatter(x=[1, 2, 3], y=[2, 4, 6], mode="markers+text", text=["2", "4", "6"], textposition="top center",
                                               marker=dict(size=14, color=COLOR_PRIMARY), showlegend=False, name="values"))
            variance_fig.update_layout(title="Variance — how far points scatter from the mean", height=230, margin=dict(l=20, r=20, t=40, b=20),
                                        xaxis=dict(visible=False), yaxis=dict(title="value", gridcolor=COLOR_GRID), **_mini_layout)
            st.plotly_chart(variance_fig, width="stretch", key=f"variance_mini_{label}")

            st.markdown("**Standard deviation**")
            st.latex(r"\boxed{\text{Std\_dev} = \sqrt{\underbrace{\text{Variance}}_{\text{computed above}}}}")
            st.latex(r"\text{Std\_dev} = \sqrt{2.667} \approx 1.633")
            bell_x = np.linspace(4 - 4 * 1.633, 4 + 4 * 1.633, 200)
            bell_y = np.exp(-0.5 * ((bell_x - 4) / 1.633) ** 2)
            std_fig = go.Figure(go.Scatter(x=bell_x.tolist(), y=bell_y.tolist(), mode="lines", line=dict(color=COLOR_PRIMARY, width=3),
                                            fill="tozeroy", fillcolor="rgba(124,58,237,0.08)", showlegend=False))
            for x_pos, sigma_label in [(4 - 1.633, "μ−σ"), (4, "μ"), (4 + 1.633, "μ+σ")]:
                std_fig.add_vline(x=x_pos, line_dash="dash", line_color=COLOR_WARNING, annotation_text=sigma_label, annotation_position="top")
            std_fig.update_layout(title="Standard deviation — spread of the bell curve around the mean", height=250,
                                   margin=dict(l=20, r=20, t=40, b=20), xaxis=dict(title="value", gridcolor=COLOR_GRID),
                                   yaxis=dict(visible=False), **_mini_layout)
            st.plotly_chart(std_fig, width="stretch", key=f"std_mini_{label}")
            st.info(
                "⚠️ **Common misconception:** variance and std_dev are **not interchangeable numbers** — variance is "
                "in *squared* units of the original data (hard to interpret directly), while std_dev brings it back "
                "to the *same* units as `value` itself, which is why std_dev is the one usually reported."
            )

        st.markdown(f"**Actual `value` rows (`n = {stats.n}`):**")
        st.code(value_list, language="text")
        st.markdown(
            f"**Mean**  \n"
            f"Formula: `Mean = sum(values) / n`  \n"
            f"<div class=\"nl-formula-line\"><code>({sum_expression}) / {stats.n} = {stats.mean:.4f}</code></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Median**  \n"
            f"Formula: `Median = middle value of sorted(values)`  \n"
            f"<div class=\"nl-formula-line\"><code>Median = middle value of sorted(values)<br>Sorted: {sorted_expression}<br>{median_formula}</code></div>",
            unsafe_allow_html=True,
        )
        mode_note = "all values are unique; no repeated mode" if unique_values else f"most frequent value = {stats.mode:.4f}"
        st.markdown(
            f"**Mode**  \n"
            f"Formula: `Mode = most frequent value`  \n"
            f"<div class=\"nl-formula-line\"><code>{mode_note}</code></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Range**  \n"
            f"Formula: `Range = max - min`  \n"
            f"<div class=\"nl-formula-line\"><code>max - min = {stats.maximum:.4f} - {stats.minimum:.4f} = {stats.value_range:.4f}</code></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Variance**  \n"
            f"Formula: `Variance = ∑(xᵢ − mean)² / n`  \n"
            f"<div class=\"nl-formula-line\"><code>∑(xᵢ − mean)² / n<br>(({variance_expression}) / {stats.n}) = {stats.variance:.4f}</code></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Standard deviation**  \n"
            f"Formula: `Std_dev = sqrt(variance)`  \n"
            f"<div class=\"nl-formula-line\"><code>Std_dev = sqrt(variance)<br>sqrt({stats.variance:.4f}) = {stats.std_dev:.4f}</code></div>",
            unsafe_allow_html=True,
        )
