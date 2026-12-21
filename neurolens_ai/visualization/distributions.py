"""
FILE:      visualization/distributions.py
PURPOSE:   Reference-vs-current distribution visualizations that make PSI
           and MMD *visible*, not just numeric (spec sections 16-17).
INPUT:     A `mathematics.psi.PSIResult` (for the categorical/binned view)
           and/or raw numeric reference/current arrays (for the continuous
           overlay).
PROCESSING: Turns `PSIResult.bins` (already-computed reference_pct /
           current_pct / psi_contribution per bin) directly into bar
           charts -- no re-computation, so the chart can never disagree
           with the number shown next to it. The continuous overlay uses a
           shared bin edge set so both histograms are directly comparable.
OUTPUT:    `plotly.graph_objects.Figure` instances.
WHO CALLS IT: pages/psi_analyzer.py, pages/drift_monitor.py, pages/overview.py.
WHAT IT CALLS: mathematics/psi.PSIResult (type only, no computation here).
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from mathematics.psi import PSIResult
from visualization.charts import COLOR_CRITICAL, COLOR_GRID, COLOR_PRIMARY, COLOR_SECONDARY, _LAYOUT_DEFAULTS


def psi_bin_distribution(psi_result: PSIResult) -> go.Figure:
    """Reference% vs Current% per bin, with each bar's PSI contribution
    shown on hover -- lets a reader see exactly which category is driving
    the overall PSI number."""
    labels = [b.bin_label for b in psi_result.bins]
    ref_pct = [b.reference_pct for b in psi_result.bins]
    cur_pct = [b.current_pct for b in psi_result.bins]
    contributions = [b.psi_contribution for b in psi_result.bins]

    fig = go.Figure(data=[
        go.Bar(name="Reference %", x=labels, y=ref_pct, marker_color=COLOR_SECONDARY,
               customdata=contributions, hovertemplate="%{x}<br>Reference: %{y:.4f}<br>PSI contribution: %{customdata:.4f}<extra></extra>"),
        go.Bar(name="Current %", x=labels, y=cur_pct, marker_color=COLOR_PRIMARY,
               customdata=contributions, hovertemplate="%{x}<br>Current: %{y:.4f}<br>PSI contribution: %{customdata:.4f}<extra></extra>"),
    ])
    fig.update_layout(
        title=f"Distribution by bin — total PSI = {psi_result.psi:.4f} ({psi_result.risk_level})",
        barmode="group", height=420, xaxis=dict(gridcolor=COLOR_GRID, tickangle=-30), yaxis=dict(gridcolor=COLOR_GRID, title="Proportion"),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def psi_contribution_waterfall(psi_result: PSIResult) -> go.Figure:
    """Each bin's signed contribution to the total PSI, stacked as a
    waterfall so a reader can see which bins pushed PSI up vs down."""
    labels = [b.bin_label for b in psi_result.bins]
    contributions = [b.psi_contribution for b in psi_result.bins]
    fig = go.Figure(go.Waterfall(
        x=labels, y=contributions, connector={"line": {"color": COLOR_GRID}},
        increasing={"marker": {"color": COLOR_CRITICAL}}, decreasing={"marker": {"color": "#00B894"}},
        totals={"marker": {"color": COLOR_PRIMARY}},
    ))
    fig.update_layout(title="PSI contribution per bin", height=380,
                       xaxis=dict(gridcolor=COLOR_GRID, tickangle=-30), yaxis=dict(gridcolor=COLOR_GRID), **_LAYOUT_DEFAULTS)
    return fig


def continuous_overlay(reference_values: list[float], current_values: list[float], title: str, n_bins: int = 20) -> go.Figure:
    """Overlaid histograms of a numeric column for reference vs current,
    on one shared bin-edge set so the shift is visually honest."""
    ref = np.asarray(reference_values, dtype=np.float64)
    cur = np.asarray(current_values, dtype=np.float64)
    lo = float(min(ref.min(), cur.min()))
    hi = float(max(ref.max(), cur.max()))
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=ref, xbins=dict(start=lo, end=hi, size=(hi - lo) / n_bins),
                                name="Reference", marker_color=COLOR_SECONDARY, opacity=0.65))
    fig.add_trace(go.Histogram(x=cur, xbins=dict(start=lo, end=hi, size=(hi - lo) / n_bins),
                                name="Current", marker_color=COLOR_PRIMARY, opacity=0.65))
    fig.update_layout(title=title, barmode="overlay", height=380,
                       xaxis=dict(gridcolor=COLOR_GRID), yaxis=dict(gridcolor=COLOR_GRID, title="Count"), **_LAYOUT_DEFAULTS)
    return fig


def continuous_line_overlay(reference_values: list[float], current_values: list[float], title: str) -> go.Figure:
    """Line comparison of both sorted numeric samples using their real values."""
    reference = sorted(float(value) for value in reference_values)
    current = sorted(float(value) for value in current_values)
    fig = go.Figure(data=[
        go.Scatter(
            x=list(range(1, len(reference) + 1)), y=reference,
            mode="lines+markers", name="Reference", line=dict(color="#06B6D4", width=3),
            marker=dict(size=7, color="#06B6D4"),
            hovertemplate="Rank %{x}<br>Reference: %{y:.4f}<extra></extra>",
        ),
        go.Scatter(
            x=list(range(1, len(current) + 1)), y=current,
            mode="lines+markers", name="Current", line=dict(color="#7C3AED", width=3),
            marker=dict(size=7, color="#7C3AED"),
            hovertemplate="Rank %{x}<br>Current: %{y:.4f}<extra></extra>",
        ),
    ])
    fig.update_layout(
        title=title, height=380, hovermode="x unified",
        xaxis=dict(gridcolor=COLOR_GRID, title="Sorted value rank"),
        yaxis=dict(gridcolor=COLOR_GRID, title="Value"),
        **_LAYOUT_DEFAULTS,
    )
    return fig
