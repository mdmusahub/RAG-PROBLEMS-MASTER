"""
FILE:      visualization/charts.py
PURPOSE:   General-purpose animated Plotly chart builders shared by several
           pages (spec section 30: "Plotly animations... animated metric
           changes"). Every function takes REAL numbers computed elsewhere
           (mathematics/*.py, database/repository.py) -- nothing here
           invents a value, it only visualizes one.
INPUT:     Plain Python numbers/lists produced by mathematics/*.py or
           database/repository.py history queries.
PROCESSING: Builds `plotly.graph_objects.Figure` objects: an animated
           gauge (`animated_gauge`), a metric-over-time line chart with a
           built-in Plotly "play" animation frame per new point
           (`animated_metric_history`), and a reference-vs-current grouped
           bar chart (`grouped_bar`).
OUTPUT:    `plotly.graph_objects.Figure` instances, rendered by pages/*.py
           via `st.plotly_chart(fig, width="stretch")`.
WHO CALLS IT: pages/overview.py, pages/psi_analyzer.py, pages/mmd_analyzer.py,
              pages/perplexity_analyzer.py, pages/drift_monitor.py.
WHAT IT CALLS: nothing (leaf module, only plotly).
"""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# Light-mode palette for the whole app so every screen uses a bright UI
# while keeping the same professional signal colors for status indicators.
COLOR_PRIMARY = "#7C3AED"
COLOR_SECONDARY = "#06B6D4"
COLOR_WARNING = "#F59E0B"
COLOR_CRITICAL = "#EF4444"
COLOR_SUCCESS = "#10B981"
COLOR_BG = "#F5F7FF"
COLOR_GRID = "rgba(76, 29, 149, 0.12)"

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor=COLOR_BG,
    plot_bgcolor="#FFFFFF",
    font=dict(color="#0F172A", family="Inter, -apple-system, sans-serif"),
    margin=dict(l=30, r=20, t=50, b=30),
    transition=dict(duration=500, easing="cubic-in-out"),
)


def _status_color(value: float, warn_at: float, crit_at: float) -> str:
    if value >= crit_at:
        return COLOR_CRITICAL
    if value >= warn_at:
        return COLOR_WARNING
    return COLOR_SUCCESS


def animated_gauge(value: float, title: str, warn_at: float, crit_at: float, max_value: float | None = None) -> go.Figure:
    """A gauge whose needle animates into place -- used for PSI/MMD/Perplexity
    single-number headline metrics. `max_value` defaults to 1.5x the
    critical threshold so the needle range always makes sense relative to
    the metric's own configured thresholds (never a hard-coded 0-100)."""
    upper = max_value if max_value is not None else round(crit_at * 1.5, 4)
    color = _status_color(value, warn_at, crit_at)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        title={"text": title, "font": {"size": 18, "color": "#0F172A"}},
        number={"font": {"size": 36, "color": color}},
        delta={"reference": warn_at, "increasing": {"color": color}},
        gauge={
            "axis": {"range": [0, upper], "tickcolor": "#475569", "tickfont": {"color": "#475569"}},
            "bar": {"color": color, "thickness": 0.32},
            "bgcolor": "rgba(255,255,255,0.90)",
            "borderwidth": 1,
            "bordercolor": "rgba(148, 163, 184, 0.5)",
            "steps": [
                {"range": [0, warn_at], "color": "rgba(16,185,129,0.10)"},
                {"range": [warn_at, crit_at], "color": "rgba(245,158,11,0.12)"},
                {"range": [crit_at, upper], "color": "rgba(239,68,68,0.10)"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.8, "value": value},
        },
    ))
    fig.update_layout(
        height=300,
        paper_bgcolor="#F8FAFC",
        plot_bgcolor="#F8FAFC",
        margin=dict(l=18, r=18, t=30, b=20),
        font=dict(color="#0F172A", family="Inter, -apple-system, sans-serif"),
    )
    return fig


def animated_metric_history(history: list[float], labels: list[str], title: str, threshold: float | None = None) -> go.Figure:
    """A line chart that plays in as an animation (one Plotly frame added
    per point) so the trend visibly draws itself in when a page loads."""
    if not history:
        fig = go.Figure()
        fig.update_layout(title=f"{title} (no history yet)", height=320, **_LAYOUT_DEFAULTS)
        return fig

    frames = [
        go.Frame(data=[go.Scatter(x=labels[: i + 1], y=history[: i + 1], mode="lines+markers")])
        for i in range(len(history))
    ]
    fig = go.Figure(
        data=[go.Scatter(x=labels[:1], y=history[:1], mode="lines+markers",
                          line=dict(color=COLOR_PRIMARY, width=3), marker=dict(size=8, color=COLOR_SECONDARY),
                          fill="tozeroy", fillcolor="rgba(79,70,229,0.08)")],
        frames=frames,
    )
    if threshold is not None:
        fig.add_hline(y=threshold, line_dash="dash", line_color=COLOR_WARNING,
                       annotation_text="threshold", annotation_position="top left",
                       annotation_font=dict(color="#B45309"))
    fig.update_layout(
        title=title, height=320,
        xaxis=dict(gridcolor=COLOR_GRID, tickfont=dict(color="#475569")),
        yaxis=dict(gridcolor=COLOR_GRID, tickfont=dict(color="#475569")),
        updatemenus=[{
            "type": "buttons", "showactive": False, "y": 1.15, "x": 0,
            "buttons": [{"label": "▶ Play", "method": "animate",
                         "args": [None, {"frame": {"duration": 120, "redraw": True}, "fromcurrent": True}]}],
        }],
        hovermode="x unified",
        **_LAYOUT_DEFAULTS,
    )
    return fig


def grouped_bar(labels: list[str], reference_values: list[float], current_values: list[float],
                 title: str, y_title: str = "Proportion") -> go.Figure:
    """Reference vs. current side-by-side bars (used for PSI bin breakdowns
    and category distributions)."""
    fig = go.Figure(data=[
        go.Bar(name="Reference", x=labels, y=reference_values, marker_color=COLOR_SECONDARY),
        go.Bar(name="Current", x=labels, y=current_values, marker_color=COLOR_PRIMARY),
    ])
    fig.update_layout(title=title, barmode="group", yaxis_title=y_title, height=380,
                       xaxis=dict(gridcolor=COLOR_GRID), yaxis=dict(gridcolor=COLOR_GRID), **_LAYOUT_DEFAULTS)
    return fig


# ---------------------------------------------------------------------------
# Global CSS / small HTML widgets shared by app.py and every page (spec
# section 30: "professional and meaningful" animation -- gradient
# backgrounds, glowing panels, animated borders, hover effects, animated
# counters -- implemented in plain CSS so it costs nothing at runtime and
# never depends on a JS framework).
# ---------------------------------------------------------------------------

GLOBAL_CSS = """
<style>
@keyframes nl-fade-in { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
@keyframes nl-pulse { 0% { box-shadow: 0 0 0 0 rgba(124,58,237,0.42); } 70% { box-shadow: 0 0 0 10px rgba(124,58,237,0); } 100% { box-shadow: 0 0 0 0 rgba(124,58,237,0); } }
@keyframes nl-border-flow { 0% { background-position: 0% 50%; } 100% { background-position: 200% 50%; } }
@keyframes nl-count-up { from { opacity: 0; transform: scale(0.92); } to { opacity: 1; transform: scale(1); } }

.stApp {
    background: linear-gradient(135deg, #f5f3ff 0%, #ecfeff 25%, #eff6ff 55%, #fdf2f8 100%);
    color: #0f172a;
}

html, body, [data-testid="stAppViewContainer"] {
    background: transparent;
    color: #0f172a;
}

.main .block-container {
    background: transparent;
    color: #0f172a;
}

[data-testid="stSidebar"] {
    display: none !important;
}
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}
[data-testid="stSidebarNav"] {
    display: none !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(239,246,255,0.9));
    border-right: 1px solid rgba(124, 58, 237, 0.12);
    box-shadow: inset -1px 0 0 rgba(124,58,237,0.08);
}
section[data-testid="stSidebar"] > div {
    background: transparent;
}

.stRadio > div {
    background: linear-gradient(135deg, rgba(255,255,255,0.86), rgba(237,233,254,0.8));
    border: 1px solid rgba(124,58,237,0.18);
    border-radius: 14px;
    padding: 10px 12px;
    box-shadow: 0 6px 18px rgba(124,58,237,0.06);
}

.nl-nav-heading { color: #64748B; font-size: 0.7rem; font-weight: 800; letter-spacing: 0.14em; margin: 4px 0 9px; }
.nl-main-header { display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; margin-bottom: 2px; }
.nl-brand-title { font-size: 1.8rem; font-weight: 850; }
.nl-brand-subtitle { color: #64748B; font-size: 0.9rem; }
.nl-status-strip { color: #475569; font-size: 0.82rem; margin: 2px 0 18px; }
.nl-main-nav-heading { margin-top: 4px; }
.main .block-container button[kind="secondary"], .main .block-container button[kind="primary"] { min-height: 48px; border-radius: 14px; font-weight: 700; transition: transform 0.18s ease, box-shadow 0.18s ease; }
.main .block-container button[kind="secondary"] { background: rgba(255,255,255,0.72); border: 1px solid rgba(124,58,237,0.16); color: #334155; }
.main .block-container button[kind="secondary"]:hover { transform: translateY(-3px); border-color: rgba(6,182,212,0.55); box-shadow: 0 9px 20px rgba(6,182,212,0.14); }
.main .block-container button[kind="primary"] { background: linear-gradient(100deg, #7C3AED, #06B6D4); border: 0; color: #FFFFFF; box-shadow: 0 9px 20px rgba(124,58,237,0.22); animation: nl-nav-pop 0.35s ease-out both; }
[data-testid="stSidebar"] button[kind="secondary"], [data-testid="stSidebar"] button[kind="primary"] {
    min-height: 42px;
    justify-content: flex-start;
    text-align: left;
    border-radius: 12px;
    margin: 4px 0;
    padding-left: 14px;
    font-weight: 650;
    transition: transform 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
}
[data-testid="stSidebar"] button[kind="secondary"] { background: rgba(255,255,255,0.66); border: 1px solid rgba(124,58,237,0.12); color: #334155; }
[data-testid="stSidebar"] button[kind="secondary"]:hover { transform: translateX(4px); border-color: rgba(6,182,212,0.5); box-shadow: 0 7px 16px rgba(6,182,212,0.13); color: #172554; }
[data-testid="stSidebar"] button[kind="primary"] { background: linear-gradient(100deg, #7C3AED, #06B6D4); border: 0; color: #FFFFFF; box-shadow: 0 8px 18px rgba(124,58,237,0.24); animation: nl-nav-pop 0.35s ease-out both; }
@keyframes nl-nav-pop { from { opacity: 0.5; transform: translateX(-5px); } to { opacity: 1; transform: translateX(0); } }

.nl-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.98), rgba(233, 246, 255, 0.9), rgba(245, 243, 255, 0.95));
    border: 1px solid rgba(124, 58, 237, 0.18);
    border-radius: 20px;
    padding: 18px 20px;
    animation: nl-fade-in 0.5s ease-out both;
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    box-shadow: 0 14px 28px rgba(124, 58, 237, 0.10), 0 4px 12px rgba(6, 182, 212, 0.08);
}
.nl-card:hover { transform: translateY(-3px); border-color: rgba(124,58,237,0.42); box-shadow: 0 18px 34px rgba(124, 58, 237, 0.14); }

.nl-metric-value { font-size: 2.3rem; font-weight: 800; color: #111827; animation: nl-count-up 0.6s ease-out both; }
.nl-metric-label { font-size: 0.8rem; opacity: 0.8; text-transform: uppercase; letter-spacing: 0.07em; color: #4c1d95; }
.nl-metric-sub { font-size: 0.8rem; opacity: 0.74; margin-top: 4px; color: #475569; }

.nl-stats-panel { animation: nl-fade-in 0.55s ease-out both; }
.nl-stat-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 10px 0 14px; }
.nl-stat-card { background: linear-gradient(135deg, rgba(255,255,255,0.98), rgba(236,254,255,0.82)); border: 1px solid rgba(6,182,212,0.24); border-radius: 12px; padding: 12px; box-shadow: 0 8px 18px rgba(6,182,212,0.08); animation: nl-count-up 0.55s ease-out both; }
.nl-stat-card:nth-child(2) { animation-delay: 0.12s; }
.nl-stat-card:nth-child(3) { animation-delay: 0.24s; }
.nl-stat-label { color: #475569; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; }
.nl-stat-value { color: #111827; font-size: 1.45rem; font-weight: 800; margin-top: 3px; }
.nl-formula-line { background: linear-gradient(90deg, rgba(124,58,237,0.08), rgba(6,182,212,0.08)); border-left: 3px solid #7C3AED; border-radius: 0 8px 8px 0; padding: 8px 11px; margin: 7px 0; animation: nl-fade-in 0.45s ease-out both; }
.nl-formula-line code { color: #172554; font-size: 0.82rem; white-space: pre-wrap; }
.nl-threshold-card, .nl-threshold-active { min-height: 82px; border-radius: 12px; padding: 11px; border: 1px solid rgba(148,163,184,0.28); background: rgba(255,255,255,0.7); color: #475569; animation: nl-fade-in 0.45s ease-out both; }
.nl-threshold-active { border: 2px solid #7C3AED; background: linear-gradient(135deg, rgba(124,58,237,0.14), rgba(6,182,212,0.14)); color: #172554; box-shadow: 0 8px 18px rgba(124,58,237,0.15); }
.nl-threshold-card span, .nl-threshold-active span { font-size: 0.78rem; }
.nl-threshold-marker { color: #7C3AED; font-size: 0.62rem; font-weight: 850; letter-spacing: 0.1em; min-height: 13px; }

.nl-badge { display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: 0.72rem; font-weight: 800; letter-spacing: 0.04em; animation: nl-fade-in 0.4s ease-out both; }
.nl-badge-demo { background: linear-gradient(135deg, rgba(253,224,71,0.24), rgba(251,191,36,0.12)); color: #92400E; border: 1px solid rgba(245,158,11,0.4); }
.nl-badge-live { background: linear-gradient(135deg, rgba(16,185,129,0.18), rgba(34,197,94,0.12)); color: #047857; animation: nl-fade-in 0.4s ease-out both, nl-pulse 2.2s infinite; border: 1px solid rgba(16,185,129,0.35); }
.nl-badge-pass { background: linear-gradient(135deg, rgba(16,185,129,0.18), rgba(34,197,94,0.12)); color: #047857; border: 1px solid rgba(16,185,129,0.35); }
.nl-badge-flag { background: linear-gradient(135deg, rgba(251,191,36,0.22), rgba(245, 158, 11, 0.12)); color: #B45309; border: 1px solid rgba(245,158,11,0.35); }
.nl-badge-block { background: linear-gradient(135deg, rgba(248,113,113,0.18), rgba(239,68,68,0.12)); color: #B91C1C; border: 1px solid rgba(239,68,68,0.35); animation: nl-fade-in 0.4s ease-out both, nl-pulse 1.6s infinite; }

.nl-glow-border {
    border-radius: 14px; padding: 2px;
    background: linear-gradient(90deg, #7C3AED, #06B6D4, #EC4899, #7C3AED);
    background-size: 200% 200%; animation: nl-border-flow 4s linear infinite;
}
.nl-glow-border > div { background: rgba(255,255,255,0.96); border-radius: 12px; padding: 16px 20px; }

.nl-title-gradient {
    background: linear-gradient(90deg, #7C3AED, #06B6D4, #EC4899);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-weight: 800;
}

div[data-testid="stForm"], div[data-testid="stExpander"], div[data-testid="stTabs"], div[data-testid="stFileUploader"] {
    background: transparent;
}
</style>
"""


def inject_global_css() -> None:
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def status_badge(text: str, kind: str) -> str:
    """`kind` one of demo|live|pass|flag|block. Returns an HTML snippet;
    caller renders it with st.markdown(..., unsafe_allow_html=True)."""
    return f'<span class="nl-badge nl-badge-{kind}">{text}</span>'


def metric_card(label: str, value: str, sub: str = "", badge_html: str = "") -> str:
    return f"""
    <div class="nl-card">
        <div class="nl-metric-label">{label}</div>
        <div class="nl-metric-value">{value}</div>
        <div class="nl-metric-sub">{sub} {badge_html}</div>
    </div>
    """


def formula_result_card(label: str, formula: str, calculation: str) -> None:
    """Render a consistent formula-first card with a live calculation."""
    st.markdown(
        f"""<div class="nl-formula-line">
        <strong>{label}</strong><br>
        <span>Formula: <code>{formula}</code></span><br>
        <code>{calculation}</code>
        </div>""",
        unsafe_allow_html=True,
    )

def function_curve_chart(
    x_values: list[float], y_values: list[float], title: str, x_label: str, y_label: str,
    point_x: list[float] | None = None, point_y: list[float] | None = None,
    point_text: list[str] | None = None, point_label: str = "live values",
) -> go.Figure:
    """Plot the shape of a formula as y = f(x), optionally marking real
    computed (x, y) points on top of the theoretical curve so a viewer can
    see exactly where their live numbers fall on it."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_values, y=y_values, mode="lines", name="f(x)",
        line=dict(color=COLOR_PRIMARY, width=3),
        fill="tozeroy", fillcolor="rgba(124,58,237,0.08)",
        hovertemplate=f"{x_label}=%{{x:.4f}}<br>{y_label}=%{{y:.4f}}<extra></extra>",
        showlegend=False,
    ))
    if point_x:
        fig.add_trace(go.Scatter(
            x=point_x, y=point_y, mode="markers", name=point_label,
            marker=dict(size=11, color=COLOR_WARNING, line=dict(width=1.5, color="white")),
            text=point_text,
            hovertemplate="%{text}<br>" + f"{x_label}=%{{x:.4f}}<br>{y_label}=%{{y:.4f}}<extra></extra>" if point_text
            else f"{x_label}=%{{x:.4f}}<br>{y_label}=%{{y:.4f}}<extra></extra>",
        ))
    fig.update_layout(
        title=title, height=320, showlegend=bool(point_x),
        xaxis=dict(title=x_label, gridcolor=COLOR_GRID, tickfont=dict(color="#475569"), zeroline=True, zerolinecolor=COLOR_GRID),
        yaxis=dict(title=y_label, gridcolor=COLOR_GRID, tickfont=dict(color="#475569"), zeroline=True, zerolinecolor=COLOR_GRID),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def threshold_band_cards(title: str, bands: list[tuple[str, str, bool]]) -> None:
    """Show all configured bands and highlight the band matched by the live result."""
    st.markdown(f"**{title}**")
    columns = st.columns(len(bands))
    for column, (label, meaning, active) in zip(columns, bands):
        state = "nl-threshold-active" if active else "nl-threshold-card"
        marker = "CURRENT" if active else ""
        column.markdown(
            f"""<div class="{state}">
            <div class="nl-threshold-marker">{marker}</div>
            <strong>{label}</strong><br><span>{meaning}</span>
            </div>""",
            unsafe_allow_html=True,
        )
def quality_donut(quality_score: float, decision: str) -> go.Figure:
    """A donut showing the composite quality_score with the gate decision
    as the center label -- used on the Output Gate page."""
    color = {"PASS": COLOR_SUCCESS, "FLAG": COLOR_WARNING, "BLOCK": COLOR_CRITICAL}.get(decision, COLOR_PRIMARY)
    fig = go.Figure(go.Pie(
        values=[quality_score, max(0.0, 1.0 - quality_score)],
        hole=0.72, marker_colors=[color, "rgba(255,255,255,0.06)"],
        textinfo="none", sort=False, direction="clockwise",
    ))
    fig.add_annotation(text=f"<b>{decision}</b><br>{quality_score:.2f}", showarrow=False, font=dict(size=20, color=color))
    fig.update_layout(height=260, showlegend=False, **_LAYOUT_DEFAULTS)
    return fig
