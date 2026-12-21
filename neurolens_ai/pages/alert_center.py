"""
FILE:      pages/alert_center.py
PURPOSE:   Alert Center (spec section 24): lists every alert the rule
           engine has raised (INPUT_DRIFT_ALERT, DISTRIBUTION_SHIFT_ALERT,
           LOW_PREDICTABILITY_WARNING, OUTPUT_BLOCKED, SYSTEM_ERROR), lets
           the operator filter by status and acknowledge/resolve them.
INPUT:     None (reads from the `alerts` table).
PROCESSING: database/repository.list_alerts / update_alert_status /
           count_open_alerts.
OUTPUT:    Streamlit UI: a filterable, animated alert feed.
WHO CALLS IT: app.py.
WHAT IT CALLS: database/repository.py, visualization/charts.py.
"""
from __future__ import annotations

import streamlit as st

from database import repository
from visualization.charts import status_badge

_SEVERITY_TO_KIND = {"critical": "block", "warning": "flag", "info": "pass"}


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">🔔 Alert Center</h1>', unsafe_allow_html=True)
    st.caption("Every alert the Output Gate's rule engine has raised, in one place.")

    try:
        open_count = repository.count_open_alerts()
    except Exception as exc:
        st.error(f"Could not connect to the database: {exc}")
        return

    st.metric("Open alerts", open_count)

    status_filter = st.selectbox("Filter by status", ["all", "open", "acknowledged", "resolved"])
    try:
        alerts = repository.list_alerts(status=None if status_filter == "all" else status_filter, limit=100)
    except Exception as exc:
        st.error(f"Could not load alerts: {exc}")
        return

    if not alerts:
        st.info("No alerts match this filter yet. Run the Drift Monitor, PSI/MMD analyzers, or Output Gate to generate real alerts.")
        return

    for alert in alerts:
        kind = _SEVERITY_TO_KIND.get(alert["severity"], "flag")
        with st.container():
            st.markdown(
                f"""<div class="nl-card">
                <b>{alert['alert_type']}</b> {status_badge(alert['severity'].upper(), kind)}
                <span style="float:right; opacity:0.6;">{alert['created_at'].strftime('%Y-%m-%d %H:%M:%S')}</span>
                <br/><span style="opacity:0.85;">{alert['explanation']}</span>
                <br/><span style="opacity:0.6; font-size:0.82rem;">metric: {alert['metric']} = {alert['current_value']:.4f} (threshold {alert['threshold']:.4f}) · status: {alert['status']}</span>
                </div>""",
                unsafe_allow_html=True,
            )
            cols = st.columns([1, 1, 6])
            if alert["status"] != "acknowledged" and cols[0].button("Acknowledge", key=f"ack_{alert['id']}"):
                repository.update_alert_status(alert["id"], "acknowledged")
                st.rerun()
            if alert["status"] != "resolved" and cols[1].button("Resolve", key=f"res_{alert['id']}"):
                repository.update_alert_status(alert["id"], "resolved")
                st.rerun()
            st.markdown("###")
