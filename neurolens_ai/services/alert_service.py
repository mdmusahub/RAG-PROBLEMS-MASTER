"""
FILE:      services/alert_service.py
PURPOSE:   Turn a threshold breach into a persisted Alert row (spec
           section 23's rule engine feeds this).
INPUT:     A metric name/value/threshold plus an explanation string.
PROCESSING: Pure "does this breach warrant an alert" functions, kept
           separate from persistence so they're easy to unit test; the
           `raise_*` functions additionally write to the database.
OUTPUT:    Alert IDs (str) or None when no alert was warranted.
WHO CALLS IT: graph/output_gate.py, services/monitoring.py, pages/alert_center.py.
WHAT IT CALLS: database/repository.py.
"""
from __future__ import annotations

from database import repository


def raise_input_drift_alert(psi_value: float, threshold: float) -> str | None:
    if psi_value < threshold:
        return None
    return repository.create_alert(
        alert_type="INPUT_DRIFT_ALERT", severity="warning", metric="psi",
        current_value=psi_value, threshold=threshold,
        explanation=f"PSI reached {psi_value:.4f}, at or above the drift threshold of {threshold}.",
    )


def raise_distribution_shift_alert(mmd_value: float, threshold: float) -> str | None:
    if mmd_value < threshold:
        return None
    return repository.create_alert(
        alert_type="DISTRIBUTION_SHIFT_ALERT", severity="critical", metric="mmd",
        current_value=mmd_value, threshold=threshold,
        explanation=f"MMD reached {mmd_value:.4f}, at or above the distribution-shift threshold of {threshold}.",
    )


def raise_low_predictability_warning(perplexity_value: float, threshold: float) -> str | None:
    if perplexity_value < threshold:
        return None
    return repository.create_alert(
        alert_type="LOW_PREDICTABILITY_WARNING", severity="warning", metric="perplexity",
        current_value=perplexity_value, threshold=threshold,
        explanation=f"Perplexity reached {perplexity_value:.2f}, above the low-predictability threshold of {threshold}.",
    )


def raise_output_blocked_alert(decision: str, reasons: list[str], request_id: str | None = None) -> str | None:
    if decision not in ("FLAG", "BLOCK"):
        return None
    return repository.create_alert(
        alert_type="OUTPUT_BLOCKED", severity="critical" if decision == "BLOCK" else "warning", metric="gate_decision",
        current_value=1.0, threshold=0.0, explanation=f"Output gate returned {decision}: " + "; ".join(reasons),
        related_request_id=request_id,
    )


def raise_system_error_alert(message: str) -> str:
    return repository.create_alert(
        alert_type="SYSTEM_ERROR", severity="critical", metric="system", current_value=1.0, threshold=0.0,
        explanation=message,
    )
