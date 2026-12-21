"""
FILE:      services/monitoring.py
PURPOSE:   Compute PSI/MMD between the bundled reference.csv and current.csv
           samples (or a supplied pair of samples) and persist + alert on
           the result. This is what pages/drift_monitor.py and
           graph/input_agent.py both call so the calculation happens in
           exactly one place.
INPUT:     Two pandas DataFrames (reference, current) with a `category`
           column and a numeric `value` column, or paths to CSV files.
PROCESSING: mathematics.psi.calculate_psi_categorical on `category`,
           mathematics.mmd.calculate_mmd on embeddings of the `query` column.
OUTPUT:    A dict with the PSI result, MMD result, and any alert IDs raised.
WHO CALLS IT: graph/input_agent.py, pages/drift_monitor.py, pages/overview.py.
WHAT IT CALLS: mathematics/psi.py, mathematics/mmd.py,
              services/embedding_service.py, services/alert_service.py,
              database/repository.py.
"""
from __future__ import annotations

import pandas as pd

import config
from mathematics import psi as psi_engine
from mathematics import mmd as mmd_engine
from services.embedding_service import EmbeddingService
from services import alert_service
from database import repository


def load_reference_and_current(reference_path: str | None = None, current_path: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = pd.read_csv(reference_path or config.REFERENCE_DATA_PATH)
    cur = pd.read_csv(current_path or config.CURRENT_DATA_PATH)
    required = {"query", "category", "value"}
    for name, df in (("reference", ref), ("current", cur)):
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name} data is missing required column(s): {sorted(missing)}")
        if df.empty:
            raise ValueError(f"{name} data must not be empty")
    return ref, cur


def get_uploaded_reference_and_current(session_state) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Return the user-uploaded (reference, current) pair from the Input Drift Monitor
    only if BOTH were uploaded; otherwise (None, None) -- no bundled-sample fallback."""
    reference_df = session_state.get("drift_reference_df")
    current_df = session_state.get("drift_current_df")
    if reference_df is None or current_df is None:
        return None, None
    return reference_df, current_df


def run_drift_analysis(reference_df: pd.DataFrame, current_df: pd.DataFrame, persist: bool = True, raise_alerts: bool = True) -> dict:
    """Compute PSI (on `category`) and MMD (on embeddings of `query`)
    between two samples, optionally persisting results and raising alerts."""
    psi_result = psi_engine.calculate_psi_categorical(
        reference_df["category"].tolist(), current_df["category"].tolist(), thresholds=config.PSI_THRESHOLDS,
    )

    engine = EmbeddingService()
    ref_vectors = engine.embed(reference_df["query"].tolist()).vectors
    cur_vectors = engine.embed(current_df["query"].tolist()).vectors
    mmd_result = mmd_engine.calculate_mmd(ref_vectors, cur_vectors, thresholds=config.MMD_THRESHOLDS)

    alerts_raised = []
    if persist:
        repository.save_psi_result(psi_result.psi, psi_result.risk_level, [b.__dict__ for b in psi_result.bins])
        repository.save_mmd_result(mmd_result.mmd_squared, mmd_result.mmd, mmd_result.gamma, mmd_result.m, mmd_result.n, mmd_result.drift_status)
        repository.save_distribution_snapshot("reference", reference_df["category"].value_counts().to_dict(), len(reference_df))
        repository.save_distribution_snapshot("current", current_df["category"].value_counts().to_dict(), len(current_df))

    if raise_alerts:
        a1 = alert_service.raise_input_drift_alert(psi_result.psi, config.OUTPUT_GATE_THRESHOLDS["psi_flag"])
        a2 = alert_service.raise_distribution_shift_alert(mmd_result.mmd, config.OUTPUT_GATE_THRESHOLDS["mmd_flag"])
        alerts_raised = [a for a in (a1, a2) if a]

    return {"psi_result": psi_result, "mmd_result": mmd_result, "alerts_raised": alerts_raised, "embedding_backend": engine.backend}
