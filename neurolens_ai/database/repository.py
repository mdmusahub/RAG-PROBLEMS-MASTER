"""
FILE:      database/repository.py
PURPOSE:   Thin CRUD helpers over database/models.py so the rest of the app
           (graph/*.py agents, services/*.py, pages/*.py) never writes raw
           SQLAlchemy queries directly.
INPUT:     Plain Python values / dataclasses from mathematics/*.py results.
PROCESSING: Wraps each insert/query in a `get_session()` context manager.
OUTPUT:    Persisted rows, or plain dicts/lists for the UI to render.
WHO CALLS IT: graph/*.py, services/*.py, pages/*.py.
WHAT IT CALLS: database/database.py (get_session), database/models.py.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select, func

from database.database import get_session
from database.models import (
    Request, Embedding, DistributionSnapshot, PSIResult, MMDResult,
    ModelOutput, TokenMetric, PerplexityResult, OutputGateResult, Alert, SystemConfig,
)


# ---- requests ----

def create_request(**fields) -> str:
    with get_session() as db:
        req = Request(**fields)
        db.add(req)
        db.flush()
        return req.id


def update_request(request_id: str, **fields) -> None:
    with get_session() as db:
        req = db.get(Request, request_id)
        if req is None:
            return
        for k, v in fields.items():
            setattr(req, k, v)


def list_requests(limit: int = 100, source: str | None = None) -> list[dict]:
    with get_session() as db:
        stmt = select(Request).order_by(Request.created_at.desc()).limit(limit)
        if source:
            stmt = stmt.where(Request.source == source)
        rows = db.scalars(stmt).all()
        return [_request_to_dict(r) for r in rows]


def _request_to_dict(r: Request) -> dict:
    return {
        "id": r.id, "user_query": r.user_query, "input_length": r.input_length,
        "intent": r.intent, "category": r.category, "source": r.source,
        "psi_score": r.psi_score, "mmd_score": r.mmd_score, "perplexity": r.perplexity,
        "quality_score": r.quality_score, "gate_decision": r.gate_decision,
        "final_status": r.final_status, "created_at": r.created_at,
    }


# ---- embeddings ----

def save_embedding(*, request_id: str | None, source_text: str, model_name: str,
                    vector: list[float], vector_norm: float) -> str:
    with get_session() as db:
        emb = Embedding(request_id=request_id, source_text=source_text, model_name=model_name,
                         dimension=len(vector), vector=vector, vector_norm=vector_norm)
        db.add(emb)
        db.flush()
        return emb.id


# ---- distribution snapshots ----

def save_distribution_snapshot(source: str, category_counts: dict, total_records: int) -> str:
    with get_session() as db:
        snap = DistributionSnapshot(source=source, category_counts=category_counts, total_records=total_records)
        db.add(snap)
        db.flush()
        return snap.id


# ---- psi / mmd results ----

def save_psi_result(psi_value: float, risk_level: str, bin_details: list, feature_name: str = "category") -> str:
    with get_session() as db:
        row = PSIResult(psi_value=psi_value, risk_level=risk_level, bin_details=bin_details, feature_name=feature_name)
        db.add(row)
        db.flush()
        return row.id


def save_mmd_result(mmd_squared: float, mmd: float, gamma: float, sample_size_reference: int,
                     sample_size_current: int, drift_status: str) -> str:
    with get_session() as db:
        row = MMDResult(mmd_squared=mmd_squared, mmd=mmd, gamma=gamma,
                         sample_size_reference=sample_size_reference, sample_size_current=sample_size_current,
                         drift_status=drift_status)
        db.add(row)
        db.flush()
        return row.id


def psi_history(limit: int = 50) -> list[dict]:
    with get_session() as db:
        rows = db.scalars(select(PSIResult).order_by(PSIResult.created_at.desc()).limit(limit)).all()
        return [{"psi": r.psi_value, "risk_level": r.risk_level, "created_at": r.created_at} for r in reversed(rows)]


def mmd_history(limit: int = 50) -> list[dict]:
    with get_session() as db:
        rows = db.scalars(select(MMDResult).order_by(MMDResult.created_at.desc()).limit(limit)).all()
        return [{"mmd": r.mmd, "drift_status": r.drift_status, "created_at": r.created_at} for r in reversed(rows)]


# ---- model outputs / tokens / perplexity ----

def save_model_output(request_id: str, output_text: str, provider: str, is_live: bool) -> str:
    with get_session() as db:
        row = ModelOutput(request_id=request_id, output_text=output_text, provider=provider, is_live=is_live)
        db.add(row)
        db.flush()
        return row.id


def save_token_metrics(model_output_id: str, tokens: list[dict]) -> None:
    with get_session() as db:
        for i, t in enumerate(tokens):
            db.add(TokenMetric(model_output_id=model_output_id, position=i, token=t["token"],
                                probability=t["probability"], logprob=t["logprob"]))


def save_perplexity_result(model_output_id: str, perplexity: float, avg_logprob: float,
                            n_tokens: int, predictability: str) -> str:
    with get_session() as db:
        row = PerplexityResult(model_output_id=model_output_id, perplexity=perplexity,
                                avg_logprob=avg_logprob, n_tokens=n_tokens, predictability=predictability)
        db.add(row)
        db.flush()
        return row.id


# ---- output gate ----

def save_output_gate_result(request_id: str, decision: str, triggered_rules: list, signals: dict) -> str:
    with get_session() as db:
        row = OutputGateResult(request_id=request_id, decision=decision, triggered_rules=triggered_rules, signals=signals)
        db.add(row)
        db.flush()
        return row.id


# ---- alerts ----

def create_alert(alert_type: str, severity: str, metric: str, current_value: float,
                  threshold: float, explanation: str, related_request_id: str | None = None) -> str:
    with get_session() as db:
        row = Alert(alert_type=alert_type, severity=severity, metric=metric, current_value=current_value,
                     threshold=threshold, explanation=explanation, related_request_id=related_request_id)
        db.add(row)
        db.flush()
        return row.id


def list_alerts(status: str | None = None, limit: int = 100) -> list[dict]:
    with get_session() as db:
        stmt = select(Alert).order_by(Alert.created_at.desc()).limit(limit)
        if status:
            stmt = stmt.where(Alert.status == status)
        rows = db.scalars(stmt).all()
        return [{
            "id": a.id, "alert_type": a.alert_type, "severity": a.severity, "metric": a.metric,
            "current_value": a.current_value, "threshold": a.threshold, "explanation": a.explanation,
            "status": a.status, "created_at": a.created_at,
        } for a in rows]


def update_alert_status(alert_id: str, status: str) -> None:
    with get_session() as db:
        alert = db.get(Alert, alert_id)
        if alert is not None:
            alert.status = status


def count_open_alerts() -> int:
    with get_session() as db:
        return db.scalar(select(func.count()).select_from(Alert).where(Alert.status == "open")) or 0


# ---- dashboard aggregates ----

def dashboard_summary() -> dict:
    with get_session() as db:
        total_requests = db.scalar(select(func.count()).select_from(Request)) or 0
        today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        requests_today = db.scalar(select(func.count()).select_from(Request).where(Request.created_at >= today_start)) or 0
        avg_psi = db.scalar(select(func.avg(PSIResult.psi_value))) or 0.0
        avg_mmd = db.scalar(select(func.avg(MMDResult.mmd))) or 0.0
        avg_perplexity = db.scalar(select(func.avg(PerplexityResult.perplexity))) or 0.0
        blocked = db.scalar(select(func.count()).select_from(Request).where(Request.gate_decision == "BLOCK")) or 0
        rag_queries = db.scalar(select(func.count()).select_from(Request).where(Request.intent == "RAG")) or 0
        active_alerts = db.scalar(select(func.count()).select_from(Alert).where(Alert.status == "open")) or 0

        return {
            "total_requests": total_requests, "requests_today": requests_today,
            "avg_psi": float(avg_psi), "avg_mmd": float(avg_mmd), "avg_perplexity": float(avg_perplexity),
            "blocked_outputs": blocked, "rag_queries": rag_queries, "active_alerts": active_alerts,
        }


# ---- system config ----

def get_config(key: str, default=None):
    with get_session() as db:
        row = db.get(SystemConfig, key)
        return row.value if row is not None else default


def set_config(key: str, value, description: str | None = None) -> None:
    with get_session() as db:
        row = db.get(SystemConfig, key)
        if row is None:
            db.add(SystemConfig(key=key, value=value, description=description))
        else:
            row.value = value
            if description:
                row.description = description
