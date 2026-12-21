"""
FILE:      database/models.py
PURPOSE:   SQLAlchemy ORM models for every table required by the spec
           (section 30): requests, embeddings, distribution_snapshots,
           psi_results, mmd_results, model_outputs, token_metrics,
           perplexity_results, output_gate_results, alerts, system_config.
INPUT:     n/a (schema definitions).
PROCESSING: Declarative SQLAlchemy classes with foreign keys, timestamps,
           and indexes on frequently-queried columns.
OUTPUT:    `Base.metadata` used by database/database.py to create the SQLite
           schema on first run.
WHO CALLS IT: database/database.py (create_all), database/repository.py
              (all CRUD), graph/*.py agents (indirectly, via repository.py).
WHAT IT CALLS: nothing (leaf module; only SQLAlchemy).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import String, DateTime, Integer, Float, JSON, ForeignKey, Index, Boolean
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Request(Base):
    """One tracked analysis request (spec section 29: Input Tracking)."""
    __tablename__ = "requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, default="local-session")
    user_query: Mapped[str] = mapped_column(String(2000), nullable=False)
    input_length: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    intent: Mapped[str | None] = mapped_column(String(32), nullable=True)       # INPUT_ANALYSIS | RAG | OUTPUT_ANALYSIS | FULL_ANALYSIS
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="current")  # "reference" | "current"
    psi_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    mmd_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    perplexity: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    gate_decision: Mapped[str] = mapped_column(String(16), nullable=False, default="PASS")  # PASS | FLAG | BLOCK
    final_status: Mapped[str] = mapped_column(String(16), nullable=False, default="PASS")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    embeddings: Mapped[list["Embedding"]] = relationship(back_populates="request", cascade="all, delete-orphan")
    model_outputs: Mapped[list["ModelOutput"]] = relationship(back_populates="request", cascade="all, delete-orphan")

    __table_args__ = (Index("ix_requests_source_created_at", "source", "created_at"),)


class Embedding(Base):
    """A stored embedding vector (JSON-serialized list of floats -- SQLite
    has no native array/vector column type)."""
    __tablename__ = "embeddings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    request_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("requests.id"), nullable=True, index=True)
    source_text: Mapped[str] = mapped_column(String(2000), nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    vector: Mapped[list] = mapped_column(JSON, nullable=False)
    vector_norm: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    request: Mapped["Request"] = relationship(back_populates="embeddings")


class DistributionSnapshot(Base):
    """A point-in-time snapshot of category counts for reference/current data."""
    __tablename__ = "distribution_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    source: Mapped[str] = mapped_column(String(16), nullable=False, index=True)  # "reference" | "current"
    category_counts: Mapped[dict] = mapped_column(JSON, nullable=False)
    total_records: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class PSIResult(Base):
    __tablename__ = "psi_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    feature_name: Mapped[str] = mapped_column(String(64), nullable=False, default="category")
    psi_value: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    bin_details: Mapped[list] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class MMDResult(Base):
    __tablename__ = "mmd_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    mmd_squared: Mapped[float] = mapped_column(Float, nullable=False)
    mmd: Mapped[float] = mapped_column(Float, nullable=False)
    gamma: Mapped[float] = mapped_column(Float, nullable=False)
    sample_size_reference: Mapped[int] = mapped_column(Integer, nullable=False)
    sample_size_current: Mapped[int] = mapped_column(Integer, nullable=False)
    drift_status: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class ModelOutput(Base):
    """The text a provider (Demo or real LLM) produced for a request."""
    __tablename__ = "model_outputs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    request_id: Mapped[str] = mapped_column(String(36), ForeignKey("requests.id"), nullable=False, index=True)
    output_text: Mapped[str] = mapped_column(String(4000), nullable=False)
    provider: Mapped[str] = mapped_column(String(16), nullable=False, default="demo")  # "demo" | "real"
    is_live: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    request: Mapped["Request"] = relationship(back_populates="model_outputs")
    token_metrics: Mapped[list["TokenMetric"]] = relationship(back_populates="model_output", cascade="all, delete-orphan")


class TokenMetric(Base):
    __tablename__ = "token_metrics"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_output_id: Mapped[str] = mapped_column(String(36), ForeignKey("model_outputs.id"), nullable=False, index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    token: Mapped[str] = mapped_column(String(64), nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    logprob: Mapped[float] = mapped_column(Float, nullable=False)

    model_output: Mapped["ModelOutput"] = relationship(back_populates="token_metrics")


class PerplexityResult(Base):
    __tablename__ = "perplexity_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_output_id: Mapped[str] = mapped_column(String(36), ForeignKey("model_outputs.id"), nullable=False, unique=True)
    perplexity: Mapped[float] = mapped_column(Float, nullable=False)
    avg_logprob: Mapped[float] = mapped_column(Float, nullable=False)
    n_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    predictability: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class OutputGateResult(Base):
    __tablename__ = "output_gate_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    request_id: Mapped[str] = mapped_column(String(36), ForeignKey("requests.id"), nullable=False, unique=True)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)  # PASS | FLAG | BLOCK
    triggered_rules: Mapped[list] = mapped_column(JSON, nullable=False)
    signals: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    alert_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    # INPUT_DRIFT_ALERT | DISTRIBUTION_SHIFT_ALERT | LOW_PREDICTABILITY_WARNING | OUTPUT_BLOCKED | SYSTEM_ERROR
    severity: Mapped[str] = mapped_column(String(16), nullable=False)  # info | warning | critical
    metric: Mapped[str] = mapped_column(String(32), nullable=False)
    current_value: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    explanation: Mapped[str] = mapped_column(String(1000), nullable=False)
    related_request_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("requests.id"), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="open")  # open | acknowledged | resolved
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class SystemConfig(Base):
    """Key/value store for configurable thresholds (PSI/MMD/perplexity
    bands, gate thresholds) so they can be tuned without a code change."""
    __tablename__ = "system_config"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON, nullable=False)
    description: Mapped[str | None] = mapped_column(String(255), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
