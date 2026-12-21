"""
FILE:      config.py
PURPOSE:   Central, environment-driven configuration. No secrets or API
           keys are ever hard-coded here (spec section 43) -- everything
           sensitive comes from `.env` (see .env.example).
INPUT:     Environment variables (loaded from `.env` via python-dotenv).
PROCESSING: Reads each variable with a safe, non-secret default.
OUTPUT:    Module-level constants imported by every other package.
WHO CALLS IT: database/database.py, langchain/rag.py, graph/*.py,
              services/*.py, app.py.
WHAT IT CALLS: python-dotenv (load_dotenv).
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()  # loads variables from a local .env file if present; never overwrites real env vars that are already set

# --- Database ---
DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///neurolens.db")

# --- Embeddings ---
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- LLM provider ---
# "demo" (default, no key needed, always works) or "real" (uses LLM_API_KEY
# via LangChain's provider integrations). Never assume "real" without a key.
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "demo")
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")

# --- RAG ---
RAG_DOCUMENTS_DIR: str = os.getenv("RAG_DOCUMENTS_DIR", os.path.join(os.path.dirname(__file__), "data", "documents"))
RAG_CHUNK_SIZE: int = int(os.getenv("RAG_CHUNK_SIZE", "500"))
RAG_CHUNK_OVERLAP: int = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))
RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "3"))

# --- Sample data ---
REFERENCE_DATA_PATH: str = os.getenv("REFERENCE_DATA_PATH", os.path.join(os.path.dirname(__file__), "data", "reference.csv"))
CURRENT_DATA_PATH: str = os.getenv("CURRENT_DATA_PATH", os.path.join(os.path.dirname(__file__), "data", "current.csv"))

# --- Configurable thresholds (spec sections 16, 17, 22, 23) ---
PSI_THRESHOLDS: dict = {"low_max": 0.10, "moderate_max": 0.25}
MMD_THRESHOLDS: dict = {"normal_max": 0.05, "warning_max": 0.15}
PERPLEXITY_THRESHOLDS: dict = {"low_max": 10.0, "medium_max": 50.0}
OUTPUT_GATE_THRESHOLDS: dict = {
    "psi_flag": 0.10, "psi_block": 0.25,
    "mmd_flag": 0.05, "mmd_block": 0.15,
    "perplexity_flag": 30.0, "perplexity_block": 80.0,
    "quality_score_flag": 0.6, "quality_score_block": 0.35,
}

APP_TITLE: str = "NeuroLens AI — Black Box AI Debugging & Distribution Monitoring"
