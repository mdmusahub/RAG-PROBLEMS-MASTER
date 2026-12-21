# NeuroLens AI — Black Box AI Debugging & Distribution Monitoring Platform

A single Python + Streamlit application that opens up the "black box" of an
AI system: it detects when incoming data has drifted from what a model was
built for (PSI, MMD), measures how predictable a model's own output was
(logprobs, perplexity), answers questions about all of this using a real
LangChain RAG pipeline, and ties every signal together in an explainable
rule-based Output Gate — all orchestrated by a real LangGraph workflow, all
visualized with animated Plotly charts (including an interactive 3D system
pipeline), and all backed by real mathematics with no fabricated numbers.

## Table of contents

1. [Overview](#1-overview)
2. [The problem this solves](#2-the-problem-this-solves)
3. [Technology stack](#3-technology-stack)
4. [Project structure](#4-project-structure)
5. [Architecture & data flow](#5-architecture--data-flow)
6. [The LangGraph workflow](#6-the-langgraph-workflow)
7. [The LangChain RAG pipeline](#7-the-langchain-rag-pipeline)
8. [The mathematics engine](#8-the-mathematics-engine)
9. [Database schema](#9-database-schema)
10. [Page-by-page guide](#10-page-by-page-guide)
11. [Demo Mode vs. Real / Live Mode](#11-demo-mode-vs-real--live-mode)
12. [The Output Gate rule engine](#12-the-output-gate-rule-engine)
13. [The 3D pipeline visualization](#13-the-3d-pipeline-visualization)
14. [Installation](#14-installation)
15. [Configuration (.env)](#15-configuration-env)
16. [Running the app](#16-running-the-app)
17. [Running the tests](#17-running-the-tests)
18. [Sample data](#18-sample-data)
19. [Error handling philosophy](#19-error-handling-philosophy)
20. [Animation & UI design](#20-animation--ui-design)
21. [Extending the project](#21-extending-the-project)
22. [Performance notes](#22-performance-notes)
23. [Security notes](#23-security-notes)
24. [Troubleshooting](#24-troubleshooting)
25. [Known limitations](#25-known-limitations)
26. [Credits & license](#26-credits--license)

---

## 1. Overview

NeuroLens AI is a teaching-grade, production-styled observability platform
for AI systems. It is built entirely on **one** technology stack — Python,
Streamlit, LangChain, LangGraph, sentence-transformers, FAISS, NumPy/
Pandas/SciPy/scikit-learn, Plotly, and SQLite — with **no** separate
frontend/backend split and **no** React/Node/FastAPI/Flask/Django anywhere
in the codebase.

Every number the UI shows is either:
- a **real calculation**, traceable to a specific function in `mathematics/`, or
- **clearly labeled SIMULATED / DEMO**, when a real value isn't available
  (e.g. a provider that doesn't expose token-level logprobs).

Nothing is ever silently faked or mislabeled.

## 2. The problem this solves

Modern AI systems are often a "black box": you can see what goes in and
what comes out, but not *why* the output looks the way it does, or *whether
the world has changed* since the system was built. NeuroLens AI tackles
this "Black Box Debugging Wall" with concrete, computable signals:

- **Has the input changed?** → Population Stability Index (PSI) on
  categorical distributions, Maximum Mean Discrepancy (MMD) on embeddings.
- **How confident was the model in its own output?** → per-token
  log-probabilities and perplexity.
- **Should this output be trusted?** → a rule-based Output Gate that
  combines all of the above into PASS / FLAG / BLOCK, with human-readable
  reasons.
- **How do I ask questions about all of this?** → a real Retrieval-
  Augmented Generation (RAG) pipeline over a small knowledge base
  explaining every formula the app uses.

## 3. Technology stack

| Concern | Technology |
|---|---|
| UI | Streamlit |
| AI orchestration | LangChain (RAG) + LangGraph (agent workflow) |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`), with a deterministic lexical fallback |
| Vector search | FAISS, with a NumPy cosine-similarity fallback |
| Math | NumPy, Pandas, SciPy, scikit-learn (PCA for 3D projection) |
| Visualization | Plotly (2D **and** 3D — no Three.js, no React Three Fiber) |
| Database | SQLite via SQLAlchemy |
| Configuration | python-dotenv |
| Tests | pytest |

**Explicitly not used anywhere in this project:** React, React Native,
Next.js, Node.js, Express, NestJS, FastAPI, Flask, Django, Java, Spring
Boot, Angular, Vue, TypeScript/JavaScript application frameworks,
Three.js, or React Three Fiber.

## 4. Project structure

```
neurolens_ai/
├── app.py                      # single Streamlit entry point + sidebar router
├── config.py                   # env-driven configuration (no hard-coded secrets)
├── graph/                      # LangGraph workflow (real StateGraph, not if/else)
│   ├── state.py                # NeuroLensState TypedDict
│   ├── supervisor.py           # routes a query to a workflow
│   ├── input_agent.py          # PSI / MMD / statistics / cosine / euclidean
│   ├── rag_agent.py            # delegates to langchain/rag.py
│   ├── output_agent.py         # generation + logprobs + perplexity
│   ├── output_gate.py          # the rule engine (PASS/FLAG/BLOCK)
│   └── graph_builder.py        # wires it all into a compiled graph
├── langchain/
│   └── rag.py                  # the ENTIRE RAG pipeline in one file, by design
├── mathematics/                # pure, framework-free, independently testable math
│   ├── probability.py, statistics.py, euclidean.py, cosine.py
│   ├── psi.py, mmd.py, perplexity.py
├── database/
│   ├── database.py             # SQLite engine/session setup
│   ├── models.py                # 10 SQLAlchemy tables
│   └── repository.py           # all CRUD, nothing else touches SQL directly
├── visualization/
│   ├── charts.py                # gauges, animated line charts, global CSS
│   ├── distributions.py         # PSI bin charts, continuous overlays
│   ├── embedding_3d.py          # PCA -> interactive 3D scatter
│   └── pipeline_3d.py           # the animated 3D system pipeline
├── services/
│   ├── monitoring.py, embedding_service.py, alert_service.py
├── pages/                       # one module per page, each exposing render()
│   ├── overview.py, drift_monitor.py, psi_analyzer.py, mmd_analyzer.py,
│   │   embedding_explorer.py, rag_explorer.py, logprob_analyzer.py,
│   │   perplexity_analyzer.py, output_gate.py, alert_center.py
├── data/
│   ├── reference.csv, current.csv     # real, verifiable distribution shift
│   └── documents/*.txt                # RAG knowledge base
├── tests/                       # pytest suite, one file per math/graph concern
├── conftest.py                   # ensures the project root is importable
├── .env.example
├── requirements.txt
└── README.md
```

## 5. Architecture & data flow

```
USER → STREAMLIT (pages/*.py) → LANGGRAPH (graph/graph_builder.py)
         → SUPERVISOR (keyword-based routing, real logic)
             → INPUT AGENT   → mathematics/{psi,mmd,statistics,cosine,euclidean}.py
             → RAG AGENT     → langchain/rag.py → FAISS / EMBEDDINGS → LLM (demo or real)
             → OUTPUT AGENT  → LLM (demo or real) → mathematics/perplexity.py
         → OUTPUT GATE (graph/output_gate.py) → rule engine → alerts + DB
         → DATABASE (SQLite, 10 tables)
```

Every arrow above is a real function call, not a diagram drawn for
appearances — see `visualization/pipeline_3d.py`'s `EDGES` list, which is
literally this same list, rendered.

## 6. The LangGraph workflow

`graph/graph_builder.py` builds a real `langgraph.graph.StateGraph`:
- **Nodes**: `supervisor`, `input_agent`, `rag_agent`, `output_agent`, `output_gate`.
- **Conditional edges**: the supervisor's node sets `state["workflow"]`
  (`INPUT_ANALYSIS | RAG | OUTPUT_ANALYSIS | FULL_ANALYSIS`), and routing
  functions (`_route_from_supervisor`, `_route_from_input_agent`,
  `_route_from_rag_agent`) read that value to decide which node runs next
  — this is genuine conditional-edge graph logic, not a single giant
  if/else chain pretending to be a graph.
- **FULL_ANALYSIS** chains `input_agent → rag_agent → output_agent →
  output_gate` so every signal gets computed for a "give me everything"
  request.

If `langgraph` isn't installed, `build_graph()` catches the `ImportError`
and falls back to `_ManualGraph`, which runs the **exact same routing
functions** in a small explicit state machine — see section 25 for why
this fallback exists.

## 7. The LangChain RAG pipeline

Per the project's requirement to avoid "unnecessarily fragmented
structure", the entire RAG pipeline — LLM initialization, embedding calls,
document loading, chunking, the FAISS vector store, retrieval, prompting,
and the demo/real answer generation — lives in exactly **one file**:
`langchain/rag.py`. It also documents and works around a subtle Python
import-shadowing issue (see section 25).

## 8. The mathematics engine

Every formula below is implemented in `mathematics/`, independently
tested (`tests/test_*.py`), and shown step-by-step in the relevant page:

- **Probability**: `P(E) = favourable / total`
- **Statistics**: mean, median, mode, range, variance, standard deviation
- **Euclidean distance**: `d(x,y) = sqrt(Σ(xᵢ - yᵢ)²)`
- **Cosine similarity**: `cos(A,B) = (A·B) / (‖A‖‖B‖)`
- **PSI**: `Σ (Current% - Reference%) × ln(Current% / Reference%)`
- **MMD**: `MMD²(P,Q) = ‖μP − μQ‖²_H`, RBF kernel, median-heuristic bandwidth, unbiased U-statistic estimator
- **Logprob / Perplexity**: `logprob = ln(P)`; `perplexity = exp(-average(logprob))`

## 9. Database schema

Ten SQLite tables (via SQLAlchemy), created automatically on first run by
`database.database.init_db()`: `requests`, `embeddings`,
`distribution_snapshots`, `psi_results`, `mmd_results`, `model_outputs`,
`token_metrics`, `perplexity_results`, `output_gate_results`, `alerts`,
plus `system_config` for tunable thresholds.

## 10. Page-by-page guide

| Page | What it does |
|---|---|
| **Overview** | KPI cards, live pipeline map, a probability worked example |
| **Drift Monitor** | Runs PSI + MMD together, plus full descriptive statistics |
| **PSI Analyzer** | Formula, worked example, per-bin breakdown, history |
| **MMD Analyzer** | Formula, live kernel bandwidth, try-your-own-texts |
| **Embedding Explorer** | Interactive 3D PCA scatter, cosine/Euclidean pairwise comparison |
| **RAG Explorer** | Ask a question, see retrieved chunks + real similarity scores |
| **Logprob Analyzer** | Per-token probability → logprob conversion, step by step |
| **Perplexity Analyzer** | perplexity = exp(-avg(logprob)), with a predictability-not-correctness warning |
| **Output Gate** | Runs a full query through the real graph, shows the gate's decision & reasons |
| **Alert Center** | Every alert the rule engine has raised, filterable, acknowledge/resolve |

### Quick links

- [Main app entry point](app.py)
- [Project README](README.md)
- [Analysis report](docs/NeuroLens_AI_Analysis_Report.md)
- [Drift Monitor page](pages/drift_monitor.py)
- [PSI Analyzer page](pages/psi_analyzer.py)
- [MMD Analyzer page](pages/mmd_analyzer.py)
- [Embedding Explorer page](pages/embedding_explorer.py)
- [RAG Explorer page](pages/rag_explorer.py)
- [Logprob Analyzer page](pages/logprob_analyzer.py)
- [Perplexity Analyzer page](pages/perplexity_analyzer.py)
- [Output Gate page](pages/output_gate.py)
- [Alert Center page](pages/alert_center.py)

## 11. Demo Mode vs. Real / Live Mode

`LLM_PROVIDER=demo` (the default) uses a deterministic, seeded responder
that never calls a network API — every such answer is labeled **DEMO /
SIMULATED** in the UI. Setting `LLM_PROVIDER=real` with `LLM_API_KEY` set
enables a real LangChain LLM integration for RAG answers; however, the
Output Agent's logprob/perplexity signal **always** uses the demo
generator for token probabilities, because not every real provider
exposes true per-token logprobs — NeuroLens AI never fabricates a
real-looking number for one that doesn't (see `graph/output_agent.py`'s
docstring). This is a deliberate honesty trade-off, not an oversight.

## 12. The Output Gate rule engine

`graph/output_gate.py` computes a composite `quality_score` from whatever
signals are available, then applies:

```
IF PSI > psi_block            → BLOCK  (INPUT_DRIFT_ALERT)
ELIF PSI > psi_flag           → FLAG
IF MMD > mmd_block            → BLOCK  (DISTRIBUTION_SHIFT_ALERT)
ELIF MMD > mmd_flag           → FLAG
IF perplexity > ppl_block     → BLOCK  (LOW_PREDICTABILITY_WARNING)
ELIF perplexity > ppl_flag    → FLAG
IF quality_score < q_block    → BLOCK
ELIF quality_score < q_flag   → FLAG
OTHERWISE                     → PASS
```

Every threshold lives in `config.OUTPUT_GATE_THRESHOLDS` (tunable without
a code change), and every triggered rule is recorded as a human-readable
reason string.

## 13. The 3D pipeline visualization

`visualization/pipeline_3d.py` renders the exact 14-node pipeline (`USER`,
`STREAMLIT`, `LANGGRAPH`, `SUPERVISOR`, `INPUT AGENT`, `RAG AGENT`,
`OUTPUT AGENT`, `PSI`, `MMD`, `EMBEDDINGS`, `FAISS`, `LLM`, `PERPLEXITY`,
`OUTPUT GATE`, `DATABASE`) as an interactive Plotly 3D scatter + line
graph — rotate, zoom, and hover all work out of the box because that's
default Plotly 3D behavior. Node color/size reflect
IDLE/PROCESSING/SUCCESS/WARNING/ERROR state. **No Three.js or React Three
Fiber is used anywhere.**

## 14. Installation

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # optional — the app works with defaults
```

## 15. Configuration (.env)

See `.env.example` for every variable, all optional. Nothing sensitive is
ever hard-coded in `config.py` — everything comes from the environment.

## 16. Running the app

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

## 17. Running the tests

```bash
pytest
```

Covers `probability`, `statistics`, `cosine`, `euclidean`, `psi`, `mmd`,
and the LangGraph `supervisor`/full-workflow behavior (`test_graph.py`),
including edge cases (empty inputs, NaN/Inf, zero vectors, mismatched
shapes, ties in routing, etc).

## 18. Sample data

`data/reference.csv` / `data/current.csv` contain 200 rows each with a
**real, verifiable** category-distribution shift (support-ticket topics
shifting from mostly product/general questions toward billing/tech-support
issues) — running the Drift Monitor on the bundled data produces
PSI ≈ 1.24 ("Significant shift") and MMD ≈ 0.12 ("WARNING") out of the box,
not a hard-coded placeholder. `data/documents/*.txt` is the RAG knowledge
base explaining every formula in section 8.

## 19. Error handling philosophy

Every page wraps its computations in `try/except` around the *specific*
exceptions the underlying function documents (e.g. `ValueError` for bad
input shapes), and shows a friendly `st.error(...)` message instead of an
unhandled traceback. Covered cases include: missing/invalid CSV columns,
empty datasets, non-finite numbers, a missing embedding model (falls back
to a lexical vectorizer), a missing/failed vector index (falls back to
NumPy cosine search), an unconfigured or unavailable LLM (falls back to
Demo Mode), and database errors (caught in `graph/output_gate.py` and
surfaced as a `SYSTEM_ERROR` alert rather than crashing the page).

## 20. Animation & UI design

`visualization/charts.py`'s `GLOBAL_CSS` (injected once by `app.py`)
provides fade-in cards, a pulsing "live" badge, an animated gradient
border, and hover lift effects — all pure CSS, zero JavaScript framework.
Plotly contributes animated gauges, a "Play" button on metric-history line
charts, and fully interactive (rotate/zoom/hover) 3D scatter plots. The
goal throughout is **meaningful** motion (drawing attention to a real
state change) rather than decoration for its own sake.

## 21. Extending the project

- **New math**: add a pure function to `mathematics/`, with its own
  `tests/test_*.py` — no page or agent should ever compute a formula
  inline.
- **New agent**: add `graph/<name>_agent.py` exposing a
  `<name>_agent_node(state) -> state` function, wire it into
  `graph/graph_builder.py`'s routing, and extend `graph/state.py` if it
  needs new state keys.
- **New page**: add `pages/<name>.py` exposing `render()`, and add it to
  the `PAGES` dict in `app.py`.

## 22. Performance notes

`services/embedding_service.py` caches the sentence-transformers model
with `functools.lru_cache`; `langchain/rag.py` builds its FAISS/vector
index once per process and caches it in `_vector_store_cache`;
`graph/graph_builder.py` caches the compiled graph in `_GRAPH_SINGLETON`
so Streamlit's rerun-on-every-interaction model doesn't rebuild any of
these on every click.

## 23. Security notes

No secrets are hard-coded anywhere — `config.py` reads everything from
the environment via `python-dotenv`, and `.env` is expected to be
git-ignored. SQL access goes exclusively through SQLAlchemy's parameterized
ORM layer (`database/repository.py`) — no raw string-built SQL anywhere.

## 24. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `ModuleNotFoundError` on startup | Run `pip install -r requirements.txt` inside your virtualenv |
| Embeddings feel "less semantic" than expected | sentence-transformers isn't installed; the app is using the documented lexical fallback (still real math, just simpler) |
| RAG answers are always DEMO | Set `LLM_PROVIDER=real` and `LLM_API_KEY` in `.env`, and install `langchain-openai` or `langchain-anthropic` |
| PSI/MMD look identical every run | You're looking at the bundled sample data — try the "Try your own" tab on the PSI/MMD Analyzer pages |
| `sqlite3.OperationalError: database is locked` | Rare under Streamlit's threaded reruns; the app already sets `check_same_thread=False` — retry the action |

## 25. Known limitations

- **The `langchain/` naming collision.** This project's own package is
  named `langchain/` (per the required project structure), sitting at the
  project root next to `app.py`. Python puts a script's own directory
  first on `sys.path`, so a plain `import langchain` anywhere in this
  codebase would otherwise resolve to *our* local package instead of the
  real PyPI `langchain`. `langchain/rag.py`'s `_safe_import_thirdparty()`
  works around this deterministically by temporarily removing the project
  root from `sys.path` for the duration of each third-party import. If you
  ever rename this package, this workaround becomes unnecessary but is
  harmless to leave in place.
- **Real per-token logprobs are provider-dependent.** Many LLM APIs don't
  expose true token-level log-probabilities. Rather than fabricate
  plausible-looking numbers, `graph/output_agent.py` always uses the
  documented Demo generator for this specific signal and labels it as
  such, even when `LLM_PROVIDER=real` for the RAG answer itself.
- **Graceful fallbacks, not silent degradation.** sentence-transformers
  and FAISS are optional at runtime: if unavailable, embeddings fall back
  to a deterministic lexical (hashing + TF-IDF) vectorizer and retrieval
  falls back to a NumPy cosine-similarity search — both real
  computations, both clearly logged via `EmbeddingService.backend` /
  `REAL_STACK_AVAILABLE`, never disguised as the richer model.
- **`langgraph` optional at runtime.** If not installed,
  `graph/graph_builder.py` uses `_ManualGraph`, which runs the identical
  routing functions as the real `StateGraph` in a small explicit state
  machine, so behavior is identical either way — but you will not get
  LangGraph's own tracing/visualization tooling in that mode.
- **SQLite concurrency.** SQLite is intentionally used per the spec; it is
  fine for a single-user or small-team Streamlit deployment but is not a
  substitute for a server-grade database under heavy concurrent write load.
- **Development-environment note (not a limitation of the delivered
  code):** this project was built and syntax/logic-checked in a sandboxed
  environment that could not `pip install` any of the packages in
  `requirements.txt` (PyPI access was blocked). Every module was verified
  with `python3 -m py_compile` for syntax, and the full application logic
  (all 10 Streamlit pages, the LangGraph workflow, the RAG pipeline, and
  the math layer) was exercised end-to-end using lightweight in-memory
  stand-ins for Streamlit/Plotly/SQLAlchemy so real bugs could still be
  caught — but the actual `streamlit run app.py` / `pytest` commands have
  not been executed against the real third-party packages. Please run
  `pip install -r requirements.txt` followed by `pytest` and
  `streamlit run app.py` as your first step after downloading this project.

## 26. Credits & license

Built as a complete, from-scratch educational/portfolio project
demonstrating LangGraph orchestration, LangChain RAG, and from-first-
principles ML-observability mathematics in a single Streamlit app. Provided
as-is, with no warranty; adapt freely for your own learning or projects.
