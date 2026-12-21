"""
FILE:      tests/test_graph.py
PURPOSE:   Tests for the supervisor's routing logic (graph/supervisor.py)
           and an end-to-end smoke test of the full LangGraph workflow
           (graph/graph_builder.py) -- exercising the real StateGraph when
           `langgraph` is installed, or the behaviorally-identical
           `_ManualGraph` fallback otherwise (see graph_builder.py's own
           docstring for why that fallback exists and why it is not a
           simplified re-write of the routing logic).
INPUT:     n/a (self-contained; uses a temporary SQLite database per test
           session via the `isolated_database` fixture below, so these
           tests never touch a developer's real neurolens.db file).
"""
import os
import sys
import importlib

import pytest


@pytest.fixture(scope="module")
def isolated_database(tmp_path_factory):
    """Points DATABASE_URL at a throwaway SQLite file for the duration of
    this test module, then re-imports every module that already cached a
    connection to the *real* database so the graph nodes under test write
    to the temporary file instead."""
    db_path = tmp_path_factory.mktemp("neurolens_test") / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"

    for name in [
        "config", "database.database", "database.repository",
        "services.monitoring", "services.alert_service", "services.embedding_service",
        "graph.input_agent", "graph.rag_agent", "graph.output_agent", "graph.output_gate",
        "graph.supervisor", "graph.graph_builder", "langchain.rag",
    ]:
        sys.modules.pop(name, None)

    from database.database import init_db
    init_db()
    yield
    os.environ.pop("DATABASE_URL", None)


def test_classify_workflow_routes_input_analysis_keywords():
    from graph.supervisor import classify_workflow
    assert classify_workflow("Has our input distribution drifted recently?") == "INPUT_ANALYSIS"


def test_classify_workflow_routes_rag_keywords():
    from graph.supervisor import classify_workflow
    assert classify_workflow("Explain how the RAG retrieval pipeline works.") == "RAG"


def test_classify_workflow_routes_output_analysis_keywords():
    from graph.supervisor import classify_workflow
    assert classify_workflow("How reliable and predictable is this output?") == "OUTPUT_ANALYSIS"


def test_classify_workflow_tie_between_categories_falls_back_to_full_analysis():
    from graph.supervisor import classify_workflow
    # Matches both RAG ("what is", "difference between") AND INPUT_ANALYSIS
    # ("psi", "mmd") equally -- a genuine tie should run everything rather
    # than arbitrarily favoring one category.
    assert classify_workflow("What is the difference between PSI and MMD?") == "FULL_ANALYSIS"


def test_classify_workflow_full_analysis_keyword_wins_ties():
    from graph.supervisor import classify_workflow
    assert classify_workflow("Give me a complete health check of everything") == "FULL_ANALYSIS"


def test_classify_workflow_defaults_to_rag_when_nothing_matches():
    from graph.supervisor import classify_workflow
    assert classify_workflow("asdkjaslkdj random gibberish") == "RAG"


def test_supervisor_node_sets_workflow_key():
    from graph.supervisor import supervisor_node
    state = supervisor_node({"user_query": "What is cosine similarity?"})
    assert state["workflow"] == "RAG"


def test_full_analysis_workflow_populates_every_signal(isolated_database):
    from graph.graph_builder import run_query
    state = run_query("Give me a complete, full health check of the system.")
    assert state["workflow"] == "FULL_ANALYSIS"
    assert state["psi_score"] is not None
    assert state["mmd_score"] is not None
    assert state["perplexity"] is not None
    assert state["gate_decision"] in {"PASS", "FLAG", "BLOCK"}
    assert isinstance(state["gate_reasons"], list) and len(state["gate_reasons"]) > 0


def test_rag_workflow_produces_an_answer_without_drift_signals(isolated_database):
    from graph.graph_builder import run_query
    state = run_query("What is the difference between PSI and MMD?")
    assert state["workflow"] == "RAG"
    assert state["generated_output"]
    assert state["psi_score"] is None
    assert state["mmd_score"] is None
    assert state["gate_decision"] in {"PASS", "FLAG", "BLOCK"}


def test_input_analysis_workflow_computes_drift_but_no_perplexity(isolated_database):
    from graph.graph_builder import run_query
    state = run_query("Has the input distribution shifted?")
    assert state["workflow"] == "INPUT_ANALYSIS"
    assert state["psi_score"] is not None
    assert state["mmd_score"] is not None
    assert state["perplexity"] is None


def test_output_analysis_workflow_computes_perplexity_but_no_drift(isolated_database):
    from graph.graph_builder import run_query
    state = run_query("How predictable was that output? Show me the confidence.")
    assert state["workflow"] == "OUTPUT_ANALYSIS"
    assert state["perplexity"] is not None
    assert state["psi_score"] is None
    assert state["mmd_score"] is None


def test_gate_decision_is_always_reached_even_with_no_signals(isolated_database):
    """A workflow with no computed signals at all should still resolve to
    PASS via the output gate's default branch, never crash or return an
    undefined decision."""
    from graph.output_gate import output_gate_node
    result_state = output_gate_node({"alerts": []})
    assert result_state["gate_decision"] == "PASS"
    assert result_state["quality_score"] == pytest.approx(1.0)
