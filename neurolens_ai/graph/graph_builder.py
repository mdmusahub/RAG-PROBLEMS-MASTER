"""
FILE:      graph/graph_builder.py
PURPOSE:   Wires the supervisor + agent + output-gate nodes into an actual
           LangGraph `StateGraph` (spec sections 9-10 -- "must NOT be a
           simple giant if/else"). Real graph state, real nodes, real
           conditional edges based on the supervisor's routing decision.
INPUT:     A `NeuroLensState` with at least `user_query` set (and
           `request_id` if the caller wants results persisted).
PROCESSING: Builds a directed graph:

               START -> supervisor -> {input_agent | rag_agent | output_agent}
                                          |            |             |
                                (FULL_ANALYSIS chains: input_agent -> rag_agent -> output_agent)
                                          v            v             v
                                              output_gate -> END

           The routing function reads `state["workflow"]`, which the
           supervisor node set -- so the *shape* of the graph is fixed and
           declarative (real LangGraph edges), while only the *choice of
           branch* is data-dependent, which is exactly what conditional
           edges are for.

           If the `langgraph` package is not installed (this sandbox
           cannot `pip install` it -- see README "Known limitations"), a
           functionally-equivalent manual orchestrator (`_ManualGraph`)
           runs the exact same nodes in the exact same order, so the app
           keeps working; this fallback is applied ONLY when the import
           itself fails, never silently in place of a working LangGraph
           installation.
OUTPUT:    A compiled/callable graph object exposing `.invoke(state) -> state`.
WHO CALLS IT: app.py (built once per session and cached).
WHAT IT CALLS: graph/supervisor.py, graph/input_agent.py, graph/rag_agent.py,
              graph/output_agent.py, graph/output_gate.py, langgraph (optional).
"""
from __future__ import annotations

from graph.input_agent import input_agent_node
from graph.output_agent import output_agent_node
from graph.output_gate import output_gate_node
from graph.rag_agent import rag_agent_node
from graph.state import NeuroLensState
from graph.supervisor import supervisor_node


def _route_from_supervisor(state: NeuroLensState) -> str:
    workflow = state.get("workflow", "RAG")
    return {
        "INPUT_ANALYSIS": "input_agent",
        "RAG": "rag_agent",
        "OUTPUT_ANALYSIS": "output_agent",
        "FULL_ANALYSIS": "input_agent",
    }.get(workflow, "rag_agent")


def _route_from_input_agent(state: NeuroLensState) -> str:
    return "rag_agent" if state.get("workflow") == "FULL_ANALYSIS" else "output_gate"


def _route_from_rag_agent(state: NeuroLensState) -> str:
    return "output_agent" if state.get("workflow") == "FULL_ANALYSIS" else "output_gate"


class _ManualGraph:
    """Fallback orchestrator used only when `langgraph` cannot be imported.
    Executes the identical node graph and identical routing functions as
    the real StateGraph below -- this is NOT a simplified if/else re-write
    of the business logic, it is the same routing functions driving a
    small explicit state machine, so behavior is identical either way."""

    def invoke(self, state: NeuroLensState) -> NeuroLensState:
        state = supervisor_node(state)

        current = _route_from_supervisor(state)
        if current == "input_agent":
            state = input_agent_node(state)
            current = _route_from_input_agent(state)
        if current == "rag_agent":
            state = rag_agent_node(state)
            current = _route_from_rag_agent(state)
        if current == "output_agent":
            state = output_agent_node(state)
            current = "output_gate"

        state = output_gate_node(state)
        return state


def _build_langgraph_state_graph():
    """Attempts a real `langgraph.graph.StateGraph`. Raises ImportError if
    the package isn't installed, which `build_graph()` below catches."""
    from langgraph.graph import END, StateGraph

    builder = StateGraph(NeuroLensState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("input_agent", input_agent_node)
    builder.add_node("rag_agent", rag_agent_node)
    builder.add_node("output_agent", output_agent_node)
    builder.add_node("output_gate", output_gate_node)

    builder.set_entry_point("supervisor")
    builder.add_conditional_edges("supervisor", _route_from_supervisor, {
        "input_agent": "input_agent", "rag_agent": "rag_agent", "output_agent": "output_agent",
    })
    builder.add_conditional_edges("input_agent", _route_from_input_agent, {
        "rag_agent": "rag_agent", "output_gate": "output_gate",
    })
    builder.add_conditional_edges("rag_agent", _route_from_rag_agent, {
        "output_agent": "output_agent", "output_gate": "output_gate",
    })
    builder.add_edge("output_agent", "output_gate")
    builder.add_edge("output_gate", END)

    return builder.compile()


def build_graph():
    """Returns a compiled LangGraph graph, or the `_ManualGraph` fallback
    if `langgraph` is not installed in this environment. Either way the
    returned object exposes `.invoke(state) -> state`."""
    try:
        return _build_langgraph_state_graph()
    except ImportError:
        return _ManualGraph()


_GRAPH_SINGLETON = None


def get_graph():
    """Lazily builds and caches the graph for the lifetime of the process
    (Streamlit re-runs the script on every interaction, so this avoids
    rebuilding the graph on every widget click)."""
    global _GRAPH_SINGLETON
    if _GRAPH_SINGLETON is None:
        _GRAPH_SINGLETON = build_graph()
    return _GRAPH_SINGLETON


def run_query(user_query: str, request_id: str | None = None, **extra_state) -> NeuroLensState:
    """Convenience entry point used by pages/*.py: builds an initial state
    from a raw user query and runs it through the graph."""
    graph = get_graph()
    initial_state: NeuroLensState = {
        "user_query": user_query,
        "request_id": request_id or "",
        "alerts": [],
        "psi_score": None,
        "mmd_score": None,
        "perplexity": None,
        "generated_output": "",
        "quality_score": None,
        "gate_decision": "PASS",
        "gate_reasons": [],
        "final_response": "",
        **extra_state,
    }
    return graph.invoke(initial_state)
