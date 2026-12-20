"""LangGraph mirror of the pure-Python supervisor graph.

The default runtime is ``app.agents.Orchestrator`` (no dependencies). When
``langgraph`` is installed, ``build_langgraph`` compiles the *same* node
functions into a LangGraph ``StateGraph`` with the same edges, so the
project demonstrates the framework employers ask for without making the
demo depend on it.

Checkpointing / human-in-the-loop: pass a checkpointer (e.g.
``langgraph.checkpoint.memory.MemorySaver``) and ``interrupt_before=
["safety_compliance"]`` to pause a run for human review before the safety
node finalises an escalation — the same checkpoint the built-in run store
implements with ``needs_human_approval`` + ``POST /runs/{id}/approve``.
"""
from __future__ import annotations

from typing import Any, TypedDict

from app.agents import Orchestrator


class GraphState(TypedDict, total=False):
    run_id: str
    question: str
    top_k: int
    trace: list
    redacted_question: str
    pii_redactions: dict
    route: str
    hits: list
    all_hits: list
    answer: str
    grounded: bool
    generation: str
    citations: list
    suggested_codes: list
    red_flags: list
    needs_human_approval: bool
    approved: bool
    disclaimer: str
    summary: str


def langgraph_available() -> bool:
    try:
        import langgraph  # noqa: F401
        return True
    except ImportError:
        return False


def build_langgraph(orchestrator: Orchestrator, checkpointer: Any = None,
                    interrupt_before: list[str] | None = None):
    """Compile the supervisor graph with LangGraph. Raises a clear
    RuntimeError when langgraph is not installed."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError(
            "langgraph is not installed; run `pip install langgraph` or use "
            "the built-in pure-Python Orchestrator (identical nodes/edges)."
        ) from exc

    graph = StateGraph(GraphState)
    for node in Orchestrator.NODES:
        graph.add_node(node, getattr(orchestrator, f"node_{node}"))
    graph.add_edge(START, Orchestrator.NODES[0])
    for current, nxt in zip(Orchestrator.NODES, Orchestrator.NODES[1:]):
        graph.add_edge(current, nxt)
    graph.add_edge(Orchestrator.NODES[-1], END)
    return graph.compile(checkpointer=checkpointer,
                         interrupt_before=interrupt_before or [])
