"""
Debate Graph (LangGraph)
------------------------
Defines the multi-agent debate workflow using LangGraph's StateGraph.

Turn order (one full round):
    Optimist → Skeptic → Ethicist → Fact-Checker → (repeat or end)

The graph supports:
  - Configurable number of rounds.
  - User (human) injection between rounds.
  - ChromaDB memory: past statements retrieved and injected per turn.
  - Streaming via LangGraph's event stream (used by the Streamlit UI).
"""

from __future__ import annotations

import operator
from typing import TypedDict, Annotated, Callable

from langgraph.graph import StateGraph, END

from agents import AGENT_ORDER, AGENT_REGISTRY
from memory.chroma_store import add_message, retrieve_relevant


# ── State Schema ───────────────────────────────────────────────────────────────

class DebateState(TypedDict):
    """
    The shared mutable state passed between all nodes in the graph.

    Fields:
        topic:        The debate topic entered by the user.
        messages:     Ordered list of debate messages (dicts with speaker/content).
                      The `operator.add` reducer means each node APPENDS to this list.
        current_step: Which agent speaks next (index into AGENT_ORDER, 0-3).
        current_round: How many full 4-agent rounds have completed.
        max_rounds:   Maximum rounds before the debate ends.
        model_name:   Ollama model to use for all agents.
        user_input:   Optional — injected human message (empty string = no injection).
    """
    topic:         str
    messages:      Annotated[list[dict], operator.add]
    current_step:  int
    current_round: int
    max_rounds:    int
    model_name:    str
    user_input:    str


# ── Helper: build a node function for each agent ──────────────────────────────

def _make_agent_node(agent_name: str) -> Callable[[DebateState], dict]:
    """
    Factory that returns a LangGraph node function for the given agent.

    The node:
      1. Retrieves relevant memory from ChromaDB.
      2. Calls the agent's run function with full history + memory context.
      3. Persists the response back to ChromaDB.
      4. Returns state delta (new message + incremented step/round counters).
    """
    run_fn, _avatar = AGENT_REGISTRY[agent_name]

    def node(state: DebateState) -> dict:
        topic      = state["topic"]
        history    = state["messages"]
        model_name = state["model_name"]

        # Retrieve semantically relevant past statements
        memory_ctx = retrieve_relevant(query=topic, topic=topic)

        # Generate the agent response
        response = run_fn(
            topic          = topic,
            history        = history,
            memory_context = memory_ctx,
            model_name     = model_name,
        )

        # Persist to long-term memory
        add_message(speaker=agent_name, content=response, topic=topic)

        # Determine next step / round counters
        step  = state["current_step"]
        round_= state["current_round"]
        is_last_agent = (step == len(AGENT_ORDER) - 1)

        new_step  = 0 if is_last_agent else step + 1
        new_round = round_ + 1 if is_last_agent else round_

        return {
            "messages":      [{"speaker": agent_name, "content": response}],
            "current_step":  new_step,
            "current_round": new_round,
            "user_input":    "",   # clear any pending user input after each agent turn
        }

    node.__name__ = agent_name   # makes LangGraph node names readable
    return node


# ── Routing logic ──────────────────────────────────────────────────────────────

def _route(state: DebateState) -> str:
    """
    Decide which node to execute next.

    After each Fact-Checker turn (end of a round):
      - If max_rounds reached → END
      - If user has typed something → "User" node to inject it first
      - Otherwise → continue to the next agent in order
    """
    step  = state["current_step"]
    round_= state["current_round"]

    # Check if the debate is over
    if round_ >= state["max_rounds"]:
        return END

    # If there is pending user input AND we are at the start of a new round
    if state.get("user_input", "").strip() and step == 0:
        return "User"

    return AGENT_ORDER[step]


def _user_node(state: DebateState) -> dict:
    """
    Inject the human participant's message into the debate.
    Called only when user_input is non-empty at the start of a round.
    """
    user_text = state["user_input"].strip()
    if user_text:
        add_message(speaker="You", content=user_text, topic=state["topic"])
        return {
            "messages":     [{"speaker": "You", "content": user_text}],
            "user_input":   "",
            "current_step": 0,   # start the round from Optimist after user speaks
        }
    return {}


# ── Graph construction ─────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Construct and compile the full debate StateGraph.

    Topology:
        START → Optimist → Skeptic → Ethicist → Fact-Checker
                                                      ↓
                                             [should_continue?]
                                             ↙              ↘
                                         User           Optimist (next round)
                                           ↓
                                        Optimist
    """
    graph = StateGraph(DebateState)

    # Register one node per agent
    for name in AGENT_ORDER:
        graph.add_node(name, _make_agent_node(name))

    # Register the human injection node
    graph.add_node("User", _user_node)

    # Linear edges within a round
    graph.add_edge(AGENT_ORDER[0], AGENT_ORDER[1])   # Optimist → Skeptic
    graph.add_edge(AGENT_ORDER[1], AGENT_ORDER[2])   # Skeptic  → Ethicist
    graph.add_edge(AGENT_ORDER[2], AGENT_ORDER[3])   # Ethicist → Fact-Checker

    # After Fact-Checker: either end, inject user, or loop back
    graph.add_conditional_edges(AGENT_ORDER[3], _route)

    # After User node: always go to Optimist to start next round
    graph.add_edge("User", AGENT_ORDER[0])

    # Entry point
    graph.set_entry_point(AGENT_ORDER[0])

    return graph.compile()


# Module-level compiled graph (cached for reuse)
debate_graph = build_graph()


# ── Convenience runner ─────────────────────────────────────────────────────────

def run_debate(
    topic:      str,
    max_rounds: int  = 2,
    model_name: str  = "llama3.1:8b",
    user_input: str  = "",
) -> list[dict]:
    """
    Run a complete debate and return the full message list.

    Args:
        topic:      The debate topic.
        max_rounds: Number of full 4-agent rounds.
        model_name: Ollama model identifier.
        user_input: Optional initial user statement injected before round 1.

    Returns:
        List of message dicts: [{"speaker": ..., "content": ...}, ...]
    """
    initial_state: DebateState = {
        "topic":         topic,
        "messages":      [],
        "current_step":  0,
        "current_round": 0,
        "max_rounds":    max_rounds,
        "model_name":    model_name,
        "user_input":    user_input,
    }

    result = debate_graph.invoke(initial_state)
    return result["messages"]
