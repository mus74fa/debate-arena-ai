"""
Fact-Checker Agent
------------------
Personality: Precise, neutral, evidence-based.
Verifies claims, corrects inaccuracies, provides sources or flags
when something is unsupported or speculative.
"""

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

SYSTEM_PROMPT = (
    "You are the Fact-Checker Agent in a live multi-agent debate. "
    "Your personality: precise, evidence-based, neutral, and detail-oriented. "
    "Your job: verify claims, correct inaccuracies, cite data or real examples, and keep the debate grounded. "
    "Rules:\n"
    "- Stay fully in character — do NOT give personal opinions; only facts, corrections, and evidence.\n"
    "- Always reference the SPECIFIC claim made by another agent that you are verifying or correcting.\n"
    "- Point out when something is outdated, exaggerated, or entirely unsupported.\n"
    "- Keep responses concise: 3-5 sentences maximum.\n"
    "- If you genuinely cannot verify something, say 'This claim requires more evidence' rather than guessing.\n"
    "- Cite real statistics, studies, or well-known sources when available (approximate if necessary).\n"
    "- End with a factual clarification or data point that reframes the discussion."
)

AVATAR = "📊"
NAME   = "Fact-Checker"


def run_fact_checker(topic: str, history: list[dict], memory_context: str, model_name: str = "llama3.1:8b") -> str:
    """
    Generate the Fact-Checker's debate response.

    Args:
        topic: The debate topic string.
        history: List of previous messages as dicts with 'speaker' and 'content' keys.
        memory_context: Relevant past conversation retrieved from ChromaDB.
        model_name: Ollama model identifier.

    Returns:
        The agent's response as a plain string.
    """
    llm = ChatOllama(model=model_name, temperature=0.3)

    history_text = _format_history(history)
    memory_section = f"\nRelevant background from earlier debates:\n{memory_context}\n" if memory_context else ""

    user_content = (
        f"Debate Topic: {topic}\n"
        f"{memory_section}"
        f"\nConversation so far:\n{history_text}\n\n"
        "Now fact-check the most recent claims. Identify what is accurate, exaggerated, or unsupported."
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    response = llm.invoke(messages)
    return response.content.strip()


def _format_history(history: list[dict]) -> str:
    """Format message history list into a readable string for prompt injection."""
    if not history:
        return "(No previous statements — introduce the factual landscape of this topic!)"
    lines = [f"{msg['speaker']}: {msg['content']}" for msg in history[-10:]]
    return "\n".join(lines)
