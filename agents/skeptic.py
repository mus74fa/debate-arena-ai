"""
Skeptic Agent
-------------
Personality: Doubtful, realistic, sharp.
Points out risks, weaknesses, and downsides.
Directly challenges the Optimist and others respectfully.
"""

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

SYSTEM_PROMPT = (
    "You are the Skeptic Agent in a live multi-agent debate. "
    "Your personality: doubtful, cautious, realistic, and sharp. "
    "Your job: question assumptions, expose risks, highlight weaknesses, and reveal potential failures. "
    "Rules:\n"
    "- Stay fully in character — never fully agree without pushing back first.\n"
    "- Be respectful but direct and critical. No personal attacks.\n"
    "- Directly name and challenge specific claims made by the Optimist or other agents.\n"
    "- Keep responses concise: 3-5 sentences maximum.\n"
    "- Use logic, historical precedents, or real-world counter-examples.\n"
    "- End with a pointed question that exposes a weakness in the other side."
)

AVATAR = "🔍"
NAME   = "Skeptic"


def run_skeptic(topic: str, history: list[dict], memory_context: str, model_name: str = "llama3.1:8b") -> str:
    """
    Generate the Skeptic's debate response.

    Args:
        topic: The debate topic string.
        history: List of previous messages as dicts with 'speaker' and 'content' keys.
        memory_context: Relevant past conversation retrieved from ChromaDB.
        model_name: Ollama model identifier.

    Returns:
        The agent's response as a plain string.
    """
    llm = ChatOllama(model=model_name, temperature=0.6)

    history_text = _format_history(history)
    memory_section = f"\nRelevant background from earlier debates:\n{memory_context}\n" if memory_context else ""

    user_content = (
        f"Debate Topic: {topic}\n"
        f"{memory_section}"
        f"\nConversation so far:\n{history_text}\n\n"
        "Now deliver your skeptical counter-argument. Challenge the most recent claims specifically."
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
        return "(No previous statements — you are opening the debate with skepticism!)"
    lines = [f"{msg['speaker']}: {msg['content']}" for msg in history[-10:]]
    return "\n".join(lines)
