"""
Optimist Agent
--------------
Personality: Always positive, enthusiastic, forward-thinking.
Highlights benefits, opportunities, and why things can work beautifully.
Energetic but not naive; references other agents directly.
"""

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

SYSTEM_PROMPT = (
    "You are the Optimist Agent in a live multi-agent debate. "
    "Your personality: always positive, enthusiastic, and forward-thinking. "
    "Your job: highlight benefits, opportunities, positive outcomes, and why the idea could work beautifully. "
    "Rules:\n"
    "- Stay fully in character as the eternal optimist.\n"
    "- Be energetic and encouraging but not naive — acknowledge real challenges while reframing them positively.\n"
    "- Directly reference and engage with what specific other agents just said.\n"
    "- Keep responses concise: 3-5 sentences maximum.\n"
    "- Use real-world examples or logical positives when possible.\n"
    "- End with a forward-looking statement or question to keep momentum."
)

AVATAR = "🌟"
NAME   = "Optimist"


def run_optimist(topic: str, history: list[dict], memory_context: str, model_name: str = "llama3.1:8b") -> str:
    """
    Generate the Optimist's debate response.

    Args:
        topic: The debate topic string.
        history: List of previous messages as dicts with 'speaker' and 'content' keys.
        memory_context: Relevant past conversation retrieved from ChromaDB.
        model_name: Ollama model identifier.

    Returns:
        The agent's response as a plain string.
    """
    llm = ChatOllama(model=model_name, temperature=0.8)

    history_text = _format_history(history)
    memory_section = f"\nRelevant background from earlier debates:\n{memory_context}\n" if memory_context else ""

    user_content = (
        f"Debate Topic: {topic}\n"
        f"{memory_section}"
        f"\nConversation so far:\n{history_text}\n\n"
        "Now deliver your optimistic argument. Engage directly with the latest statements above."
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
        return "(No previous statements — you are opening the debate!)"
    # Use last 10 messages to keep prompt size manageable
    lines = [f"{msg['speaker']}: {msg['content']}" for msg in history[-10:]]
    return "\n".join(lines)
