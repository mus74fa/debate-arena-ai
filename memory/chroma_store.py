"""
ChromaDB Memory Store
---------------------
Provides persistent, semantic long-term memory for the debate agents.

Every message spoken during any debate session is embedded and stored.
When a new round begins, the most relevant past statements are retrieved
and injected into each agent's context window — giving agents "memory"
across multiple debate sessions.

Storage location: ./chroma_db  (relative to project root)
Collection name:  debate_memory
"""

import uuid
import chromadb
from chromadb.config import Settings

# ── Constants ──────────────────────────────────────────────────────────────────
PERSIST_DIR     = "./chroma_db"
COLLECTION_NAME = "debate_memory"
N_RESULTS       = 4          # how many relevant past statements to retrieve


# ── Client initialisation (module-level singleton) ─────────────────────────────
_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None


def _get_collection() -> chromadb.Collection:
    """
    Lazily initialise the ChromaDB persistent client and collection.
    Uses the default embedding function (all-MiniLM-L6-v2 via chromadb).
    """
    global _client, _collection

    if _collection is None:
        _client = chromadb.PersistentClient(
            path=PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},   # cosine similarity for relevance
        )

    return _collection


# ── Public API ─────────────────────────────────────────────────────────────────

def add_message(speaker: str, content: str, topic: str) -> None:
    """
    Persist a single debate message to ChromaDB.

    Args:
        speaker: Agent name (e.g. "Optimist", "Skeptic", "You").
        content: The full text of the spoken message.
        topic:   The debate topic — stored as metadata for filtering.
    """
    collection = _get_collection()
    doc_id     = str(uuid.uuid4())

    collection.add(
        ids       = [doc_id],
        documents = [content],
        metadatas = [{"speaker": speaker, "topic": topic}],
    )


def retrieve_relevant(query: str, topic: str | None = None, n_results: int = N_RESULTS) -> str:
    """
    Semantic search over stored debate messages.

    Args:
        query:    Free-text query (usually the current debate topic or last statement).
        topic:    Optional — filter results to a specific debate topic.
        n_results: Maximum number of results to return.

    Returns:
        A formatted multi-line string of the most relevant past statements,
        or an empty string if nothing relevant is found.
    """
    collection = _get_collection()

    # Guard: don't query an empty collection
    if collection.count() == 0:
        return ""

    where_filter = {"topic": topic} if topic else None

    try:
        results = collection.query(
            query_texts  = [query],
            n_results    = min(n_results, collection.count()),
            where        = where_filter,
            include      = ["documents", "metadatas"],
        )
    except Exception:
        # If filtering finds no matching documents, fall back to unfiltered
        results = collection.query(
            query_texts = [query],
            n_results   = min(n_results, collection.count()),
            include     = ["documents", "metadatas"],
        )

    docs      = results.get("documents",  [[]])[0]
    metadatas = results.get("metadatas",  [[]])[0]

    if not docs:
        return ""

    lines = []
    for doc, meta in zip(docs, metadatas):
        speaker = meta.get("speaker", "Unknown")
        lines.append(f"[{speaker}]: {doc}")

    return "\n".join(lines)


def clear_collection() -> None:
    """
    Delete all stored messages from the collection.
    Useful for resetting between completely unrelated debate sessions.
    """
    collection = _get_collection()
    all_ids = collection.get()["ids"]
    if all_ids:
        collection.delete(ids=all_ids)


def message_count() -> int:
    """Return the total number of stored messages."""
    return _get_collection().count()
