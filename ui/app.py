"""
Debate Arena AI — Streamlit UI
================================
A beautiful, real-time multi-agent debate simulator.

Run with:
    streamlit run ui/app.py

Features:
  - Live chat display with per-agent avatars and colour-coded bubbles
  - Real-time word-by-word streaming of agent responses
  - User can jump in as the 5th participant between rounds
  - Export the full debate transcript as an MP3 podcast (gTTS)
  - Sidebar: model selector, round count, memory stats, session reset
"""

from __future__ import annotations

import sys
import os
import time
from pathlib import Path
from io import BytesIO

import streamlit as st

# ── Path setup: allow running from project root or ui/ subdirectory ────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)   # ensure chroma_db is created relative to project root

from graph.debate_graph import debate_graph, DebateState
from memory.chroma_store import add_message, clear_collection, message_count


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title            = "Debate Arena AI",
    page_icon             = "🎙️",
    layout                = "wide",
    initial_sidebar_state = "expanded",
)


# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS — dark theme, chat bubbles, agent cards
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
/* ── Global ─────────────────────────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0f1117;
    color: #e0e0e0;
    font-family: 'Segoe UI', system-ui, sans-serif;
}
[data-testid="stSidebar"] {
    background-color: #1a1d26;
    border-right: 1px solid #2d3142;
}

/* ── Title ───────────────────────────────────────────────────────────────── */
.arena-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6c63ff 0%, #48cae4 50%, #f77f00 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.2rem;
}
.arena-subtitle {
    text-align: center;
    color: #888;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}

/* ── Chat bubbles ────────────────────────────────────────────────────────── */
.chat-row        { display: flex; align-items: flex-start; gap: 10px; margin: 10px 0; }
.chat-row.right  { flex-direction: row-reverse; }
.avatar          { font-size: 2rem; flex-shrink: 0; width: 44px; text-align: center; }
.bubble          { max-width: 78%; padding: 12px 16px; border-radius: 18px;
                   line-height: 1.6; font-size: 0.93rem; word-wrap: break-word; }

.bubble.optimist     { background:#1b3a5c; border:1px solid #2a5f9e; color:#cce4ff;
                        border-top-left-radius:4px; }
.bubble.skeptic      { background:#3a1b1b; border:1px solid #8e2a2a; color:#ffd0d0;
                        border-top-left-radius:4px; }
.bubble.ethicist     { background:#1b3a2a; border:1px solid #2a8e5a; color:#c0ffd8;
                        border-top-left-radius:4px; }
.bubble.fact-checker { background:#2d2a1b; border:1px solid #8e7e2a; color:#fff5c0;
                        border-top-left-radius:4px; }
.bubble.user         { background:#2a1b3a; border:1px solid #7e2a8e; color:#f0c0ff;
                        border-top-right-radius:4px; border-top-left-radius:18px; }

.speaker-name { font-size:0.72rem; font-weight:700; text-transform:uppercase;
                letter-spacing:0.08em; margin-bottom:4px; opacity:0.7; }

/* ── Round divider ───────────────────────────────────────────────────────── */
.round-divider { text-align:center; color:#444; font-size:0.8rem; margin:8px 0;
                 border-top:1px solid #2d3142; padding-top:8px; }

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #6c63ff, #48cae4);
    color: white; border: none; border-radius: 10px;
    font-weight: 700; padding: 0.5rem 1.2rem;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* ── Inputs ──────────────────────────────────────────────────────────────── */
.stTextInput > div > input, .stTextArea textarea {
    background-color: #1a1d26;
    color: #e0e0e0;
    border: 1px solid #2d3142;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════

def _init_state() -> None:
    """Initialise all required session state keys on first load."""
    defaults: dict = {
        "messages":      [],      # list[dict] — {"speaker": str, "content": str}
        "debate_active": False,
        "debate_done":   False,
        "current_topic": "",
        "pending_user":  "",      # buffered user statement for next graph run
        "round_count":   0,
        "model_name":    "llama3.1:8b",
        "max_rounds":    2,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

_init_state()


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

BUBBLE_CLASS: dict[str, str] = {
    "Optimist":     "optimist",
    "Skeptic":      "skeptic",
    "Ethicist":     "ethicist",
    "Fact-Checker": "fact-checker",
    "You":          "user",
}

AVATAR_MAP: dict[str, str] = {
    "Optimist":     "🌟",
    "Skeptic":      "🔍",
    "Ethicist":     "⚖️",
    "Fact-Checker": "📊",
    "You":          "🧑",
}


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS (all defined before use)
# ══════════════════════════════════════════════════════════════════════════════

def _render_bubble(speaker: str, content: str) -> None:
    """Render a static (non-streaming) chat bubble with avatar and speaker name."""
    css_class = BUBBLE_CLASS.get(speaker, "user")
    avatar    = AVATAR_MAP.get(speaker, "💬")
    row_class = "chat-row right" if speaker == "You" else "chat-row"

    st.markdown(
        f'<div class="{row_class}">'
        f'  <div class="avatar">{avatar}</div>'
        f'  <div class="bubble {css_class}">'
        f'    <div class="speaker-name">{speaker}</div>'
        f'    {content}'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_round_divider(round_num: int) -> None:
    """Render a centred round-number separator line."""
    st.markdown(
        f'<div class="round-divider">── Round {round_num} ──</div>',
        unsafe_allow_html=True,
    )


def _stream_bubble(speaker: str, full_text: str) -> None:
    """
    Animate a chat bubble by streaming words one at a time.
    The bubble frame is rendered immediately; the text is filled word-by-word
    via a Streamlit empty() placeholder.
    """
    css_class = BUBBLE_CLASS.get(speaker, "user")
    avatar    = AVATAR_MAP.get(speaker, "💬")
    row_class = "chat-row right" if speaker == "You" else "chat-row"

    # Outer wrapper rendered immediately (avatar + speaker name label)
    st.markdown(
        f'<div class="{row_class}">'
        f'  <div class="avatar">{avatar}</div>'
        f'  <div class="bubble {css_class}">'
        f'    <div class="speaker-name">{speaker}</div>',
        unsafe_allow_html=True,
    )

    # Word-by-word text stream
    placeholder = st.empty()
    words = full_text.split()
    shown: list[str] = []
    for word in words:
        shown.append(word)
        placeholder.markdown(" ".join(shown))
        time.sleep(0.025)   # ~40 words/sec — tweak for pacing preference

    # Close the bubble and row divs
    st.markdown("</div></div>", unsafe_allow_html=True)


def _stream_debate(topic: str) -> None:
    """
    Execute the LangGraph debate graph with streaming, displaying each agent's
    response live as it is generated.

    Approach:
      - Uses LangGraph .stream(stream_mode="values") which yields a full state
        snapshot after EVERY node completes.
      - We track `seen_count` to process only the NEW messages in each snapshot.
      - Responses are appended to st.session_state.messages for persistence
        across Streamlit reruns.
    """
    initial_state: DebateState = {
        "topic":         topic,
        "messages":      [],
        "current_step":  0,
        "current_round": 0,
        "max_rounds":    st.session_state.max_rounds,
        "model_name":    st.session_state.model_name,
        "user_input":    st.session_state.pending_user,
    }

    # Capture and clear pending user input before graph starts
    st.session_state.pending_user = ""

    seen_count = 0  # number of messages already processed from previous snapshots

    with chat_container:
        for state_snapshot in debate_graph.stream(initial_state, stream_mode="values"):
            all_messages: list[dict] = state_snapshot.get("messages", [])

            # Only process messages we haven't rendered yet
            for msg in all_messages[seen_count:]:
                speaker = msg["speaker"]
                content = msg["content"]

                # Insert round divider before every Optimist turn
                if speaker == "Optimist":
                    st.session_state.round_count += 1
                    _render_round_divider(st.session_state.round_count)

                # Stream the bubble word by word
                _stream_bubble(speaker, content)

                # Persist to session state for replay on next rerun
                st.session_state.messages.append(msg)

            seen_count = len(all_messages)


def _build_podcast() -> None:
    """
    Convert the full debate transcript to speech using gTTS and
    offer it as a downloadable MP3.
    Requires: pip install gtts  (and internet connection)
    """
    try:
        from gtts import gTTS
    except ImportError:
        st.error("gTTS is not installed. Run: `pip install gtts`")
        return

    if not st.session_state.messages:
        st.warning("No debate messages to convert yet.")
        return

    # Build the narration script
    lines = []
    for msg in st.session_state.messages:
        lines.append(f"{msg['speaker']} says: {msg['content']}")
    full_text = "\n\n".join(lines)

    with st.spinner("Generating podcast audio — this may take a moment…"):
        tts    = gTTS(text=full_text, lang="en", slow=False)
        buffer = BytesIO()
        tts.write_to_fp(buffer)
        buffer.seek(0)

    topic_slug = st.session_state.current_topic[:40].replace(" ", "_").lower()
    filename   = f"debate_{topic_slug}.mp3"

    st.download_button(
        label     = "⬇️ Download Podcast MP3",
        data      = buffer,
        file_name = filename,
        mime      = "audio/mpeg",
    )
    st.success("Podcast ready! Click the download button above.")


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.divider()

    st.session_state.model_name = st.selectbox(
        "🤖 Ollama Model",
        options=["llama3.1:8b", "qwen2.5:14b", "mistral:7b", "gemma2:9b"],
        index=0,
        help="Make sure the chosen model is pulled in Ollama.",
    )

    st.session_state.max_rounds = st.slider(
        "🔄 Debate Rounds",
        min_value=1, max_value=5, value=st.session_state.max_rounds,
        help="One round = Optimist → Skeptic → Ethicist → Fact-Checker.",
    )

    st.divider()
    st.markdown("### 🧠 Memory Stats")
    st.metric("Stored Messages", message_count())

    if st.button("🗑️ Clear Memory", use_container_width=True):
        clear_collection()
        st.success("Memory cleared!")
        st.rerun()

    st.divider()
    if st.button("🔄 Reset Session", use_container_width=True):
        st.session_state.messages      = []
        st.session_state.debate_active = False
        st.session_state.debate_done   = False
        st.session_state.current_topic = ""
        st.session_state.pending_user  = ""
        st.session_state.round_count   = 0
        st.rerun()

    st.divider()
    st.markdown("### 🎭 Agents")
    for avatar, name, bg, desc in [
        ("🌟", "Optimist",     "#1b3a5c", "Pro side, enthusiastic"),
        ("🔍", "Skeptic",      "#3a1b1b", "Critical, risk-focused"),
        ("⚖️", "Ethicist",    "#1b3a2a", "Moral & societal lens"),
        ("📊", "Fact-Checker", "#2d2a1b", "Evidence & accuracy"),
    ]:
        st.markdown(
            f'<div style="background:{bg};padding:8px 12px;border-radius:10px;margin:4px 0;">'
            f'<strong>{avatar} {name}</strong>'
            f'<br/><small style="opacity:.7">{desc}</small></div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="arena-title">🎙️ Debate Arena AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="arena-subtitle">'
    '4 specialized AI agents debate any topic live — '
    'powered by Ollama &amp; LangGraph'
    '</div>',
    unsafe_allow_html=True,
)

# ── Topic input + Start button ─────────────────────────────────────────────────
topic_col, btn_col = st.columns([5, 1])

with topic_col:
    topic_input = st.text_input(
        "Debate Topic",
        placeholder='e.g. "Should universities ban AI tools like ChatGPT?"',
        value=st.session_state.current_topic,
        label_visibility="collapsed",
    )

with btn_col:
    start_clicked = st.button(
        "🚀 Start Debate",
        use_container_width=True,
        disabled=st.session_state.debate_active,
    )

# ── Chat history container ─────────────────────────────────────────────────────
chat_container = st.container()

with chat_container:
    if st.session_state.messages:
        round_num = 0
        for msg in st.session_state.messages:
            if msg["speaker"] == "Optimist":
                round_num += 1
                _render_round_divider(round_num)
            _render_bubble(msg["speaker"], msg["content"])


# ── User participation panel ───────────────────────────────────────────────────
if st.session_state.messages and not st.session_state.debate_done:
    st.divider()
    st.markdown("#### 🧑 Jump In — Your Turn")

    user_col, send_col = st.columns([5, 1])
    with user_col:
        user_text = st.text_input(
            "Your statement",
            placeholder="Type your argument — agents will respond after their current round…",
            key="user_text_input",
            label_visibility="collapsed",
        )
    with send_col:
        send_clicked = st.button("Send 📨", use_container_width=True)

    if send_clicked and user_text.strip():
        text = user_text.strip()
        st.session_state.pending_user = text
        st.session_state.messages.append({"speaker": "You", "content": text})
        add_message(speaker="You", content=text, topic=st.session_state.current_topic)
        with chat_container:
            _render_bubble("You", text)
        st.rerun()


# ── Export as podcast ──────────────────────────────────────────────────────────
if st.session_state.messages:
    st.divider()
    podcast_col, info_col = st.columns([1, 3])

    with podcast_col:
        podcast_clicked = st.button("🎙️ Export as Podcast MP3", use_container_width=True)

    with info_col:
        st.caption(
            "Converts the full debate transcript to speech via gTTS "
            "and downloads it as an MP3 file."
        )

    if podcast_clicked:
        _build_podcast()


# ── Empty state ────────────────────────────────────────────────────────────────
if not st.session_state.messages and not st.session_state.debate_active:
    st.markdown("""
    <div style="text-align:center;padding:60px 0;opacity:0.4;">
        <div style="font-size:4rem;">🎙️</div>
        <div style="font-size:1.1rem;margin-top:12px;">
            Enter a topic above and press <strong>Start Debate</strong> to begin.
        </div>
        <div style="font-size:0.85rem;margin-top:8px;">
            Make sure Ollama is running with your chosen model pulled.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DEBATE TRIGGER LOGIC (at bottom — fires after all UI is rendered)
# ══════════════════════════════════════════════════════════════════════════════

if start_clicked and topic_input.strip():
    # Reset debate state and trigger rerun so graph runs fresh
    st.session_state.current_topic  = topic_input.strip()
    st.session_state.messages       = []
    st.session_state.debate_active  = True
    st.session_state.debate_done    = False
    st.session_state.round_count    = 0
    st.session_state.pending_user   = ""
    st.rerun()

if st.session_state.debate_active and not st.session_state.debate_done:
    try:
        _stream_debate(st.session_state.current_topic)
        st.session_state.debate_done   = True
        st.session_state.debate_active = False
        st.success(
            "✅ Debate complete! "
            "Use the sidebar to start a new debate or reset the session."
        )
    except Exception as exc:
        st.session_state.debate_active = False
        st.error(f"Debate error: {exc}")

        err = str(exc).lower()
        if "connect" in err or "refused" in err or "ollama" in err:
            st.warning(
                "**Cannot reach Ollama.** Make sure it is running:\n"
                "```bash\nollama serve\n```\n"
                f"Then pull the model:\n"
                f"```bash\nollama pull {st.session_state.model_name}\n```"
            )
