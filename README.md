# 🎙️ Debate Arena AI

> A production-ready multi-agent debate simulator built with **LangGraph**, **Ollama**, **ChromaDB**, and **Streamlit**.

---

## 📖 Project Description

Debate Arena AI lets you enter any debate topic and watch **four specialized AI agents** argue it out in real time — all running **100% locally** via Ollama.  You can jump in as a **5th participant** at any time, and at the end export the entire debate as a **podcast MP3**.

### The Four Agents

| Agent | Avatar | Personality |
|---|---|---|
| **Optimist** | 🌟 | Positive, enthusiastic, highlights opportunities |
| **Skeptic** | 🔍 | Doubtful, risk-focused, challenges assumptions |
| **Ethicist** | ⚖️ | Moral, principled, societal-impact lens |
| **Fact-Checker** | 📊 | Evidence-based, corrects inaccuracies, cites data |

### Architecture

```
User Input (topic)
       │
       ▼
 LangGraph StateGraph
 ┌──────────────────────────────────────────┐
 │  Optimist → Skeptic → Ethicist → Fact-Checker
 │       ↑                              │
 │       └──── (repeat N rounds) ───────┘
 │                    │
 │              [User node] ← injected between rounds
 └──────────────────────────────────────────┘
       │
       ▼
 ChromaDB (persistent semantic memory)
       │
       ▼
 Streamlit (live chat UI + podcast export)
```

### Long-Term Memory

Every message spoken is embedded and stored in **ChromaDB**.  Before each turn, the most semantically relevant past statements are retrieved and injected into the agent's context — giving it genuine memory across debate sessions.

---

## 🛠️ Installation

### Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com) installed and running

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/debate-arena-ai.git
cd debate-arena-ai
```

### Step 2 — Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Pull an Ollama model

```bash
# Recommended (fast, good quality)
ollama pull llama3.1:8b

# Alternative (larger, higher quality)
ollama pull qwen2.5:14b
```

### Step 5 — Configure environment (optional)

```bash
cp .env.example .env
# Edit .env if your Ollama runs on a non-default port
```

---

## ▶️ How to Run

Make sure Ollama is running in a separate terminal:

```bash
ollama serve
```

Then start the app:

```bash
streamlit run ui/app.py
```

Open your browser at **http://localhost:8501**

---

## 🎮 How to Use

1. **Enter a topic** in the text box at the top  
   _Example: "Should universities ban AI tools like ChatGPT?"_

2. **Click "🚀 Start Debate"** — the four agents will begin debating immediately.

3. **Watch the live chat** — each agent speaks one at a time with streaming text.

4. **Jump in** — type your own argument in the "Your Turn" box below the chat and click **Send 📨**.  
   Your message will be injected into the debate between rounds.

5. **Adjust settings** in the sidebar:
   - Choose the Ollama model
   - Set the number of rounds (1–5)
   - View/clear ChromaDB memory stats

6. **Export as Podcast** — click **"🎙️ Export as Podcast MP3"** after the debate ends.  
   gTTS will read the full transcript aloud and offer an MP3 download.

---

## 📁 Project Structure

```
debate-arena-ai/
├── agents/
│   ├── __init__.py          # Agent registry and AGENT_ORDER
│   ├── optimist.py          # Optimist agent (positive, forward-thinking)
│   ├── skeptic.py           # Skeptic agent (critical, risk-aware)
│   ├── ethicist.py          # Ethicist agent (moral, principled)
│   └── fact_checker.py      # Fact-Checker agent (evidence-based)
├── memory/
│   ├── __init__.py
│   └── chroma_store.py      # ChromaDB persistent memory store
├── graph/
│   ├── __init__.py
│   └── debate_graph.py      # LangGraph StateGraph workflow
├── ui/
│   └── app.py               # Streamlit UI (chat, streaming, podcast export)
├── chroma_db/               # Auto-created — ChromaDB vector store
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🖼️ Screenshots Description

### Main Screen
Dark-themed interface with a gradient title "🎙️ Debate Arena AI". Topic input at the top with a "Start Debate" button.

### Live Debate
Color-coded chat bubbles for each agent — blue for Optimist, red for Skeptic, green for Ethicist, yellow for Fact-Checker — streaming word by word with round dividers.

### User Participation
A text input below the chat allows the user to type their own argument, which gets injected as a purple bubble.

### Sidebar
Settings panel showing model selector, round slider, memory stats counter, and agent legend cards.

### Podcast Export
After debate completion, a button generates and downloads an MP3 of the full transcript narrated by gTTS.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `connection refused` | Make sure `ollama serve` is running |
| `model not found` | Run `ollama pull llama3.1:8b` |
| Slow responses | Use `llama3.1:8b` instead of `qwen2.5:14b` |
| ChromaDB error | Delete `./chroma_db` folder and restart |
| gTTS error | Check internet connection (gTTS requires it for audio synthesis) |

---

## 📄 License

MIT — free to use, modify, and distribute.
