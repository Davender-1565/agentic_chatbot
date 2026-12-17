# LangGraph MCP Chatbot

A multi-tool AI chatbot built with **LangGraph** and **Streamlit**, powered by NVIDIA's
**Nemotron 3 Ultra** model. It can search the web, check stock prices, do arithmetic,
track expenses through a remote **MCP** server, answer questions about **PDFs you upload**
(RAG), and render **Manim animation videos** through a local MCP server, then play them
right in the chat.

Conversations are saved to SQLite, so they survive page reloads and restarts.

---

## Features

- **Streaming chat UI** in Streamlit, with Markdown rendering
- **Tool calling** with a live status box ("Using `duckduckgo_search` …" → "Used `duckduckgo_search`")
- **Persistent multi-thread conversations**: every chat is stored in `chatbot.db`;
  the sidebar lists them most recent first
- **MCP integration** via `langchain-mcp-adapters`:
  - `expense`: a remote expense tracker (streamable HTTP)
  - `manim-server`: a local server that renders Manim scenes to MP4 (stdio)
- **Chat with your PDFs (RAG)**: upload a PDF in the sidebar and ask about it; answers
  cite the file and page. Each chat has its own documents, saved to disk
- **In-chat video playback**: when Manim renders a video, it appears under the reply
- **Date-aware answers**: the current date is given to the model on every call, so it
  doesn't mistake recent news for "future" events

### Tools available to the model

| Tool | Source | What it does |
|------|--------|--------------|
| `duckduckgo_search` | local | Web search for news and current information (with retries) |
| `get_stock_price` | local | Latest stock quote from Alpha Vantage |
| `rag_tool` | local | Searches the PDFs uploaded to the current chat and returns the best passages |
| `calculator` | local | `add`, `sub`, `mul`, `div` on two numbers |
| `add_expense`, `list_expenses`, `summarize` | `expense` MCP server | Record and summarize expenses |
| `execute_manim_code`, `cleanup_manim_temp_dir` | `manim-server` MCP server | Render a Manim scene to MP4 |

---

## How it works

```mermaid
flowchart LR
    UI[Streamlit UI<br/>streamlit_frontend.py] -->|astream messages| G
    subgraph G[LangGraph graph - langgraph_backend.py]
        C[chat_node<br/>Nemotron LLM] -->|tool_calls?| T[tools node]
        T --> C
    end
    C -->|no tool calls| END((END))
    T --> L[Local tools<br/>search, stocks, calculator]
    T --> E[expense MCP<br/>HTTP]
    T --> M[manim-server MCP<br/>stdio]
    G <--> DB[(chatbot.db<br/>AsyncSqliteSaver)]
```

1. **`chat_node`** sends the conversation, plus a system message with today's date, to
   the LLM, which has all tools bound to it.
2. If the model asks for a tool, the graph routes to the **`tools` node**, which runs
   each call and returns `ToolMessage`s, then goes back to `chat_node`.
3. When the model answers without a tool call, the graph ends.
4. The frontend streams tokens as they arrive, shows tool status, and after the turn
   looks for an `.mp4` path in the tool output to play with `st.video`.

MCP tools are async-only, so the backend runs them on a dedicated asyncio event loop in a
background thread, with a 300-second timeout.

**PDF search (RAG):** an uploaded PDF is split into 1,000-character chunks (200 overlap),
embedded with NVIDIA's `nemotron-3.5-embed-1b`, and stored in an in-memory vector store
saved under `rag_store/<thread_id>/`. When you ask about it, the model calls `rag_tool`,
which returns the 4 most similar passages with file name and page. The tool takes the chat's
`thread_id` from the run config rather than from the model, so a chat can only search its
own documents.

---

## Project structure

```
chatbot/
├── langgraph_backend.py      # LLM, tools, MCP client, graph, SQLite checkpointer
├── streamlit_frontend.py     # Chat UI, thread sidebar, tool status, video display
├── requirements.txt
├── .env                      # API keys (not committed)
├── chatbot.db                # Conversation history (created automatically, not committed)
├── rag_store/                # Uploaded-PDF vector stores, one folder per chat (not committed)
└── notebooks/                # Learning notebooks (reference only, not used by the app)
    ├── base_chatbot.ipynb               # A basic LangGraph chatbot
    ├── chatbot_with_persistence.ipynb   # Adding checkpoint persistence
    └── persistence_notebook.ipynb       # Persistence experiments
```

---

## Setup

### 1. Prerequisites

- Python 3.11 or newer
- An **NVIDIA API key** from [build.nvidia.com](https://build.nvidia.com)
- *(Optional, for videos)* [Manim Community](https://docs.manim.community/en/stable/installation.html)
  and a local copy of the Manim MCP server (see step 4)

### 2. Install

```bash
git clone https://github.com/Davender-1565/agentic_chatbot.git
cd agentic_chatbot

python -m venv chatbot_env
# Windows
chatbot_env\Scripts\activate
# macOS / Linux
source chatbot_env/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
NVIDIA_API_KEY=your-nvidia-api-key

# Optional: embedding model for PDF search (default: nvidia/nemotron-3.5-embed-1b)
# NVIDIA_EMBED_MODEL=nvidia/nemotron-3.5-embed-1b

# Optional: LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your-langsmith-key
LANGCHAIN_PROJECT=your-project-name
```

`.env` is listed in `.gitignore`. Never commit it.

### 4. Configure the MCP servers

The servers are set up in `langgraph_backend.py` in the `MultiServerMCPClient({...})` block.

**`expense`** points at a hosted server and needs no setup.

**`manim-server`** runs locally over stdio. Update the three paths to match your machine:

```python
"manim-server": {
    "transport": "stdio",
    "command": "C:\\Python315\\python.exe",               # Python that has `mcp` installed
    "args": ["C:\\path\\to\\manim-mcp-server\\src\\manim_server.py"],
    "env": {"MANIM_EXECUTABLE": "C:\\path\\to\\manim.exe"}  # output of `where manim` / `which manim`
}
```

If an MCP server can't be reached at startup, the app still runs with the tools that did load.
The terminal prints the list of tools bound to the model.

### 5. Run

```bash
streamlit run streamlit_frontend.py
```

Then open the URL Streamlit prints, usually http://localhost:8501.

---

## Example prompts

- *"Use DuckDuckGo to summarize last month's tech news"*
- *"What's the current price of TSLA?"*
- *"Multiply 1234 by 5678"*
- *"Add an expense of 450 for groceries today"* / *"Summarize my expenses for December"*
- *"Generate a video of a circle turning into a square"*
- *"Make a video to visualize eigenvalues and eigenvectors"*
- After uploading a PDF: *"Summarize this document"* / *"What does my PDF say about the deadline?"*

---

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| Manim tool times out | The Manim subprocess must not inherit the MCP stdio pipe. Run it with `stdin=subprocess.DEVNULL`, and don't `print()` to stdout inside a stdio MCP server. |
| `FileNotFoundError: [WinError 2]` from a Manim render | The scene uses `MathTex`, `Tex` or `Matrix`, which need LaTeX. Use `Text(...)` instead, or install [MiKTeX](https://miktex.org/) or TeX Live. |
| Video renders but doesn't appear in chat | The tool result must contain the absolute `.mp4` path, and the file must exist on the machine running Streamlit. |
| Model says recent dates are "in the future" | The model doesn't know today's date. The backend adds it as a system message on every call; make sure that code is present. |
| Replies are cut off mid-sentence | Increase `max_tokens` on `ChatNVIDIA` (default is 1024; this project uses 8192). |
| PDF upload says "No text found" | The PDF is a scanned image with no text layer. Run it through OCR first. |
| PDF upload fails with `[410] Gone` | NVIDIA retired the embedding model. Pick a current one from the [model catalog](https://build.nvidia.com) and set `NVIDIA_EMBED_MODEL` in `.env`. Then re-upload, since stored vectors only work with the model that made them. |
| DuckDuckGo search fails | The search service is rate-limited or unreachable. The tool retries, then returns a friendly error. |

---

## Known limitations

- When you reopen an old chat from the sidebar, it shows text only. Tool status boxes
  and videos appear only for turns made in the current session.
- Manim videos render at low quality (480p, 15 fps) to keep renders fast.
- The `manim-server` paths in `langgraph_backend.py` are machine-specific.

---

## Tech stack

[LangGraph](https://langchain-ai.github.io/langgraph/) ·
[LangChain](https://python.langchain.com/) ·
[langchain-mcp-adapters](https://github.com/langchain-ai/langchain-mcp-adapters) ·
[NVIDIA AI Endpoints](https://build.nvidia.com) ·
[Streamlit](https://streamlit.io/) ·
[Manim Community](https://www.manim.community/) ·
SQLite
