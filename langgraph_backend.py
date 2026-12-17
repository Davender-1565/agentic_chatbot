from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Literal
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage
from datetime import datetime
from langchain_nvidia_ai_endpoints import ChatNVIDIA
# from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
# async version
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.graph.message import add_messages

from dotenv import load_dotenv
import os
import sqlite3
import aiosqlite
from langgraph.prebuilt import ToolNode
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool, BaseTool
import requests
import asyncio
import threading
import time
import json
import re
import tempfile
from typing import Optional
from langchain_core.runnables import RunnableConfig
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

# Dedicated async loop for backend tasks
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()

def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)

def run_async(coro):
    return _submit_async(coro).result()

def submit_async_task(coro):
    """Schedule a coroutine on the backend event loop."""
    return _submit_async(coro)

# ---------------------------------------------------------------------------
# Local tools
# ---------------------------------------------------------------------------
def safe_duckduckgo_search(query: str) -> str:
    """
    DuckDuckGo search wrapped with timeout, retry and graceful error handling.
    Returns search results as a string, or a friendly error message on failure.
    """
    max_retries = 2
    timeout = 15  # seconds per attempt
    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            result = search_tool_raw.invoke({"query": query})
            if result and "TimeoutException" not in str(result) and "timed out" not in str(result).lower():
                return result
            last_error = Exception("search timed out")
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(1)
                continue

    return (
        "I'm unable to fetch the latest news right now — the DuckDuckGo search "
        "service is not responding (network timeout). Please try again later, "
        "or ask me about something else!"
    )


search_tool_raw = DuckDuckGoSearchRun(region="us-en")

@tool
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo for current news and information."""
    return safe_duckduckgo_search(query)


# Keep the original name referenced elsewhere if any
search_tool = duckduckgo_search

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    r = requests.get(url)
    return r.json()


# ---------------------------------------------------------------------------
# RAG: chat with uploaded PDFs (one vector store per chat thread)
# ---------------------------------------------------------------------------
# Adapted from the tutor's FAISS + OpenAI version:
# - NVIDIA embeddings instead of OpenAI (same API key as the chat model).
#   Override the model with NVIDIA_EMBED_MODEL in .env if this one is retired.
# - InMemoryVectorStore instead of FAISS (faiss-cpu has no wheel for Python 3.15);
#   it is saved to rag_store/<thread_id>/ so documents survive an app restart.
# - The tool reads thread_id from the run config instead of trusting the LLM
#   to pass it, so the model can never query another chat's documents.
# - Several PDFs per chat are supported: each upload is added to the store.
RAG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag_store")
EMBED_MODEL = os.getenv("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")

_embeddings = None
_THREAD_STORES: dict[str, InMemoryVectorStore] = {}
_RAG_LOCK = threading.Lock()


def _get_embeddings() -> NVIDIAEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = NVIDIAEmbeddings(
            model=EMBED_MODEL,
            truncate="END",
            api_key=os.getenv("NVIDIA_API_KEY"),
        )
    return _embeddings


def _thread_dir(thread_id) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", str(thread_id))
    return os.path.join(RAG_DIR, safe)


def thread_document_metadata(thread_id) -> dict:
    """{'files': [{'filename', 'pages', 'chunks'}, ...]} for a thread, or {}."""
    path = os.path.join(_thread_dir(thread_id), "meta.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def thread_has_document(thread_id) -> bool:
    return bool(thread_document_metadata(thread_id).get("files"))


def _get_store(thread_id) -> Optional[InMemoryVectorStore]:
    """Return the thread's vector store, loading it from disk if needed."""
    key = str(thread_id)
    with _RAG_LOCK:
        if key in _THREAD_STORES:
            return _THREAD_STORES[key]
        path = os.path.join(_thread_dir(key), "store.json")
        if os.path.exists(path):
            store = InMemoryVectorStore.load(path, _get_embeddings())
            _THREAD_STORES[key] = store
            return store
    return None


def ingest_pdf(file_bytes: bytes, thread_id, filename: Optional[str] = None) -> dict:
    """Split a PDF into chunks, embed them and add them to the thread's store.

    Returns a summary dict for the UI: {'filename', 'pages', 'chunks'}.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        docs = PyPDFLoader(temp_path).load()
        if not docs:
            raise ValueError("The PDF has no readable pages.")
        name = filename or os.path.basename(temp_path)
        for d in docs:
            d.metadata["source"] = name  # not the temp path

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
        if not chunks:
            raise ValueError(
                "No text found in the PDF (it may be a scanned image without a text layer)."
            )

        key = str(thread_id)
        store = _get_store(key) or InMemoryVectorStore(_get_embeddings())
        store.add_documents(chunks)

        summary = {"filename": name, "pages": len(docs), "chunks": len(chunks)}
        with _RAG_LOCK:
            _THREAD_STORES[key] = store
            os.makedirs(_thread_dir(key), exist_ok=True)
            store.dump(os.path.join(_thread_dir(key), "store.json"))
            meta = thread_document_metadata(key) or {"files": []}
            meta["files"] = [f for f in meta["files"] if f["filename"] != name] + [summary]
            with open(os.path.join(_thread_dir(key), "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        return summary
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """
    Search the PDF document(s) the user uploaded to THIS chat and return the
    most relevant passages with file name and page number.
    Use it for any question about the uploaded document's content.
    Pass a focused search query (keywords or a short question).
    """
    # `config` is injected by LangChain (not visible to the LLM): the chat's
    # thread_id comes from the run, so the model cannot pick another thread.
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    store = _get_store(thread_id) if thread_id else None
    if store is None:
        return {
            "error": "No document indexed for this chat. Ask the user to upload a PDF in the sidebar.",
            "query": query,
        }

    results = store.similarity_search(query, k=4)
    return {
        "query": query,
        "passages": [
            {
                "file": d.metadata.get("source"),
                "page": (d.metadata.get("page") or 0) + 1,  # PyPDF pages are 0-based
                "text": d.page_content,
            }
            for d in results
        ],
    }


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
nvidia_api_key = os.getenv("NVIDIA_API_KEY")

llm = ChatNVIDIA(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        temperature=0,
        timeout=120,
        max_tokens=8192,  # default (1024) truncates long answers / long Manim scripts
        api_key=os.getenv("NVIDIA_API_KEY")
    )

# ---------------------------------------------------------------------------
# MCP client (expense + local manim-server)
# ---------------------------------------------------------------------------
client = MultiServerMCPClient(
    {
        "expense": {
            "transport": "streamable_http",  # if this fails, try "sse"
            "url": "https://expense-tracker-dav.fastmcp.app/mcp"
        }
    ,
    "manim-server": {
        "transport": "stdio",
        "command": "C:\\Python315\\python.exe",
        "args": [
            "C:\\Users\\olw08\\OneDrive - ORMAE\\Desktop\\manim-mcp-server\\src\\manim_server.py"],
            "env": {"MANIM_EXECUTABLE": "C:\\Users\\olw08\\AppData\\Roaming\\Python\\Python315\\Scripts\\manim.exe"}
    }
    }
)

# ---------------------------------------------------------------------------
# MCP tool loading
# ---------------------------------------------------------------------------
def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []


mcp_tools = load_mcp_tools()

tools = [duckduckgo_search, get_stock_price, calculator, rag_tool, *mcp_tools]
llm_with_tools = llm.bind_tools(tools) if tools else llm

print(f"\n[INFO] Total tools bound to LLM: {len(tools)}")
for t in tools:
    print(f"    - {getattr(t, 'name', str(t))}")


# ---------------------------------------------------------------------------
# Custom routing: detect tool_calls and route to 'tools' node
# ---------------------------------------------------------------------------
def _route_tools(state: ChatState) -> Literal["tools", "__end__"]:
    """Route to tools node if the last message has tool_calls, else end."""
    messages = state.get("messages", [])
    if not messages:
        return "__end__"
    last_msg = messages[-1]
    tool_calls = getattr(last_msg, "tool_calls", None)
    if tool_calls:
        print(f"\n========== ROUTING: {len(tool_calls)} tool_call(s) detected -> going to 'tools' node ==========")
        for tc in tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
            print(f"    Tool: {name}, args: {args}")
        return "tools"
    print("\n========== ROUTING: no tool_calls -> going to END ==========")
    return "__end__"


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def chat_node(state: ChatState, config: RunnableConfig):
    """ LLM node that may answer or request a tool call """
    messages = state['messages']
    # response =llm_with_tools.invoke(messages)

    print("\n========== DEBUG MESSAGES ==========")
    for msg in messages:
        print(type(msg).__name__, msg.content)

    print("\n========== DEBUG LLM ==========")
    print(llm_with_tools)

    # The model does not know today's date (its training data is older), so it
    # assumes an earlier year. Prepend a fresh system message with the real date
    # on every call; it is NOT stored in the graph state / checkpoint.
    now = datetime.now().astimezone()
    system_msg = SystemMessage(content=(
        f"Current date and time: {now.strftime('%A, %d %B %Y, %H:%M %Z')}. "
        "Treat this as the real present date. Your training data may be older, so "
        "do not assume an earlier year; events dated before today are in the past, "
        "and recent dates in tool results are real, not future or simulated."
        + _rag_instructions(config)
    ))
    response = await llm_with_tools.ainvoke([system_msg, *messages])

    print("\n========== LLM RESPONSE ==========")
    print(response)

    # --- Capture manim tool name so frontend can match tool result and display video ---
    ai_content = getattr(response, "content", "") or ""
    tool_calls = getattr(response, "tool_calls", None) or []

    manim_tool_name = None
    for tc in tool_calls:
        name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
        if name and "manim" in str(name).lower():
            manim_tool_name = name
            break

    extra_kwargs = {}
    if manim_tool_name:
        extra_kwargs["manim_tool"] = manim_tool_name

    return {"messages": [response], **extra_kwargs}
    # -------------------------------------------------------------------------------

def _rag_instructions(config) -> str:
    """Tell the model whether this chat has uploaded PDFs (adapted from the tutor's system prompt)."""
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    files = thread_document_metadata(thread_id).get("files", []) if thread_id else []
    if files:
        names = ", ".join(f"'{f['filename']}'" for f in files)
        return (
            f"\n\nThe user has uploaded these PDF documents to this chat: {names}. "
            "For any question about them, call `rag_tool` with a focused search query "
            "and answer from the returned passages, citing file and page. If the "
            "passages don't contain the answer, say so instead of guessing."
        )
    return (
        "\n\nNo PDF is uploaded in this chat. If the user asks about a document, "
        "ask them to upload the PDF in the sidebar first."
    )


tool_node = ToolNode(tools) if tools else None

# ---------------------------------------------------------------------------
# Dedicated event loop for MCP tool calls (avoids stdio transport deadlocks)
# ---------------------------------------------------------------------------
_MCP_LOOP = asyncio.new_event_loop()
_MCP_THREAD = threading.Thread(target=_MCP_LOOP.run_forever, daemon=True)
_MCP_THREAD.start()


def _call_mcp_tool(tool_obj, args, config=None):
    """Call tool.ainvoke() on the dedicated MCP loop, avoiding deadlocks.

    `config` carries the thread_id to tools that need it (rag_tool).
    """
    future = asyncio.run_coroutine_threadsafe(tool_obj.ainvoke(args, config=config), _MCP_LOOP)
    return future.result(timeout=300)  # 5 minute timeout (manim server caps renders at 240s)


# Custom async tool node that properly awaits async MCP tools
async def async_tool_node(state: ChatState, config: RunnableConfig):
    """Execute tool calls from the last AI message.

    MCP tools from langchain-mcp-adapters are async-only and use stdio
    transport. We call tool.ainvoke() on a dedicated event loop running
    in its own thread to avoid event loop deadlocks.
    """
    import asyncio as _asyncio

    messages = state.get("messages", [])
    if not messages:
        return {"messages": []}
    last_msg = messages[-1]
    tool_calls = getattr(last_msg, "tool_calls", None) or []

    tool_messages = []
    for tc in tool_calls:
        name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
        args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
        call_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)

        print(f"\n========== EXECUTING TOOL: {name} ==========")
        print(f"    Args: {str(args)[:200]}...")

        result_str = None

        # Find the tool object
        tool_obj = None
        for t in tools:
            tname = getattr(t, "name", None)
            if tname == name:
                tool_obj = t
                break

        if tool_obj is None:
            result_str = f"Error: tool '{name}' not found"
        else:
            # Call ainvoke on the dedicated MCP loop via thread-safe future
            try:
                loop = _asyncio.get_event_loop()
                # Pass only the thread_id (not the whole graph config with its
                # callbacks), since the tool runs on a different event loop.
                tool_config = {"configurable": {
                    "thread_id": (config or {}).get("configurable", {}).get("thread_id")
                }}
                result = await loop.run_in_executor(
                    None, _call_mcp_tool, tool_obj, args, tool_config
                )
                result_str = str(result)
                print(f"    Result: {result_str[:500]}...")
            except _asyncio.TimeoutError:
                result_str = "Error: tool execution timed out (300s)"
                print(f"    Timeout: {name}")
            except Exception as e:
                result_str = f"Error: {e}"
                print(f"    Error: {e}")

        # Return real ToolMessage objects (not dicts): stream_mode="messages" only
        # streams message objects, and the frontend needs `.name` for the status box.
        tool_messages.append(ToolMessage(
            content=result_str,
            tool_call_id=call_id,
            name=name,
        ))

    return {"messages": tool_messages}


# ---------------------------------------------------------------------------
# Checkpointer
# ---------------------------------------------------------------------------
async def _init_checkpointer():
    conn = await aiosqlite.connect(database="chatbot.db")
    return AsyncSqliteSaver(conn)


# Checkpointer
# checkpointer = InMemorySaver()
checkpointer = run_async(_init_checkpointer())


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", async_tool_node)
    # If the LLM asked for a tool, go to ToolNode; else finish
    graph.add_conditional_edges("chat_node", _route_tools)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Thread helpers
# ---------------------------------------------------------------------------
async def _alist_threads():
    """Return thread ids ordered OLDEST -> NEWEST by last activity.

    alist() yields checkpoints newest-first (ORDER BY checkpoint_id DESC, and
    checkpoint ids are time-ordered), so the first time we see a thread is its
    most recent activity. A set() here lost that order, hence the random sidebar.
    The frontend renders the list reversed, so the newest chat ends up on top.
    """
    newest_first = {}  # dict keeps insertion order
    async for checkpoint in checkpointer.alist(None):
        tid = checkpoint.config["configurable"]["thread_id"]
        if tid not in newest_first:
            newest_first[tid] = True
    return list(reversed(list(newest_first)))


def retrieve_all_threads():
    return run_async(_alist_threads())
