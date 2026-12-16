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

tools = [duckduckgo_search, get_stock_price, calculator, *mcp_tools]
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


async def chat_node(state: ChatState):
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

tool_node = ToolNode(tools) if tools else None

# ---------------------------------------------------------------------------
# Dedicated event loop for MCP tool calls (avoids stdio transport deadlocks)
# ---------------------------------------------------------------------------
_MCP_LOOP = asyncio.new_event_loop()
_MCP_THREAD = threading.Thread(target=_MCP_LOOP.run_forever, daemon=True)
_MCP_THREAD.start()


def _call_mcp_tool(tool_obj, args):
    """Call tool.ainvoke() on the dedicated MCP loop, avoiding deadlocks."""
    future = asyncio.run_coroutine_threadsafe(tool_obj.ainvoke(args), _MCP_LOOP)
    return future.result(timeout=300)  # 5 minute timeout (manim server caps renders at 240s)


# Custom async tool node that properly awaits async MCP tools
async def async_tool_node(state: ChatState):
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
                result = await loop.run_in_executor(
                    None, _call_mcp_tool, tool_obj, args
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
