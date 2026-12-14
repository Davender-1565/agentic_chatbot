from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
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
from langgraph.prebuilt import ToolNode, tools_condition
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

#Tools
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


nvidia_api_key = os.getenv("NVIDIA_API_KEY")

llm = ChatNVIDIA(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        temperature=0,
        timeout=120,
        api_key=os.getenv("NVIDIA_API_KEY")
    )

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

def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []


mcp_tools = load_mcp_tools()

tools = [duckduckgo_search, get_stock_price, calculator, *mcp_tools]
llm_with_tools = llm.bind_tools(tools) if tools else llm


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

    response =await llm_with_tools.ainvoke(messages)

    print("\n========== LLM RESPONSE ==========")
    print(response)
    return {"messages": [response]}

tool_node= ToolNode(tools) if tools else None

async def _init_checkpointer():
    conn=await aiosqlite.connect(database="chatbot.db")
    return AsyncSqliteSaver(conn)


# Checkpointer
#checkpointer = InMemorySaver()
checkpointer = run_async(_init_checkpointer())


graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", tool_node)
    # If the LLM asked for a tool, go to ToolNode; else finish
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def retrieve_all_threads():
    return run_async(_alist_threads())