import streamlit as st
from langgraph_backend import chatbot, retrieve_all_threads, submit_async_task
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid
import queue

#utility functions

def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    st.session_state['message_history'] = []
    # Do NOT add to chat_threads yet - only after first message

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get('messages', [])

def set_thread_label(thread_id, label):
    st.session_state.setdefault('thread_labels', {})[thread_id] = label

def get_first_message_from_backend(thread_id):
    """Fetch first HumanMessage from SQLite backend for label"""
    messages = load_conversation(thread_id)
    for msg in messages:
        if isinstance(msg, HumanMessage):
            return msg.content[:30] + ("..." if len(msg.content) > 30 else "")
    return None

def get_thread_label(thread_id):
    # Return cached label if available
    if thread_id in st.session_state.get('thread_labels', {}):
        return st.session_state['thread_labels'][thread_id]
    # Otherwise fetch from backend (works after page refresh)
    label = get_first_message_from_backend(thread_id)
    if label:
        set_thread_label(thread_id, label)
        return label
    return "start chatting..."

# st.session_state -> dict ->

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

if 'thread_labels' not in st.session_state:
    st.session_state['thread_labels'] = {}

# NOTE: We do NOT auto-add the current thread_id to chat_threads here.
# It will be added only after the first message is sent (ChatGPT behavior).


# sidebar UI
st.sidebar.title('Langgraph MCP Chatbot')
if st.sidebar.button('New chat'):
    reset_chat()

st.sidebar.header('My conversations')
for thread_id in st.session_state['chat_threads'][::-1]:
    # get_thread_label now fetches from backend if not cached (handles page refresh)
    button_label = get_thread_label(thread_id)
    if st.sidebar.button(button_label, key=f"thread_{thread_id}"):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role='user'
            else:
                role='assistant'
            temp_messages.append({'role': role, 'content': msg.content})
            
        st.session_state['message_history'] = temp_messages

# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

#{'role': 'user', 'content': 'Hi'}
#{'role': 'assistant', 'content': 'Hello'}

user_input = st.chat_input('Type here') 

if user_input:

    # Add current thread to chat_threads on first message (ChatGPT behavior)
    current_tid = st.session_state.get('thread_id')
    if current_tid and current_tid not in st.session_state['chat_threads']:
        add_thread(current_tid)
        set_thread_label(current_tid, user_input[:30] + ("..." if len(user_input) > 30 else ""))

    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    #CONFIG= {'configurable': {'thread_id': st.session_state['thread_id']}}
    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_turn",
    }
    with st.chat_message('assistant'):
        # Use a mutable holder so the generator can set/modify it
        status_holder = {"box": None}

        def ai_only_stream():
            event_queue: queue.Queue = queue.Queue()
            async def run_stream():
                try:
                    async for message_chunk, metadata in chatbot.astream(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=CONFIG,
                        stream_mode="messages",
                    ):
                        event_queue.put((message_chunk, metadata))
                except Exception as exc:
                    event_queue.put(("error", exc))
                finally:
                    event_queue.put(None)

            submit_async_task(run_stream())

            while True:
                item = event_queue.get()
                if item is None:
                    break
                message_chunk, metadata = item
                if message_chunk == "error":
                    raise metadata

                # Lazily create & update the SAME status container when any tool runs
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Stream ONLY assistant tokens
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        # Finalize only if a tool was actually used
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="Tool finished", state="complete", expanded=False
            )
        
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})

    # Redraw immediately so sidebar shows the new thread with label
    st.rerun()