import streamlit as st
from langgraph_backend import (
    chatbot,
    retrieve_all_threads,
    submit_async_task,
    ingest_pdf,
    thread_document_metadata,
)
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

# --- PDF upload for RAG (adapted from the tutor's streamlit_rag_frontend.py) ---
# Each chat has its own documents; the backend stores them in rag_store/<thread_id>/.
_tid = str(st.session_state['thread_id'])
_doc_files = thread_document_metadata(_tid).get('files', [])

st.sidebar.subheader('Documents in this chat')
uploaded_pdf = st.sidebar.file_uploader(
    'Upload a PDF to ask questions about it',
    type=['pdf'],
    key=f"pdf_uploader_{_tid}",  # per-thread key: switching chats clears the widget
)
if uploaded_pdf is not None:
    _already = any(f['filename'] == uploaded_pdf.name for f in _doc_files)
    if not _already:
        with st.sidebar.status(f"Indexing `{uploaded_pdf.name}` …", expanded=True) as _box:
            try:
                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=_tid,
                    filename=uploaded_pdf.name,
                )
                _doc_files = thread_document_metadata(_tid).get('files', [])
                _box.update(
                    label=f"Indexed `{summary['filename']}` "
                          f"({summary['chunks']} chunks, {summary['pages']} pages)",
                    state="complete", expanded=False,
                )
            except Exception as e:
                _box.update(label=f"Could not index PDF: {e}", state="error", expanded=True)

if _doc_files:
    for f in _doc_files:
        st.sidebar.success(f"📄 {f['filename']} · {f['pages']} pages · {f['chunks']} chunks")
else:
    st.sidebar.caption('No PDF in this chat yet.')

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
        st.rerun()  # redraw so the sidebar shows this chat's documents

# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        if message.get('tools'):
            st.status(
                "Used " + ", ".join(f"`{t}`" for t in message['tools']),
                state="complete", expanded=False,
            )
        if message.get('type') == 'manim_video':
            st.video(message['content'])
        else:
            st.markdown(message['content'])

#{'role': 'user', 'content': 'Hi'}
#{'role': 'assistant', 'content': 'Hello'}

user_input = st.chat_input('Ask anything, or ask about your uploaded PDF') 

if user_input:

    # Add current thread to chat_threads on first message (ChatGPT behavior)
    current_tid = st.session_state.get('thread_id')
    if current_tid and current_tid not in st.session_state['chat_threads']:
        add_thread(current_tid)
        set_thread_label(current_tid, user_input[:30] + ("..." if len(user_input) > 30 else ""))
    elif current_tid:
        # Continuing an older chat: move it to the top (end of the list, since the
        # sidebar renders reversed), matching the order you get after a reload.
        st.session_state['chat_threads'].remove(current_tid)
        st.session_state['chat_threads'].append(current_tid)

    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.markdown(user_input)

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
        tools_used = []  # tool names used this turn (kept in history so they survive st.rerun)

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

                # Show the status box as soon as the model STARTS a tool call
                # (tool_call_chunks carry the tool name), not only after it finishes.
                if isinstance(message_chunk, AIMessage):
                    for tcc in getattr(message_chunk, "tool_call_chunks", None) or []:
                        tool_name = tcc.get("name")
                        if not tool_name:
                            continue
                        if tool_name not in tools_used:
                            tools_used.append(tool_name)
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

                # Tool finished: note it inside the same status box
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", None) or "tool"
                    if tool_name not in tools_used:
                        tools_used.append(tool_name)
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"Using `{tool_name}` …", expanded=True
                        )
                    status_holder["box"].write(f" `{tool_name}` finished")

                # Stream ONLY assistant tokens
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        # Finalize only if a tool was actually used
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="Used " + ", ".join(f"`{t}`" for t in tools_used),
                state="complete", expanded=False
            )
    _turn_start_idx = len(st.session_state['message_history'])

    # --- NEW: fetch latest backend state and render manim video if present ---
    import json, os
    video_path = None
    try:
        # The checkpointer is async (AsyncSqliteSaver), so the sync get_state() fails;
        # run aget_state() on the backend loop instead.
        latest_state = submit_async_task(chatbot.aget_state(
            config={'configurable': {'thread_id': st.session_state["thread_id"]}}
        )).result()
        state_values = latest_state.values or {}
        messages_in_state = state_values.get('messages', [])

        import re
        _VIDEO_RE = re.compile(r"([A-Za-z]:[\\/][^\n'\"]*?\.(?:mp4|mov|webm|mkv|avi))", re.IGNORECASE)

        def _extract_video_path(text):
            """Try to extract a video file path from plain text or JSON content."""
            if not text or not isinstance(text, str):
                return None
            text = text.strip()
            # Absolute Windows path anywhere in the text (handles spaces and
            # paths embedded in "[{'type': 'text', 'text': '...'}]" tool output).
            for m in _VIDEO_RE.finditer(text.replace("\\\\", "\\")):
                if os.path.exists(m.group(1)):
                    return m.group(1)
            # Direct file path
            if text.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
                return text if os.path.exists(text) else None
            # Contains a videos folder path
            if "videos" in text.lower():
                for token in text.split():
                    if token.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
                        return token if os.path.exists(token) else None
            # JSON payload
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    for key in ("path", "video_path", "file", "output", "result", "video"):
                        val = obj.get(key)
                        if val and isinstance(val, str) and val.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
                            return val if os.path.exists(val) else None
                    # recursive search
                    for val in obj.values():
                        if isinstance(val, str) and val.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
                            return val if os.path.exists(val) else None
                elif isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, str) and item.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
                            return item if os.path.exists(item) else None
            except (json.JSONDecodeError, TypeError):
                pass
            return None

        # Only look at the current turn (after the last user message), so an
        # older video in this thread is not shown again on every reply.
        for msg in reversed(messages_in_state):
            if isinstance(msg, HumanMessage):
                break
            content = getattr(msg, "content", None)
            candidate = _extract_video_path(content)
            if candidate:
                video_path = candidate
                break

        if video_path:
            st.session_state['message_history'].append(
                {'role': 'assistant', 'content': ai_message}
            )
            st.session_state['message_history'].append({
                'role': 'assistant',
                'content': video_path,
                'type': 'manim_video'
            })
        else:
            st.session_state['message_history'].append(
                {'role': 'assistant', 'content': ai_message}
            )
    except Exception as e:
        st.session_state['message_history'].append(
            {'role': 'assistant', 'content': ai_message}
        )
        print(f"[Video] Could not fetch backend state: {e}")
    # ------------------------------------------------------------------------

    # Remember which tools this turn used, so the status survives the rerun below
    if tools_used and len(st.session_state['message_history']) > _turn_start_idx:
        st.session_state['message_history'][_turn_start_idx]['tools'] = tools_used

    # Redraw immediately so sidebar shows the new thread with label
    st.rerun()