"""Scout's Streamlit UI: upload + index, Q&A (streaming), research, and approvals."""
import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from src.agent import ask_stream, build_agent, document_search, send_email
from src.extract import extract
from src.guardrails import check_input, check_output
from src.ingest import ingest
from src.research import research
from src.vectorless import answer_vectorless, build_tree

st.set_page_config(page_title="Scout")
st.title("Scout")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
    # one agent, with the read-only search tool AND the approval-gated email tool
    st.session_state.agent = build_agent(tools=[document_search, send_email])
    st.session_state.history = []
    st.session_state.pending = None  # holds an action that is waiting for approval

config = {"configurable": {"thread_id": st.session_state.session_id}}

with st.sidebar:
    st.header("Your documents")
    uploaded = st.file_uploader("Upload PDF or .txt", accept_multiple_files=True)
    if uploaded and st.button("Ingest"):
        Path("data").mkdir(exist_ok=True)
        paths = []
        for f in uploaded:
            p = Path("data") / f.name
            p.write_bytes(f.getbuffer())
            paths.append(str(p))
        chunks = ingest(paths)          # vector index (embeddings + Chroma)
        sections = build_tree(paths)     # vectorless outline (no embeddings)
        st.success(f"Indexed {chunks} chunks and {sections} sections.")
    mode = st.radio("Mode", ["Document Q&A", "Vectorless Q&A", "Extract (structured)", "Research"])
    stream = st.checkbox("Stream answers (Document Q&A only)", value=True)

for role, content in st.session_state.history:
    st.chat_message(role).write(content)

# --- Approval box (FR-18): shown only when an action is paused, waiting for a human ---
if st.session_state.pending:
    with st.chat_message("assistant"):
        st.warning(f"Approve this action?\n\n{st.session_state.pending}")
        col_a, col_r = st.columns(2)
        for label, decision, col in [("Approve", "approve", col_a), ("Reject", "reject", col_r)]:
            if col.button(label):
                out = st.session_state.agent.invoke(Command(resume=decision), config=config)
                st.session_state.pending = None
                st.session_state.history.append(("assistant", check_output(out["messages"][-1].content)))
                st.rerun()

# --- New message ---
if prompt := st.chat_input("Ask a question"):
    st.session_state.history.append(("user", prompt))
    st.chat_message("user").write(prompt)
    ok, cleaned, _ = check_input(prompt)  # input guardrail on EVERY path (FR-16/17)

    if not ok:
        reply = "That request can't be processed for safety reasons."
        st.session_state.history.append(("assistant", reply))
        st.chat_message("assistant").write(reply)

    elif mode == "Vectorless Q&A":  # retrieval by LLM navigation of the outline, no embeddings
        out = answer_vectorless(cleaned)
        reply = check_output(out["text"])
        if out["sources"]:
            reply += "\n\n*Sections used: " + ", ".join(out["sources"]) + "*"
        st.session_state.history.append(("assistant", reply))
        st.chat_message("assistant").write(reply)

    elif mode == "Extract (structured)":  # fixed-shape answer (structured output)
        result = extract(cleaned)
        with st.chat_message("assistant"):
            st.write(check_output(result.answer))
            st.caption(f"confidence {result.confidence:.2f}")
            if result.key_points:
                st.markdown("\n".join(f"- {p}" for p in result.key_points))
            if result.sources:
                st.caption("sources: " + ", ".join(result.sources))
        st.session_state.history.append(("assistant", check_output(result.answer)))

    elif mode == "Research":
        reply = research(cleaned)  # research() runs its own guards + output check
        st.session_state.history.append(("assistant", reply))
        st.chat_message("assistant").write(reply)

    elif stream:  # Document Q&A, word-by-word (FR-9) — uses ask_stream
        with st.chat_message("assistant"):
            text = st.write_stream(ask_stream(st.session_state.agent, cleaned, st.session_state.session_id))
        st.session_state.history.append(("assistant", check_output(text)))

    else:  # Q&A, non-streaming — can pause for approval
        result = st.session_state.agent.invoke({"messages": [("user", cleaned)]}, config=config)
        if "__interrupt__" in result:  # the agent asked to run a sensitive tool
            st.session_state.pending = result["__interrupt__"][0].value
            st.rerun()
        reply = check_output(result["messages"][-1].content)
        st.session_state.history.append(("assistant", reply))
        st.chat_message("assistant").write(reply)
