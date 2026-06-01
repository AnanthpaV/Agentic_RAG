from __future__ import annotations

import os
import sys
import time
import uuid

import streamlit as st
from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from src.graph.workflow import AgenticRAGEngine
from src.ingest import extract_text

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Global font */
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stButton button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    width: 100%;
    padding: 0.5rem;
    transition: all 0.2s;
}
[data-testid="stSidebar"] .stButton button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(99,102,241,0.4);
}

/* Main area */
.main { background: #0f172a; }
.block-container { padding-top: 1rem !important; max-width: 900px; }

/* Header */
.rag-header {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1rem;
}
.rag-header h1 { color: #f1f5f9; font-size: 1.8rem; margin: 0; font-weight: 700; }
.rag-header p { color: #94a3b8; margin: 0; font-size: 0.9rem; }

/* Chat session pill */
.session-pill {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-size: 0.75rem;
    color: #64748b;
    margin-bottom: 1rem;
    display: inline-block;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    margin-bottom: 0.75rem !important;
    padding: 1rem !important;
}

/* Metrics row */
.metric-row {
    display: flex;
    gap: 1rem;
    margin: 0.75rem 0;
}
.metric-card {
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 0.6rem 1rem;
    flex: 1;
    text-align: center;
}
.metric-card .label { color: #64748b; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; }
.metric-card .value { color: #f1f5f9; font-size: 1.4rem; font-weight: 700; }

/* Provider badge */
.provider-badge {
    display: inline-block;
    background: linear-gradient(135deg, #10b981, #059669);
    color: white;
    padding: 0.15rem 0.6rem;
    border-radius: 12px;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Score bar */
.score-bar-bg {
    background: #1e293b;
    border-radius: 4px;
    height: 6px;
    margin: 3px 0 8px 0;
}
.score-bar-fill {
    height: 6px;
    border-radius: 4px;
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
}

/* Source chip */
.source-chip {
    display: inline-block;
    background: #1e3a5f;
    border: 1px solid #1e40af;
    color: #93c5fd;
    padding: 0.15rem 0.5rem;
    border-radius: 6px;
    font-size: 0.72rem;
    margin: 0.1rem;
}

/* Expander */
[data-testid="stExpander"] {
    background: #0f172a !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
}

/* Chat input */
[data-testid="stChatInput"] textarea {
    background: #1e293b !important;
    border: 1px solid #4f46e5 !important;
    color: #f1f5f9 !important;
    border-radius: 12px !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.2) !important;
}

/* Fact check unsupported */
.unsupported-claim {
    background: #450a0a;
    border-left: 3px solid #ef4444;
    padding: 0.4rem 0.8rem;
    border-radius: 0 6px 6px 0;
    margin: 0.3rem 0;
    font-size: 0.85rem;
    color: #fca5a5;
}

/* Empty state */
.empty-state {
    text-align: center;
    padding: 3rem 1rem;
    color: #475569;
}
.empty-state h3 { color: #94a3b8; font-size: 1.1rem; }
.empty-state .hint { font-size: 0.85rem; margin: 0.3rem 0; }

/* New chat button in sidebar */
.new-chat-btn button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Session state initialisation ─────────────────────────────────────────────

def _new_session() -> str:
    return str(uuid.uuid4())[:8]


if "engine" not in st.session_state:
    st.session_state.engine = AgenticRAGEngine()

if "chats" not in st.session_state:
    # List of chat sessions: [{id, title, messages, indexed_files}]
    first_id = _new_session()
    st.session_state.chats = [{"id": first_id, "title": "New Chat", "messages": [], "indexed_files": []}]
    st.session_state.active_chat = first_id

if "active_chat" not in st.session_state:
    st.session_state.active_chat = st.session_state.chats[0]["id"]

engine: AgenticRAGEngine = st.session_state.engine
provider = engine.nodes.llm.provider.upper() if engine.nodes.llm.available else "OFFLINE"
model = engine.nodes.llm.model


def _get_chat(chat_id: str) -> dict | None:
    for c in st.session_state.chats:
        if c["id"] == chat_id:
            return c
    return None


def _active_chat() -> dict:
    return _get_chat(st.session_state.active_chat) or st.session_state.chats[0]


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    # Logo + provider
    st.markdown(f"""
        <div style="padding:1rem 0 0.5rem 0;">
            <div style="font-size:1.4rem;font-weight:800;color:#f1f5f9;">🧠 Agentic RAG</div>
            <div style="margin-top:0.3rem;">
                <span class="provider-badge">{provider}</span>
                <span style="color:#64748b;font-size:0.72rem;margin-left:0.4rem;">{model}</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── New Chat button ───────────────────────────────────────────────────────
    if st.button("＋  New Chat", key="new_chat_btn", use_container_width=True):
        new_id = _new_session()
        st.session_state.chats.append({
            "id": new_id,
            "title": "New Chat",
            "messages": [],
            "indexed_files": [],
        })
        st.session_state.active_chat = new_id
        st.rerun()

    # ── Chat history list ─────────────────────────────────────────────────────
    st.markdown("<div style='color:#64748b;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;margin:0.5rem 0 0.3rem;'>Chat History</div>", unsafe_allow_html=True)

    for chat in reversed(st.session_state.chats):
        is_active = chat["id"] == st.session_state.active_chat
        label = chat["title"][:28] + ("…" if len(chat["title"]) > 28 else "")
        btn_style = "primary" if is_active else "secondary"

        col_btn, col_del = st.columns([5, 1])
        with col_btn:
            if st.button(f"{'▶ ' if is_active else ''}{label}", key=f"chat_{chat['id']}", use_container_width=True, type=btn_style):
                st.session_state.active_chat = chat["id"]
                st.rerun()
        with col_del:
            if len(st.session_state.chats) > 1:
                if st.button("✕", key=f"del_{chat['id']}", help="Delete chat"):
                    st.session_state.chats = [c for c in st.session_state.chats if c["id"] != chat["id"]]
                    if st.session_state.active_chat == chat["id"]:
                        st.session_state.active_chat = st.session_state.chats[0]["id"]
                    st.rerun()

    st.divider()

    # ── Sources ───────────────────────────────────────────────────────────────
    st.markdown("**⚡ Retrieval Sources**")
    selected_sources = st.multiselect(
        "Active sources",
        options=["vector", "web", "sql"],
        default=["vector", "web", "sql"],
        label_visibility="collapsed",
    )

    # ── Max iterations ────────────────────────────────────────────────────────
    max_iter = st.slider("Max retrieval loops", 1, 3, 3)

    st.divider()

    # ── Document upload ───────────────────────────────────────────────────────
    st.markdown("**📂 Document Upload**")
    uploads = st.file_uploader(
        "Drop PDF/TXT/MD files",
        accept_multiple_files=True,
        type=["pdf", "txt", "md"],
        label_visibility="collapsed",
    )

    if st.button("📥 Index Documents", use_container_width=True):
        if not uploads:
            st.warning("No files selected.")
        else:
            docs = []
            for f in uploads:
                text = extract_text(f.name, f.getvalue())
                if text:
                    docs.append({"content": text, "source": f.name, "metadata": {"source": f.name}})
            indexed = engine.nodes.vector_retriever.add_documents(docs)
            chat = _active_chat()
            for f in uploads:
                if f.name not in chat["indexed_files"]:
                    chat["indexed_files"].append(f.name)
            st.success(f"✅ Indexed {indexed} chunks from {len(docs)} file(s)")

    # Show indexed files for current chat
    chat_now = _active_chat()
    if chat_now.get("indexed_files"):
        st.markdown("<div style='margin-top:0.5rem;'>", unsafe_allow_html=True)
        for fname in chat_now["indexed_files"]:
            st.markdown(f"<span class='source-chip'>📄 {fname[:22]}</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # ── System info ───────────────────────────────────────────────────────────
    st.markdown("**⚙️ System**")
    llm_status = "🟢 Connected" if engine.nodes.llm.available else "🔴 Offline"
    web_status = "🟢 Active" if engine.nodes.web_retriever.available else "⚪ No key"
    st.markdown(f"""
        <div style='font-size:0.8rem;color:#94a3b8;'>
            LLM &nbsp;&nbsp;{llm_status}<br>
            Web &nbsp;&nbsp;{web_status}<br>
            Vector &nbsp;🟢 Active<br>
            SQL &nbsp;&nbsp;&nbsp;🟢 Active
        </div>
    """, unsafe_allow_html=True)


# ── Main area ─────────────────────────────────────────────────────────────────

active = _active_chat()

# Header
st.markdown(f"""
<div class="rag-header">
    <div style="font-size:2rem;">🧠</div>
    <div>
        <h1>Agentic RAG Engine</h1>
        <p>Intelligent retrieval · Multi-source · Grounded answers · <span class="provider-badge">{provider}</span></p>
    </div>
</div>
""", unsafe_allow_html=True)

# Session pill
st.markdown(f"<span class='session-pill'>Session: {active['id']} · {len(active['messages'])//2} turns</span>", unsafe_allow_html=True)

# ── Render existing messages ──────────────────────────────────────────────────

if not active["messages"]:
    st.markdown("""
    <div class="empty-state">
        <div style="font-size:3rem;margin-bottom:0.5rem;">💬</div>
        <h3>Start a conversation</h3>
        <p class="hint">Upload documents in the sidebar, then ask questions about them.</p>
        <p class="hint">Try: <em>"Summarize the uploaded document"</em></p>
        <p class="hint">Or: <em>"Compare PostgreSQL vs MySQL performance"</em></p>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in active["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and "state" in msg:
                s = msg["state"]
                confidence = float(s.get("confidence", 0.0) or 0.0)
                iterations = int(s.get("iteration_count", 0))
                sources = s.get("sources", [])
                evaluation = s.get("evaluation", {})

                # Metrics row
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("🔄 Iterations", iterations)
                col2.metric("📚 Sources", len(sources))
                col3.metric("🎯 Confidence", f"{confidence:.0%}")
                col4.metric("⭐ Score", f"{evaluation.get('overall', 0):.2f}")

                # Score bars
                if evaluation:
                    with st.expander("📊 Evaluation Scores", expanded=False):
                        scores = {
                            "Semantic Similarity": evaluation.get("semantic_similarity", 0),
                            "Completeness": evaluation.get("completeness", 0),
                            "Freshness": evaluation.get("freshness", 0),
                            "Source Authority": evaluation.get("source_authority", 0),
                            "Overall": evaluation.get("overall", 0),
                        }
                        for label, val in scores.items():
                            pct = int(val * 100)
                            color = "#10b981" if val >= 0.7 else "#f59e0b" if val >= 0.5 else "#ef4444"
                            st.markdown(f"""
                                <div style='display:flex;justify-content:space-between;font-size:0.8rem;color:#94a3b8;'>
                                    <span>{label}</span><span style='color:{color};font-weight:600;'>{pct}%</span>
                                </div>
                                <div class='score-bar-bg'>
                                    <div class='score-bar-fill' style='width:{pct}%;background:linear-gradient(90deg,{color},{color}cc);'></div>
                                </div>
                            """, unsafe_allow_html=True)

                # Retrieved docs
                docs = s.get("retrieved_docs", [])
                if docs:
                    with st.expander(f"🗂️ Retrieved Documents ({len(docs)})", expanded=False):
                        for idx, doc in enumerate(docs[:5], 1):
                            src = doc.get("source", "unknown")
                            score = doc.get("score", 0)
                            st.markdown(f"""
                                <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;'>
                                    <span style='color:#6366f1;font-weight:600;font-size:0.85rem;'>[{idx}] {src[:60]}</span>
                                    <span style='color:#64748b;font-size:0.75rem;'>score: {score:.3f}</span>
                                </div>
                            """, unsafe_allow_html=True)
                            st.markdown(f"<div style='color:#94a3b8;font-size:0.8rem;background:#0f172a;padding:0.5rem;border-radius:6px;margin-bottom:0.75rem;'>{doc.get('content','')[:300]}…</div>", unsafe_allow_html=True)

                # Sub-queries
                sub_queries = s.get("sub_queries", [])
                if sub_queries and len(sub_queries) > 1:
                    with st.expander(f"🔀 Query Decomposition ({len(sub_queries)} sub-queries)", expanded=False):
                        for i, sq in enumerate(sub_queries, 1):
                            st.markdown(f"**{i}.** {sq}")

                # Fact check
                fact_check = s.get("fact_check", [])
                if fact_check:
                    fc = fact_check[0] if isinstance(fact_check, list) else fact_check
                    unsupported = fc.get("unsupported_claims", [])
                    qualifications = fc.get("qualifications", [])
                    if unsupported or qualifications:
                        with st.expander("🔍 Fact Check", expanded=False):
                            if unsupported:
                                st.markdown("**⚠️ Unverified claims:**")
                                for claim in unsupported:
                                    st.markdown(f"<div class='unsupported-claim'>{claim}</div>", unsafe_allow_html=True)
                            if qualifications:
                                st.markdown("**✅ Supported:**")
                                for q in qualifications:
                                    st.markdown(f"<div style='color:#86efac;font-size:0.85rem;'>• {q}</div>", unsafe_allow_html=True)

                # Retrieval trace (collapsed by default)
                with st.expander("🔎 Retrieval Trace", expanded=False):
                    st.json(s.get("retrieval_trace", []))


# ── Chat input + response ─────────────────────────────────────────────────────

question = st.chat_input("Ask a question about your documents…")

if question:
    # Update chat title from first question
    if active["title"] == "New Chat" and len(active["messages"]) == 0:
        active["title"] = question[:40]

    active["messages"].append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Retrieving and reasoning…"):
            t0 = time.time()
            state = engine.run(
                question=question,
                sources=selected_sources,
                max_iterations=max_iter,
                session_id=active["id"],
            )
            elapsed = round(time.time() - t0, 2)

        answer = state.get("answer", "I could not produce an answer.")
        confidence = float(state.get("confidence", 0.0) or 0.0)
        iterations = int(state.get("iteration_count", 0))
        sources = state.get("sources", [])
        evaluation = state.get("evaluation", {})

        st.markdown(answer)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("🔄 Iterations", iterations)
        col2.metric("📚 Sources", len(sources))
        col3.metric("🎯 Confidence", f"{confidence:.0%}")
        col4.metric("⏱️ Latency", f"{elapsed}s")

        # Score bars
        if evaluation:
            with st.expander("📊 Evaluation Scores", expanded=False):
                scores = {
                    "Semantic Similarity": evaluation.get("semantic_similarity", 0),
                    "Completeness": evaluation.get("completeness", 0),
                    "Freshness": evaluation.get("freshness", 0),
                    "Source Authority": evaluation.get("source_authority", 0),
                    "Overall": evaluation.get("overall", 0),
                }
                for label, val in scores.items():
                    pct = int(val * 100)
                    color = "#10b981" if val >= 0.7 else "#f59e0b" if val >= 0.5 else "#ef4444"
                    st.markdown(f"""
                        <div style='display:flex;justify-content:space-between;font-size:0.8rem;color:#94a3b8;'>
                            <span>{label}</span><span style='color:{color};font-weight:600;'>{pct}%</span>
                        </div>
                        <div class='score-bar-bg'>
                            <div class='score-bar-fill' style='width:{pct}%;background:linear-gradient(90deg,{color},{color}cc);'></div>
                        </div>
                    """, unsafe_allow_html=True)

        docs = state.get("retrieved_docs", [])
        if docs:
            with st.expander(f"🗂️ Retrieved Documents ({len(docs)})", expanded=False):
                for idx, doc in enumerate(docs[:5], 1):
                    src = doc.get("source", "unknown")
                    score = doc.get("score", 0)
                    st.markdown(f"""
                        <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;'>
                            <span style='color:#6366f1;font-weight:600;font-size:0.85rem;'>[{idx}] {src[:60]}</span>
                            <span style='color:#64748b;font-size:0.75rem;'>score: {score:.3f}</span>
                        </div>
                    """, unsafe_allow_html=True)
                    st.markdown(f"<div style='color:#94a3b8;font-size:0.8rem;background:#0f172a;padding:0.5rem;border-radius:6px;margin-bottom:0.75rem;'>{doc.get('content','')[:300]}…</div>", unsafe_allow_html=True)

        sub_queries = state.get("sub_queries", [])
        if sub_queries and len(sub_queries) > 1:
            with st.expander(f"🔀 Query Decomposition ({len(sub_queries)} sub-queries)", expanded=False):
                for i, sq in enumerate(sub_queries, 1):
                    st.markdown(f"**{i}.** {sq}")

        fact_check = state.get("fact_check", [])
        if fact_check:
            fc = fact_check[0] if isinstance(fact_check, list) else fact_check
            unsupported = fc.get("unsupported_claims", [])
            qualifications = fc.get("qualifications", [])
            if unsupported or qualifications:
                with st.expander("🔍 Fact Check", expanded=False):
                    if unsupported:
                        st.markdown("**⚠️ Unverified claims:**")
                        for claim in unsupported:
                            st.markdown(f"<div class='unsupported-claim'>{claim}</div>", unsafe_allow_html=True)
                    if qualifications:
                        st.markdown("**✅ Supported:**")
                        for q in qualifications:
                            st.markdown(f"<div style='color:#86efac;font-size:0.85rem;'>• {q}</div>", unsafe_allow_html=True)

        with st.expander("🔎 Retrieval Trace", expanded=False):
            st.json(state.get("retrieval_trace", []))

    # Save message with full state for re-rendering
    active["messages"].append({
        "role": "assistant",
        "content": answer,
        "state": {
            "confidence": confidence,
            "iteration_count": iterations,
            "sources": sources,
            "evaluation": evaluation,
            "retrieved_docs": docs,
            "sub_queries": sub_queries,
            "fact_check": state.get("fact_check", []),
            "retrieval_trace": state.get("retrieval_trace", []),
        },
    })
