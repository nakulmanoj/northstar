"""NorthStar — Streamlit Enterprise Knowledge Assistant Interface."""

import os
import sys
from pathlib import Path

# Ensure src is on sys.path before importing northstar modules
root_dir = Path(__file__).parents[1]
if str(root_dir / "src") not in sys.path:
    sys.path.insert(0, str(root_dir / "src"))

import streamlit as st  # noqa: E402

# Forward top-level Streamlit Secrets to env vars so pydantic-settings reads them
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and _k not in os.environ:
            os.environ[_k] = _v
except Exception:
    pass

from northstar.config import get_settings  # noqa: E402
from northstar.ingestion.parsers import SUPPORTED_EXTENSIONS  # noqa: E402
from northstar.ingestion.pipeline import IngestPipeline  # noqa: E402
from northstar.knowledge.metadata import MetadataStore  # noqa: E402
from northstar.knowledge.vectorstore import VectorStore  # noqa: E402
from northstar.rag.pipeline import RAGPipeline  # noqa: E402

# Page configuration
st.set_page_config(
    page_title="NorthStar — Enterprise GenAI Assistant",
    page_icon="⭐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .citation-card {
        background-color: #F8FAFC;
        border-left: 4px solid #3B82F6;
        padding: 0.75rem 1rem;
        border-radius: 4px;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
    }
    .metric-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()
if "ingest_pipeline" not in st.session_state:
    st.session_state.ingest_pipeline = IngestPipeline()

# Helper stats functions
def get_stats():
    try:
        vs = VectorStore()
        ms = MetadataStore()
        return vs.count(), len(ms.list_documents())
    except Exception:
        return 0, 0

# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.title("⭐ NorthStar Control")
    st.caption("Enterprise RAG & Grounded Knowledge")

    chunk_count, doc_count = get_stats()
    st.markdown("### 📊 Knowledge Repository")
    col1, col2 = st.columns(2)
    col1.metric("Documents", doc_count)
    col2.metric("Chunks", chunk_count)

    st.divider()

    st.markdown("### 📥 Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload enterprise documents",
        type=[ext.replace(".", "") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        help="Supported: PDF, DOCX, HTML, TXT, CSV, JSON, Markdown",
    )

    if uploaded_files and st.button("Index Documents", type="primary"):
        settings = get_settings()
        upload_dir = settings.upload_dir
        upload_dir.mkdir(parents=True, exist_ok=True)

        progress_bar = st.progress(0)
        total = len(uploaded_files)

        for i, up_file in enumerate(uploaded_files):
            save_path = upload_dir / up_file.name
            with open(save_path, "wb") as f:
                f.write(up_file.getbuffer())

            try:
                res = st.session_state.ingest_pipeline.ingest_file(save_path)
                st.success(f"Indexed **{up_file.name}** ({res['chunks_created']} chunks)")
            except Exception as e:
                st.error(f"Failed to ingest {up_file.name}: {e}")

            progress_bar.progress((i + 1) / total)

        st.rerun()

    st.divider()
    st.markdown("### ⚙️ Pipeline Configuration")
    top_k = st.slider("Retrieved Chunks (top-k)", min_value=1, max_value=15, value=5)
    use_hybrid = st.toggle("Hybrid Search (Vector + BM25)", value=True)
    mask_pii = st.toggle("PII Masking & Anonymization", value=True)

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear Knowledge Base"):
        try:
            VectorStore().reset()
            ms = MetadataStore()
            for doc in ms.list_documents():
                ms.delete_document(doc["doc_id"])
            st.session_state.pipeline = RAGPipeline()
            st.session_state.ingest_pipeline = IngestPipeline()
        except Exception as e:
            st.error(f"Failed to reset knowledge base: {e}")
        st.rerun()

# ── Main Chat Interface ────────────────────────────────────
st.markdown(
    '<div class="main-header">⭐ NorthStar GenAI Knowledge Assistant</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Citation-grounded enterprise answers with hybrid retrieval, '
    "guardrails, and automated evaluation.</div>",
    unsafe_allow_html=True,
)

# Display existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "citations" in msg and msg["citations"]:
            with st.expander(f"📚 Verified Sources ({len(msg['citations'])})", expanded=False):
                for c in msg["citations"]:
                    page_info = f" | Page {c['page']}" if c.get("page") else ""
                    st.markdown(
                        f"""
                        <div class="citation-card">
                            <strong>[{c['ref']}] {c['source']}</strong>{page_info}<br/>
                            <em>\"{c['snippet']}\"</em>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        if "metadata" in msg:
            meta = msg["metadata"]
            st.caption(
                f"⚡ {meta.get('latency_ms', 0)} ms | "
                f"Grounding Score: {meta.get('grounding_score', 0):.0%} | "
                f"Model: {meta.get('model', 'gemini-3.5-flash-lite')}"
            )

# Handle user input
chat_placeholder = "Ask a question about enterprise policies, products, or guidelines..."
if prompt := st.chat_input(chat_placeholder):
    # Render user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge repository and verifying grounding..."):
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            response = st.session_state.pipeline.answer(
                query=prompt,
                conversation_history=history,
                top_k=top_k,
                use_hybrid=use_hybrid,
                mask_pii=mask_pii,
            )

        # Show guardrail warnings if present
        if response.guardrail_warnings:
            st.warning(f"🛡️ Guardrail alert: {', '.join(response.guardrail_warnings)}")

        # Render answer
        st.markdown(response.answer)

        # Render citations
        citations_data = []
        if response.citations:
            with st.expander(f"📚 Verified Sources ({len(response.citations)})", expanded=True):
                for c in response.citations:
                    page_info = f" | Page {c.page}" if c.page else ""
                    st.markdown(
                        f"""
                        <div class="citation-card">
                            <strong>[{c.ref}] {c.source}</strong>{page_info}<br/>
                            <em>\"{c.snippet}\"</em>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    citations_data.append(
                        {
                            "ref": c.ref,
                            "source": c.source,
                            "page": c.page,
                            "snippet": c.snippet,
                        }
                    )

        # Metadata caption
        st.caption(
            f"⚡ {response.latency_ms} ms | "
            f"Grounding Score: {response.grounding_score:.0%} | "
            f"Model: {response.model} | "
            f"Trace: {response.trace_id[:8]}"
        )

        # Save to chat history
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response.answer,
                "citations": citations_data,
                "metadata": {
                    "latency_ms": response.latency_ms,
                    "grounding_score": response.grounding_score,
                    "model": response.model,
                },
            }
        )
