"""DocuMind AI - Full RAG Streamlit Web Application (Phase 6).

Provides a dark navy and blue-accent AI dashboard for multi-PDF upload,
validated PyPDF text extraction, configurable chunking, Sentence Transformers
embedding generation, FAISS semantic retrieval, Google Gemini question
answering, conversation history, and expandable source citations.
"""

from __future__ import annotations

import html
import logging
import os
import sys
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitAPIException

# Ensure project root is on sys.path before importing local modules
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Settings, configure_logging, get_settings
from src.document_manager import DocumentManager
from src.embeddings import EmbeddingError, EmbeddingService
from src.llm_service import (
    AuthenticationError,
    GeminiLLMService,
    LLMServiceError,
    MissingAPIKeyError,
    NetworkError,
    RateLimitError,
)
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStoreError


@st.cache_resource(show_spinner=False)
def get_cached_embedding_service(model_name: str) -> EmbeddingService:
    """Share one cached EmbeddingService across Streamlit reruns."""
    return EmbeddingService(model_name=model_name)


def sync_streamlit_secrets() -> None:
    """Bridge Streamlit Cloud secrets into os.environ when no .env is present."""
    secret_keys = (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "EMBEDDING_MODEL_NAME",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "TOP_K_RESULTS",
        "MAX_FILE_SIZE_MB",
        "PERSIST_VECTOR_STORE",
        "LOG_LEVEL",
    )
    try:
        for key in secret_keys:
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except (StreamlitAPIException, FileNotFoundError, KeyError, OSError) as exc:
        logging.getLogger("documind").debug("No Streamlit secrets loaded: %s", exc)


def inject_custom_styles(style_path: Path) -> None:
    """Load custom CSS styling from assets/style.css."""
    if style_path.exists():
        css = style_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def init_session_state(settings: Settings) -> None:
    """Initialize DocumentManager, chat history, and UI state safely."""
    if "doc_manager" not in st.session_state:
        embedder = get_cached_embedding_service(settings.embedding_model_name)
        manager = DocumentManager(
            embedding_service=embedder,
            uploads_dir=settings.uploads_dir,
            vector_store_dir=settings.vector_store_dir,
            persist=settings.persist_vector_store,
            max_file_size_bytes=settings.max_file_size_bytes,
        )
        if settings.persist_vector_store:
            try:
                manager.load_persisted_store()
            except VectorStoreError as exc:
                logging.getLogger("documind").warning(
                    "Skipped corrupted persisted store: %s",
                    exc,
                )
        st.session_state.doc_manager = manager

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "upload_status" not in st.session_state:
        st.session_state.upload_status = None
    if "chunk_size" not in st.session_state:
        st.session_state.chunk_size = settings.chunk_size
    if "chunk_overlap" not in st.session_state:
        st.session_state.chunk_overlap = settings.chunk_overlap
    if "top_k" not in st.session_state:
        st.session_state.top_k = settings.top_k_results


def render_sidebar(settings: Settings) -> None:
    """Render sidebar with brand logo, PDF uploader, document list, and RAG settings."""
    manager: DocumentManager = st.session_state.doc_manager

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-logo-icon">🧠</div>
                <div>
                    <p class="sidebar-brand-title">DocuMind AI</p>
                    <p class="sidebar-brand-sub">RAG PDF Assistant</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.subheader("Upload PDFs")
        uploaded_files = st.file_uploader(
            "Select PDF document(s)",
            type=["pdf"],
            accept_multiple_files=True,
            help=f"Maximum {settings.max_file_size_mb} MB per PDF.",
        )

        if uploaded_files and st.button(
            "Process & Index PDFs",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Extracting text, chunking, and building FAISS index..."):
                try:
                    summary = manager.ingest_pdfs(
                        list(uploaded_files),
                        chunk_size=st.session_state.chunk_size,
                        chunk_overlap=st.session_state.chunk_overlap,
                    )
                    st.session_state.upload_status = summary
                except (EmbeddingError, VectorStoreError, ValueError) as exc:
                    st.error(f"Indexing failed: {exc}")

        # Display latest processing status / per-file errors
        status = st.session_state.upload_status
        if status is not None:
            if status.added_documents:
                st.success(
                    f"Indexed {len(status.added_documents)} new PDF(s) "
                    f"({status.total_chunks_added} chunks)."
                )
            if status.updated_documents:
                st.info(
                    f"Updated {len(status.updated_documents)} modified PDF(s)."
                )
            if status.skipped_unchanged:
                st.caption(
                    f"Skipped unchanged: {', '.join(status.skipped_unchanged)}"
                )
            for err in status.errors:
                st.error(f"**{err.document_name}:** {err.error}")

        st.divider()
        docs = manager.list_documents()
        st.subheader(f"Uploaded Documents ({len(docs)})")

        if not docs:
            st.caption("No documents indexed yet.")
        else:
            for doc in docs:
                safe_name = html.escape(doc["document_name"])
                col_info, col_del = st.columns([4, 1])
                with col_info:
                    st.markdown(
                        f"""
                        <div class="doc-card">
                            <div class="doc-card-title">📄 {safe_name}</div>
                            <div class="doc-card-meta">
                                {doc['extracted_pages']}/{doc['total_pages']} pages · {doc['chunk_count']} chunks
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with col_del:
                    if st.button(
                        "🗑️",
                        key=f"remove_{doc['document_name']}",
                        help=f"Remove {doc['document_name']} and rebuild index",
                    ):
                        manager.remove_document(doc["document_name"])
                        st.session_state.upload_status = None
                        st.rerun()

            if st.button(
                "Clear All Documents",
                use_container_width=True,
                help="Remove all uploaded documents and reset the vector store",
            ):
                manager.clear_all()
                st.session_state.upload_status = None
                st.rerun()

        st.divider()
        with st.expander("⚙️ RAG Settings", expanded=False):
            new_chunk_size = st.slider(
                "Chunk Size (chars)",
                min_value=300,
                max_value=2000,
                step=50,
                value=int(st.session_state.chunk_size),
            )
            max_overlap = max(50, new_chunk_size - 50)
            default_overlap = min(int(st.session_state.chunk_overlap), max_overlap)
            new_chunk_overlap = st.slider(
                "Chunk Overlap (chars)",
                min_value=0,
                max_value=max_overlap,
                step=25,
                value=default_overlap,
            )
            new_top_k = st.slider(
                "Top-K Retrieved Chunks",
                min_value=1,
                max_value=10,
                step=1,
                value=int(st.session_state.top_k),
            )
            st.session_state.chunk_size = new_chunk_size
            st.session_state.chunk_overlap = new_chunk_overlap
            st.session_state.top_k = new_top_k

            if docs and st.button("Rebuild Index with Settings", use_container_width=True):
                with st.spinner("Re-chunking documents and rebuilding FAISS index..."):
                    rebuilt = manager.rebuild_index(
                        chunk_size=new_chunk_size,
                        chunk_overlap=new_chunk_overlap,
                    )
                st.success(f"Rebuilt index with {rebuilt} chunks.")


def render_metrics(manager: DocumentManager, settings: Settings) -> None:
    """Render top KPI summary cards."""
    docs = manager.list_documents()
    total_pages = sum(doc["extracted_pages"] for doc in docs)
    total_chunks = manager.vector_store.total_vectors
    turns = len([m for m in st.session_state.chat_history if m["role"] == "user"])

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">Uploaded Documents</div>
                <div class="metric-value metric-accent">{len(docs)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Indexed Pages</div>
                <div class="metric-value">{total_pages}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">FAISS Vector Chunks</div>
                <div class="metric-value">{total_chunks}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Active LLM</div>
                <div class="metric-value" style="font-size: 1.02rem; padding-top: 0.25rem;">
                    {html.escape(settings.gemini_model)}
                </div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Questions Asked</div>
                <div class="metric-value">{turns}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_citations(sources: list[dict]) -> None:
    """Render expandable retrieved evidence citations clearly distinct from AI text."""
    if not sources:
        return
    with st.expander(f"📚 Retrieved Source Citations ({len(sources)})", expanded=False):
        st.caption(
            "Exact passages retrieved from your uploaded PDFs (evidence only, separate from AI generation):"
        )
        for idx, src in enumerate(sources, start=1):
            safe_doc = html.escape(str(src["document_name"]))
            safe_excerpt = html.escape(str(src["text"]))
            page_num = int(src["page_number"])
            score = float(src["score"])
            st.markdown(
                f"""
                <div class="citation-card">
                    <div class="citation-header">
                        <span class="citation-badge">
                            [{idx}] 📄 {safe_doc} · Page {page_num}
                        </span>
                        <span class="citation-score">Similarity: {score:.3f}</span>
                    </div>
                    <div class="citation-excerpt">{safe_excerpt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_extracted_preview(manager: DocumentManager) -> None:
    """Render collapsible preview of extracted page text for loaded documents."""
    if not manager.documents:
        return
    with st.expander("🔍 Inspect Extracted Document Text", expanded=False):
        for doc_name, record in manager.documents.items():
            st.markdown(
                f"**{doc_name}** — {record.extracted_pages}/{record.total_pages} page(s), "
                f"{record.chunk_count} chunk(s)"
            )
            for page in record.pages:
                st.caption(f"Page {page['page_number']}")
                st.text(page["text"])
            st.divider()


def handle_user_question(question: str, settings: Settings) -> None:
    """Execute the RAG pipeline for a user question and append to chat history."""
    manager: DocumentManager = st.session_state.doc_manager
    cleaned = question.strip()
    if not cleaned:
        return

    if manager.vector_store.total_vectors == 0:
        st.warning(
            "No indexed PDFs found. Please upload and process at least one PDF "
            "document in the sidebar first."
        )
        return

    if not settings.has_valid_api_key:
        st.error(
            "GEMINI_API_KEY is missing or invalid. Please add your Gemini API key "
            "to `.env` and refresh the page."
        )
        return

    prior_history = list(st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "user", "content": cleaned, "sources": []})

    with st.chat_message("user"):
        st.markdown(cleaned)

    with (
        st.chat_message("assistant"),
        st.spinner("Searching FAISS index and generating grounded answer..."),
    ):
            try:
                llm = GeminiLLMService(
                    api_key=settings.gemini_api_key,
                    model_name=settings.gemini_model,
                )
                pipeline = RAGPipeline(
                    embedding_service=manager.embedding_service,
                    vector_store=manager.vector_store,
                    llm_service=llm,
                    top_k=st.session_state.top_k,
                )
                rag_result = pipeline.answer_question(
                    question=cleaned,
                    chat_history=prior_history,
                    top_k=st.session_state.top_k,
                )
                sources_payload = [src.model_dump() for src in rag_result.sources]
                st.markdown(rag_result.answer)
                render_citations(sources_payload)
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": rag_result.answer,
                        "sources": sources_payload,
                    }
                )
                st.rerun()
            except (
                MissingAPIKeyError,
                AuthenticationError,
                RateLimitError,
                NetworkError,
                LLMServiceError,
                EmbeddingError,
                VectorStoreError,
            ) as exc:
                error_msg = f"Unable to answer question: {exc}"
                st.error(error_msg)
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": f"⚠️ {error_msg}",
                        "sources": [],
                    }
                )
                st.rerun()


def main() -> None:
    """Main Streamlit entry point for DocuMind AI."""
    sync_streamlit_secrets()
    settings = get_settings()
    logger = configure_logging(settings.log_level)
    settings.ensure_directories()
    logger.debug("Rendering DocuMind AI dashboard.")

    st.set_page_config(
        page_title=f"{settings.app_name} — {settings.app_subtitle}",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_styles(settings.base_dir / "assets" / "style.css")
    init_session_state(settings)
    render_sidebar(settings)

    manager: DocumentManager = st.session_state.doc_manager

    st.markdown(
        f"""
        <div class="documind-hero">
            <h1>🧠 {html.escape(settings.app_name)}</h1>
            <p>{html.escape(settings.app_subtitle)} — Upload PDFs, search semantically with FAISS, and get citation-backed answers from Gemini.</p>
            <span class="status-pill">RAG Pipeline Ready · Semantic Search + Grounded Citations</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not settings.has_valid_api_key:
        st.warning(
            "GEMINI_API_KEY is not configured. You can upload and inspect PDFs now, "
            "and add your key to `.env` to enable AI question answering."
        )

    render_metrics(manager, settings)
    render_extracted_preview(manager)

    # Chat Section Header + Clear Chat button
    col_chat_title, col_clear_btn = st.columns([5, 1])
    with col_chat_title:
        st.subheader("💬 Document Q&A Chat")
    with col_clear_btn:
        if st.button(
            "Clear Chat",
            use_container_width=True,
            disabled=not st.session_state.chat_history,
            help="Clear the conversation history",
        ):
            st.session_state.chat_history = []
            st.rerun()

    if not manager.documents and not st.session_state.chat_history:
        st.markdown(
            """
            <div class="welcome-card">
                <h3>Welcome to DocuMind AI</h3>
                <p>Get started in three simple steps:</p>
                <ol>
                    <li>Upload one or more PDF files in the left sidebar and click <strong>Process &amp; Index PDFs</strong>.</li>
                    <li>Review indexed document page counts and optionally inspect extracted text above.</li>
                    <li>Ask natural-language questions below — every answer includes verified PDF filename and page citations.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Render existing conversation history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_citations(message["sources"])

    # Question Input + Send button (built into st.chat_input)
    user_prompt = st.chat_input(
        "Ask a question about your uploaded PDF documents...",
    )
    if user_prompt:
        handle_user_question(user_prompt, settings)


if __name__ == "__main__":
    main()
