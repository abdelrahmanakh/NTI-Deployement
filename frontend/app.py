import sys
from pathlib import Path
import tempfile
import traceback
import hashlib

# ============================================================
# PROJECT ROOT
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# ============================================================
# IMPORTS
# ============================================================

import streamlit as st

from src.ingestion import PDFLoader
from src.chunking import TextChunker
from src.embeddings import GeminiEmbedder
from src.vector_store import ChromaVectorStore
from src.retriever import Retriever
from src.generator import HybridGenerator
from src.learning_tools import LearningTools
from src.youtube_processor import YouTubeProcessor
from src.podcast import PodcastGenerator
from src.image_processor import GeminiImageProcessor


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Gemini EduRAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# VISUAL IDENTITY
# ============================================================
#
# Design tokens for Gemini EduRAG.
#
# Palette:
#   Ink       #1B2A41  headings, primary text
#   Parchment #FAF7F0  page background (warm paper, not stark white)
#   Panel     #FFFFFF  card surfaces
#   Amber     #E8A33D  primary accent (highlighter-pen amber)
#   Sage      #6E8F76  success / grounded-answer accent
#   Rust      #C1502E  error / warning accent
#   Ink-40    #5B6B80  secondary text
#
# Type:
#   Display: "Source Serif 4"  — headings, evokes a textbook, not a SaaS dashboard
#   Body:    "Inter"           — UI text, legible at small sizes
#   Mono:    "IBM Plex Mono"   — citations, timestamps, source tags
#
# Layout principle (redesign):
#   The sidebar is navigation + status ONLY. Every upload control and
#   every generated result lives in the main content area, inside tabs,
#   so results always render at full width instead of being squeezed
#   into a 380px rail.
# ============================================================

st.markdown(
    """
    <style>

    @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

    :root {
        --ink: #1B2A41;
        --ink-40: #5B6B80;
        --parchment: #FAF7F0;
        --panel: #FFFFFF;
        --amber: #E8A33D;
        --amber-deep: #C97F1E;
        --sage: #6E8F76;
        --rust: #C1502E;
        --hairline: #E4DDCC;
    }

    .stApp {
        background: var(--parchment);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, sans-serif;
        color: var(--ink);
    }

    h1, h2, h3,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3 {
        font-family: 'Source Serif 4', Georgia, serif !important;
        font-weight: 600 !important;
        color: var(--ink) !important;
        letter-spacing: -0.01em;
    }

    section[data-testid="stSidebar"] {
        background: var(--ink);
        border-right: 1px solid var(--hairline);
    }

    section[data-testid="stSidebar"] * {
        color: #EDE7D9 !important;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        font-family: 'Source Serif 4', Georgia, serif !important;
        color: #FFFFFF !important;
    }

    section[data-testid="stSidebar"] hr {
        border-color: rgba(237, 231, 217, 0.18);
    }

    section[data-testid="stSidebar"] .stButton button {
        background: transparent;
        border: 1px solid rgba(237, 231, 217, 0.35);
        color: #EDE7D9 !important;
        border-radius: 6px;
        font-weight: 500;
        transition: border-color 0.15s ease, background 0.15s ease;
    }

    section[data-testid="stSidebar"] .stButton button:hover {
        border-color: var(--amber);
        background: rgba(232, 163, 61, 0.12);
        color: #FFFFFF !important;
    }

    .edurag-status-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.35rem 0;
        font-size: 0.85rem;
    }

    .edurag-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        flex: 0 0 auto;
    }

    .edurag-dot-on { background: #7FBF8F; }
    .edurag-dot-off { background: #5B6B80; }
    .edurag-dot-warn { background: var(--amber); }

    /* Body text inside markdown (paragraphs, lists, table cells) must
       always be fully opaque ink, never inherit a faded default. */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] td,
    [data-testid="stMarkdownContainer"] th,
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stMarkdownContainer"] span {
        color: var(--ink) !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--panel);
        border: 1px solid var(--hairline) !important;
        border-radius: 10px !important;
        box-shadow: 0 1px 2px rgba(27, 42, 65, 0.04);
    }

    .stButton button[kind="primary"],
    div[data-testid="stForm"] .stButton button {
        background: var(--amber) !important;
        border: none !important;
        color: var(--ink) !important;
        font-weight: 600;
        border-radius: 6px;
    }

    .stButton button[kind="primary"]:hover {
        background: var(--amber-deep) !important;
    }

    .stButton button[kind="secondary"] {
        border-radius: 6px;
        border: 1px solid var(--hairline);
    }

    [data-testid="stCaptionContainer"],
    .stCaption {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.78rem !important;
        color: var(--ink-40) !important;
        letter-spacing: 0.01em;
    }

    div[data-testid="stAlertContentInfo"] {
        color: var(--ink);
    }

    div[data-baseweb="notification"] {
        border-radius: 8px;
    }

    .edurag-hero {
        background: linear-gradient(135deg, #1B2A41 0%, #2C4159 100%);
        border-radius: 14px;
        padding: 2rem 2.4rem;
        margin-bottom: 1.2rem;
        position: relative;
        overflow: hidden;
    }

    .edurag-hero::after {
        content: "";
        position: absolute;
        right: -60px;
        top: -60px;
        width: 220px;
        height: 220px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(232,163,61,0.22) 0%, rgba(232,163,61,0) 70%);
    }

    .edurag-hero-eyebrow {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: var(--amber);
        margin-bottom: 0.5rem;
    }

    .edurag-hero-title {
        font-family: 'Source Serif 4', Georgia, serif;
        font-weight: 700;
        font-size: 2.1rem;
        color: #FFFFFF;
        margin: 0 0 0.4rem 0;
        line-height: 1.15;
    }

    .edurag-hero-sub {
        font-family: 'Inter', sans-serif;
        font-size: 0.98rem;
        color: #C9D2DE;
        max-width: 680px;
        line-height: 1.5;
        margin: 0;
    }

    .edurag-source-tag {
        display: inline-block;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        background: #FDF0D9;
        border: 1px solid #EFCB8B;
        color: #8A5A16;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        margin: 0.15rem 0.3rem 0.15rem 0;
        transform: rotate(-0.4deg);
    }

    .edurag-section-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--ink-40);
        border-bottom: 1px solid var(--hairline);
        padding-bottom: 0.4rem;
        margin: 1.2rem 0 1rem 0;
    }

    button[data-baseweb="tab"] {
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        font-size: 0.95rem;
    }

    button[data-baseweb="tab"] p {
        font-size: 0.95rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# INITIALIZE COMPONENTS
# ============================================================

@st.cache_resource
def initialize_components():

    embedder = GeminiEmbedder()

    vector_store = ChromaVectorStore(
        persist_directory="data/chroma",
        collection_name="documents",
    )

    retriever = Retriever(
        vector_store=vector_store,
        embedder=embedder,
        top_k=3,
    )

    generator = HybridGenerator()

    learning_tools = LearningTools(
        generator=generator,
    )

    podcast_generator = PodcastGenerator()

    youtube_processor = YouTubeProcessor()

    image_processor = GeminiImageProcessor()

    return (
        embedder,
        vector_store,
        retriever,
        generator,
        learning_tools,
        podcast_generator,
        youtube_processor,
        image_processor,
    )


try:

    (
        embedder,
        vector_store,
        retriever,
        generator,
        learning_tools,
        podcast_generator,
        youtube_processor,
        image_processor,
    ) = initialize_components()

    components_ready = True

except Exception as e:

    components_ready = False

    st.error(
        f"Failed to initialize RAG components: {e}"
    )

    with st.expander("Developer Details"):

        st.code(
            traceback.format_exc()
        )


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_SESSION_STATE = {
    "messages": [],
    "document_loaded": False,
    "document_name": None,
    "chunk_count": 0,
    "source_type": None,
    "youtube_loaded": False,
    "youtube_url": None,
    "youtube_video_id": None,
    "youtube_chunk_count": 0,
    "test_results": None,
    "podcast_script": None,
    "podcast_audio": None,
    "podcast_topic": "",
    "image_analysis": None,
    "image_name": None,
    "image_preview_bytes": None,
    "pdf_chat_messages": [],
    "youtube_chat_messages": [],
    "image_chat_messages": [],
    "tutor_answer": None,
    "tutor_docs": None,
    "summary_result": None,
    "summary_docs": None,
    "explain_result": None,
    "explain_docs": None,
    "quiz_result": None,
    "quiz_docs": None,
    "flashcards_result": None,
    "flashcards_docs": None,
    "study_guide_result": None,
    "study_guide_docs": None,
}

for key, value in DEFAULT_SESSION_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def make_file_hash(uploaded_file) -> str:

    data = uploaded_file.getvalue()

    return hashlib.sha256(
        data
    ).hexdigest()


def retrieve_learning_context(
    query: str,
    top_k: int = 5,
):

    if not components_ready:

        raise RuntimeError(
            "RAG components are not ready."
        )

    query = query.strip()

    if not query:

        raise ValueError(
            "Query cannot be empty."
        )

    documents = retriever.retrieve(
        query=query,
        top_k=top_k,
    )

    if not documents:

        raise ValueError(
            "No relevant knowledge was retrieved."
        )

    return documents


def render_source_tags(
    documents: list,
) -> None:
    """
    Render retrieved documents as margin-note style source tags,
    e.g. [lecture.pdf · p.3] or [youtube · 02:15-03:10], so every
    grounded answer visibly shows what it was grounded in.
    """

    if not documents:
        return

    seen = set()
    tags_html = []

    for doc in documents:

        source = doc.get("source", "unknown")
        page = doc.get("page", None)
        start_ts = doc.get("start_timestamp")
        end_ts = doc.get("end_timestamp")

        if source == "youtube" and start_ts:
            label = f"youtube · {start_ts}"
            if end_ts:
                label += f"–{end_ts}"
        elif page not in (None, "unknown"):
            label = f"{source} · p.{page}"
        else:
            label = str(source)

        if label in seen:
            continue

        seen.add(label)
        tags_html.append(
            f'<span class="edurag-source-tag">{label}</span>'
        )

    if tags_html:

        st.markdown(
            '<div style="margin-top: 0.6rem;">'
            + "".join(tags_html)
            + "</div>",
            unsafe_allow_html=True,
        )


def reset_derived_results() -> None:
    """
    Clear previously generated tool outputs when the active
    knowledge source changes, so stale answers from a prior
    PDF/video never linger next to a new one.
    """

    st.session_state.tutor_answer = None
    st.session_state.tutor_docs = None
    st.session_state.summary_result = None
    st.session_state.summary_docs = None
    st.session_state.explain_result = None
    st.session_state.explain_docs = None
    st.session_state.quiz_result = None
    st.session_state.quiz_docs = None
    st.session_state.flashcards_result = None
    st.session_state.flashcards_docs = None
    st.session_state.study_guide_result = None
    st.session_state.study_guide_docs = None
    st.session_state.podcast_script = None
    st.session_state.podcast_audio = None
    st.session_state.pdf_chat_messages = []
    st.session_state.youtube_chat_messages = []


# ============================================================
# SIDEBAR — NAVIGATION + STATUS ONLY
# ============================================================
#
# Redesign rule: the sidebar never hosts an uploader, a text input
# tied to a generation action, or a generated result. It only shows
# where things stand. All actual work happens in the main tabs below.
# ============================================================

with st.sidebar:

    st.title("🎓 Gemini EduRAG")

    st.caption(
        "Multimodal AI Learning Assistant"
    )

    st.divider()

    if st.button(
        "➕ New Chat",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.subheader("System Status")

    dot_class = "edurag-dot-on" if components_ready else "edurag-dot-off"
    dot_label = "RAG components ready" if components_ready else "RAG components failed"

    st.markdown(
        f'<div class="edurag-status-row">'
        f'<span class="edurag-dot {dot_class}"></span>{dot_label}</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.document_loaded:

        source_label = (
            f"{st.session_state.source_type.upper()} · "
            f"{st.session_state.chunk_count} chunks"
        )

        st.markdown(
            f'<div class="edurag-status-row">'
            f'<span class="edurag-dot edurag-dot-on"></span>{source_label}</div>',
            unsafe_allow_html=True,
        )

        st.caption(st.session_state.document_name or "")

    else:

        st.markdown(
            '<div class="edurag-status-row">'
            '<span class="edurag-dot edurag-dot-warn"></span>'
            'No knowledge loaded yet</div>',
            unsafe_allow_html=True,
        )

    if st.session_state.image_analysis:

        st.markdown(
            f'<div class="edurag-status-row">'
            f'<span class="edurag-dot edurag-dot-on"></span>'
            f'Image analyzed: {st.session_state.image_name}</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    st.caption(
        "Upload material and run tools from the "
        "tabs in the main panel →"
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="edurag-hero">
        <div class="edurag-hero-eyebrow">Retrieval-Augmented Learning</div>
        <p class="edurag-hero-title">Gemini EduRAG</p>
        <p class="edurag-hero-sub">
            Turn a PDF, a lecture video, or a photo of a whiteboard
            into a study partner that only tells you what's actually
            in your material — with the source and page cited every time.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# STATUS STRIP
# ============================================================

if st.session_state.document_loaded:

    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:0.6rem;
                    background:#EFF5F0; border:1px solid #CFE2D3;
                    border-radius:8px; padding:0.7rem 1rem;
                    margin-bottom:1.4rem;">
            <span style="font-family:'IBM Plex Mono',monospace;
                        font-size:0.75rem; letter-spacing:0.08em;
                        text-transform:uppercase; color:#3F6B49;
                        font-weight:500;">
                ● Knowledge loaded
            </span>
            <span style="color:var(--ink-40); font-size:0.85rem;">
                {st.session_state.source_type.upper()} ·
                {st.session_state.document_name} ·
                {st.session_state.chunk_count} chunks
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

else:

    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:0.6rem;
                    background:#FDF0D9; border:1px solid #EFCB8B;
                    border-radius:8px; padding:0.7rem 1rem;
                    margin-bottom:1.4rem;">
            <span style="font-family:'IBM Plex Mono',monospace;
                        font-size:0.75rem; letter-spacing:0.08em;
                        text-transform:uppercase; color:#8A5A16;
                        font-weight:500;">
                ○ No knowledge loaded yet
            </span>
            <span style="color:var(--ink-40); font-size:0.85rem;">
                Start in the PDF, YouTube, or Image tab below.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MAIN TABS
# ============================================================

tab_pdf, tab_youtube, tab_image, tab_tools, tab_podcast = st.tabs(
    [
        "📄 PDF",
        "▶️ YouTube",
        "🖼️ Image",
        "⚡ Learning Tools",
        "🎙️ Podcast",
    ]
)


# ============================================================
# TAB: PDF
# ============================================================

with tab_pdf:

    left, right = st.columns([1, 1.4], gap="large")

    with left:

        st.subheader("Upload a PDF")

        st.write(
            "Upload a PDF and build a searchable, "
            "grounded knowledge base from it."
        )

        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            key="pdf_uploader",
            label_visibility="collapsed",
        )

        process_pdf_clicked = st.button(
            "⚡ Process PDF",
            use_container_width=True,
            type="primary",
            disabled=uploaded_file is None,
        )

        if (
            st.session_state.document_loaded
            and st.session_state.source_type == "pdf"
        ):

            st.divider()
            st.markdown("**Active knowledge source**")
            st.write(f"📄 {st.session_state.document_name}")
            st.metric("Chunks", st.session_state.chunk_count)

    with right:

        if process_pdf_clicked and uploaded_file is not None:

            if not components_ready:

                st.error("RAG components are not ready.")

            else:

                temp_path = None

                try:

                    with st.spinner("Processing PDF..."):

                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=".pdf",
                        ) as temp_file:

                            temp_file.write(uploaded_file.getvalue())
                            temp_path = Path(temp_file.name)

                        loader = PDFLoader()
                        documents = loader.load(temp_path)

                        if not documents:

                            raise ValueError(
                                "No content could be extracted "
                                "from the PDF."
                            )

                        chunker = TextChunker(
                            chunk_size=500,
                            chunk_overlap=100,
                        )

                        chunks = chunker.split(documents)

                        if not chunks:

                            raise ValueError(
                                "No chunks were created from the PDF."
                            )

                        valid_chunks = []
                        texts = []

                        for chunk in chunks:

                            text = getattr(chunk, "text", "")

                            if text and text.strip():

                                valid_chunks.append(chunk)
                                texts.append(text.strip())

                        if not texts:

                            raise ValueError(
                                "No valid text found for embeddings."
                            )

                        embeddings = embedder.embed_batch(texts)

                        if not embeddings:

                            raise ValueError(
                                "Embedding generation returned "
                                "empty results."
                            )

                        if len(embeddings) != len(valid_chunks):

                            raise ValueError(
                                "Embedding/chunk count mismatch."
                            )

                        vector_store.add_documents(
                            chunks=valid_chunks,
                            embeddings=embeddings,
                        )

                        st.session_state.document_loaded = True
                        st.session_state.document_name = uploaded_file.name
                        st.session_state.chunk_count = len(valid_chunks)
                        st.session_state.source_type = "pdf"
                        st.session_state.youtube_loaded = False
                        st.session_state.youtube_url = None
                        st.session_state.youtube_video_id = None
                        st.session_state.youtube_chunk_count = 0
                        st.session_state.messages = []

                        reset_derived_results()

                    st.success("PDF processed successfully!")
                    st.write(f"📄 {uploaded_file.name}")
                    st.write(f"🧩 {len(valid_chunks)} chunks created")

                except Exception as e:

                    st.error(f"PDF processing failed: {e}")

                    with st.expander("Developer Details"):
                        st.code(traceback.format_exc())

                finally:

                    if temp_path is not None:
                        temp_path.unlink(missing_ok=True)

        elif (
            st.session_state.document_loaded
            and st.session_state.source_type == "pdf"
        ):

            st.info(
                "This PDF is loaded and ready. Ask a question "
                "about it below, or use **Learning Tools** for "
                "summaries, quizzes, and flashcards."
            )

        else:

            st.info(
                "Upload a PDF on the left, then click "
                "**Process PDF** to build its knowledge base."
            )

    # --------------------------------------------------------
    # EMBEDDED Q&A CHAT
    # --------------------------------------------------------
    #
    # Lets the person ask about the PDF right here, without
    # switching to the Learning Tools tab. Uses the same
    # retriever + tutor call as AI Tutor, with its own
    # message history so it doesn't mix with YouTube chat.
    # --------------------------------------------------------

    if (
        st.session_state.document_loaded
        and st.session_state.source_type == "pdf"
        and components_ready
    ):

        st.markdown(
            '<div class="edurag-section-label">Ask about this PDF</div>',
            unsafe_allow_html=True,
        )

        for message in st.session_state.pdf_chat_messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                if message["role"] == "assistant" and message.get("docs"):
                    render_source_tags(message["docs"])

        pdf_chat_input = st.chat_input(
            "Ask a question about this PDF...",
            key="pdf_chat_input",
        )

        if pdf_chat_input:

            st.session_state.pdf_chat_messages.append(
                {"role": "user", "content": pdf_chat_input}
            )

            with st.chat_message("user"):
                st.markdown(pdf_chat_input)

            with st.chat_message("assistant"):

                try:

                    with st.spinner("🔎 Retrieving relevant knowledge..."):
                        docs = retrieve_learning_context(
                            pdf_chat_input, top_k=5
                        )

                    with st.spinner("🧠 Thinking..."):
                        answer = learning_tools.tutor(
                            question=pdf_chat_input,
                            retrieved_documents=docs,
                        )

                    st.markdown(answer)
                    render_source_tags(docs)

                    st.session_state.pdf_chat_messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "docs": docs,
                        }
                    )

                except Exception as e:

                    error_message = f"Sorry, that failed: {e}"
                    st.error(error_message)

                    st.session_state.pdf_chat_messages.append(
                        {"role": "assistant", "content": error_message}
                    )


# ============================================================
# TAB: YOUTUBE
# ============================================================

with tab_youtube:

    left, right = st.columns([1, 1.4], gap="large")

    with left:

        st.subheader("Process a YouTube video")

        st.write(
            "Paste a YouTube link to extract its transcript "
            "and turn it into a grounded knowledge base."
        )

        youtube_url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            key="youtube_url_input",
        )

        process_youtube_clicked = st.button(
            "⚡ Process YouTube Video",
            use_container_width=True,
            type="primary",
        )

        if (
            st.session_state.document_loaded
            and st.session_state.source_type == "youtube"
        ):

            st.divider()
            st.markdown("**Active knowledge source**")
            st.write(f"🎬 Video ID: {st.session_state.youtube_video_id}")
            st.metric("Chunks", st.session_state.youtube_chunk_count)

    with right:

        if process_youtube_clicked:

            if not components_ready:

                st.error("RAG components are not ready.")

            elif not youtube_url.strip():

                st.warning("Please enter a YouTube URL.")

            else:

                try:

                    with st.spinner("Processing YouTube transcript..."):

                        youtube_chunks = youtube_processor.process(
                            youtube_url.strip()
                        )

                        if not youtube_chunks:

                            raise ValueError(
                                "No YouTube chunks were created."
                            )

                        valid_documents = []
                        texts = []

                        for chunk in youtube_chunks:

                            text = chunk.get("text", "")

                            if text and text.strip():

                                valid_documents.append(chunk)
                                texts.append(text.strip())

                        if not texts:

                            raise ValueError(
                                "YouTube chunks contain no valid text."
                            )

                        embeddings = embedder.embed_batch(texts)

                        if not embeddings:

                            raise ValueError(
                                "YouTube embeddings are empty."
                            )

                        if len(embeddings) != len(valid_documents):

                            raise ValueError(
                                "YouTube embedding/chunk count mismatch."
                            )

                        vector_store.add_documents(
                            chunks=valid_documents,
                            embeddings=embeddings,
                        )

                        video_id = youtube_processor.extract_video_id(
                            youtube_url.strip()
                        )

                        st.session_state.document_loaded = True
                        st.session_state.source_type = "youtube"
                        st.session_state.youtube_loaded = True
                        st.session_state.youtube_url = youtube_url.strip()
                        st.session_state.youtube_video_id = video_id
                        st.session_state.youtube_chunk_count = len(
                            valid_documents
                        )
                        st.session_state.document_name = (
                            f"YouTube: {video_id}"
                        )
                        st.session_state.chunk_count = len(valid_documents)
                        st.session_state.messages = []

                        reset_derived_results()

                    st.success("YouTube video processed successfully!")
                    st.write(f"🎬 Video ID: {video_id}")
                    st.write(f"🧩 {len(valid_documents)} chunks created")

                    if youtube_url.strip():

                        st.video(youtube_url.strip())

                except Exception as e:

                    st.error(f"YouTube processing failed: {e}")

                    with st.expander("Developer Details"):
                        st.code(traceback.format_exc())

        elif (
            st.session_state.document_loaded
            and st.session_state.source_type == "youtube"
        ):

            st.video(st.session_state.youtube_url)

            st.info(
                "This video is loaded and ready. Ask a question "
                "about it below, or use **Learning Tools** to "
                "summarize it."
            )

        else:

            st.info(
                "Paste a YouTube URL on the left, then click "
                "**Process YouTube Video**."
            )

    # --------------------------------------------------------
    # EMBEDDED Q&A CHAT
    # --------------------------------------------------------

    if (
        st.session_state.document_loaded
        and st.session_state.source_type == "youtube"
        and components_ready
    ):

        st.markdown(
            '<div class="edurag-section-label">Ask about this video</div>',
            unsafe_allow_html=True,
        )

        for message in st.session_state.youtube_chat_messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                if message["role"] == "assistant" and message.get("docs"):
                    render_source_tags(message["docs"])

        youtube_chat_input = st.chat_input(
            "Ask a question about this video...",
            key="youtube_chat_input",
        )

        if youtube_chat_input:

            st.session_state.youtube_chat_messages.append(
                {"role": "user", "content": youtube_chat_input}
            )

            with st.chat_message("user"):
                st.markdown(youtube_chat_input)

            with st.chat_message("assistant"):

                try:

                    with st.spinner("🔎 Retrieving relevant knowledge..."):
                        docs = retrieve_learning_context(
                            youtube_chat_input, top_k=5
                        )

                    with st.spinner("🧠 Thinking..."):
                        answer = learning_tools.tutor(
                            question=youtube_chat_input,
                            retrieved_documents=docs,
                        )

                    st.markdown(answer)
                    render_source_tags(docs)

                    st.session_state.youtube_chat_messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "docs": docs,
                        }
                    )

                except Exception as e:

                    error_message = f"Sorry, that failed: {e}"
                    st.error(error_message)

                    st.session_state.youtube_chat_messages.append(
                        {"role": "assistant", "content": error_message}
                    )


# ============================================================
# TAB: IMAGE
# ============================================================

with tab_image:

    left, right = st.columns([1, 1.4], gap="large")

    with left:

        st.subheader("Analyze an image")

        st.write(
            "Upload a diagram, screenshot, chart, or "
            "lecture slide and ask Gemini Vision about it."
        )

        uploaded_image = st.file_uploader(
            "Upload an image",
            type=["png", "jpg", "jpeg", "webp"],
            key="image_uploader",
            label_visibility="collapsed",
        )

        if uploaded_image is not None:
            st.image(uploaded_image, use_container_width=True)

        image_question = st.text_input(
            "Ask about the image (optional)",
            placeholder="Example: What does this diagram show?",
            key="image_question",
        )

        analyze_image_clicked = st.button(
            "🔍 Analyze Image",
            use_container_width=True,
            type="primary",
            disabled=uploaded_image is None,
        )

        if st.session_state.image_analysis:

            st.divider()

            if st.button(
                "🗑️ Clear image result",
                use_container_width=True,
            ):

                st.session_state.image_analysis = None
                st.session_state.image_name = None
                st.session_state.image_preview_bytes = None
                st.session_state.image_chat_messages = []
                st.rerun()

    with right:

        if analyze_image_clicked and uploaded_image is not None:

            if not components_ready:

                st.error("RAG components are not ready.")

            else:

                temp_image_path = None

                try:

                    with st.spinner("Analyzing image with Gemini Vision..."):

                        suffix = (
                            Path(uploaded_image.name).suffix or ".png"
                        )

                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=suffix,
                        ) as temp_file:

                            temp_file.write(uploaded_image.getvalue())
                            temp_image_path = Path(temp_file.name)

                        analysis = image_processor.analyze_image(
                            image_path=temp_image_path,
                            question=image_question,
                        )

                    st.session_state.image_analysis = analysis
                    st.session_state.image_name = uploaded_image.name
                    st.session_state.image_preview_bytes = (
                        uploaded_image.getvalue()
                    )
                    st.session_state.image_chat_messages = []

                    st.success("Image analyzed successfully!")

                except Exception as e:

                    st.error(f"Image analysis failed: {e}")

                    with st.expander("Developer Details"):
                        st.code(traceback.format_exc())

                finally:

                    if temp_image_path is not None:
                        temp_image_path.unlink(missing_ok=True)

        if st.session_state.image_analysis:

            st.markdown(
                f'<div class="edurag-section-label">'
                f'Analysis · {st.session_state.image_name}</div>',
                unsafe_allow_html=True,
            )

            with st.container(border=True):
                st.markdown(st.session_state.image_analysis)

        elif not (analyze_image_clicked and uploaded_image is not None):

            st.info(
                "Upload an image on the left and click "
                "**Analyze Image** to see the explanation here, "
                "at full width."
            )

    # --------------------------------------------------------
    # EMBEDDED FOLLOW-UP CHAT
    # --------------------------------------------------------
    #
    # analyze_image() is stateless per call, so a follow-up
    # question re-sends the same stored image bytes plus the
    # new question. The image bytes stay in session state,
    # not the analysis text, so each turn gets a fresh answer
    # grounded in the actual image rather than in prior text.
    # --------------------------------------------------------

    if (
        st.session_state.image_analysis
        and st.session_state.image_preview_bytes
        and components_ready
    ):

        st.markdown(
            '<div class="edurag-section-label">Ask more about this image</div>',
            unsafe_allow_html=True,
        )

        for message in st.session_state.image_chat_messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        image_chat_input = st.chat_input(
            "Ask a follow-up about this image...",
            key="image_chat_input",
        )

        if image_chat_input:

            st.session_state.image_chat_messages.append(
                {"role": "user", "content": image_chat_input}
            )

            with st.chat_message("user"):
                st.markdown(image_chat_input)

            with st.chat_message("assistant"):

                temp_followup_path = None

                try:

                    with st.spinner("🔍 Looking at the image again..."):

                        suffix = (
                            Path(st.session_state.image_name or "image.png").suffix
                            or ".png"
                        )

                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=suffix,
                        ) as temp_file:

                            temp_file.write(
                                st.session_state.image_preview_bytes
                            )
                            temp_followup_path = Path(temp_file.name)

                        followup_answer = image_processor.analyze_image(
                            image_path=temp_followup_path,
                            question=image_chat_input,
                        )

                    st.markdown(followup_answer)

                    st.session_state.image_chat_messages.append(
                        {"role": "assistant", "content": followup_answer}
                    )

                except Exception as e:

                    error_message = f"Sorry, that failed: {e}"
                    st.error(error_message)

                    st.session_state.image_chat_messages.append(
                        {"role": "assistant", "content": error_message}
                    )

                finally:

                    if temp_followup_path is not None:
                        temp_followup_path.unlink(missing_ok=True)


# ============================================================
# TAB: LEARNING TOOLS
# ============================================================

with tab_tools:

    if not st.session_state.document_loaded:

        st.info(
            "Upload a PDF or process a YouTube video first — "
            "then come back here to use the learning tools."
        )

    elif not components_ready:

        st.error("RAG components are not ready.")

    else:

        tool_names = [
            "AI Tutor",
            "Summarize",
            "Explain",
            "Quiz Generator",
            "Flashcards",
            "Study Guide",
        ]

        selected_tool = st.radio(
            "Choose a tool",
            tool_names,
            horizontal=True,
            key="learning_tool_selector",
        )

        st.divider()

        # ====================================================
        # AI TUTOR
        # ====================================================

        if selected_tool == "AI Tutor":

            tutor_question = st.text_area(
                "Ask your question",
                placeholder="Example: Explain this concept step by step.",
                key="tutor_question",
            )

            if st.button("Ask AI Tutor", use_container_width=True, type="primary"):

                if not tutor_question.strip():

                    st.warning("Please enter a question.")

                else:

                    try:

                        with st.spinner("🔎 Retrieving relevant knowledge..."):
                            docs = retrieve_learning_context(tutor_question, top_k=5)

                        with st.spinner("🧠 AI Tutor is thinking..."):
                            answer = learning_tools.tutor(
                                question=tutor_question,
                                retrieved_documents=docs,
                            )

                        st.session_state.tutor_answer = answer
                        st.session_state.tutor_docs = docs

                    except Exception as e:

                        st.session_state.tutor_answer = None
                        st.error(f"AI Tutor failed: {e}")

                        with st.expander("Developer Details"):
                            st.code(traceback.format_exc())

            if st.session_state.tutor_answer:

                with st.container(border=True):
                    st.markdown(st.session_state.tutor_answer)

                render_source_tags(st.session_state.tutor_docs)

        # ====================================================
        # SUMMARIZE
        # ====================================================

        elif selected_tool == "Summarize":

            if st.button("Generate Summary", use_container_width=True, type="primary"):

                try:

                    with st.spinner("🔎 Retrieving relevant material..."):
                        docs = retrieve_learning_context(
                            "main concepts important information summary",
                            top_k=7,
                        )

                    with st.spinner("📝 Creating summary..."):
                        summary = learning_tools.summarize(retrieved_documents=docs)

                    st.session_state.summary_result = summary
                    st.session_state.summary_docs = docs

                except Exception as e:

                    st.session_state.summary_result = None
                    st.error(f"Summarization failed: {e}")

                    with st.expander("Developer Details"):
                        st.code(traceback.format_exc())

            if st.session_state.summary_result:

                with st.container(border=True):
                    st.markdown(st.session_state.summary_result)

                render_source_tags(st.session_state.summary_docs)

        # ====================================================
        # EXPLAIN
        # ====================================================

        elif selected_tool == "Explain":

            explain_topic = st.text_input(
                "Topic to explain",
                placeholder="Example: Explain the Transformer architecture.",
                key="explain_topic",
            )

            if st.button("Explain Topic", use_container_width=True, type="primary"):

                if not explain_topic.strip():

                    st.warning("Please enter a topic.")

                else:

                    try:

                        with st.spinner("🔎 Finding relevant knowledge..."):
                            docs = retrieve_learning_context(explain_topic, top_k=5)

                        with st.spinner("👨‍🏫 Preparing explanation..."):
                            explanation = learning_tools.explain(
                                topic=explain_topic,
                                retrieved_documents=docs,
                            )

                        st.session_state.explain_result = explanation
                        st.session_state.explain_docs = docs

                    except Exception as e:

                        st.session_state.explain_result = None
                        st.error(f"Explanation failed: {e}")

                        with st.expander("Developer Details"):
                            st.code(traceback.format_exc())

            if st.session_state.explain_result:

                with st.container(border=True):
                    st.markdown(st.session_state.explain_result)

                render_source_tags(st.session_state.explain_docs)

        # ====================================================
        # QUIZ
        # ====================================================

        elif selected_tool == "Quiz Generator":

            quiz_count = st.number_input(
                "Number of questions",
                min_value=1,
                max_value=20,
                value=5,
                step=1,
            )

            if st.button("Generate Quiz", use_container_width=True, type="primary"):

                try:

                    with st.spinner("🔎 Retrieving learning material..."):
                        docs = retrieve_learning_context(
                            "important concepts definitions "
                            "mechanisms relationships facts",
                            top_k=7,
                        )

                    with st.spinner("📝 Generating quiz..."):
                        quiz = learning_tools.generate_quiz(
                            retrieved_documents=docs,
                            number_of_questions=int(quiz_count),
                        )

                    st.session_state.quiz_result = quiz
                    st.session_state.quiz_docs = docs

                except Exception as e:

                    st.session_state.quiz_result = None
                    st.error(f"Quiz generation failed: {e}")

                    with st.expander("Developer Details"):
                        st.code(traceback.format_exc())

            if st.session_state.quiz_result:

                with st.container(border=True):
                    st.markdown(st.session_state.quiz_result)

                render_source_tags(st.session_state.quiz_docs)

        # ====================================================
        # FLASHCARDS
        # ====================================================

        elif selected_tool == "Flashcards":

            card_count = st.number_input(
                "Number of flashcards",
                min_value=1,
                max_value=30,
                value=10,
                step=1,
            )

            if st.button("Create Flashcards", use_container_width=True, type="primary"):

                try:

                    with st.spinner("🔎 Retrieving learning material..."):
                        docs = retrieve_learning_context(
                            "important concepts definitions "
                            "key facts mechanisms relationships",
                            top_k=7,
                        )

                    with st.spinner("🧠 Creating flashcards..."):
                        flashcards = learning_tools.generate_flashcards(
                            retrieved_documents=docs,
                            number_of_cards=int(card_count),
                        )

                    st.session_state.flashcards_result = flashcards
                    st.session_state.flashcards_docs = docs

                except Exception as e:

                    st.session_state.flashcards_result = None
                    st.error(f"Flashcard generation failed: {e}")

                    with st.expander("Developer Details"):
                        st.code(traceback.format_exc())

            if st.session_state.flashcards_result:

                with st.container(border=True):
                    st.markdown(st.session_state.flashcards_result)

                render_source_tags(st.session_state.flashcards_docs)

        # ====================================================
        # STUDY GUIDE
        # ====================================================

        elif selected_tool == "Study Guide":

            if st.button(
                "Generate Study Guide", use_container_width=True, type="primary"
            ):

                try:

                    with st.spinner("🔎 Retrieving learning material..."):
                        docs = retrieve_learning_context(
                            "core concepts definitions "
                            "important relationships key information",
                            top_k=8,
                        )

                    with st.spinner("📚 Building study guide..."):
                        study_guide = learning_tools.generate_study_guide(
                            retrieved_documents=docs,
                        )

                    st.session_state.study_guide_result = study_guide
                    st.session_state.study_guide_docs = docs

                except Exception as e:

                    st.session_state.study_guide_result = None
                    st.error(f"Study guide generation failed: {e}")

                    with st.expander("Developer Details"):
                        st.code(traceback.format_exc())

            if st.session_state.study_guide_result:

                with st.container(border=True):
                    st.markdown(st.session_state.study_guide_result)

                render_source_tags(st.session_state.study_guide_docs)


# ============================================================
# TAB: PODCAST
# ============================================================

with tab_podcast:

    left, right = st.columns([1, 1.4], gap="large")

    with left:

        st.subheader("Turn your material into a podcast")

        st.write(
            "Generate a grounded educational podcast from your "
            "currently loaded PDF or YouTube video."
        )

        if not st.session_state.document_loaded:

            st.info("Upload a PDF or process a YouTube video first.")

        podcast_topic = st.text_input(
            "Podcast topic",
            value=st.session_state.podcast_topic,
            placeholder="Example: Explain the main concepts of this material",
            key="podcast_topic_input",
        )

        generate_podcast_button = st.button(
            "🎙️ Generate Podcast",
            use_container_width=True,
            type="primary",
        )

    with right:

        if generate_podcast_button:

            if not st.session_state.document_loaded:

                st.warning("Please upload a PDF or process a YouTube video first.")

            elif not podcast_topic.strip():

                st.warning("Please enter a podcast topic.")

            else:

                try:

                    st.session_state.podcast_topic = podcast_topic

                    with st.spinner("🔎 Finding the most relevant material..."):
                        retrieved_documents = retriever.retrieve(
                            podcast_topic,
                            top_k=7,
                        )

                    if not retrieved_documents:

                        st.error("No relevant knowledge was found.")

                    else:

                        with st.spinner("🎙️ Creating your educational podcast..."):
                            script, audio_path = podcast_generator.generate(
                                topic=podcast_topic,
                                retrieved_documents=retrieved_documents,
                                filename="educational_podcast.wav",
                            )

                        st.session_state.podcast_script = script
                        st.session_state.podcast_audio = str(audio_path)

                        st.success("🎉 Podcast generated successfully!")

                except Exception as e:

                    st.error(f"Podcast generation failed: {e}")

                    with st.expander("Developer Details"):
                        st.code(traceback.format_exc())

        if st.session_state.podcast_audio:

            audio_path = Path(st.session_state.podcast_audio)

            if audio_path.exists():

                st.subheader("🎧 Your Podcast")

                audio_bytes = audio_path.read_bytes()

                st.audio(audio_bytes, format="audio/wav")

                st.download_button(
                    label="⬇️ Download Podcast",
                    data=audio_bytes,
                    file_name="educational_podcast.wav",
                    mime="audio/wav",
                    use_container_width=True,
                )

            if st.session_state.podcast_script:

                with st.expander("📄 Podcast Script"):
                    st.markdown(st.session_state.podcast_script)

        elif not generate_podcast_button:

            st.info(
                "Enter a topic on the left and click "
                "**Generate Podcast** — the audio player and "
                "script will appear here."
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Gemini EduRAG • Evidence-grounded multimodal learning assistant"
)