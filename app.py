"""AskMyPDF — ChatGPT-style Local & Cloud PDF RAG Assistant.

Connects:
  - auth.py           (SQLite user accounts with salted scrypt hashing)
  - pdf_processor.py  (PyMuPDF extraction + RapidOCR fallback + chunking)
  - embeddings.py     (Sentence Transformers all-MiniLM-L6-v2)
  - vector_store.py   (Persistent FAISS vector database with cross-tab sync)
  - chatbot.py        (Ollama / Groq / Gemini streaming + per-user SQLite chat history)
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

from auth import AuthManager
from chatbot import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_LLM_MODEL,
    ChatHistoryDB,
    RAGChatbot,
    check_backend_status,
    group_page_references,
    summarize_sources,
)
from embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingGenerator
from pdf_processor import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    delete_pdf_file,
    process_pdf,
    save_uploaded_pdf,
)
from vector_store import FAISSVectorStore

APP_NAME = "AskMyPDF"
ASSETS_DIR = Path(__file__).parent / "assets"
LOGO_PATH = ASSETS_DIR / "logo_rounded.png"

st.set_page_config(
    page_title=APP_NAME,
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_logo_data_uri(path_str: str) -> str:
    """Base64-encode the minimalist AskMyPDF logo for crisp inline HTML rendering."""
    raw = Path(path_str).read_bytes()
    return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"


LOGO_DATA_URI = get_logo_data_uri(str(LOGO_PATH)) if LOGO_PATH.exists() else ""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --cg-bg: #212121;
    --cg-sidebar: #171717;
    --cg-surface: #2F2F2F;
    --cg-surface-hover: #383838;
    --cg-border: rgba(255, 255, 255, 0.10);
    --cg-border-subtle: rgba(255, 255, 255, 0.06);
    --cg-text: #ECECEC;
    --cg-text-muted: #B4B4B4;
    --cg-text-dim: #8E8E8E;
    --cg-ok: #10A37F;
    --cg-warn: #F59E0B;
    --cg-err: #EF4444;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background: var(--cg-bg) !important;
    color: var(--cg-text);
}

/* Hide noisy Streamlit chrome while preserving sidebar toggle */
header[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stHeaderActionElements"],
.stDeployButton {
    display: none !important;
}

.block-container {
    max-width: 780px;
    padding-top: 0.9rem;
    padding-bottom: 6.5rem;
}

/* ── ChatGPT Sidebar (#171717) ───────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: var(--cg-sidebar) !important;
    border-right: 1px solid var(--cg-border-subtle) !important;
    min-width: 268px;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.85rem;
    padding-bottom: 0.9rem;
}

.cg-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.15rem 0.25rem 0.7rem 0.25rem;
}
.cg-brand img {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    flex-shrink: 0;
}
.cg-brand-text {
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--cg-text);
    letter-spacing: -0.015em;
}

.cg-sb-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--cg-text-dim);
    padding: 0.75rem 0.35rem 0.28rem 0.35rem;
    letter-spacing: 0.01em;
}

/* Flat borderless sidebar buttons (ChatGPT feel) */
section[data-testid="stSidebar"] .stButton > button {
    background: transparent !important;
    color: var(--cg-text) !important;
    border: 1px solid transparent !important;
    border-radius: 9px !important;
    font-size: 0.84rem !important;
    font-weight: 400 !important;
    padding: 0.42rem 0.65rem !important;
    min-height: 2.15rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    box-shadow: none !important;
    transition: background 0.12s ease !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255, 255, 255, 0.06) !important;
}
/* Active conversation highlight */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: var(--cg-surface) !important;
    color: #FFFFFF !important;
    font-weight: 500 !important;
    border: 1px solid transparent !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:disabled {
    background: rgba(255, 255, 255, 0.04) !important;
    color: var(--cg-text-dim) !important;
    opacity: 1 !important;
    cursor: not-allowed !important;
}

/* Primary New Chat & Index buttons in sidebar */
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] > div:has(button[kind="secondary"]) {
    gap: 0.15rem;
}

/* Compact sidebar uploader */
section[data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px dashed rgba(255, 255, 255, 0.16) !important;
    border-radius: 11px !important;
    padding: 0.55rem 0.6rem !important;
}
section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(255, 255, 255, 0.30) !important;
}

/* Sidebar expanders (Library, Settings & OCR) */
section[data-testid="stSidebar"] div[data-testid="stExpander"] {
    background: transparent !important;
    border: 1px solid var(--cg-border-subtle) !important;
    border-radius: 10px !important;
    margin-top: 0.25rem;
}
section[data-testid="stSidebar"] div[data-testid="stExpander"] summary {
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    color: var(--cg-text-muted) !important;
    padding: 0.45rem 0.65rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stExpander"] summary:hover {
    color: var(--cg-text) !important;
}

/* Document item inside Library expander */
.cg-doc {
    padding: 0.42rem 0.5rem;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.035);
    margin-bottom: 0.25rem;
}
.cg-doc-name {
    font-size: 0.77rem;
    font-weight: 500;
    color: var(--cg-text);
    overflow-wrap: break-word;
    line-height: 1.3;
}
.cg-doc-meta {
    font-size: 0.68rem;
    color: var(--cg-text-dim);
    margin-top: 0.18rem;
}
.cg-ocr-dot {
    color: #10A37F;
    font-weight: 600;
}

/* Sidebar status & profile footer */
.cg-status-line {
    display: flex;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.73rem;
    color: var(--cg-text-dim);
    padding: 0.55rem 0.35rem 0.2rem 0.35rem;
    margin-top: 0.65rem;
    border-top: 1px solid var(--cg-border-subtle);
}
.cg-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.cg-dot-ok { background: var(--cg-ok); }
.cg-dot-err { background: var(--cg-err); }

.cg-user {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.45rem 0.35rem 0.25rem 0.35rem;
}
.cg-avatar {
    width: 30px;
    height: 30px;
    border-radius: 999px;
    background: #3F3F46;
    color: #FFFFFF;
    font-size: 0.78rem;
    font-weight: 600;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.cg-user-info {
    min-width: 0;
}
.cg-user-name {
    font-size: 0.81rem;
    font-weight: 500;
    color: var(--cg-text);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.cg-user-email {
    font-size: 0.69rem;
    color: var(--cg-text-dim);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* ── Minimal Top Header Bar ──────────────────────────────────────────────── */
.cg-topbar {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    min-height: 38px;
}
.cg-topbar-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--cg-text);
    letter-spacing: -0.015em;
}
.cg-topbar-pill {
    font-size: 0.73rem;
    font-weight: 500;
    color: var(--cg-text-muted);
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid var(--cg-border-subtle);
    padding: 0.16rem 0.58rem;
    border-radius: 999px;
}
.cg-topbar-pill.active {
    color: #ECECEC;
    background: var(--cg-surface);
}

/* Subtle main-area Export button */
.stDownloadButton > button {
    background: transparent !important;
    color: var(--cg-text-muted) !important;
    border: 1px solid var(--cg-border) !important;
    border-radius: 999px !important;
    font-size: 0.76rem !important;
    font-weight: 500 !important;
    padding: 0.25rem 0.75rem !important;
    min-height: 2rem !important;
}
.stDownloadButton > button:hover {
    background: var(--cg-surface) !important;
    color: #FFFFFF !important;
}

/* ── Empty State (ChatGPT Centered Welcome) ──────────────────────────────── */
.cg-welcome {
    text-align: center;
    padding: 4.5rem 1rem 1.75rem 1rem;
}
.cg-welcome img {
    width: 48px;
    height: 48px;
    border-radius: 14px;
    margin-bottom: 0.9rem;
    border: 1px solid var(--cg-border);
}
.cg-welcome h1 {
    font-size: 1.72rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    margin: 0 0 0.45rem 0;
}
.cg-welcome p {
    font-size: 0.9rem;
    color: var(--cg-text-dim);
    margin: 0 auto;
    max-width: 440px;
    line-height: 1.5;
}

/* Prompt suggestion pills in main area */
div[data-testid="stMain"] .stButton > button {
    background: rgba(255, 255, 255, 0.03) !important;
    color: var(--cg-text-muted) !important;
    border: 1px solid var(--cg-border) !important;
    border-radius: 14px !important;
    font-size: 0.82rem !important;
    font-weight: 400 !important;
    padding: 0.65rem 0.9rem !important;
    text-align: left !important;
    line-height: 1.38 !important;
    transition: all 0.14s ease !important;
}
div[data-testid="stMain"] .stButton > button:hover {
    background: var(--cg-surface) !important;
    color: #FFFFFF !important;
    border-color: rgba(255, 255, 255, 0.18) !important;
}

/* ── Messages (TRUE ChatGPT Style) ───────────────────────────────────────── */
/* Reset outer box on all chat messages */
div[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0.65rem 0.25rem !important;
    margin-bottom: 0.35rem !important;
    gap: 0.85rem !important;
}
div[data-testid="stChatMessage"] img {
    width: 28px !important;
    height: 28px !important;
    border-radius: 8px !important;
    border: 1px solid var(--cg-border) !important;
}
div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li {
    font-size: 0.95rem !important;
    line-height: 1.65 !important;
    color: var(--cg-text) !important;
}

/* Right-aligned #2F2F2F user pill bubble (no avatar) */
.cg-user-msg-row {
    display: flex;
    justify-content: flex-end;
    margin: 0.95rem 0 0.65rem 0;
}
.cg-user-bubble {
    background: var(--cg-surface);
    color: #FFFFFF;
    padding: 0.68rem 1.08rem;
    border-radius: 20px;
    max-width: 78%;
    font-size: 0.95rem;
    line-height: 1.55;
    white-space: pre-wrap;
    word-break: break-word;
}

/* Compact source citation pills */
.cg-sources {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin: 0.55rem 0 0.4rem 0;
}
.cg-source-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--cg-text-muted);
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid var(--cg-border);
}

/* Excerpt cards inside Sources expander */
div[data-testid="stMain"] div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.025) !important;
    border: 1px solid var(--cg-border-subtle) !important;
    border-radius: 12px !important;
    margin-top: 0.25rem;
}
div[data-testid="stMain"] div[data-testid="stExpander"] summary {
    font-size: 0.79rem !important;
    font-weight: 500 !important;
    color: var(--cg-text-dim) !important;
}
.cg-excerpt {
    padding: 0.7rem 0.85rem;
    border-radius: 9px;
    margin-bottom: 0.45rem;
    border: 1px solid var(--cg-border-subtle);
    background: #1A1A1A;
    font-size: 0.82rem;
    line-height: 1.52;
    color: var(--cg-text-muted);
}
.cg-excerpt-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--cg-text-dim);
    margin-bottom: 0.34rem;
}
.cg-match {
    color: var(--cg-ok);
    background: rgba(16, 163, 127, 0.14);
    padding: 0.05rem 0.44rem;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 600;
}

/* ── Bottom ChatGPT Composer Pill ────────────────────────────────────────── */
div[data-testid="stBottom"] {
    background: linear-gradient(180deg, rgba(33, 33, 33, 0) 0%, rgba(33, 33, 33, 0.94) 36%, #212121 100%) !important;
    padding-bottom: 0.6rem;
}
div[data-testid="stBottomBlockContainer"] {
    max-width: 780px;
    padding-left: 1rem;
    padding-right: 1rem;
}
div[data-testid="stChatInput"] {
    background: var(--cg-surface) !important;
    border: 1px solid var(--cg-border) !important;
    border-radius: 26px !important;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.28) !important;
    padding: 0.18rem 0.35rem !important;
}
div[data-testid="stChatInput"]:focus-within {
    border-color: rgba(255, 255, 255, 0.26) !important;
}
div[data-testid="stChatInput"] textarea {
    color: #FFFFFF !important;
    font-size: 0.94rem !important;
    max-height: 140px !important;
}
div[data-testid="stChatInput"] button {
    border-radius: 999px !important;
    background: #FFFFFF !important;
    color: #171717 !important;
}
div[data-testid="stChatInput"] button:disabled {
    background: #676767 !important;
    color: #2F2F2F !important;
}

/* Clean inputs & selects */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background: #2A2A2A !important;
    border-color: var(--cg-border) !important;
    border-radius: 10px !important;
    color: var(--cg-text) !important;
}
div[data-baseweb="input"] input {
    color: #FFFFFF !important;
}
div[data-baseweb="input"] > div:focus-within {
    border-color: rgba(255, 255, 255, 0.36) !important;
    box-shadow: none !important;
}
</style>
"""

AUTH_PAGE_CSS = """
<style>
section[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}
.block-container {
    max-width: 460px;
    padding-top: 2.2rem;
    padding-bottom: 1.5rem;
}
.cg-auth-head {
    text-align: center;
    margin-bottom: 1.15rem;
}
.cg-auth-head img {
    width: 46px;
    height: 46px;
    border-radius: 13px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    margin-bottom: 0.65rem;
}
.cg-auth-head h1 {
    font-size: 1.65rem;
    font-weight: 600;
    color: #FFFFFF;
    letter-spacing: -0.025em;
    margin: 0 0 0.28rem 0;
}
.cg-auth-head p {
    font-size: 0.86rem;
    color: #8E8E8E;
    margin: 0;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #1B1B1B !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 18px !important;
    padding: 0.75rem 0.9rem 0.95rem 0.9rem !important;
}
div[data-baseweb="tab-list"],
.stTabs [role="tablist"] {
    background: #121212 !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 10px !important;
    padding: 0.2rem !important;
    gap: 0.2rem !important;
    margin-bottom: 0.55rem !important;
}
div[data-baseweb="tab"],
.stTabs button[role="tab"] {
    flex: 1 1 50% !important;
    justify-content: center !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
    color: #9E9E9E !important;
    padding: 0.42rem 0.5rem !important;
}
div[data-baseweb="tab"][aria-selected="true"],
.stTabs button[role="tab"][aria-selected="true"] {
    background: #2F2F2F !important;
    color: #FFFFFF !important;
}
div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    display: none !important;
}
/* ChatGPT signature pure-white primary submit button */
div[data-testid="stFormSubmitButton"] > button {
    background: #FFFFFF !important;
    color: #171717 !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1rem !important;
    margin-top: 0.25rem;
}
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #E5E5E5 !important;
}
.cg-auth-foot {
    text-align: center;
    font-size: 0.74rem;
    color: #A3A3A3;
    margin-top: 0.8rem;
}
</style>
"""


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_generator(model_name: str = DEFAULT_EMBEDDING_MODEL) -> EmbeddingGenerator:
    """Cache the Sentence Transformer model across reruns."""
    return EmbeddingGenerator(model_name=model_name)


@st.cache_resource
def get_chat_db() -> ChatHistoryDB:
    """Cache the SQLite chat history database wrapper."""
    return ChatHistoryDB()


@st.cache_resource
def get_auth_manager() -> AuthManager:
    """Cache the SQLite user authentication manager."""
    return AuthManager()


def get_vector_store() -> FAISSVectorStore:
    """Retrieve or initialize the FAISS vector store and keep it synced with disk."""
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = FAISSVectorStore()
    else:
        st.session_state.vector_store.sync_from_disk()
    return st.session_state.vector_store


def ensure_active_session(chat_db: ChatHistoryDB, user_id: str) -> str:
    """Ensure session_state points to an existing SQLite chat session for this user."""
    current_id = st.session_state.get("active_session_id")
    if current_id and chat_db.get_session(current_id, user_id=user_id):
        return current_id

    sessions = chat_db.list_sessions(user_id=user_id)
    if sessions:
        st.session_state.active_session_id = sessions[0]["id"]
    else:
        st.session_state.active_session_id = chat_db.create_session("New chat", user_id=user_id)
    return st.session_state.active_session_id


def logout_user() -> None:
    """Clear authenticated session state and return to the Sign In screen."""
    for key in ("user", "active_session_id", "index_feedback"):
        st.session_state.pop(key, None)


def render_auth_page(auth_manager: AuthManager) -> None:
    """Render a minimal ChatGPT-style Sign In / Create Account screen."""
    st.markdown(AUTH_PAGE_CSS, unsafe_allow_html=True)

    logo_img = (
        f'<img src="{LOGO_DATA_URI}" alt="{APP_NAME} logo" />' if LOGO_DATA_URI else ""
    )
    st.markdown(
        f'<div class="cg-auth-head">{logo_img}'
        f"<h1>{APP_NAME}</h1>"
        f"<p>Chat with your PDFs. Grounded, page-cited answers.</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        tab_login, tab_signup = st.tabs(["Sign in", "Create account"])

        with tab_login:
            with st.form("login_form", border=False):
                login_email = st.text_input(
                    "Email address",
                    placeholder="you@example.com",
                    key="login_email",
                )
                login_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                    key="login_password",
                )
                login_submitted = st.form_submit_button(
                    "Continue",
                    type="primary",
                    use_container_width=True,
                )

            if login_submitted:
                ok, msg, user = auth_manager.authenticate_user(login_email, login_password)
                if ok and user:
                    st.session_state["user"] = user
                    st.session_state.pop("active_session_id", None)
                    st.rerun()
                else:
                    st.error(msg)

        with tab_signup:
            with st.form("signup_form", border=False):
                signup_name = st.text_input(
                    "Full name",
                    placeholder="e.g. Aarav Sharma",
                    key="signup_name",
                )
                signup_email = st.text_input(
                    "Email address",
                    placeholder="you@example.com",
                    key="signup_email",
                )
                signup_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="At least 6 characters",
                    key="signup_password",
                )
                signup_confirm = st.text_input(
                    "Confirm password",
                    type="password",
                    placeholder="Re-enter your password",
                    key="signup_confirm",
                )
                signup_submitted = st.form_submit_button(
                    "Create account",
                    type="primary",
                    use_container_width=True,
                )

            if signup_submitted:
                ok, msg, user = auth_manager.register_user(
                    signup_name,
                    signup_email,
                    signup_password,
                    signup_confirm,
                )
                if ok and user:
                    st.session_state["user"] = user
                    st.session_state.pop("active_session_id", None)
                    st.rerun()
                else:
                    st.error(msg)

    st.markdown(
        '<div class="cg-auth-foot">Stored locally in SQLite · Passwords hashed with scrypt</div>',
        unsafe_allow_html=True,
    )


def format_file_size(num_bytes: int) -> str:
    """Format byte size into a compact human-readable label."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def build_chat_export_markdown(title: str, messages: List[Dict]) -> str:
    """Export a conversation and its source citations as Markdown."""
    lines = [f"# {APP_NAME} — {title}", ""]
    for msg in messages:
        role_label = "You" if msg["role"] == "user" else APP_NAME
        lines.append(f"## {role_label}")
        lines.append(msg["content"])
        sources = msg.get("sources") or []
        if sources:
            grouped = group_page_references(sources)
            refs = ", ".join(
                f"{name} (p. {', '.join(str(p) for p in pages)})" if pages else name
                for name, pages in grouped
            )
            lines.append(f"\n**Sources:** {refs}")
        lines.append("")
    return "\n".join(lines)


def render_user_bubble(text: str) -> None:
    """Render a right-aligned ChatGPT-style user pill bubble."""
    safe_text = html.escape(text)
    st.markdown(
        f'<div class="cg-user-msg-row"><div class="cg-user-bubble">{safe_text}</div></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources: List[Dict]) -> None:
    """Render compact page-reference pills and expandable retrieved excerpts."""
    if not sources:
        return

    grouped = group_page_references(sources)
    pills_html = '<div class="cg-sources">'
    for doc_name, pages in grouped:
        safe_name = html.escape(doc_name)
        page_label = (
            f"p. {', '.join(str(p) for p in pages)}"
            if len(pages) == 1
            else f"pp. {', '.join(str(p) for p in pages)}"
        )
        pills_html += f'<span class="cg-source-pill">📄 {safe_name} · {page_label}</span>'
    pills_html += "</div>"
    st.markdown(pills_html, unsafe_allow_html=True)

    with st.expander(f"Sources & excerpts ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            safe_doc = html.escape(src.get("source", "Unknown PDF"))
            page = src.get("page", "?")
            score = float(src.get("score", 0.0))
            match_pct = max(0, min(100, int(round(score * 100))))
            excerpt = html.escape(src.get("text", ""))
            st.markdown(
                f'<div class="cg-excerpt">'
                f'<div class="cg-excerpt-top">'
                f"<span>{idx}. {safe_doc} · Page {page}</span>"
                f'<span class="cg-match">{match_pct}% match</span>'
                f"</div>"
                f"<div>{excerpt}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


def handle_pdf_indexing(
    uploaded_files: List,
    vector_store: FAISSVectorStore,
    chunk_size: int,
    chunk_overlap: int,
    enable_ocr: bool = True,
) -> None:
    """Save, extract, chunk, embed, and index uploaded PDF files with live progress."""
    if not uploaded_files:
        return

    total_files = len(uploaded_files)
    progress = st.sidebar.progress(0.02, text="Starting PDF processing...")
    summary_messages: List[tuple] = []

    for idx, uploaded in enumerate(uploaded_files):
        file_name = uploaded.name
        file_base = idx / total_files
        file_span = 1.0 / total_files

        def report_progress(local_frac: float, message: str) -> None:
            overall = min(0.99, max(0.02, file_base + file_span * local_frac))
            prefix = f"[{idx + 1}/{total_files}] " if total_files > 1 else ""
            progress.progress(overall, text=f"{prefix}{message}")

        report_progress(0.03, f"Reading {file_name}...")
        try:
            file_bytes = uploaded.getvalue()
            saved_path, file_hash = save_uploaded_pdf(file_name, file_bytes)

            existing = vector_store.has_document_hash(file_hash)
            if existing:
                summary_messages.append(
                    ("info", f"Skipped **{file_name}** (already indexed as **{existing}**).")
                )
                continue

            chunks, doc_info = process_pdf(
                file_path=saved_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                source_name=saved_path.name,
                file_hash=file_hash,
                enable_ocr=enable_ocr,
                progress_callback=report_progress,
            )

            report_progress(0.75, f"Generating embeddings for {len(chunks)} chunks...")
            embedder = get_embedding_generator(DEFAULT_EMBEDDING_MODEL)
            chunk_texts = [chunk["text"] for chunk in chunks]
            embeddings = embedder.encode_texts(chunk_texts)

            report_progress(0.92, "Saving to FAISS vector database...")
            added_count = vector_store.add_documents(chunks, embeddings, doc_info)
            ocr_note = (
                f", OCR on {doc_info['ocr_pages']} page(s)" if doc_info.get("ocr_pages") else ""
            )
            summary_messages.append(
                (
                    "success",
                    f"Indexed **{doc_info['source']}** "
                    f"({doc_info['total_pages']} page(s), {added_count} chunks{ocr_note}).",
                )
            )
        except Exception as exc:
            summary_messages.append(("error", f"Failed to process **{file_name}**: {exc}"))

    progress.progress(1.0, text="Done!")
    progress.empty()
    st.session_state.index_feedback = summary_messages


def render_sidebar(
    vector_store: FAISSVectorStore,
    chat_db: ChatHistoryDB,
    active_session_id: str,
    current_user: Dict,
) -> Dict:
    """Render ChatGPT-ordered sidebar: Brand → New chat → PDFs → Chats → Account."""
    user_id = current_user["id"]
    provider_labels = {
        "ollama": "Ollama (Local)",
        "groq": "Groq Cloud",
        "gemini": "Google Gemini",
    }

    with st.sidebar:
        # 1. Minimalist Brand Header
        logo_img = (
            f'<img src="{LOGO_DATA_URI}" alt="{APP_NAME} logo" />' if LOGO_DATA_URI else ""
        )
        st.markdown(
            f'<div class="cg-brand">{logo_img}'
            f'<span class="cg-brand-text">{APP_NAME}</span></div>',
            unsafe_allow_html=True,
        )

        # 2. Primary Action: New chat (ChatGPT top placement)
        if st.button("✎  New chat", use_container_width=True, key="new_chat_btn"):
            st.session_state.active_session_id = chat_db.create_session(
                "New chat", user_id=user_id
            )
            st.rerun()

        # 3. Compact PDF Upload & Indexing
        st.markdown('<div class="cg-sb-label">Documents</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        # Read settings inside expander (defaults used when collapsed)
        documents = vector_store.list_documents()
        backend_status = check_backend_status(DEFAULT_LLM_MODEL)
        available_providers = backend_status["available_providers"]

        selected_sources: Optional[List[str]] = None
        if documents:
            with st.expander(f"Library ({len(documents)})", expanded=False):
                doc_names = [doc["source"] for doc in documents]
                chosen = st.multiselect(
                    "Search scope",
                    options=doc_names,
                    default=[],
                    placeholder="All indexed PDFs",
                    label_visibility="collapsed",
                )
                selected_sources = chosen if chosen else None

                for doc in documents:
                    safe_source = html.escape(doc["source"]).replace("_", "_&#8203;")
                    size_str = format_file_size(doc.get("file_size_bytes", 0))
                    pages_n = doc.get("total_pages", "?")
                    chunks_n = doc.get("chunk_count", 0)
                    ocr_part = ' · <span class="cg-ocr-dot">OCR</span>' if doc.get("ocr_pages") else ""

                    col_info, col_del = st.columns([5, 1])
                    with col_info:
                        st.markdown(
                            f'<div class="cg-doc">'
                            f'<div class="cg-doc-name">{safe_source}</div>'
                            f'<div class="cg-doc-meta">{pages_n}p · {chunks_n} chunks · {size_str}{ocr_part}</div>'
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    with col_del:
                        if st.button(
                            "×",
                            key=f"del_doc_{doc['doc_hash'][:10]}",
                            help=f"Remove {doc['source']}",
                        ):
                            vector_store.remove_document(doc["source"])
                            delete_pdf_file(doc["source"])
                            st.rerun()

                if st.button("Clear library", use_container_width=True, key="clear_lib_btn"):
                    for doc in documents:
                        delete_pdf_file(doc["source"])
                    vector_store.clear()
                    st.rerun()

        with st.expander("Model & settings", expanded=False):
            active_provider = backend_status["active_provider"] or "ollama"
            if len(available_providers) > 1:
                active_provider = st.selectbox(
                    "AI Provider",
                    options=available_providers,
                    format_func=lambda p: provider_labels.get(p, p),
                    index=0,
                )

            selected_model = DEFAULT_LLM_MODEL
            if active_provider == "ollama":
                installed_models = backend_status["installed_models"]
                if installed_models:
                    default_idx = 0
                    for i, name in enumerate(installed_models):
                        if name == DEFAULT_LLM_MODEL or name.startswith(f"{DEFAULT_LLM_MODEL}:"):
                            default_idx = i
                            break
                    selected_model = st.selectbox(
                        "Model",
                        options=installed_models,
                        index=default_idx,
                    )
            elif active_provider == "groq":
                selected_model = backend_status.get("groq_model") or DEFAULT_GROQ_MODEL
                st.caption(f"Model: `{selected_model}`")
            elif active_provider == "gemini":
                selected_model = backend_status.get("gemini_model") or DEFAULT_GEMINI_MODEL
                st.caption(f"Model: `{selected_model}`")

            chunk_size = st.slider("Chunk size", 300, 1500, DEFAULT_CHUNK_SIZE, 50)
            chunk_overlap = st.slider("Chunk overlap", 0, 400, DEFAULT_CHUNK_OVERLAP, 20)
            if chunk_overlap >= chunk_size:
                chunk_overlap = max(0, chunk_size - 50)
            top_k = st.slider("Excerpts (Top-K)", 1, 10, 4)
            min_score = st.slider("Min similarity", 0.0, 0.8, 0.15, 0.05)
            temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
            enable_ocr = st.checkbox("OCR for scanned PDFs", value=True)

        if uploaded_files:
            if st.button(
                f"Index {len(uploaded_files)} PDF(s)",
                type="primary",
                use_container_width=True,
                key="index_pdfs_btn",
            ):
                handle_pdf_indexing(
                    uploaded_files,
                    vector_store,
                    chunk_size,
                    chunk_overlap,
                    enable_ocr=enable_ocr,
                )
                st.rerun()

        if st.session_state.get("index_feedback"):
            for level, text in st.session_state.index_feedback:
                if level == "success":
                    st.success(text)
                elif level == "info":
                    st.info(text)
                else:
                    st.error(text)
            if st.button("Dismiss", use_container_width=True, key="dismiss_notices_btn"):
                st.session_state.pop("index_feedback", None)
                st.rerun()

        # 4. Chats History List (Main middle section — ChatGPT placement)
        st.markdown('<div class="cg-sb-label">Chats</div>', unsafe_allow_html=True)
        sessions = chat_db.list_sessions(user_id=user_id)
        for session in sessions:
            is_active = session["id"] == active_session_id
            col_sess, col_rm = st.columns([6, 1])
            with col_sess:
                if st.button(
                    session["title"],
                    key=f"sess_{session['id']}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    st.session_state.active_session_id = session["id"]
                    st.rerun()
            with col_rm:
                if st.button("×", key=f"del_sess_{session['id']}", help="Delete chat"):
                    chat_db.delete_session(session["id"], user_id=user_id)
                    if session["id"] == active_session_id:
                        st.session_state.pop("active_session_id", None)
                    st.rerun()

        if len(sessions) > 1:
            if st.button("Clear all chats", use_container_width=True, key="clear_chats_btn"):
                chat_db.clear_all(user_id=user_id)
                st.session_state.pop("active_session_id", None)
                st.rerun()

        # 5. Bottom Status + User Account (ChatGPT bottom anchor)
        if available_providers:
            display_engine = provider_labels.get(active_provider, active_provider)
            model_short = "Auto" if selected_model == "auto" else selected_model
            st.markdown(
                f'<div class="cg-status-line">'
                f'<span class="cg-dot cg-dot-ok"></span>'
                f"<span>{html.escape(display_engine)} · {html.escape(model_short)}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="cg-status-line">'
                '<span class="cg-dot cg-dot-err"></span>'
                "<span>No AI engine connected</span>"
                "</div>",
                unsafe_allow_html=True,
            )

        display_name = current_user.get("full_name", "User")
        display_email = current_user.get("email", "")
        initial = html.escape(display_name[:1].upper() or "U")
        st.markdown(
            f'<div class="cg-user">'
            f'<div class="cg-avatar">{initial}</div>'
            f'<div class="cg-user-info">'
            f'<div class="cg-user-name">{html.escape(display_name)}</div>'
            f'<div class="cg-user-email">{html.escape(display_email)}</div>'
            f"</div></div>",
            unsafe_allow_html=True,
        )
        if st.button("Sign out", use_container_width=True, key="sign_out_btn"):
            logout_user()
            st.rerun()

    return {
        "backend_status": backend_status,
        "provider": active_provider,
        "model_name": selected_model,
        "top_k": top_k,
        "min_score": min_score,
        "temperature": temperature,
        "selected_sources": selected_sources,
    }


def render_empty_state(documents: List[Dict], backend_status: Dict) -> Optional[str]:
    """Render a calm, centered ChatGPT-style empty state."""
    if not backend_status["available_providers"]:
        st.warning(
            "**No AI engine is connected yet.**\n\n"
            "- **Local PC:** Start Ollama (`ollama serve`) with `ollama pull qwen2.5:1.5b`.\n"
            "- **Streamlit Cloud:** Add `GROQ_API_KEY` or `GEMINI_API_KEY` in *Manage app → Settings → Secrets*."
        )

    logo_img = (
        f'<img src="{LOGO_DATA_URI}" alt="{APP_NAME} logo" />' if LOGO_DATA_URI else ""
    )
    if not documents:
        st.markdown(
            f'<div class="cg-welcome">{logo_img}'
            f"<h1>What can I help you find?</h1>"
            f"<p>Upload a PDF in the sidebar to ask questions, summarize chapters, "
            f"and get answers with exact page citations.</p>"
            f"</div>",
            unsafe_allow_html=True,
        )
        return None

    doc_hint = (
        f"Searching <b>{html.escape(documents[0]['source'])}</b>"
        if len(documents) == 1
        else f"Searching <b>{len(documents)} indexed PDFs</b>"
    )
    st.markdown(
        f'<div class="cg-welcome">{logo_img}'
        f"<h1>What would you like to know?</h1>"
        f"<p>{doc_hint}. Ask anything below or pick a starter prompt.</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    suggestions = [
        "Summarize the key points",
        "List main objectives & goals",
        "Extract important details & names",
    ]
    cols = st.columns(len(suggestions))
    for col, suggestion in zip(cols, suggestions):
        if col.button(suggestion, use_container_width=True):
            return suggestion
    return None


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    auth_manager = get_auth_manager()
    current_user = st.session_state.get("user")
    if not current_user:
        render_auth_page(auth_manager)
        return

    vector_store = get_vector_store()
    chat_db = get_chat_db()
    active_session_id = ensure_active_session(chat_db, user_id=current_user["id"])

    settings = render_sidebar(vector_store, chat_db, active_session_id, current_user)
    documents = vector_store.list_documents()
    messages = chat_db.get_messages(active_session_id)
    session_meta = chat_db.get_session(
        active_session_id, user_id=current_user["id"]
    ) or {"title": "New chat"}

    # ── Minimal Single-Line Top Bar ────────────────────────────────────────
    top_left, top_right = st.columns([5, 1.1])
    with top_left:
        model_display = "Groq Auto" if settings["model_name"] == "auto" else settings["model_name"]
        scope_text = (
            f"{len(settings['selected_sources'])} selected"
            if settings["selected_sources"]
            else f"{len(documents)} PDF{'s' if len(documents) != 1 else ''}"
        )
        st.markdown(
            f'<div class="cg-topbar">'
            f'<span class="cg-topbar-title">{APP_NAME}</span>'
            f'<span class="cg-topbar-pill active">{html.escape(model_display)}</span>'
            f'<span class="cg-topbar-pill">{html.escape(scope_text)} · {vector_store.total_chunks} chunks</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with top_right:
        if messages:
            export_md = build_chat_export_markdown(session_meta["title"], messages)
            st.download_button(
                "Export",
                data=export_md,
                file_name=f"askmypdf_{active_session_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )

    # ── Conversation Stream ────────────────────────────────────────────────
    assistant_avatar = str(LOGO_PATH) if LOGO_PATH.exists() else "💬"
    clicked_suggestion: Optional[str] = None
    if not messages:
        clicked_suggestion = render_empty_state(documents, settings["backend_status"])
    else:
        for msg in messages:
            if msg["role"] == "user":
                render_user_bubble(msg["content"])
            else:
                with st.chat_message("assistant", avatar=assistant_avatar):
                    st.markdown(msg["content"])
                    if msg.get("sources"):
                        render_sources(msg["sources"])

    # ── Bottom Composer Pill ───────────────────────────────────────────────
    user_input = st.chat_input(
        "Message AskMyPDF...",
        disabled=len(documents) == 0,
    )
    prompt = user_input or clicked_suggestion

    if prompt:
        history_for_context = [{"role": m["role"], "content": m["content"]} for m in messages]

        render_user_bubble(prompt)
        chat_db.add_message(active_session_id, "user", prompt)

        with st.chat_message("assistant", avatar=assistant_avatar):
            try:
                with st.spinner("Searching PDFs..."):
                    embedder = get_embedding_generator(DEFAULT_EMBEDDING_MODEL)
                    query_vec = embedder.encode_query(prompt)
                    retrieved = vector_store.search(
                        query_embedding=query_vec,
                        top_k=settings["top_k"],
                        selected_sources=settings["selected_sources"],
                        min_score=settings["min_score"],
                    )
                    sources = summarize_sources(retrieved)

                chatbot = RAGChatbot(
                    model_name=settings["model_name"],
                    temperature=settings["temperature"],
                    provider=settings["provider"],
                )
                if not retrieved:
                    assistant_reply = (
                        "I could not find relevant excerpts matching your question in the "
                        "selected PDF document(s). Try lowering **Min similarity** in "
                        "**Model & settings** or rephrasing your question."
                    )
                    st.markdown(assistant_reply)
                else:
                    assistant_reply = st.write_stream(
                        chatbot.stream_answer(
                            question=prompt,
                            retrieved_chunks=retrieved,
                            chat_history=history_for_context,
                        )
                    )
                    render_sources(sources)

                chat_db.add_message(
                    active_session_id,
                    "assistant",
                    assistant_reply,
                    sources=sources,
                    model=settings["model_name"],
                )
                st.rerun()
            except Exception as exc:
                st.error(str(exc))


if __name__ == "__main__":
    main()
