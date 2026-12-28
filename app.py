"""AskMyPDF — AI-Based PDF Question Answering System (Local RAG).

Clean, modern Streamlit web interface connecting:
  - pdf_processor.py  (PyMuPDF extraction + RapidOCR fallback + chunking)
  - embeddings.py     (Sentence Transformers all-MiniLM-L6-v2)
  - vector_store.py   (Persistent FAISS vector database with cross-tab sync)
  - chatbot.py        (Ollama local LLM streaming + SQLite chat history)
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
APP_TAGLINE = "Ask questions. Get page-cited answers. 100% local."
ASSETS_DIR = Path(__file__).parent / "assets"
LOGO_PATH = ASSETS_DIR / "logo_rounded.png"

st.set_page_config(
    page_title=f"{APP_NAME} — Local PDF RAG Assistant",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_logo_data_uri(path_str: str) -> str:
    """Read and base64-encode the app logo for crisp inline HTML rendering."""
    raw = Path(path_str).read_bytes()
    return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"


LOGO_DATA_URI = get_logo_data_uri(str(LOGO_PATH)) if LOGO_PATH.exists() else ""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --amp-bg: #0B1120;
    --amp-sidebar: #0E1628;
    --amp-card: rgba(17, 25, 44, 0.88);
    --amp-card-solid: #11192C;
    --amp-card-hover: rgba(24, 35, 61, 0.95);
    --amp-blue: #3B82F6;
    --amp-blue-bright: #60A5FA;
    --amp-indigo: #6366F1;
    --amp-gold: #FBBF24;
    --amp-soft: rgba(59, 130, 246, 0.14);
    --amp-soft-border: rgba(96, 165, 250, 0.30);
    --amp-border: rgba(148, 163, 184, 0.16);
    --amp-border-strong: rgba(148, 163, 184, 0.28);
    --amp-text: #F1F5F9;
    --amp-text-soft: #CBD5E1;
    --amp-muted: #94A3B8;
    --amp-ok-bg: rgba(16, 185, 129, 0.14);
    --amp-ok-fg: #34D399;
    --amp-ok-bd: rgba(52, 211, 153, 0.32);
    --amp-warn-bg: rgba(245, 158, 11, 0.14);
    --amp-warn-fg: #FBBF24;
    --amp-warn-bd: rgba(251, 191, 36, 0.32);
    --amp-err-bg: rgba(239, 68, 68, 0.14);
    --amp-err-fg: #F87171;
    --amp-err-bd: rgba(248, 113, 113, 0.32);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Atmospheric midnight backdrop with subtle blue/indigo glow */
.stApp {
    background:
        radial-gradient(900px 480px at 15% -5%, rgba(37, 99, 235, 0.18), transparent 60%),
        radial-gradient(760px 440px at 88% 4%, rgba(99, 102, 241, 0.16), transparent 58%),
        radial-gradient(600px 360px at 50% 100%, rgba(14, 165, 233, 0.08), transparent 60%),
        var(--amp-bg) !important;
    color: var(--amp-text);
}

/* Clean chrome while keeping sidebar toggle usable */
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
    max-width: 940px;
    padding-top: 1.5rem;
    padding-bottom: 6rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1526 0%, #0A101E 100%) !important;
    border-right: 1px solid var(--amp-border) !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.1rem;
}

.amp-brand {
    display: flex;
    align-items: center;
    gap: 0.72rem;
    padding-bottom: 0.8rem;
    margin-bottom: 0.7rem;
    border-bottom: 1px solid var(--amp-border);
}
.amp-brand img {
    width: 40px;
    height: 40px;
    border-radius: 11px;
    box-shadow: 0 0 0 1px rgba(96, 165, 250, 0.35), 0 6px 18px rgba(37, 99, 235, 0.38);
    flex-shrink: 0;
}
.amp-brand-title {
    font-size: 1.18rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #F8FAFC;
    line-height: 1.1;
}
.amp-brand-sub {
    font-size: 0.71rem;
    color: var(--amp-muted);
    font-weight: 500;
    margin-top: 0.14rem;
}

.amp-label {
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #64748B;
    margin: 1.05rem 0 0.45rem 0;
}

/* Main Header */
.amp-header {
    display: flex;
    align-items: center;
    gap: 0.95rem;
    padding: 1rem 1.2rem;
    margin-bottom: 0.85rem;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(23, 35, 62, 0.85) 0%, rgba(17, 25, 44, 0.72) 100%);
    border: 1px solid rgba(96, 165, 250, 0.22);
    box-shadow: 0 10px 30px rgba(2, 6, 23, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(12px);
}
.amp-header img {
    width: 48px;
    height: 48px;
    border-radius: 13px;
    box-shadow: 0 0 0 1px rgba(96, 165, 250, 0.40), 0 8px 22px rgba(37, 99, 235, 0.42);
    flex-shrink: 0;
}
.amp-header-title {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.12;
}
.amp-header-title span {
    background: linear-gradient(135deg, #60A5FA 0%, #818CF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.amp-header-sub {
    font-size: 0.85rem;
    color: var(--amp-muted);
    margin: 0.22rem 0 0 0;
    font-weight: 500;
}

/* Status & metadata pills */
.amp-stats-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    min-height: 38px;
    gap: 0.4rem;
    margin-bottom: 0.9rem;
}
.amp-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.34rem;
    padding: 0.24rem 0.66rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.75);
    color: var(--amp-text-soft);
    border: 1px solid var(--amp-border);
    line-height: 1.3;
}
.amp-pill-accent {
    background: var(--amp-soft);
    color: var(--amp-blue-bright);
    border-color: var(--amp-soft-border);
}
.amp-pill-ok {
    background: var(--amp-ok-bg);
    color: var(--amp-ok-fg);
    border-color: var(--amp-ok-bd);
}
.amp-pill-warn {
    background: var(--amp-warn-bg);
    color: var(--amp-warn-fg);
    border-color: var(--amp-warn-bd);
}
.amp-pill-err {
    background: var(--amp-err-bg);
    color: var(--amp-err-fg);
    border-color: var(--amp-err-bd);
}
.amp-dot {
    width: 6.5px;
    height: 6.5px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
    box-shadow: 0 0 8px currentColor;
}

/* Sidebar Document Cards */
.amp-doc-card {
    background: rgba(17, 25, 44, 0.85);
    border: 1px solid var(--amp-border);
    border-radius: 11px;
    padding: 0.58rem 0.7rem;
    margin-bottom: 0.38rem;
    transition: border-color 0.15s ease;
}
.amp-doc-card:hover {
    border-color: var(--amp-soft-border);
}
.amp-doc-name {
    font-size: 0.79rem;
    font-weight: 600;
    color: var(--amp-text);
    overflow-wrap: break-word;
    line-height: 1.32;
}
.amp-doc-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 0.28rem;
    margin-top: 0.34rem;
}
.amp-tag {
    font-size: 0.66rem;
    font-weight: 600;
    padding: 0.08rem 0.42rem;
    border-radius: 6px;
    background: rgba(30, 41, 59, 0.9);
    color: var(--amp-muted);
    border: 1px solid var(--amp-border);
}
.amp-tag-ocr {
    background: rgba(251, 191, 36, 0.12);
    color: var(--amp-gold);
    border-color: rgba(251, 191, 36, 0.30);
}

/* Onboarding Cards */
.amp-section-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--amp-text);
    margin: 0.4rem 0 0.75rem 0;
}
.amp-step-card {
    background: var(--amp-card);
    border: 1px solid var(--amp-border);
    border-radius: 14px;
    padding: 1.18rem 1.08rem;
    height: 100%;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.04);
}
.amp-step-badge {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.22), rgba(99, 102, 241, 0.22));
    color: var(--amp-blue-bright);
    border: 1px solid var(--amp-soft-border);
    font-size: 0.8rem;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.65rem;
}
.amp-step-card h4 {
    margin: 0 0 0.34rem 0;
    font-size: 0.94rem;
    font-weight: 700;
    color: #F8FAFC;
}
.amp-step-card p {
    margin: 0;
    font-size: 0.82rem;
    line-height: 1.52;
    color: var(--amp-muted);
}

.amp-ready-card {
    background: linear-gradient(135deg, rgba(23, 35, 62, 0.78), rgba(17, 25, 44, 0.78));
    border: 1px solid var(--amp-soft-border);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
}
.amp-ready-card h4 {
    margin: 0 0 0.24rem 0;
    font-size: 0.96rem;
    font-weight: 700;
    color: #F8FAFC;
}
.amp-ready-card p {
    margin: 0;
    font-size: 0.83rem;
    color: var(--amp-muted);
}

/* Chat Cards */
div[data-testid="stChatMessage"] {
    background: var(--amp-card);
    border: 1px solid var(--amp-border);
    border-radius: 15px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 6px 20px rgba(2, 6, 23, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    backdrop-filter: blur(8px);
}
div[data-testid="stChatMessage"] img {
    border-radius: 9px !important;
    box-shadow: 0 0 0 1px rgba(96, 165, 250, 0.35);
}
div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li {
    color: var(--amp-text);
    line-height: 1.6;
}

/* Source pills & excerpt cards */
.amp-sources {
    display: flex;
    flex-wrap: wrap;
    gap: 0.36rem;
    margin: 0.65rem 0 0.42rem 0;
}
.amp-source-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.2rem 0.6rem;
    border-radius: 8px;
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--amp-blue-bright);
    background: var(--amp-soft);
    border: 1px solid var(--amp-soft-border);
}
.amp-excerpt {
    padding: 0.78rem 0.95rem 0.78rem 1.05rem;
    border-radius: 10px;
    margin-bottom: 0.52rem;
    border: 1px solid var(--amp-border);
    box-shadow: inset 3.5px 0 0 var(--amp-blue);
    background: rgba(11, 17, 32, 0.78);
    font-size: 0.83rem;
    line-height: 1.54;
    color: var(--amp-text-soft);
}
.amp-excerpt-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    font-size: 0.73rem;
    font-weight: 600;
    color: var(--amp-muted);
    margin-bottom: 0.36rem;
}
.amp-match {
    background: rgba(251, 191, 36, 0.14);
    color: var(--amp-gold);
    border: 1px solid rgba(251, 191, 36, 0.28);
    padding: 0.06rem 0.46rem;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 700;
}

/* Expanders */
div[data-testid="stExpander"] {
    background: rgba(15, 23, 42, 0.55) !important;
    border: 1px solid var(--amp-border) !important;
    border-radius: 11px !important;
}
div[data-testid="stExpander"] summary {
    color: var(--amp-text-soft) !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
}

/* Inputs & Selects */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background: rgba(15, 23, 42, 0.88) !important;
    border-color: var(--amp-border-strong) !important;
    border-radius: 10px !important;
    color: var(--amp-text) !important;
}
div[data-baseweb="input"] input {
    color: var(--amp-text) !important;
}
div[data-baseweb="input"] > div:focus-within {
    border-color: var(--amp-blue) !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.20) !important;
}

/* Buttons */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    background: rgba(30, 41, 59, 0.72) !important;
    color: var(--amp-text) !important;
    border: 1px solid var(--amp-border) !important;
    transition: all 0.14s ease !important;
}
.stButton > button:hover {
    background: rgba(51, 65, 85, 0.85) !important;
    border-color: var(--amp-border-strong) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 4px 16px rgba(37, 99, 235, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.18) !important;
}
.stButton > button[kind="primary"]:disabled {
    background: rgba(30, 41, 59, 0.65) !important;
    color: #64748B !important;
    border: 1px solid var(--amp-border) !important;
    box-shadow: none !important;
    opacity: 1 !important;
    cursor: not-allowed !important;
}
.stButton > button[kind="primary"]:not(:disabled):hover {
    filter: brightness(1.1);
    transform: translateY(-1px);
}
.stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    border: 1px solid var(--amp-soft-border) !important;
    color: var(--amp-blue-bright) !important;
    background: rgba(59, 130, 246, 0.10) !important;
}
.stDownloadButton > button:hover {
    background: rgba(59, 130, 246, 0.20) !important;
}

/* Form submit buttons */
div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"],
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.52rem 1rem !important;
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.2) !important;
}
div[data-testid="stFormSubmitButton"] > button:hover {
    filter: brightness(1.1);
}

/* Chat input floating bar */
div[data-testid="stBottom"] {
    background: linear-gradient(180deg, rgba(11, 17, 32, 0) 0%, rgba(11, 17, 32, 0.92) 38%, #0B1120 100%) !important;
}
div[data-testid="stBottomBlockContainer"] {
    max-width: 940px;
    padding-left: 5rem;
    padding-right: 5rem;
}
div[data-testid="stChatInput"] {
    border-radius: 14px !important;
    border: 1.5px solid var(--amp-border-strong) !important;
    background: rgba(17, 25, 44, 0.95) !important;
    box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45) !important;
}
div[data-testid="stChatInput"]:focus-within {
    border-color: var(--amp-blue) !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.20), 0 10px 30px rgba(2, 6, 23, 0.50) !important;
}
div[data-testid="stChatInput"] textarea {
    max-height: 120px !important;
    font-size: 0.92rem !important;
    color: var(--amp-text) !important;
}

/* Upload dropzone */
section[data-testid="stFileUploaderDropzone"] {
    border-radius: 12px !important;
    border: 1.5px dashed rgba(96, 165, 250, 0.30) !important;
    background: rgba(17, 25, 44, 0.65) !important;
}

/* User account card in sidebar */
.amp-user-card {
    display: flex;
    align-items: center;
    gap: 0.64rem;
    padding: 0.58rem 0.68rem;
    border-radius: 11px;
    background: rgba(17, 25, 44, 0.9);
    border: 1px solid var(--amp-border);
    margin: 0.9rem 0 0.45rem 0;
}
.amp-user-avatar {
    width: 34px;
    height: 34px;
    border-radius: 999px;
    background: linear-gradient(135deg, #2563EB, #6366F1);
    color: #FFFFFF;
    font-size: 0.82rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.25);
}
.amp-user-meta {
    min-width: 0;
}
.amp-user-name {
    font-size: 0.8rem;
    font-weight: 700;
    color: #F8FAFC;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.amp-user-email {
    font-size: 0.69rem;
    color: var(--amp-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.amp-footer {
    margin-top: 0.85rem;
    padding-top: 0.68rem;
    border-top: 1px solid var(--amp-border);
    font-size: 0.7rem;
    color: #64748B;
    text-align: center;
    line-height: 1.5;
}

/* Auth Split Layout Styling */
.amp-auth-showcase {
    padding: 2.1rem 1.8rem 1.5rem 0.4rem;
}
.amp-auth-showcase img {
    display: block;
    width: 58px;
    height: 58px;
    border-radius: 16px;
    box-shadow: 0 0 0 1px rgba(96, 165, 250, 0.45), 0 14px 36px rgba(37, 99, 235, 0.48);
    margin-bottom: 1rem;
}
.amp-auth-kicker {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--amp-gold);
    background: rgba(251, 191, 36, 0.10);
    border: 1px solid rgba(251, 191, 36, 0.28);
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    margin-bottom: 0.9rem;
}
.amp-auth-headline {
    font-size: 2.35rem;
    font-weight: 800;
    letter-spacing: -0.035em;
    color: #F8FAFC;
    line-height: 1.12;
    margin: 0 0 0.75rem 0;
}
.amp-auth-headline span {
    background: linear-gradient(135deg, #60A5FA 0%, #818CF8 55%, #C084FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.amp-auth-desc {
    font-size: 0.95rem;
    line-height: 1.6;
    color: var(--amp-muted);
    margin: 0 0 1.45rem 0;
    max-width: 420px;
}
.amp-auth-feat {
    display: flex;
    align-items: flex-start;
    gap: 0.72rem;
    margin-bottom: 0.9rem;
}
.amp-auth-feat-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.28);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.95rem;
    flex-shrink: 0;
}
.amp-auth-feat-title {
    font-size: 0.87rem;
    font-weight: 700;
    color: #F1F5F9;
    line-height: 1.25;
}
.amp-auth-feat-sub {
    font-size: 0.78rem;
    color: var(--amp-muted);
    margin-top: 0.12rem;
}
.amp-auth-card-title {
    font-size: 1.18rem;
    font-weight: 800;
    color: #F8FAFC;
    margin: 0 0 0.18rem 0;
}
.amp-auth-card-sub {
    font-size: 0.81rem;
    color: var(--amp-muted);
    margin: 0 0 0.65rem 0;
}
.amp-auth-foot {
    text-align: center;
    font-size: 0.74rem;
    color: #94A3B8;
    margin-top: 0.8rem;
    line-height: 1.5;
}
</style>
"""

AUTH_PAGE_CSS = """
<style>
.stApp {
    background:
        radial-gradient(880px 520px at 18% 20%, rgba(37, 99, 235, 0.24), transparent 60%),
        radial-gradient(760px 480px at 84% 78%, rgba(99, 102, 241, 0.22), transparent 58%),
        #080E1A !important;
}
section[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}
.block-container {
    max-width: 1020px;
    padding-top: 2.6rem;
    padding-bottom: 2rem;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15, 23, 42, 0.78) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 20px !important;
    padding: 0.9rem 1rem 1rem 1rem !important;
    box-shadow: 0 24px 60px rgba(2, 6, 23, 0.58), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
    backdrop-filter: blur(18px);
}
div[data-baseweb="tab-list"] {
    background: rgba(11, 17, 32, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 11px;
    padding: 0.2rem;
    gap: 0.2rem;
    margin-bottom: 0.55rem;
}
div[data-baseweb="tab"] {
    flex: 1;
    justify-content: center;
    font-weight: 600;
    font-size: 0.85rem;
    border-radius: 9px;
    color: #94A3B8 !important;
}
div[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(37, 99, 235, 0.22) !important;
    color: #FFFFFF !important;
}
div[data-baseweb="tab-highlight"] {
    display: none !important;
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
        st.session_state.active_session_id = chat_db.create_session("New Chat", user_id=user_id)
    return st.session_state.active_session_id


def logout_user() -> None:
    """Clear authenticated session state and return to the Sign In screen."""
    for key in ("user", "active_session_id", "index_feedback"):
        st.session_state.pop(key, None)


def render_auth_page(auth_manager: AuthManager) -> None:
    """Render the sleek Midnight split-screen Sign In / Create Account page."""
    st.markdown(AUTH_PAGE_CSS, unsafe_allow_html=True)

    left_col, right_col = st.columns([1.15, 1], gap="large", vertical_alignment="center")

    with left_col:
        logo_img = (
            f'<img src="{LOGO_DATA_URI}" alt="{APP_NAME} logo" />' if LOGO_DATA_URI else ""
        )
        st.markdown(
            f'<div class="amp-auth-showcase">'
            f"{logo_img}"
            f'<div class="amp-auth-kicker">✦ 100% Local AI · Zero API Fees</div>'
            f'<h1 class="amp-auth-headline">Chat with every<br>PDF, <span>privately.</span></h1>'
            f'<p class="amp-auth-desc">'
            f"Upload research papers, reports, or scanned screenshots. "
            f"AskMyPDF retrieves the exact passages and answers with verified page citations — "
            f"all running offline on your PC."
            f"</p>"
            f'<div class="amp-auth-feat">'
            f'<div class="amp-auth-feat-icon">🔒</div>'
            f'<div><div class="amp-auth-feat-title">Private Local Inference</div>'
            f'<div class="amp-auth-feat-sub">Powered by Ollama (Qwen2.5 1.5B) &amp; local FAISS vectors.</div></div>'
            f"</div>"
            f'<div class="amp-auth-feat">'
            f'<div class="amp-auth-feat-icon">📑</div>'
            f'<div><div class="amp-auth-feat-title">Verified Page Citations</div>'
            f'<div class="amp-auth-feat-sub">Every answer links back to exact source PDF pages &amp; match scores.</div></div>'
            f"</div>"
            f'<div class="amp-auth-feat">'
            f'<div class="amp-auth-feat-icon">👁️</div>'
            f'<div><div class="amp-auth-feat-title">Built-in OCR Support</div>'
            f'<div class="amp-auth-feat-sub">Automatically reads scanned and image-based screenshot PDFs.</div></div>'
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with right_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="amp-auth-card-title">Welcome to {APP_NAME}</div>'
                f'<div class="amp-auth-card-sub">Sign in or create a local account to continue.</div>',
                unsafe_allow_html=True,
            )
            tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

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
                        "Sign In →",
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
                        "Create Account →",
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
            '<div class="amp-auth-foot">'
            "🔒 Passwords hashed with scrypt · Stored locally in SQLite"
            "</div>",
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


def render_sources(sources: List[Dict]) -> None:
    """Render clean page-reference pills and expandable retrieved excerpts."""
    if not sources:
        return

    grouped = group_page_references(sources)
    pills_html = '<div class="amp-sources">'
    for doc_name, pages in grouped:
        safe_name = html.escape(doc_name)
        page_label = (
            f"p. {', '.join(str(p) for p in pages)}"
            if len(pages) == 1
            else f"pp. {', '.join(str(p) for p in pages)}"
        )
        pills_html += f'<span class="amp-source-pill">📄 {safe_name} · {page_label}</span>'
    pills_html += "</div>"
    st.markdown(pills_html, unsafe_allow_html=True)

    with st.expander(f"View retrieved excerpts ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            safe_doc = html.escape(src.get("source", "Unknown PDF"))
            page = src.get("page", "?")
            score = float(src.get("score", 0.0))
            match_pct = max(0, min(100, int(round(score * 100))))
            excerpt = html.escape(src.get("text", ""))
            st.markdown(
                f'<div class="amp-excerpt">'
                f'<div class="amp-excerpt-top">'
                f'<span>Excerpt {idx} · {safe_doc} · Page {page}</span>'
                f'<span class="amp-match">{match_pct}% match</span>'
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

            report_progress(0.92, "Saving vectors to FAISS database...")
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
    """Render sidebar controls and return active RAG settings."""
    user_id = current_user["id"]
    with st.sidebar:
        logo_img = f'<img src="{LOGO_DATA_URI}" alt="{APP_NAME} logo" />' if LOGO_DATA_URI else ""
        st.markdown(
            f'<div class="amp-brand">{logo_img}'
            f'<div><div class="amp-brand-title">{APP_NAME}</div>'
            f'<div class="amp-brand-sub">Local AI Document Q&amp;A</div></div></div>',
            unsafe_allow_html=True,
        )

        # ── Live Backend Status (Ollama / Groq / Gemini) ───────────────────
        backend_status = check_backend_status(DEFAULT_LLM_MODEL)
        available_providers = backend_status["available_providers"]
        provider_labels = {
            "ollama": "Ollama (Local)",
            "groq": "Groq Cloud",
            "gemini": "Google Gemini",
        }
        badge_labels = {
            "ollama": "Local AI Online",
            "groq": "Groq AI Online",
            "gemini": "Gemini AI Online",
        }

        active_provider = backend_status["active_provider"] or "ollama"
        if not available_providers:
            st.markdown(
                '<span class="amp-pill amp-pill-err"><span class="amp-dot"></span>No AI Engine Ready</span>',
                unsafe_allow_html=True,
            )
        else:
            if len(available_providers) > 1:
                active_provider = st.selectbox(
                    "AI Provider",
                    options=available_providers,
                    format_func=lambda p: provider_labels.get(p, p),
                    index=0,
                    help="Switch between local Ollama and configured free cloud APIs.",
                )
            st.markdown(
                f'<span class="amp-pill amp-pill-ok"><span class="amp-dot"></span>'
                f"{badge_labels.get(active_provider, 'AI Online')}</span>",
                unsafe_allow_html=True,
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
                    "Language Model",
                    options=installed_models,
                    index=default_idx,
                    help="Select a locally installed Ollama model.",
                )
        elif active_provider == "groq":
            selected_model = backend_status.get("groq_model") or DEFAULT_GROQ_MODEL
        elif active_provider == "gemini":
            selected_model = backend_status.get("gemini_model") or DEFAULT_GEMINI_MODEL

        # ── Upload Documents ───────────────────────────────────────────────
        st.markdown('<div class="amp-label">Upload Documents</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        with st.expander("Settings & OCR", expanded=False):
            chunk_size = st.slider(
                "Chunk size (characters)",
                min_value=300,
                max_value=1500,
                value=DEFAULT_CHUNK_SIZE,
                step=50,
            )
            chunk_overlap = st.slider(
                "Chunk overlap (characters)",
                min_value=0,
                max_value=400,
                value=DEFAULT_CHUNK_OVERLAP,
                step=20,
            )
            if chunk_overlap >= chunk_size:
                chunk_overlap = max(0, chunk_size - 50)
                st.caption(f"Overlap adjusted to {chunk_overlap} (must be < chunk size).")

            top_k = st.slider("Top-K retrieved excerpts", min_value=1, max_value=10, value=4)
            min_score = st.slider(
                "Minimum similarity score",
                min_value=0.0,
                max_value=0.8,
                value=0.15,
                step=0.05,
                help="Higher values filter out weakly related excerpts.",
            )
            temperature = st.slider(
                "Model temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05
            )
            enable_ocr = st.checkbox(
                "Enable OCR for scanned/image PDFs",
                value=True,
                help="Automatically runs local RapidOCR on pages with no selectable text.",
            )

        if st.button(
            "Process & Index PDFs",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        ):
            handle_pdf_indexing(
                uploaded_files, vector_store, chunk_size, chunk_overlap, enable_ocr=enable_ocr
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
            if st.button("Dismiss notices", use_container_width=True):
                st.session_state.pop("index_feedback", None)
                st.rerun()

        # ── Document Library ───────────────────────────────────────────────
        documents = vector_store.list_documents()
        st.markdown(
            f'<div class="amp-label">Library ({len(documents)})</div>',
            unsafe_allow_html=True,
        )

        selected_sources: Optional[List[str]] = None
        if documents:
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
                ocr_tag = '<span class="amp-tag amp-tag-ocr">OCR</span>' if doc.get("ocr_pages") else ""

                col_info, col_del = st.columns([5, 1])
                with col_info:
                    st.markdown(
                        f'<div class="amp-doc-card">'
                        f'<div class="amp-doc-name">{safe_source}</div>'
                        f'<div class="amp-doc-tags">'
                        f'<span class="amp-tag">{pages_n}p</span>'
                        f'<span class="amp-tag">{chunks_n} chunks</span>'
                        f'<span class="amp-tag">{size_str}</span>'
                        f"{ocr_tag}"
                        f"</div></div>",
                        unsafe_allow_html=True,
                    )
                with col_del:
                    if st.button(
                        "🗑️",
                        key=f"del_doc_{doc['doc_hash'][:10]}",
                        help=f"Remove {doc['source']}",
                    ):
                        vector_store.remove_document(doc["source"])
                        delete_pdf_file(doc["source"])
                        st.rerun()

            if st.button("Clear Library", use_container_width=True):
                for doc in documents:
                    delete_pdf_file(doc["source"])
                vector_store.clear()
                st.rerun()
        else:
            st.caption("No documents indexed yet.")

        # ── Conversations (SQLite) ─────────────────────────────────────────
        st.markdown('<div class="amp-label">Conversations</div>', unsafe_allow_html=True)
        if st.button("＋ New Chat", use_container_width=True):
            st.session_state.active_session_id = chat_db.create_session(
                "New Chat", user_id=user_id
            )
            st.rerun()

        sessions = chat_db.list_sessions(user_id=user_id)
        for session in sessions:
            is_active = session["id"] == active_session_id
            col_sess, col_rm = st.columns([5, 1])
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
                if st.button("✕", key=f"del_sess_{session['id']}", help="Delete conversation"):
                    chat_db.delete_session(session["id"], user_id=user_id)
                    if session["id"] == active_session_id:
                        st.session_state.pop("active_session_id", None)
                    st.rerun()

        if sessions and st.button("Clear History", use_container_width=True):
            chat_db.clear_all(user_id=user_id)
            st.session_state.pop("active_session_id", None)
            st.rerun()

        # ── Account & Sign Out ─────────────────────────────────────────────
        display_name = current_user.get("full_name", "User")
        display_email = current_user.get("email", "")
        initial = html.escape(display_name[:1].upper() or "U")
        st.markdown(
            f'<div class="amp-user-card">'
            f'<div class="amp-user-avatar">{initial}</div>'
            f'<div class="amp-user-meta">'
            f'<div class="amp-user-name">{html.escape(display_name)}</div>'
            f'<div class="amp-user-email">{html.escape(display_email)}</div>'
            f"</div></div>",
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", use_container_width=True, key="sign_out_btn"):
            logout_user()
            st.rerun()

        st.markdown(
            f'<div class="amp-footer">'
            f"<b>{APP_NAME}</b> · Local RAG<br>"
            f"FAISS · MiniLM · Ollama · SQLite"
            f"</div>",
            unsafe_allow_html=True,
        )

    return {
        "backend_status": backend_status,
        "provider": active_provider,
        "model_name": selected_model,
        "top_k": top_k,
        "min_score": min_score,
        "temperature": temperature,
        "selected_sources": selected_sources,
    }


def render_onboarding(documents: List[Dict], backend_status: Dict) -> Optional[str]:
    """Show clean onboarding steps or clickable starter questions."""
    if not backend_status["available_providers"]:
        st.warning(
            "**No AI engine is connected yet.**\n\n"
            "- **Running locally:** Start Ollama (`ollama serve`) and run `ollama pull qwen2.5:1.5b`.\n"
            "- **On Streamlit Cloud:** Open *Manage app → Settings → Secrets* and add either:\n"
            '  - `GROQ_API_KEY = "your_free_groq_key"` *(from console.groq.com/keys)*\n'
            '  - `GEMINI_API_KEY = "your_free_gemini_key"` *(from aistudio.google.com/apikey)*'
        )

    if not documents:
        st.markdown(f'<div class="amp-section-title">Get started with {APP_NAME}</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                '<div class="amp-step-card">'
                '<div class="amp-step-badge">1</div>'
                "<h4>Upload PDFs</h4>"
                "<p>Add text or scanned PDFs in the sidebar and click <b>Process &amp; Index PDFs</b>.</p>"
                "</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                '<div class="amp-step-card">'
                '<div class="amp-step-badge">2</div>'
                "<h4>Local Indexing</h4>"
                "<p>PyMuPDF and RapidOCR extract text, MiniLM creates embeddings, and FAISS stores vectors locally.</p>"
                "</div>",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                '<div class="amp-step-card">'
                '<div class="amp-step-badge">3</div>'
                "<h4>Ask &amp; Verify</h4>"
                "<p>Chat naturally and verify every answer against exact page citations and source excerpts.</p>"
                "</div>",
                unsafe_allow_html=True,
            )
        return None

    doc_label = (
        f"<b>{html.escape(documents[0]['source'])}</b>"
        if len(documents) == 1
        else f"<b>{len(documents)} indexed PDFs</b>"
    )
    st.markdown(
        f'<div class="amp-ready-card">'
        f"<h4>Ready to answer questions</h4>"
        f"<p>Searching across {doc_label}. Type a question below or pick a quick starter prompt.</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    suggestions = [
        "Summarize the key points of this document.",
        "What are the main objectives or goals?",
        "List important names, dates, and requirements.",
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
    ) or {"title": "New Chat"}

    # ── Clean Header ───────────────────────────────────────────────────────
    logo_img = f'<img src="{LOGO_DATA_URI}" alt="{APP_NAME} logo" />' if LOGO_DATA_URI else ""
    st.markdown(
        f'<div class="amp-header">{logo_img}'
        f'<div><h1 class="amp-header-title">Ask<span>MyPDF</span></h1>'
        f'<p class="amp-header-sub">{APP_TAGLINE}</p></div></div>',
        unsafe_allow_html=True,
    )

    scope_label = (
        f"{len(settings['selected_sources'])} selected"
        if settings["selected_sources"]
        else f"All PDFs ({len(documents)})"
    )
    stats_col, export_col = st.columns([5, 1.15])
    with stats_col:
        st.markdown(
            f'<div class="amp-stats-row">'
            f'<span class="amp-pill amp-pill-accent">{html.escape(scope_label)}</span>'
            f'<span class="amp-pill">{vector_store.total_chunks} chunks</span>'
            f'<span class="amp-pill">{html.escape("Groq (auto)" if settings["model_name"] == "auto" else settings["model_name"])}</span>'
            f'<span class="amp-pill">{html.escape(session_meta["title"])}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with export_col:
        if messages:
            export_md = build_chat_export_markdown(session_meta["title"], messages)
            st.download_button(
                "⬇ Export",
                data=export_md,
                file_name=f"askmypdf_{active_session_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )

    # ── Conversation Area ──────────────────────────────────────────────────
    assistant_avatar = str(LOGO_PATH) if LOGO_PATH.exists() else "📄"
    clicked_suggestion: Optional[str] = None
    if not messages:
        clicked_suggestion = render_onboarding(documents, settings["backend_status"])
    else:
        for msg in messages:
            avatar = "🧑" if msg["role"] == "user" else assistant_avatar
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    render_sources(msg["sources"])

    # ── Question Input & Streaming RAG Pipeline ────────────────────────────
    user_input = st.chat_input(
        "Ask a question about your PDFs...",
        disabled=len(documents) == 0,
    )
    prompt = user_input or clicked_suggestion

    if prompt:
        history_for_context = [{"role": m["role"], "content": m["content"]} for m in messages]

        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)
        chat_db.add_message(active_session_id, "user", prompt)

        with st.chat_message("assistant", avatar=assistant_avatar):
            try:
                with st.spinner("Searching your PDFs..."):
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
                        "selected PDF document(s). Try lowering the minimum similarity score "
                        "in **Settings & OCR** or rephrasing your question."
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
