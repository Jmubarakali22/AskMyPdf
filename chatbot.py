"""AI question-answering and SQLite chat history module.

Combines:
  1. ChatHistoryDB  - persistent multi-session conversation storage in SQLite
  2. RAGChatbot     - local LLM execution via Ollama (default: qwen2.5:1.5b)
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Generator, List, Optional, Sequence, Tuple

import ollama

DATABASE_DIR = Path("database")
DEFAULT_DB_PATH = DATABASE_DIR / "chat_history.db"
DEFAULT_LLM_MODEL = "qwen2.5:1.5b"

SYSTEM_PROMPT = (
    "You are an accurate, helpful PDF Question Answering assistant. "
    "Answer the user's question strictly using the provided document excerpts. "
    "Follow these rules:\n"
    "1. Be concise, clear, and well-structured.\n"
    "2. Cite the document name and page number inline when helpful (e.g., [Page 3]).\n"
    "3. If the answer cannot be found in the provided context, explicitly state: "
    "\"I could not find this information in the uploaded document(s).\" "
    "Do not invent facts or rely on outside assumptions.\n"
    "4. If the excerpts contain partial information, present what is supported and note what is missing."
)


class ChatHistoryDB:
    """SQLite storage manager for chat sessions and messages."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    user_id TEXT
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT,
                    model TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions (id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                    ON messages (session_id);
                """
            )
            # Safe migration for existing databases created before user auth was added.
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "user_id" not in existing_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN user_id TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions (user_id)"
            )

    def create_session(self, title: str = "New Chat", user_id: Optional[str] = None) -> str:
        """Create a new chat session (optionally scoped to a user) and return its ID."""
        session_id = uuid.uuid4().hex[:12]
        now = datetime.now().isoformat(timespec="seconds")
        clean_title = (title or "New Chat").strip()[:80]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at, user_id) VALUES (?, ?, ?, ?, ?)",
                (session_id, clean_title, now, now, user_id),
            )
        return session_id

    def list_sessions(self, user_id: Optional[str] = None) -> List[Dict]:
        """Return chat sessions ordered by most recently updated."""
        with self._connect() as conn:
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT s.id, s.title, s.created_at, s.updated_at, s.user_id,
                           COUNT(m.id) AS message_count
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    WHERE s.user_id = ?
                    GROUP BY s.id
                    ORDER BY s.updated_at DESC
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.id, s.title, s.created_at, s.updated_at, s.user_id,
                           COUNT(m.id) AS message_count
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    GROUP BY s.id
                    ORDER BY s.updated_at DESC
                    """
                ).fetchall()
        return [dict(row) for row in rows]

    def get_session(self, session_id: str, user_id: Optional[str] = None) -> Optional[Dict]:
        """Fetch a single chat session by ID (and optional owner check)."""
        with self._connect() as conn:
            if user_id is not None:
                row = conn.execute(
                    "SELECT id, title, created_at, updated_at, user_id FROM sessions WHERE id = ? AND user_id = ?",
                    (session_id, user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT id, title, created_at, updated_at, user_id FROM sessions WHERE id = ?",
                    (session_id,),
                ).fetchone()
        return dict(row) if row else None

    def rename_session(self, session_id: str, new_title: str) -> None:
        """Update a session's display title."""
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (new_title.strip()[:80], now, session_id),
            )

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: Optional[Sequence[Dict]] = None,
        model: Optional[str] = None,
    ) -> int:
        """Insert a message into a session and auto-title on the first user message."""
        now = datetime.now().isoformat(timespec="seconds")
        sources_json = json.dumps(list(sources), ensure_ascii=False) if sources else None

        with self._connect() as conn:
            existing_count = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]

            cursor = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, sources_json, model, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, sources_json, model, now),
            )

            if existing_count == 0 and role == "user":
                auto_title = " ".join(content.strip().split())
                if len(auto_title) > 48:
                    auto_title = f"{auto_title[:45]}..."
                conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                    (auto_title or "New Chat", now, session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id = ?",
                    (now, session_id),
                )

            return int(cursor.lastrowid)

    def get_messages(self, session_id: str) -> List[Dict]:
        """Retrieve all messages for a session in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, sources_json, model, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        messages: List[Dict] = []
        for row in rows:
            item = dict(row)
            raw_sources = item.pop("sources_json", None)
            item["sources"] = json.loads(raw_sources) if raw_sources else []
            messages.append(item)
        return messages

    def delete_session(self, session_id: str, user_id: Optional[str] = None) -> None:
        """Delete a single chat session and its messages."""
        with self._connect() as conn:
            if user_id is not None:
                conn.execute(
                    "DELETE FROM sessions WHERE id = ? AND user_id = ?",
                    (session_id, user_id),
                )
            else:
                conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def clear_all(self, user_id: Optional[str] = None) -> None:
        """Delete chat sessions and messages (scoped to user_id when provided)."""
        with self._connect() as conn:
            if user_id is not None:
                conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            else:
                conn.execute("DELETE FROM messages")
                conn.execute("DELETE FROM sessions")


def _extract_model_name(model_entry: object) -> str:
    """Safely extract the model name from both new and legacy ollama-python responses."""
    if isinstance(model_entry, dict):
        return str(model_entry.get("model") or model_entry.get("name") or "")
    return str(getattr(model_entry, "model", None) or getattr(model_entry, "name", None) or "")


def _extract_stream_text(chunk: object) -> str:
    """Safely extract message content from an Ollama streaming chunk."""
    if isinstance(chunk, dict):
        return str(chunk.get("message", {}).get("content", ""))
    message = getattr(chunk, "message", None)
    if message is not None:
        return str(getattr(message, "content", "") or "")
    return ""


def check_ollama_status(target_model: str = DEFAULT_LLM_MODEL) -> Dict:
    """Check whether Ollama is reachable and which local models are installed."""
    try:
        response = ollama.list()
        raw_models = (
            response.get("models", [])
            if isinstance(response, dict)
            else getattr(response, "models", [])
        )
        installed_models = [name for name in (_extract_model_name(m) for m in raw_models) if name]
        model_ready = any(
            m == target_model or m.startswith(f"{target_model}:") or target_model == m.split(":")[0]
            for m in installed_models
        )
        return {
            "running": True,
            "model_ready": model_ready,
            "installed_models": installed_models,
            "error": None,
        }
    except Exception as exc:
        return {
            "running": False,
            "model_ready": False,
            "installed_models": [],
            "error": str(exc),
        }


def format_context(retrieved_chunks: Sequence[Dict]) -> str:
    """Format retrieved PDF chunks into a numbered, cited prompt context block."""
    if not retrieved_chunks:
        return ""
    sections: List[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk.get("source", "Unknown PDF")
        page = chunk.get("page", "?")
        score = chunk.get("score", 0.0)
        text = chunk.get("text", "").strip()
        sections.append(
            f"[Excerpt {idx} | Source: {source} | Page {page} | Relevance: {score:.2f}]\n{text}"
        )
    return "\n\n".join(sections)


def summarize_sources(retrieved_chunks: Sequence[Dict]) -> List[Dict]:
    """Build serializable source reference records from retrieved chunks."""
    references: List[Dict] = []
    for chunk in retrieved_chunks:
        references.append(
            {
                "source": chunk.get("source", "Unknown PDF"),
                "page": int(chunk.get("page", 0)),
                "score": round(float(chunk.get("score", 0.0)), 4),
                "text": chunk.get("text", "").strip(),
            }
        )
    return references


def group_page_references(sources: Sequence[Dict]) -> List[Tuple[str, List[int]]]:
    """Return sorted unique (filename, [page_numbers]) tuples for compact display."""
    grouped: Dict[str, set] = {}
    for src in sources:
        name = src.get("source", "Unknown PDF")
        page = src.get("page")
        grouped.setdefault(name, set())
        if isinstance(page, int) and page > 0:
            grouped[name].add(page)
    return [(name, sorted(pages)) for name, pages in sorted(grouped.items())]


class RAGChatbot:
    """Generates context-grounded answers using a locally running Ollama LLM."""

    def __init__(
        self,
        model_name: str = DEFAULT_LLM_MODEL,
        temperature: float = 0.2,
        history_turns: int = 4,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.history_turns = history_turns

    def build_messages(
        self,
        question: str,
        retrieved_chunks: Sequence[Dict],
        chat_history: Optional[Sequence[Dict]] = None,
    ) -> List[Dict[str, str]]:
        """Assemble the chat messages list including system prompt, brief history, and context."""
        messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        if chat_history and self.history_turns > 0:
            recent = list(chat_history)[-(self.history_turns * 2) :]
            for item in recent:
                role = item.get("role")
                content = item.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        context_block = format_context(retrieved_chunks)
        user_prompt = (
            f"Use ONLY the following document excerpts to answer the question.\n\n"
            f"### Document Context\n{context_block}\n\n"
            f"### Question\n{question.strip()}\n\n"
            f"### Answer"
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def stream_answer(
        self,
        question: str,
        retrieved_chunks: Sequence[Dict],
        chat_history: Optional[Sequence[Dict]] = None,
    ) -> Generator[str, None, None]:
        """Yield response tokens incrementally from Ollama for streaming UI output."""
        if not retrieved_chunks:
            yield (
                "I could not find relevant content in the currently selected PDF documents. "
                "Please upload and index a PDF, or try rephrasing your question."
            )
            return

        messages = self.build_messages(question, retrieved_chunks, chat_history)
        try:
            stream = ollama.chat(
                model=self.model_name,
                messages=messages,
                stream=True,
                options={"temperature": self.temperature},
            )
            for chunk in stream:
                token = _extract_stream_text(chunk)
                if token:
                    yield token
        except ollama.ResponseError as exc:
            error_msg = str(exc)
            if "not found" in error_msg.lower():
                raise RuntimeError(
                    f"Model '{self.model_name}' is not installed in Ollama. "
                    f"Run `ollama pull {self.model_name}` in your terminal and try again."
                ) from exc
            raise RuntimeError(f"Ollama returned an error: {error_msg}") from exc
        except Exception as exc:
            raise RuntimeError(
                "Could not connect to Ollama. Make sure Ollama is installed and running, "
                f"and that the model '{self.model_name}' is pulled (`ollama pull {self.model_name}`). "
                f"Details: {exc}"
            ) from exc

    def answer(
        self,
        question: str,
        retrieved_chunks: Sequence[Dict],
        chat_history: Optional[Sequence[Dict]] = None,
    ) -> str:
        """Generate a complete answer synchronously (useful for CLI or testing)."""
        return "".join(self.stream_answer(question, retrieved_chunks, chat_history))
