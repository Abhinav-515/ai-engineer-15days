"""SQLite persistence for multi-turn RAG conversations."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class StoredConversation:
    """Conversation metadata and its retained history."""

    conversation_id: str
    created_at: str
    updated_at: str
    turns: list[tuple[str, str]]


class ConversationStore:
    """Persist conversations and their completed question/answer turns."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)

        if self.db_path == ":memory:":
            raise ValueError(
                "ConversationStore requires a file-backed database; ':memory:' is not supported."
            )

        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Manage a database transaction and always close its connection."""
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations (conversation_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_conversation_turns_history
                    ON conversation_turns (conversation_id, id);
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def create_conversation(self) -> str:
        """Create a conversation and return its unique identifier."""
        conversation_id = str(uuid.uuid4())
        now = self._now()

        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, created_at, updated_at)
                VALUES (?, ?, ?)
                """,
                (conversation_id, now, now),
            )

        return conversation_id

    def conversation_exists(self, conversation_id: str) -> bool:
        """Return whether a conversation exists."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()

        return row is not None

    def save_turn(self, conversation_id: str, question: str, answer: str) -> None:
        """Atomically persist one completed turn and update its timestamp."""
        question = question.strip()
        answer = answer.strip()

        if not question:
            raise ValueError("question must not be empty")
        if not answer:
            raise ValueError("answer must not be empty")

        now = self._now()

        with self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE conversation_id = ?
                """,
                (now, conversation_id),
            )

            if cursor.rowcount != 1:
                raise KeyError(f"conversation not found: {conversation_id}")

            conn.execute(
                """
                INSERT INTO conversation_turns
                    (conversation_id, question, answer, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (conversation_id, question, answer, now),
            )

    def load_turns(
        self,
        conversation_id: str,
        *,
        max_turns: int | None = None,
    ) -> list[tuple[str, str]]:
        """Load completed turns oldest-first, optionally retaining the latest N."""
        if max_turns is not None and max_turns <= 0:
            raise ValueError("max_turns must be positive")

        with self._connection() as conn:
            exists = conn.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()

            if exists is None:
                raise KeyError(f"conversation not found: {conversation_id}")

            query = """
                SELECT question, answer
                FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY id DESC
            """
            params: tuple[object, ...] = (conversation_id,)

            if max_turns is not None:
                query += " LIMIT ?"
                params += (max_turns,)

            rows = conn.execute(query, params).fetchall()

        return [(row["question"], row["answer"]) for row in reversed(rows)]

    def get_conversation(self, conversation_id: str) -> StoredConversation:
        """Return conversation metadata and its complete turn history."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT conversation_id, created_at, updated_at
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()

        if row is None:
            raise KeyError(f"conversation not found: {conversation_id}")

        return StoredConversation(
            conversation_id=row["conversation_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            turns=self.load_turns(conversation_id),
        )

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and its turns; return whether it existed."""
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            )

        return cursor.rowcount == 1
