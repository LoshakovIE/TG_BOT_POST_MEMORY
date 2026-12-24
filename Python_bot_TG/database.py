"""долговременное хранение истории и фактов в SQLite."""

import re
import sqlite3
import unicodedata
import json
import math
from collections.abc import Sequence
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Fact:
    id: int
    text: str
    category: str
    created_at: str
    updated_at: str
    score: float = 0.0
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class ConversationMessage:
    role: str
    content: str


STOP_WORDS = {
    "а", "без", "бы", "был", "была", "были", "было", "быть", "в", "вам", "вас",
    "весь", "во", "вот", "все", "всей", "всех", "вы", "где", "да", "для", "до",
    "его", "ее", "её", "если", "есть", "ещё", "же", "за", "здесь", "и", "из",
    "или", "им", "их", "к", "как", "ко", "когда", "кто", "ли", "мне", "мой",
    "моя", "моё", "мы", "на", "над", "нам", "не", "него", "нее", "неё", "нет",
    "ни", "них", "но", "ну", "о", "об", "он", "она", "они", "оно", "от", "по",
    "под", "при", "про", "с", "со", "так", "такой", "там", "те", "тем", "то",
    "тогда", "того", "тоже", "той", "только", "том", "тот", "три", "ты", "у", "уже",
    "хотя", "чего", "чем", "что", "чтобы", "эта", "эти", "это", "этой", "этом", "этот",
    "я", "запомни", "сохрани", "запиши",
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "do", "does", "did", "for", "from", "had", "has", "have",
    "he", "her", "hers", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "me", "my", "of", "on", "or", "our", "ours", "she", "so",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your", "yours",
}
RUSSIAN_ENDINGS = (
    "иями", "ями", "ами", "ого", "ему", "ому", "ыми", "ими", "иях", "ией",
    "иям", "ием", "ия", "ах", "ях", "ов", "ев", "ей", "ой", "ый", "ая", "яя",
    "ое", "ее", "ые", "ие", "ую", "юю", "ом", "ем", "ам", "ям", "а", "я", "ы", "и", "у", "ю", "е",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _tokens(text: str) -> set[str]:
    result: set[str] = set()
    for original in re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()):
        if len(original) < 2 or original in STOP_WORDS:
            continue
        normalized = original
        if re.search(r"[а-яё]", normalized):
            for ending in RUSSIAN_ENDINGS:
                if len(normalized) - len(ending) >= 3 and normalized.endswith(ending):
                    normalized = normalized[: -len(ending)]
                    break
        result.add(normalized)
    return result


def _encode_embedding(embedding: list[float] | None) -> str | None:
    if not embedding:
        return None
    return json.dumps(embedding, separators=(",", ":"))


def _cosine_similarity(
    first: Sequence[float] | None,
    second: Sequence[float] | None,
) -> float | None:
    if first is None or second is None or len(first) != len(second) or not first:
        return None
    dot_product = sum(left * right for left, right in zip(first, second))
    first_norm = math.sqrt(sum(value * value for value in first))
    second_norm = math.sqrt(sum(value * value for value in second))
    if first_norm == 0.0 or second_norm == 0.0:
        return None
    return dot_product / (first_norm * second_norm)


class MemoryStore:
    """Каждая операция использует короткую самостоятельную транзакцию SQLite."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    text TEXT NOT NULL CHECK(length(trim(text)) > 0),
                    category TEXT NOT NULL DEFAULT 'fact',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    embedding TEXT
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(facts)").fetchall()
            }
            if "embedding" not in columns:
                connection.execute("ALTER TABLE facts ADD COLUMN embedding TEXT")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_user_updated "
                "ON facts (user_id, updated_at DESC, id DESC)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_user_id ON messages (user_id, id DESC)"
            )

    @staticmethod
    def _fact(row: sqlite3.Row, score: float = 0.0) -> Fact:
        return Fact(
            id=row["id"],
            text=row["text"],
            category=row["category"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            score=score,
            embedding=tuple(json.loads(row["embedding"])) if row["embedding"] else None,
        )

    def save_fact(
        self,
        user_id: int,
        text: str,
        category: str = "fact",
        embedding: list[float] | None = None,
    ) -> int:
        fact_text = text.strip()
        if not fact_text:
            raise ValueError("Нельзя сохранить пустой факт.")
        now = _timestamp()
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO facts (user_id, text, category, created_at, updated_at, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, fact_text, category, now, now, _encode_embedding(embedding)),
            )
            return int(cursor.lastrowid)

    def list_facts(self, user_id: int) -> list[Fact]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM facts WHERE user_id = ? ORDER BY id ASC", (user_id,)
            ).fetchall()
        return [self._fact(row) for row in rows]

    def delete_fact(self, user_id: int, fact_id: int) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM facts WHERE user_id = ? AND id = ?", (user_id, fact_id)
            )
            return cursor.rowcount == 1

    def update_fact(
        self,
        user_id: int,
        fact_id: int,
        text: str,
        category: str = "fact",
        embedding: list[float] | None = None,
    ) -> bool:
        fact_text = text.strip()
        if not fact_text:
            raise ValueError("Нельзя сохранить пустой факт.")
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE facts SET text = ?, category = ?, updated_at = ?, embedding = ? "
                "WHERE user_id = ? AND id = ?",
                (fact_text, category, _timestamp(), _encode_embedding(embedding), user_id, fact_id),
            )
            return cursor.rowcount == 1

    def set_fact_embedding(self, user_id: int, fact_id: int, embedding: list[float]) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE facts SET embedding = ? WHERE user_id = ? AND id = ?",
                (_encode_embedding(embedding), user_id, fact_id),
            )
            return cursor.rowcount == 1

    def facts_missing_embeddings(self, user_id: int, limit: int = 64) -> list[Fact]:
        if limit <= 0:
            return []
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM facts WHERE user_id = ? AND embedding IS NULL "
                "ORDER BY id ASC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [self._fact(row) for row in rows]

    def search_facts(
        self,
        user_id: int,
        query: str,
        limit: int = 5,
        query_embedding: list[float] | None = None,
    ) -> list[Fact]:
        query_tokens = _tokens(query)
        if not query_tokens or limit <= 0:
            return []
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM facts WHERE user_id = ? "
                "ORDER BY updated_at DESC, id DESC",
                (user_id,),
            ).fetchall()

        ranked: list[Fact] = []
        normalized_query = query.casefold()
        has_query_embedding = query_embedding is not None
        for row in rows:
            fact = self._fact(row)
            shared = query_tokens & _tokens(f"{fact.category} {fact.text}")
            if not shared and not has_query_embedding:
                continue
            lexical_score = len(shared) / len(query_tokens) if query_tokens else 0.0
            semantic_score = _cosine_similarity(query_embedding, fact.embedding)
            if has_query_embedding and semantic_score is None and not shared:
                continue
            score = (
                semantic_score * 0.75 + lexical_score * 0.25
                if semantic_score is not None
                else lexical_score
            )
            if fact.text.casefold() in normalized_query or normalized_query in fact.text.casefold():
                score += 0.5
            ranked.append(self._fact(row, score))
        ranked.sort(key=lambda fact: (fact.score, fact.updated_at, fact.id), reverse=True)
        return ranked[:limit]

    def add_message(self, user_id: int, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("Роль должна быть user или assistant.")
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO messages (user_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (user_id, role, content, _timestamp()),
            )

    def clear_history(self, user_id: int) -> int:
        """Удаляет переписку пользователя и сохраняет независимую долговременную память."""
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))
            return cursor.rowcount

    def delete_all_facts(self, user_id: int) -> int:
        """Удаляет все факты только указанного пользователя."""
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM facts WHERE user_id = ?", (user_id,))
            return cursor.rowcount

    def recent_messages(
        self,
        user_id: int,
        limit: int,
        *,
        exclude_latest_user_message: bool = False,
    ) -> list[ConversationMessage]:
        if limit <= 0:
            return []
        count = limit + int(exclude_latest_user_message)
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT role, content FROM messages WHERE user_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (user_id, count),
            ).fetchall()
        ordered = list(reversed(rows))
        if exclude_latest_user_message and ordered and ordered[-1]["role"] == "user":
            ordered.pop()
        return [
            ConversationMessage(role=row["role"], content=row["content"])
            for row in ordered[-limit:]
        ]
