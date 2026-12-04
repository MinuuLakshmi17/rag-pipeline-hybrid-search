"""SQLite persistence via the standard library sqlite3 module.

Documents, chunks and query history live in a single SQLite file under
RAG_DATA_DIR, so the corpus survives a server restart in the same data
directory. One connection per store instance, guarded by a lock, is
enough for this service.
"""

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import config

_stores: dict[str, "Store"] = {}


def get_store() -> "Store":
    path = str(config.db_path())
    if path not in _stores:
        _stores[path] = Store(config.db_path())
    return _stores[path]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(id),
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS query_history (
                    id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    chunk_ids_json TEXT NOT NULL DEFAULT '[]',
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self.conn.commit()

    # -- documents -----------------------------------------------------
    def create_document(self, title: str, content: str, metadata: dict) -> dict:
        doc_id = uuid.uuid4().hex[:12]
        with self._lock:
            self.conn.execute(
                "INSERT INTO documents (id, title, content, metadata_json, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (doc_id, title, content, json.dumps(metadata), _now()),
            )
            self.conn.commit()
        return self.get_document(doc_id)  # type: ignore[return-value]

    def get_document(self, doc_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return None
        doc = dict(row)
        doc["metadata"] = json.loads(doc.pop("metadata_json"))
        doc["chunks"] = self.get_chunks(doc_id)
        return doc

    def list_documents(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM documents ORDER BY created_at DESC"
        ).fetchall()
        docs = []
        for row in rows:
            doc = dict(row)
            doc["metadata"] = json.loads(doc.pop("metadata_json"))
            doc["chunk_count"] = self.conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc["id"],)
            ).fetchone()[0]
            docs.append(doc)
        return docs

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            cur = self.conn.execute(
                "DELETE FROM documents WHERE id = ?", (doc_id,)
            )
            self.conn.commit()
        return cur.rowcount > 0

    # -- chunks --------------------------------------------------------
    def add_chunk(
        self,
        doc_id: str,
        chunk_index: int,
        text: str,
        embedding: list[float],
        metadata: dict,
    ) -> dict:
        chunk_id = f"{doc_id}-{chunk_index}"
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO chunks"
                " (id, doc_id, chunk_index, text, embedding_json, metadata_json)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    chunk_id,
                    doc_id,
                    chunk_index,
                    text,
                    json.dumps(embedding),
                    json.dumps(metadata),
                ),
            )
            self.conn.commit()
        return self.get_chunk(chunk_id)  # type: ignore[return-value]

    def get_chunk(self, chunk_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM chunks WHERE id = ?", (chunk_id,)
        ).fetchone()
        if row is None:
            return None
        return self._chunk_dict(row)

    def get_chunks(self, doc_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index",
            (doc_id,),
        ).fetchall()
        return [self._chunk_dict(r) for r in rows]

    def list_chunks(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM chunks ORDER BY doc_id, chunk_index"
        ).fetchall()
        return [self._chunk_dict(r) for r in rows]

    @staticmethod
    def _chunk_dict(row: sqlite3.Row) -> dict:
        chunk = dict(row)
        chunk["embedding"] = json.loads(chunk.pop("embedding_json"))
        chunk["metadata"] = json.loads(chunk.pop("metadata_json"))
        return chunk

    # -- query history -------------------------------------------------
    def record_query(
        self, question: str, answer: str, chunk_ids: list[str], latency_ms: float
    ) -> dict:
        qid = uuid.uuid4().hex[:12]
        with self._lock:
            self.conn.execute(
                "INSERT INTO query_history"
                " (id, question, answer, chunk_ids_json, latency_ms, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (qid, question, answer, json.dumps(chunk_ids), latency_ms, _now()),
            )
            self.conn.commit()
        return {
            "id": qid,
            "question": question,
            "answer": answer,
            "chunk_ids": chunk_ids,
            "latency_ms": latency_ms,
        }

    def list_query_history(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM query_history ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["chunk_ids"] = json.loads(item.pop("chunk_ids_json"))
            out.append(item)
        return out
