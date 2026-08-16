"""
Workflow state: SQLite, one row per turn (a user query and everything the
orchestrator does to answer it). Low-latency, structured, short-lived --
distinct from the long-term semantic memory in vector_store.py.

The `turns` table is what makes "the current node for any in-flight turn
must be queryable" true: app.main exposes it as GET /turns/{turn_id}, and
the orchestrator updates it as it moves through the node graph.
"""

import json
import sqlite3
import threading
import time
import uuid

from app.config import STATE_DB_PATH

_lock = threading.Lock()


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(STATE_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _lock, get_db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            created_at REAL NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at REAL NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS conversation_documents (
            conversation_id TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_name TEXT NOT NULL,
            added_at REAL NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS turns (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            query TEXT NOT NULL,
            node TEXT NOT NULL,
            status TEXT NOT NULL,
            tool_calls_json TEXT NOT NULL DEFAULT '[]',
            pending_approval_json TEXT,
            final_answer TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_conv "
                     "ON messages(conversation_id, created_at)")


# --- conversations / messages / documents -------------------------------


def ensure_conversation(conversation_id: str) -> None:
    with _lock, get_db() as conn:
        conn.execute("INSERT OR IGNORE INTO conversations (id, created_at) VALUES (?, ?)",
                     (conversation_id, time.time()))


def save_message(conversation_id: str, role: str, content: str) -> int:
    with _lock, get_db() as conn:
        cur = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, time.time()))
        return cur.lastrowid


def get_recent_messages(conversation_id: str, turns: int) -> list[sqlite3.Row]:
    """Last `turns` user+assistant pairs, oldest first."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, role, content FROM messages WHERE conversation_id = ? "
            "ORDER BY created_at DESC LIMIT ?", (conversation_id, turns * 2)).fetchall()
    return list(reversed(rows))


def get_all_conversations() -> list[dict]:
    with get_db() as conn:
        rows = conn.execute("""
            SELECT c.id AS id,
                   COALESCE(MAX(m.created_at), c.created_at) AS last_activity,
                   (SELECT content FROM messages m2
                    WHERE m2.conversation_id = c.id AND m2.role = 'user'
                    ORDER BY m2.created_at ASC LIMIT 1) AS title
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            GROUP BY c.id
            ORDER BY last_activity DESC
        """).fetchall()
    return [{"id": r["id"], "title": r["title"], "last_activity": r["last_activity"]} for r in rows]


def get_conversation_messages(conversation_id: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? "
            "ORDER BY created_at ASC", (conversation_id,)).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def delete_conversation(conversation_id: str) -> bool:
    """Remove a conversation and everything scoped to it (messages, linked
    document records, workflow-state turns). Returns False if the
    conversation didn't exist."""
    with _lock, get_db() as conn:
        cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM conversation_documents WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM turns WHERE conversation_id = ?", (conversation_id,))
        return cur.rowcount > 0


def link_document_to_conversation(conversation_id: str, file_path: str, file_name: str) -> None:
    with _lock, get_db() as conn:
        conn.execute(
            "INSERT INTO conversation_documents (conversation_id, file_path, file_name, added_at) "
            "VALUES (?, ?, ?, ?)", (conversation_id, str(file_path), file_name, time.time()))


def get_conversation_documents(conversation_id: str) -> list[tuple]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT DISTINCT file_path, file_name FROM conversation_documents "
            "WHERE conversation_id = ?", (conversation_id,)).fetchall()
    return [(r["file_path"], r["file_name"]) for r in rows]


# --- turns: per-turn workflow state (orchestration progress) ------------


def create_turn(conversation_id: str, query: str) -> str:
    turn_id = uuid.uuid4().hex
    now = time.time()
    with _lock, get_db() as conn:
        conn.execute(
            "INSERT INTO turns (id, conversation_id, query, node, status, tool_calls_json, "
            "created_at, updated_at) VALUES (?, ?, ?, 'receive', 'running', '[]', ?, ?)",
            (turn_id, conversation_id, query, now, now))
    return turn_id


def set_turn_node(turn_id: str, node: str) -> None:
    with _lock, get_db() as conn:
        conn.execute("UPDATE turns SET node = ?, updated_at = ? WHERE id = ?",
                     (node, time.time(), turn_id))


def record_tool_call(turn_id: str, tool_name: str, args: dict, ok: bool, summary: str) -> None:
    with _lock, get_db() as conn:
        row = conn.execute("SELECT tool_calls_json FROM turns WHERE id = ?", (turn_id,)).fetchone()
        calls = json.loads(row["tool_calls_json"]) if row else []
        calls.append({"tool": tool_name, "args": args, "ok": ok, "summary": summary, "ts": time.time()})
        conn.execute("UPDATE turns SET tool_calls_json = ?, updated_at = ? WHERE id = ?",
                     (json.dumps(calls), time.time(), turn_id))


def set_pending_approval(turn_id: str, tool_name: str, args: dict) -> None:
    payload = json.dumps({"tool": tool_name, "args": args, "requested_at": time.time()})
    with _lock, get_db() as conn:
        conn.execute(
            "UPDATE turns SET status = 'awaiting_approval', pending_approval_json = ?, "
            "node = 'approval_gate', updated_at = ? WHERE id = ?",
            (payload, time.time(), turn_id))


def resolve_approval(turn_id: str, approved: bool) -> None:
    with _lock, get_db() as conn:
        conn.execute(
            "UPDATE turns SET status = ?, pending_approval_json = NULL, updated_at = ? WHERE id = ?",
            ("running" if approved else "denied", time.time(), turn_id))


def finish_turn(turn_id: str, status: str, final_answer: str) -> None:
    with _lock, get_db() as conn:
        conn.execute(
            "UPDATE turns SET status = ?, node = 'log', final_answer = ?, updated_at = ? WHERE id = ?",
            (status, final_answer, time.time(), turn_id))


def get_turn(turn_id: str) -> dict | None:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM turns WHERE id = ?", (turn_id,)).fetchone()
    if not row:
        return None
    return {
        "id": row["id"], "conversation_id": row["conversation_id"], "query": row["query"],
        "node": row["node"], "status": row["status"],
        "tool_calls": json.loads(row["tool_calls_json"]),
        "pending_approval": json.loads(row["pending_approval_json"]) if row["pending_approval_json"] else None,
        "final_answer": row["final_answer"],
    }
