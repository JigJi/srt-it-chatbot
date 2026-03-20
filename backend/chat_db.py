"""
SQLite database for chat history — conversations & messages.
"""

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone

DB_PATH = os.path.join(os.path.dirname(__file__), "chat_history.db")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(username, updated_at);

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            sources TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id);

        CREATE TABLE IF NOT EXISTS feedbacks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            category TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_fb_user ON feedbacks(username);
    """)
    # Migration: add feedback column if missing
    cols = [r[1] for r in conn.execute("PRAGMA table_info(messages)").fetchall()]
    if "feedback" not in cols:
        conn.execute("ALTER TABLE messages ADD COLUMN feedback TEXT")
        conn.commit()
    conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generate_title(text: str) -> str:
    """Auto-generate a short title from the first user message."""
    title = text.strip().replace("\n", " ")
    if len(title) > 60:
        title = title[:57] + "..."
    return title


def create_conversation(username: str, first_message: str = "") -> dict:
    """Create a new conversation, return {id, title, created_at, updated_at}."""
    conv_id = uuid.uuid4().hex[:12]
    now = _now()
    title = _generate_title(first_message) if first_message else "สนทนาใหม่"
    conn = _get_conn()
    conn.execute(
        "INSERT INTO conversations (id, username, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (conv_id, username, title, now, now),
    )
    conn.commit()
    conn.close()
    return {"id": conv_id, "title": title, "created_at": now, "updated_at": now}


def list_conversations(username: str) -> list[dict]:
    """List all conversations for a user, newest first."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT id, title, created_at, updated_at FROM conversations WHERE username = ? ORDER BY updated_at DESC",
        (username,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_conversation(conv_id: str, username: str) -> dict | None:
    """Get a conversation with all its messages."""
    conn = _get_conn()
    conv = conn.execute(
        "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ? AND username = ?",
        (conv_id, username),
    ).fetchone()
    if not conv:
        conn.close()
        return None
    messages = conn.execute(
        "SELECT id, role, content, sources, feedback, created_at FROM messages WHERE conversation_id = ? ORDER BY id",
        (conv_id,),
    ).fetchall()
    conn.close()
    result = dict(conv)
    result["messages"] = []
    for m in messages:
        msg = dict(m)
        if msg["sources"]:
            msg["sources"] = json.loads(msg["sources"])
        else:
            msg["sources"] = None
        result["messages"].append(msg)
    return result


def delete_conversation(conv_id: str, username: str) -> bool:
    """Delete a conversation and its messages. Returns True if deleted."""
    conn = _get_conn()
    cursor = conn.execute(
        "DELETE FROM conversations WHERE id = ? AND username = ?",
        (conv_id, username),
    )
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted


def update_conversation_title(conv_id: str, username: str, title: str) -> bool:
    """Update conversation title. Returns True if updated."""
    conn = _get_conn()
    cursor = conn.execute(
        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND username = ?",
        (title, _now(), conv_id, username),
    )
    conn.commit()
    updated = cursor.rowcount > 0
    conn.close()
    return updated


def add_message(conv_id: str, role: str, content: str, sources: list | None = None) -> int:
    """Add a message to a conversation and update its updated_at. Returns message id."""
    now = _now()
    sources_json = json.dumps(sources, ensure_ascii=False) if sources else None
    conn = _get_conn()
    cursor = conn.execute(
        "INSERT INTO messages (conversation_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
        (conv_id, role, content, sources_json, now),
    )
    msg_id = cursor.lastrowid
    conn.execute(
        "UPDATE conversations SET updated_at = ? WHERE id = ?",
        (now, conv_id),
    )
    conn.commit()
    conn.close()
    return msg_id


def update_feedback(message_id: int, feedback: str) -> bool:
    """Update feedback ('up' or 'down') on a message. Returns True if updated."""
    conn = _get_conn()
    cursor = conn.execute(
        "UPDATE messages SET feedback = ? WHERE id = ?",
        (feedback, message_id),
    )
    conn.commit()
    updated = cursor.rowcount > 0
    conn.close()
    return updated


def get_message_owner(message_id: int) -> str | None:
    """Get the username that owns the conversation containing this message."""
    conn = _get_conn()
    row = conn.execute(
        "SELECT c.username FROM messages m JOIN conversations c ON m.conversation_id = c.id WHERE m.id = ?",
        (message_id,),
    ).fetchone()
    conn.close()
    return row["username"] if row else None


def add_feedback(username: str, category: str, message: str) -> int:
    """Add a feedback entry. Returns feedback id."""
    now = _now()
    conn = _get_conn()
    cursor = conn.execute(
        "INSERT INTO feedbacks (username, category, message, created_at) VALUES (?, ?, ?, ?)",
        (username, category, message, now),
    )
    fb_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return fb_id


def list_feedbacks(limit: int = 50) -> list[dict]:
    """List recent feedbacks, newest first."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT id, username, category, message, created_at FROM feedbacks ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_stats() -> dict:
    """Get dashboard stats: totals, per-day counts, feedback breakdown, negative answers."""
    conn = _get_conn()

    total_questions = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE role = 'user'"
    ).fetchone()[0]

    total_users = conn.execute(
        "SELECT COUNT(DISTINCT username) FROM conversations"
    ).fetchone()[0]

    feedback_up = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE feedback = 'up'"
    ).fetchone()[0]

    feedback_down = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE feedback = 'down'"
    ).fetchone()[0]

    total_feedbacks = conn.execute(
        "SELECT COUNT(*) FROM feedbacks"
    ).fetchone()[0]

    # Questions per day (last 30 days)
    questions_per_day = [
        dict(r) for r in conn.execute(
            """SELECT DATE(created_at) as date, COUNT(*) as count
               FROM messages WHERE role = 'user'
               GROUP BY DATE(created_at) ORDER BY date DESC LIMIT 30"""
        ).fetchall()
    ]

    # Negative feedback answers (most recent 50)
    negative_answers = [
        dict(r) for r in conn.execute(
            """SELECT m.id, m.content, m.created_at, c.username,
                      (SELECT m2.content FROM messages m2
                       WHERE m2.conversation_id = m.conversation_id AND m2.id < m.id
                       ORDER BY m2.id DESC LIMIT 1) as question
               FROM messages m JOIN conversations c ON m.conversation_id = c.id
               WHERE m.feedback = 'down' ORDER BY m.created_at DESC LIMIT 50"""
        ).fetchall()
    ]

    conn.close()
    return {
        "total_questions": total_questions,
        "total_users": total_users,
        "feedback_up": feedback_up,
        "feedback_down": feedback_down,
        "total_feedbacks": total_feedbacks,
        "questions_per_day": questions_per_day,
        "negative_answers": negative_answers,
    }


# Initialize DB on module import
init_db()
