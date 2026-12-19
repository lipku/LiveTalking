###############################################################################
#  SQLite Storage Layer — Avatar Management (avatars)
#
#  Uses Python standard library sqlite3 with zero external dependencies.
#  Admin operations have very low concurrency, so short-lived
#  "connect-execute-commit-close" connections are used to avoid sqlite3 cross-thread limits.
###############################################################################

import os
import sqlite3
from datetime import datetime

from utils.logger import logger

# Global database path set by init_db()
_db_path = None


def _now():
    return datetime.now().isoformat(timespec='seconds')


def init_db(db_path):
    """Initialize database and schema, and store global db_path."""
    global _db_path
    _db_path = db_path
    parent = os.path.dirname(os.path.abspath(db_path))
    os.makedirs(parent, exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS avatars (
                avatar_id   TEXT PRIMARY KEY,
                name        TEXT DEFAULT '',
                description TEXT DEFAULT '',
                model_type  TEXT DEFAULT '',
                status      TEXT DEFAULT '',
                thumbnail   TEXT DEFAULT '',
                created_at  TEXT,
                updated_at  TEXT
            );
            CREATE TABLE IF NOT EXISTS avatar_actions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                avatar_id   TEXT NOT NULL,
                tag         TEXT NOT NULL,
                audiotype   INTEGER NOT NULL,
                description TEXT DEFAULT '',
                voice_text  TEXT DEFAULT '',
                imgpath     TEXT NOT NULL,
                audiopath   TEXT NOT NULL,
                created_at  TEXT,
                updated_at  TEXT,
                UNIQUE(avatar_id, tag),
                UNIQUE(avatar_id, audiotype)
            );
            """
        )
        # Lightweight migration for existing databases without voice_text column
        cols = {r[1] for r in conn.execute("PRAGMA table_info(avatar_actions)").fetchall()}
        if "voice_text" not in cols:
            conn.execute("ALTER TABLE avatar_actions ADD COLUMN voice_text TEXT DEFAULT ''")
        conn.commit()
    finally:
        conn.close()
    logger.info(f"admin db initialized: {db_path}")


def _connect(db_path=None):
    path = db_path or _db_path
    if not path:
        raise RuntimeError("admin db not initialized, call init_db() first")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


# ─── Avatar Management ─────────────────────────────────────────────────────

def list_avatars(db_path=None):
    """Return all avatar records ordered by creation time descending."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT avatar_id, name, description, model_type, status, thumbnail, "
            "created_at, updated_at FROM avatars ORDER BY created_at DESC, avatar_id ASC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def upsert_avatar(avatar_id, name=None, description=None, model_type=None,
                  status=None, db_path=None):
    """Insert or update avatar metadata. Omitted fields retain their existing values."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM avatars WHERE avatar_id=?", (avatar_id,)
        ).fetchone()
        now = _now()
        if row is None:
            conn.execute(
                "INSERT INTO avatars "
                "(avatar_id, name, description, model_type, status, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (avatar_id, name or '', description or '', model_type or '',
                 status or '', now, now),
            )
        else:
            conn.execute(
                "UPDATE avatars SET name=?, description=?, model_type=?, status=?, updated_at=? "
                "WHERE avatar_id=?",
                (
                    name if name is not None else row['name'],
                    description if description is not None else row['description'],
                    model_type if model_type is not None else row['model_type'],
                    status if status is not None else row['status'],
                    now,
                    avatar_id,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def update_avatar_status(avatar_id, status, db_path=None):
    """Update only the generation status of an existing avatar; returns whether a record was matched."""
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "UPDATE avatars SET status=?, updated_at=? WHERE avatar_id=?",
            (status or '', _now(), avatar_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def delete_avatar(avatar_id, db_path=None):
    """Delete avatar metadata and its custom actions; returns whether any avatar record was deleted."""
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM avatar_actions WHERE avatar_id=?", (avatar_id,))
        cur = conn.execute("DELETE FROM avatars WHERE avatar_id=?", (avatar_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


# ─── Avatar Custom Actions ─────────────────────────────────────────────────

FIXED_ACTION_AUDIOTYPES = {
    "NOD": 2,
    "WAVE": 3,
    "WAVING": 3,
    "EXPLAIN": 4,
}


def list_avatar_actions(avatar_id, db_path=None):
    """Return all custom actions for an avatar ordered by audiotype ascending."""
    if not _db_path and not db_path:
        return []
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, avatar_id, tag, audiotype, description, voice_text, imgpath, audiopath, "
            "created_at, updated_at FROM avatar_actions WHERE avatar_id=? ORDER BY audiotype ASC",
            (avatar_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def upsert_avatar_action(avatar_id, tag, description, imgpath, audiopath,
                         voice_text="", audiotype=None, db_path=None):
    """Insert or update a custom action for an avatar and return the stored record."""
    norm_tag = tag.strip().upper()
    if norm_tag == "WAVING":
        norm_tag = "WAVE"
    conn = _connect(db_path)
    try:
        existing = conn.execute(
            "SELECT * FROM avatar_actions WHERE avatar_id=? AND tag=?",
            (avatar_id, norm_tag),
        ).fetchone()
        now = _now()
        if existing is not None:
            resolved_type = existing["audiotype"]
            conn.execute(
                "UPDATE avatar_actions SET description=?, voice_text=?, imgpath=?, audiopath=?, updated_at=? "
                "WHERE id=?",
                (description or "", voice_text or "", imgpath, audiopath, now, existing["id"]),
            )
        else:
            if audiotype is not None:
                resolved_type = int(audiotype)
            elif norm_tag in FIXED_ACTION_AUDIOTYPES:
                resolved_type = FIXED_ACTION_AUDIOTYPES[norm_tag]
            else:
                row = conn.execute(
                    "SELECT MAX(audiotype) AS max_type FROM avatar_actions WHERE avatar_id=?",
                    (avatar_id,),
                ).fetchone()
                max_type = row["max_type"] if row and row["max_type"] is not None else 4
                resolved_type = max(4, int(max_type)) + 1

            conn.execute(
                "INSERT INTO avatar_actions "
                "(avatar_id, tag, audiotype, description, voice_text, imgpath, audiopath, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (avatar_id, norm_tag, resolved_type, description or "", voice_text or "", imgpath, audiopath, now, now),
            )
        conn.commit()
        row = conn.execute(
            "SELECT id, avatar_id, tag, audiotype, description, voice_text, imgpath, audiopath, "
            "created_at, updated_at FROM avatar_actions WHERE avatar_id=? AND tag=?",
            (avatar_id, norm_tag),
        ).fetchone()
        return dict(row)
    finally:
        conn.close()


def delete_avatar_action(avatar_id, tag, db_path=None):
    """Delete a custom action by avatar_id and tag; returns the deleted record or None."""
    norm_tag = tag.strip().upper()
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT id, avatar_id, tag, audiotype, description, voice_text, imgpath, audiopath, "
            "created_at, updated_at FROM avatar_actions WHERE avatar_id=? AND tag=?",
            (avatar_id, norm_tag),
        ).fetchone()
        if row is None:
            return None
        conn.execute("DELETE FROM avatar_actions WHERE id=?", (row["id"],))
        conn.commit()
        return dict(row)
    finally:
        conn.close()
