"""Persistence for analysis history: Supabase (PostgreSQL) with connection pooling + SQLite fallback."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from dotenv import load_dotenv

from .config import DB_PATH

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
USE_POSTGRES = DATABASE_URL.startswith("postgres://") or DATABASE_URL.startswith("postgresql://")

_pg_pool = None

if USE_POSTGRES:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from psycopg2.pool import ThreadedConnectionPool


def _get_pool():
    global _pg_pool
    if _pg_pool is None:
        url = DATABASE_URL
        if "sslmode=" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}sslmode=require"
        # minconn=1 keeps 1 connection warm; maxconn=5 handles parallel requests
        _pg_pool = ThreadedConnectionPool(1, 5, dsn=url)
    return _pg_pool


@contextmanager
def _conn():
    if USE_POSTGRES:
        pool = _get_pool()
        con = pool.getconn()
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            pool.putconn(con)
    else:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(DB_PATH)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()


def init_db() -> None:
    with _conn() as con:
        cur = con.cursor()
        if USE_POSTGRES:
            cur.execute(
                """CREATE TABLE IF NOT EXISTS analyses (
                    id SERIAL PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    filename TEXT,
                    verdict TEXT NOT NULL,
                    confidence DOUBLE PRECISION NOT NULL,
                    result_json TEXT NOT NULL
                )"""
            )
        else:
            cur.execute(
                """CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    filename TEXT,
                    verdict TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    result_json TEXT NOT NULL
                )"""
            )
        cur.close()


def save_analysis(kind: str, filename: str | None, verdict: str, confidence: float, result: dict) -> int:
    created_at = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(result)
    with _conn() as con:
        cur = con.cursor()
        if USE_POSTGRES:
            cur.execute(
                "INSERT INTO analyses (created_at, kind, filename, verdict, confidence, result_json) VALUES (%s,%s,%s,%s,%s,%s) RETURNING id",
                (created_at, kind, filename, verdict, float(confidence), payload),
            )
            new_id = int(cur.fetchone()[0])
        else:
            cur.execute(
                "INSERT INTO analyses (created_at, kind, filename, verdict, confidence, result_json) VALUES (?,?,?,?,?,?)",
                (created_at, kind, filename, verdict, float(confidence), payload),
            )
            new_id = int(cur.lastrowid)
        cur.close()
        return new_id


def list_analyses(limit: int = 50, offset: int = 0) -> list[dict]:
    with _conn() as con:
        if USE_POSTGRES:
            cur = con.cursor(cursor_factory=RealDictCursor)
            cur.execute(
                "SELECT id, created_at, kind, filename, verdict, confidence FROM analyses ORDER BY id DESC LIMIT %s OFFSET %s",
                (limit, offset),
            )
            rows = cur.fetchall()
            cur.close()
            return [dict(r) for r in rows]
        else:
            rows = con.execute(
                "SELECT id, created_at, kind, filename, verdict, confidence FROM analyses ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [dict(r) for r in rows]


def get_analysis(analysis_id: int) -> dict | None:
    with _conn() as con:
        if USE_POSTGRES:
            cur = con.cursor(cursor_factory=RealDictCursor)
            cur.execute("SELECT * FROM analyses WHERE id = %s", (analysis_id,))
            row = cur.fetchone()
            cur.close()
        else:
            row = con.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    if row is None:
        return None
    result = json.loads(row["result_json"])
    result["id"] = row["id"]
    result["created_at"] = row["created_at"]
    return result


def delete_analysis(analysis_id: int) -> bool:
    with _conn() as con:
        cur = con.cursor()
        if USE_POSTGRES:
            cur.execute("DELETE FROM analyses WHERE id = %s", (analysis_id,))
        else:
            cur.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        deleted = cur.rowcount > 0
        cur.close()
        return deleted