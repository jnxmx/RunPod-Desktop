"""Chat-history-only SQLite sync between RunPod-Desktop and pods.

Only syncs agent_threads, agent_messages, agent_tool_calls, and agent_asks
(excluding rows with status == 'streaming'). Never reads or writes CRDT
workflow tables (workflows, workflow_drafts, workflow_docs) so open workflows
on the canvas are never corrupted or overwritten across pods.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional

import aiohttp

logger = logging.getLogger("RunPod-Desktop.chat_history_sync")

DEFAULT_CHAT_DB_PATH = Path(__file__).resolve().parent / "data" / "chat_history.db"
CHAT_SYNC_TABLES = ("agent_threads", "agent_messages", "agent_tool_calls", "agent_asks")
AGENT_KEY_HEADER = "X-RP-Agent-Key"
DEFAULT_SYNC_UA = "RunPod-Desktop/0.2"


def ensure_chat_tables(conn: sqlite3.Connection) -> None:
    """Create the four chat-history tables if they do not exist."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS "agent_threads" (
         "id" text NOT NULL PRIMARY KEY,
         "workspace_id" text NOT NULL,
         "created_by_user_id" text NOT NULL,
         "workflow_id" text,
         "title" text,
         "status" text NOT NULL DEFAULT 'active',
         "last_message_at" datetime,
         "memory" json,
         "create_time" datetime NOT NULL,
         "update_time" datetime NOT NULL
        );
        CREATE TABLE IF NOT EXISTS "agent_messages" (
         "id" text NOT NULL PRIMARY KEY,
         "thread_id" text NOT NULL,
         "seq" integer NOT NULL DEFAULT 0,
         "role" text NOT NULL,
         "content" json,
         "status" text NOT NULL DEFAULT 'complete',
         "turn_id" text,
         "workflow_id" text,
         "selection_context" json,
         "draft_version_before" integer,
         "draft_version_after" integer,
         "token_usage" json,
         "completed_at" datetime,
         "create_time" datetime NOT NULL,
         FOREIGN KEY ("thread_id") REFERENCES "agent_threads" ("id") ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS "agent_tool_calls" (
         "id" text NOT NULL PRIMARY KEY,
         "message_id" text NOT NULL,
         "thread_id" text NOT NULL,
         "tool_name" text NOT NULL,
         "arguments" json,
         "result" json,
         "status" text NOT NULL DEFAULT 'pending',
         "draft_version_before" integer,
         "draft_version_after" integer,
         "prompt_id" text,
         "error_code" text,
         "tool_call_id" text,
         "result_ref" text,
         "result_bytes" integer,
         "workflow_id" text,
         "parent_call_id" text,
         "op_index" integer,
         "op_name" text,
         "op_id" text,
         "doc_seq" integer,
         "started_at" datetime,
         "finished_at" datetime,
         "duration_ms" integer,
         "create_time" datetime NOT NULL,
         FOREIGN KEY ("message_id") REFERENCES "agent_messages" ("id") ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS "agent_asks" (
         "id" text NOT NULL PRIMARY KEY,
         "thread_id" text NOT NULL,
         "message_id" text NOT NULL,
         "turn_id" text NOT NULL,
         "workspace_id" text NOT NULL,
         "status" text NOT NULL DEFAULT 'pending',
         "kind" text NOT NULL DEFAULT 'ask_user',
         "context" json,
         "prompt" text NOT NULL,
         "options" json NOT NULL,
         "min_selections" integer NOT NULL DEFAULT 1,
         "max_selections" integer NOT NULL DEFAULT 1,
         "allow_other" bool NOT NULL DEFAULT 0,
         "timeout_seconds" integer,
         "selected" json,
         "other_text" text,
         "resolved_at" datetime,
         "create_time" datetime NOT NULL,
         FOREIGN KEY ("thread_id") REFERENCES "agent_threads" ("id") ON DELETE CASCADE
        );
        """
    )


def _row_to_json_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite row into a JSON-serializable dict (converting BLOB bytes safely)."""
    out: dict[str, Any] = {}
    for key in row.keys():
        val = row[key]
        if isinstance(val, (bytes, bytearray, memoryview)):
            raw = bytes(val)
            try:
                out[key] = raw.decode("utf-8")
            except UnicodeDecodeError:
                out[key] = {"__rp_b64__": base64.b64encode(raw).decode("ascii")}
        else:
            out[key] = val
    return out


def _restore_row_value(val: Any) -> Any:
    """Restore base64-wrapped binary BLOB values before SQLite insertion."""
    if isinstance(val, dict) and set(val.keys()) == {"__rp_b64__"} and isinstance(val["__rp_b64__"], str):
        return base64.b64decode(val["__rp_b64__"].encode("ascii"))
    return val


def read_local_chat_snapshot(db_path: Path = DEFAULT_CHAT_DB_PATH) -> dict[str, list[dict[str, Any]]]:
    """Read finalized chat-history rows from local desktop SQLite store."""
    result: dict[str, list[dict[str, Any]]] = {t: [] for t in CHAT_SYNC_TABLES}
    if not db_path.is_file():
        return result
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        existing = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "agent_threads" in existing:
            result["agent_threads"] = [
                _row_to_json_dict(r) for r in conn.execute("SELECT * FROM agent_threads").fetchall()
            ]
        if "agent_messages" in existing:
            result["agent_messages"] = [
                _row_to_json_dict(r)
                for r in conn.execute("SELECT * FROM agent_messages WHERE status != 'streaming'").fetchall()
            ]
        if "agent_tool_calls" in existing:
            result["agent_tool_calls"] = [
                _row_to_json_dict(r)
                for r in conn.execute(
                    "SELECT tc.* FROM agent_tool_calls tc "
                    "JOIN agent_messages m ON tc.message_id = m.id "
                    "WHERE m.status != 'streaming'"
                ).fetchall()
            ]
        if "agent_asks" in existing:
            result["agent_asks"] = [
                _row_to_json_dict(r)
                for r in conn.execute(
                    "SELECT a.* FROM agent_asks a "
                    "JOIN agent_messages m ON a.message_id = m.id "
                    "WHERE m.status != 'streaming'"
                ).fetchall()
            ]
    finally:
        conn.close()
    return result


def merge_chat_snapshot(
    payload: dict[str, Any],
    db_path: Path = DEFAULT_CHAT_DB_PATH,
) -> dict[str, int]:
    """Merge incoming chat-history rows into local SQLite without duplicating IDs."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    inserted = {t: 0 for t in CHAT_SYNC_TABLES}
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        ensure_chat_tables(conn)
        with conn:
            for table in CHAT_SYNC_TABLES:
                rows = payload.get(table) or []
                if not isinstance(rows, list) or not rows:
                    continue
                cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
                if not cols:
                    continue
                col_list = ", ".join(f'"{c}"' for c in cols)
                placeholders = ", ".join("?" for _ in cols)
                if table == "agent_threads":
                    sql = (
                        f'INSERT INTO "agent_threads" ({col_list}) VALUES ({placeholders}) '
                        f'ON CONFLICT("id") DO UPDATE SET '
                        f'"title" = COALESCE(excluded."title", "agent_threads"."title"), '
                        f'"last_message_at" = COALESCE(excluded."last_message_at", "agent_threads"."last_message_at"), '
                        f'"update_time" = CASE WHEN excluded."update_time" > "agent_threads"."update_time" '
                        f'THEN excluded."update_time" ELSE "agent_threads"."update_time" END'
                    )
                else:
                    sql = f'INSERT OR IGNORE INTO "{table}" ({col_list}) VALUES ({placeholders})'
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    if table == "agent_messages" and row.get("status") == "streaming":
                        continue
                    vals = [_restore_row_value(row.get(c)) for c in cols]
                    cur = conn.execute(sql, vals)
                    if cur.rowcount > 0:
                        inserted[table] += 1
    finally:
        conn.close()
    return inserted


class ChatHistorySync:
    """Bidirectional debounced chat-history synchronizer for the active pod."""

    def __init__(self, db_path: Path = DEFAULT_CHAT_DB_PATH) -> None:
        self.db_path = db_path
        self._lock = asyncio.Lock()
        self._http_origin = ""
        self._agent_key = ""
        self._token = ""
        self._pending_task: Optional[asyncio.Task[None]] = None

    def bind(self, http_origin: str, agent_key: str, token: str = "") -> None:
        self._http_origin = http_origin.rstrip("/")
        self._agent_key = agent_key
        self._token = token

    def unbind(self) -> None:
        self._http_origin = ""
        self._agent_key = ""
        self._token = ""
        if self._pending_task is not None and not self._pending_task.done():
            self._pending_task.cancel()
        self._pending_task = None

    def schedule_sync(self, delay_s: float = 0.8) -> None:
        """Schedule a debounced background sync with the bound pod."""
        if not self._http_origin or not self._agent_key:
            return
        if self._pending_task is not None and not self._pending_task.done():
            self._pending_task.cancel()

        async def _delayed() -> None:
            try:
                await asyncio.sleep(delay_s)
                await self.sync_now()
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.debug("Background chat sync failed: %s", exc)

        self._pending_task = asyncio.create_task(_delayed())

    async def sync_now(self) -> dict[str, Any]:
        """Pull pod chat history into local DB, then push local history to the pod."""
        async with self._lock:
            origin = self._http_origin
            agent_key = self._agent_key
            token = self._token
            if not origin or not agent_key:
                return {"ok": False, "reason": "unbound"}

            headers = {
                AGENT_KEY_HEADER: agent_key,
                "User-Agent": DEFAULT_SYNC_UA,
                "Origin": origin,
            }
            if token:
                headers["Authorization"] = f"Bearer {token}"

            timeout = aiohttp.ClientTimeout(total=20, connect=8)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(f"{origin}/__rp_agent_chat_sync", headers=headers) as resp:
                    if resp.status != 200:
                        return {"ok": False, "reason": f"pull_http_{resp.status}"}
                    pod_snap = await resp.json()

                pulled = await asyncio.to_thread(merge_chat_snapshot, pod_snap, self.db_path)
                local_snap = await asyncio.to_thread(read_local_chat_snapshot, self.db_path)

                async with session.post(
                    f"{origin}/__rp_agent_chat_sync",
                    json=local_snap,
                    headers=headers,
                ) as post_resp:
                    if post_resp.status != 200:
                        return {"ok": False, "pulled": pulled, "reason": f"push_http_{post_resp.status}"}
                    push_res = await post_resp.json()

            return {
                "ok": True,
                "pulled": pulled,
                "pushed": push_res.get("inserted", {}),
            }

    async def shutdown(self) -> None:
        if self._pending_task is not None and not self._pending_task.done():
            self._pending_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._pending_task
        self._pending_task = None
