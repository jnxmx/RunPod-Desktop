"""Consistent SQLite snapshot and UUID-based merge helpers for agent.db sync."""

from __future__ import annotations

import gzip
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Optional

_INSERT_IGNORE_TABLES: tuple[str, ...] = (
    "workflows",
    "agent_messages",
    "agent_tool_calls",
    "agent_asks",
    "agent_skills",
    "agent_run_mode_preferences",
    "agent_turn_budget_preferences",
)


def resolve_local_agent_db_path(config_path: Optional[Path] = None) -> Path:
    """Resolve the local ComfyUI user/__agent/agent.db path (falling back to plugin dir)."""
    try:
        import folder_paths  # type: ignore

        agent_dir = folder_paths.get_system_user_directory("agent")
        if isinstance(agent_dir, str) and agent_dir.strip():
            return Path(agent_dir.strip()) / "agent.db"
    except Exception:
        pass
    if config_path is not None:
        return config_path.parent / "agent.db"
    return Path(__file__).resolve().parent / "agent.db"


def has_agent_threads(db_path: Path) -> bool:
    """Return True if db_path exists and contains at least one row in agent_threads."""
    if not db_path.is_file():
        return False
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            row = con.execute("SELECT 1 FROM agent_threads LIMIT 1").fetchone()
            return row is not None
        finally:
            con.close()
    except sqlite3.Error:
        return False


def snapshot_sqlite_gzip(db_path: Path) -> Optional[bytes]:
    """Create a consistent online backup of a SQLite WAL database and return gzip bytes."""
    if not db_path.is_file():
        return None
    with tempfile.TemporaryDirectory(prefix="rp_agent_snap_") as tmp_dir:
        snap_path = Path(tmp_dir) / "snap.db"
        src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
        dst = sqlite3.connect(str(snap_path), timeout=10.0)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        raw = snap_path.read_bytes()
        return gzip.compress(raw, compresslevel=6)


def _table_columns(con: sqlite3.Connection, schema: str, table: str) -> list[str]:
    rows = con.execute(f'PRAGMA "{schema}".table_info("{table}")').fetchall()
    return [str(r[1]) for r in rows]


def _table_exists(con: sqlite3.Connection, schema: str, table: str) -> bool:
    row = con.execute(
        f"SELECT 1 FROM \"{schema}\".sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def merge_agent_databases(src_db: Path, dst_db: Path) -> dict[str, int]:
    """Merge rows from src_db into dst_db by UUID without overwriting newer state.

    If dst_db does not exist or has no schema yet, copies a clean backup of src_db.
    """
    if not src_db.is_file():
        return {"inserted": 0, "updated": 0}

    dst_db.parent.mkdir(parents=True, exist_ok=True)
    need_seed = not dst_db.is_file() or dst_db.stat().st_size == 0
    if not need_seed:
        try:
            chk = sqlite3.connect(f"file:{dst_db}?mode=ro", uri=True, timeout=5.0)
            try:
                need_seed = not _table_exists(chk, "main", "agent_threads")
            finally:
                chk.close()
        except sqlite3.Error:
            need_seed = True

    if need_seed:
        with tempfile.TemporaryDirectory(prefix="rp_agent_seed_") as tmp_dir:
            tmp_dst = Path(tmp_dir) / "seed.db"
            src = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True, timeout=10.0)
            dst = sqlite3.connect(str(tmp_dst), timeout=10.0)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
            for suffix in ("-wal", "-shm", "-journal"):
                wal = Path(str(dst_db) + suffix)
                if wal.exists():
                    try:
                        wal.unlink()
                    except OSError:
                        pass
            shutil.move(str(tmp_dst), str(dst_db))
            try:
                os.chmod(dst_db, 0o600)
            except OSError:
                pass
        return {"seeded": 1, "inserted": 0, "updated": 0}

    inserted_total = 0
    updated_total = 0
    con = sqlite3.connect(str(dst_db), timeout=15.0)
    try:
        con.execute("PRAGMA busy_timeout = 15000")
        con.execute("ATTACH DATABASE ? AS src_db", (str(src_db),))
        con.execute("BEGIN IMMEDIATE")
        try:
            for table in _INSERT_IGNORE_TABLES:
                if not (_table_exists(con, "main", table) and _table_exists(con, "src_db", table)):
                    continue
                dst_cols = _table_columns(con, "main", table)
                src_cols = set(_table_columns(con, "src_db", table))
                common = [c for c in dst_cols if c in src_cols]
                if not common or "id" not in common:
                    continue
                cols_sql = ", ".join(f'"{c}"' for c in common)
                cur = con.execute(
                    f'INSERT OR IGNORE INTO main."{table}" ({cols_sql}) '
                    f'SELECT {cols_sql} FROM src_db."{table}"'
                )
                inserted_total += max(0, cur.rowcount)

            # Update agent_messages that finished streaming in src_db
            if _table_exists(con, "main", "agent_messages") and _table_exists(con, "src_db", "agent_messages"):
                common_m = set(_table_columns(con, "main", "agent_messages")) & set(
                    _table_columns(con, "src_db", "agent_messages")
                )
                if {"id", "status", "content", "completed_at"}.issubset(common_m):
                    cur = con.execute(
                        """
                        UPDATE main.agent_messages
                        SET status = (SELECT s.status FROM src_db.agent_messages s WHERE s.id = main.agent_messages.id),
                            content = (SELECT s.content FROM src_db.agent_messages s WHERE s.id = main.agent_messages.id),
                            completed_at = (SELECT s.completed_at FROM src_db.agent_messages s WHERE s.id = main.agent_messages.id)
                        WHERE EXISTS (
                            SELECT 1 FROM src_db.agent_messages s
                            WHERE s.id = main.agent_messages.id
                              AND s.completed_at IS NOT NULL
                              AND (main.agent_messages.completed_at IS NULL OR main.agent_messages.status = 'streaming')
                        )
                        """
                    )
                    updated_total += max(0, cur.rowcount)

            # Merge agent_threads (insert new + update if src update_time is newer)
            if _table_exists(con, "main", "agent_threads") and _table_exists(con, "src_db", "agent_threads"):
                dst_cols = _table_columns(con, "main", "agent_threads")
                src_cols = set(_table_columns(con, "src_db", "agent_threads"))
                common = [c for c in dst_cols if c in src_cols]
                if common and "id" in common:
                    cols_sql = ", ".join(f'"{c}"' for c in common)
                    cur = con.execute(
                        f'INSERT OR IGNORE INTO main.agent_threads ({cols_sql}) '
                        f'SELECT {cols_sql} FROM src_db.agent_threads'
                    )
                    inserted_total += max(0, cur.rowcount)
                    upd_cols = [c for c in ("title", "status", "last_message_at", "memory", "update_time") if c in common]
                    if upd_cols and "update_time" in common:
                        set_clause = ", ".join(
                            f'"{c}" = (SELECT s."{c}" FROM src_db.agent_threads s WHERE s.id = main.agent_threads.id)'
                            for c in upd_cols
                        )
                        cur = con.execute(
                            f"""
                            UPDATE main.agent_threads
                            SET {set_clause}
                            WHERE EXISTS (
                                SELECT 1 FROM src_db.agent_threads s
                                WHERE s.id = main.agent_threads.id
                                  AND COALESCE(s.update_time, '') > COALESCE(main.agent_threads.update_time, '')
                            )
                            """
                        )
                        updated_total += max(0, cur.rowcount)

            # Merge workflow_docs by highest seq / lineage_seq
            if _table_exists(con, "main", "workflow_docs") and _table_exists(con, "src_db", "workflow_docs"):
                dst_cols = _table_columns(con, "main", "workflow_docs")
                src_cols = set(_table_columns(con, "src_db", "workflow_docs"))
                common = [c for c in dst_cols if c in src_cols]
                if common and "id" in common:
                    cols_sql = ", ".join(f'"{c}"' for c in common)
                    cur = con.execute(
                        f'INSERT OR IGNORE INTO main.workflow_docs ({cols_sql}) '
                        f'SELECT {cols_sql} FROM src_db.workflow_docs'
                    )
                    inserted_total += max(0, cur.rowcount)
                    if {"doc_state", "seq", "lineage_seq"}.issubset(set(common)):
                        cur = con.execute(
                            """
                            UPDATE main.workflow_docs
                            SET doc_state = (SELECT s.doc_state FROM src_db.workflow_docs s WHERE s.id = main.workflow_docs.id),
                                seq = (SELECT s.seq FROM src_db.workflow_docs s WHERE s.id = main.workflow_docs.id),
                                lineage_seq = (SELECT s.lineage_seq FROM src_db.workflow_docs s WHERE s.id = main.workflow_docs.id)
                            WHERE EXISTS (
                                SELECT 1 FROM src_db.workflow_docs s
                                WHERE s.id = main.workflow_docs.id
                                  AND (
                                      COALESCE(s.lineage_seq, 0) > COALESCE(main.workflow_docs.lineage_seq, 0)
                                      OR (
                                          COALESCE(s.lineage_seq, 0) = COALESCE(main.workflow_docs.lineage_seq, 0)
                                          AND COALESCE(s.seq, 0) > COALESCE(main.workflow_docs.seq, 0)
                                      )
                                  )
                            )
                            """
                        )
                        updated_total += max(0, cur.rowcount)

            # Merge workflow_drafts by highest version
            if _table_exists(con, "main", "workflow_drafts") and _table_exists(con, "src_db", "workflow_drafts"):
                dst_cols = _table_columns(con, "main", "workflow_drafts")
                src_cols = set(_table_columns(con, "src_db", "workflow_drafts"))
                common = [c for c in dst_cols if c in src_cols]
                if common and "id" in common:
                    cols_sql = ", ".join(f'"{c}"' for c in common)
                    cur = con.execute(
                        f'INSERT OR IGNORE INTO main.workflow_drafts ({cols_sql}) '
                        f'SELECT {cols_sql} FROM src_db.workflow_drafts'
                    )
                    inserted_total += max(0, cur.rowcount)
                    if {"content", "version"}.issubset(set(common)):
                        upd_cols = [c for c in ("content", "version", "updated_by", "source") if c in common]
                        set_clause = ", ".join(
                            f'"{c}" = (SELECT s."{c}" FROM src_db.workflow_drafts s WHERE s.id = main.workflow_drafts.id)'
                            for c in upd_cols
                        )
                        cur = con.execute(
                            f"""
                            UPDATE main.workflow_drafts
                            SET {set_clause}
                            WHERE EXISTS (
                                SELECT 1 FROM src_db.workflow_drafts s
                                WHERE s.id = main.workflow_drafts.id
                                  AND COALESCE(s.version, 0) > COALESCE(main.workflow_drafts.version, 0)
                            )
                            """
                        )
                        updated_total += max(0, cur.rowcount)

            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    finally:
        con.close()

    return {"inserted": inserted_total, "updated": updated_total}
