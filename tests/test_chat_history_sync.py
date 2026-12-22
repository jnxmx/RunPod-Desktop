"""Tests for chat-history-only SQLite sync between Desktop and Pod agent.db."""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_package():
    pkg_name = "runpod_desktop_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module


def _load_pod_tunnel():
    mod_name = "pod_agent_tunnel_under_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(
        mod_name,
        Path(
            os.environ.get("RP_POD_TUNNEL_FILE")
            or "/Users/jnx/Documents/GitHub/ComfyUI-Web-Terminal/pod_agent_tunnel.py"
        ),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


PKG = _load_package()
sync_mod = sys.modules["runpod_desktop_pkg.chat_history_sync"]
pod_tunnel_mod = _load_pod_tunnel()


def _seed_sample_db(db_path: Path, *, thread_id: str, msg_id: str, include_workflow_table: bool = False) -> None:
    conn = sqlite3.connect(str(db_path))
    sync_mod.ensure_chat_tables(conn)
    with conn:
        conn.execute(
            "INSERT INTO agent_threads (id, workspace_id, created_by_user_id, workflow_id, title, status, create_time, update_time) "
            "VALUES (?, 'w1', 'u1', NULL, ?, 'active', '2026-12-01T00:00:00Z', '2026-12-01T00:01:00Z')",
            (thread_id, f"Title {thread_id}"),
        )
        conn.execute(
            "INSERT INTO agent_messages (id, thread_id, seq, role, content, status, create_time) "
            "VALUES (?, ?, 1, 'assistant', '\"hi\"', 'complete', '2026-12-01T00:01:00Z')",
            (msg_id, thread_id),
        )
        conn.execute(
            "INSERT INTO agent_messages (id, thread_id, seq, role, content, status, create_time) "
            "VALUES (?, ?, 2, 'assistant', '\"partial\"', 'streaming', '2026-12-01T00:02:00Z')",
            (f"{msg_id}_streaming", thread_id),
        )
        if include_workflow_table:
            conn.executescript(
                """
                CREATE TABLE workflows (id TEXT PRIMARY KEY, doc_json TEXT);
                INSERT INTO workflows (id, doc_json) VALUES ('wf_pod_canvas', '{"nodes":[1,2,3]}');
                """
            )
    conn.close()


class ChatHistorySyncTests(unittest.IsolatedAsyncioTestCase):
    def test_streaming_messages_excluded_and_only_chat_tables_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "chat_history.db"
            _seed_sample_db(db_path, thread_id="t1", msg_id="m1")
            snap = sync_mod.read_local_chat_snapshot(db_path)
            self.assertEqual(len(snap["agent_threads"]), 1)
            self.assertEqual([m["id"] for m in snap["agent_messages"]], ["m1"])

            conn = sqlite3.connect(str(db_path))
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            conn.close()
            self.assertEqual(tables, set(sync_mod.CHAT_SYNC_TABLES))

    async def test_bidirectional_sync_preserves_pod_workflows_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            local_db = tmp_path / "desktop_chat.db"
            pod_agent_dir = tmp_path / "pod_agent"
            pod_cert_dir = tmp_path / "pod_certs"
            pod_agent_dir.mkdir(parents=True)

            _seed_sample_db(local_db, thread_id="t_from_pod_a", msg_id="m_from_pod_a")
            _seed_sample_db(
                pod_agent_dir / "agent.db",
                thread_id="t_from_pod_b",
                msg_id="m_from_pod_b",
                include_workflow_table=True,
            )

            mgr = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=pod_agent_dir,
                cert_dir=pod_cert_dir,
                local_port=8188,
            )
            mgr.ensure_started()
            try:
                app = web.Application()
                mgr.register_on_app(app)

                async with TestClient(TestServer(app)) as client:
                    origin = f"http://127.0.0.1:{client.port}"
                    sync = sync_mod.ChatHistorySync(db_path=local_db)
                    sync.bind(origin, mgr.agent_key)
                    res = await sync.sync_now()
                    self.assertTrue(res["ok"])

                    local_after = sync_mod.read_local_chat_snapshot(local_db)
                    local_tids = {t["id"] for t in local_after["agent_threads"]}
                    self.assertEqual(local_tids, {"t_from_pod_a", "t_from_pod_b"})

                    pod_after = pod_tunnel_mod.read_chat_sync_snapshot(pod_agent_dir / "agent.db")
                    pod_tids = {t["id"] for t in pod_after["agent_threads"]}
                    self.assertEqual(pod_tids, {"t_from_pod_a", "t_from_pod_b"})

                    # Crucial guarantee: pod's CRDT workflows table is completely untouched
                    conn = sqlite3.connect(str(pod_agent_dir / "agent.db"))
                    wf_rows = conn.execute("SELECT id, doc_json FROM workflows").fetchall()
                    conn.close()
                    self.assertEqual(wf_rows, [("wf_pod_canvas", '{"nodes":[1,2,3]}')])
            finally:
                mgr.shutdown()

    async def test_blob_bytes_columns_serialize_and_sync_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            local_db = tmp_path / "desktop_chat.db"
            pod_agent_dir = tmp_path / "pod_agent"
            pod_cert_dir = tmp_path / "pod_certs"
            pod_agent_dir.mkdir(parents=True)

            conn = sqlite3.connect(str(pod_agent_dir / "agent.db"))
            sync_mod.ensure_chat_tables(conn)
            conn.execute("PRAGMA user_version = 3")
            utf8_blob = '{"text":"привет"}'.encode("utf-8")
            usage_blob = b'{"input_tokens":10}'
            bin_blob = b"\x89PNG\r\n\x1a\n\x00\xff"
            with conn:
                conn.execute(
                    "INSERT INTO agent_threads (id, workspace_id, created_by_user_id, workflow_id, title, status, create_time, update_time) "
                    "VALUES ('t_blob', 'w1', 'u1', NULL, 'Blob Thread', 'active', '2026-12-01T00:00:00Z', '2026-12-01T00:01:00Z')"
                )
                conn.execute(
                    "INSERT INTO agent_messages (id, thread_id, seq, role, content, token_usage, status, create_time) "
                    "VALUES ('m_utf8_blob', 't_blob', 1, 'assistant', ?, ?, 'complete', '2026-12-01T00:01:00Z')",
                    (utf8_blob, usage_blob),
                )
                conn.execute(
                    "INSERT INTO agent_messages (id, thread_id, seq, role, content, status, create_time) "
                    "VALUES ('m_bin_blob', 't_blob', 2, 'assistant', ?, 'complete', '2026-12-01T00:02:00Z')",
                    (bin_blob,),
                )
            conn.close()

            pod_snap = pod_tunnel_mod.read_chat_sync_snapshot(pod_agent_dir / "agent.db")
            json.dumps(pod_snap)

            mgr = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=pod_agent_dir,
                cert_dir=pod_cert_dir,
                local_port=8188,
            )
            mgr.ensure_started()
            try:
                app = web.Application()
                mgr.register_on_app(app)

                async with TestClient(TestServer(app)) as client:
                    origin = f"http://127.0.0.1:{client.port}"
                    sync = sync_mod.ChatHistorySync(db_path=local_db)
                    sync.bind(origin, mgr.agent_key)
                    res = await sync.sync_now()
                    self.assertTrue(res["ok"])

                    local_snap = sync_mod.read_local_chat_snapshot(local_db)
                    json.dumps(local_snap)
                    by_id = {m["id"]: m for m in local_snap["agent_messages"]}
                    self.assertEqual(by_id["m_utf8_blob"]["content"], '{"text":"привет"}')
                    self.assertEqual(by_id["m_utf8_blob"]["token_usage"], '{"input_tokens":10}')

                    conn_local = sqlite3.connect(str(local_db))
                    raw_bin = conn_local.execute(
                        "SELECT content FROM agent_messages WHERE id='m_bin_blob'"
                    ).fetchone()[0]
                    conn_local.close()
                    self.assertEqual(raw_bin, bin_blob)

                    fresh_pod_db = tmp_path / "fresh_pod.db"
                    pod_tunnel_mod.merge_chat_sync_snapshot(fresh_pod_db, local_snap)
                    conn_fresh = sqlite3.connect(str(fresh_pod_db))
                    fresh_bin = conn_fresh.execute(
                        "SELECT content FROM agent_messages WHERE id='m_bin_blob'"
                    ).fetchone()[0]
                    conn_fresh.close()
                    self.assertEqual(fresh_bin, bin_blob)
            finally:
                mgr.shutdown()

    async def test_uninitialized_agent_db_deferred_and_rescued(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pod_agent_dir = tmp_path / "pod_agent"
            pod_cert_dir = tmp_path / "pod_certs"
            pod_agent_dir.mkdir(parents=True)

            # Case 1: POST when agent.db does not exist yet must defer and NOT create a uv=0 DB
            mgr = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=pod_agent_dir,
                cert_dir=pod_cert_dir,
                local_port=8188,
            )
            mgr.ensure_started()
            try:
                app = web.Application()
                mgr.register_on_app(app)
                async with TestClient(TestServer(app)) as client:
                    resp = await client.post(
                        "/__rp_agent_chat_sync",
                        headers={pod_tunnel_mod.AGENT_KEY_HEADER: mgr.agent_key},
                        json={"agent_threads": [{"id": "t_defer", "workspace_id": "w1", "created_by_user_id": "u1", "create_time": "2026-12-01T00:00:00Z", "update_time": "2026-12-01T00:00:00Z"}]},
                    )
                    self.assertEqual(resp.status, 200)
                    body = await resp.json()
                    self.assertTrue(body.get("deferred"))
                    self.assertFalse((pod_agent_dir / "agent.db").exists())
            finally:
                mgr.shutdown()

            # Case 2: Poisoned 4-table user_version=0 agent.db is rescued and restored once uv=3 DB exists
            db_path = pod_agent_dir / "agent.db"
            _seed_sample_db(db_path, thread_id="t_rescued", msg_id="m_rescued")
            self.assertTrue(pod_tunnel_mod._rescue_uninitialized_agent_db(pod_agent_dir))
            self.assertFalse(db_path.exists())
            self.assertTrue((pod_agent_dir / ".rp_rescued_chat.json").is_file())

            conn = sqlite3.connect(str(db_path))
            sync_mod.ensure_chat_tables(conn)
            conn.execute("PRAGMA user_version = 3")
            conn.close()
            pod_tunnel_mod._restore_rescued_chat_if_ready(pod_agent_dir)
            self.assertFalse((pod_agent_dir / ".rp_rescued_chat.json").exists())
            restored = pod_tunnel_mod.read_chat_sync_snapshot(db_path)
            self.assertEqual([t["id"] for t in restored["agent_threads"]], ["t_rescued"])
            self.assertEqual([m["id"] for m in restored["agent_messages"]], ["m_rescued"])


if __name__ == "__main__":
    unittest.main()
