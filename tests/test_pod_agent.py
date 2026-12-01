"""Tests for pod-side ComfyUI-Web-Terminal agent_relay and PodAgentManager."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
SIBLING_WEB_TERMINAL = REPO_ROOT.parent / "130" / "custom_nodes" / "ComfyUI-Web-Terminal"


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


PKG = _load_package()
bridge_api_mod = sys.modules["runpod_desktop_pkg.bridge_api"]
pod_agent_mod = sys.modules["runpod_desktop_pkg.pod_agent_manager"]
proxy_mod = sys.modules["runpod_desktop_pkg.proxy"]


class _FakeHandle:
    def __init__(self) -> None:
        self.returncode = None


class _FakeHost:
    def __init__(self, port: int, session_token: str) -> None:
        self._upstream = (port, session_token)
        self._handle = _FakeHandle()
        self._status = {"state": "ready", "reason": None}

    def status(self) -> dict[str, Any]:
        return dict(self._status)


class PodAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_relay_source_matches_web_terminal_and_enforces_key_and_proxies(self) -> None:
        relay_file = SIBLING_WEB_TERMINAL / "agent_relay.py"
        if relay_file.is_file():
            self.assertEqual(
                relay_file.read_text(encoding="utf-8"),
                pod_agent_mod.POD_AGENT_RELAY_SOURCE,
                "POD_AGENT_RELAY_SOURCE in pod_agent_manager.py drifted from ComfyUI-Web-Terminal/agent_relay.py",
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Load agent_relay module from POD_AGENT_RELAY_SOURCE
            mod_path = tmp_path / "agent_relay.py"
            mod_path.write_text(pod_agent_mod.POD_AGENT_RELAY_SOURCE, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("test_pod_agent_relay", mod_path)
            assert spec is not None and spec.loader is not None
            relay_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(relay_mod)

            # Mock local comfy-agent child on pod
            seen_agent_headers: list[dict[str, str]] = []
            agent_app = web.Application()

            async def agent_identity(request: web.Request) -> web.Response:
                seen_agent_headers.append(dict(request.headers))
                return web.json_response({"user_id": "pod-user", "ok": True})

            async def agent_events(request: web.Request) -> web.WebSocketResponse:
                seen_agent_headers.append(dict(request.headers))
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                await ws.send_str(json.dumps({"type": "hello_from_pod_agent"}))
                async for msg in ws:
                    if msg.type == WSMsgType.TEXT:
                        await ws.send_str(msg.data)
                return ws

            agent_app.router.add_get("/agent/identity", agent_identity)
            agent_app.router.add_get("/agent/events", agent_events)
            agent_server = TestServer(agent_app)
            await agent_server.start_server()

            key_path = tmp_path / ".rp_pod_agent.key"
            key_path.write_text("secret-pod-key-123\n", encoding="utf-8")
            fake_host = _FakeHost(agent_server.port, "session-tok-abc")

            pod_app = web.Application()
            relay_mod.register_routes(
                pod_app,
                host_getter=lambda: fake_host,
                key_path_override=str(key_path),
            )
            pod_server = TestServer(pod_app)
            await pod_server.start_server()
            pod_client = TestClient(pod_server)
            await pod_client.start_server()

            try:
                # 1. Missing or wrong key -> 403
                r_no_key = await pod_client.get("/__rp_pod_agent/status")
                self.assertEqual(r_no_key.status, 403)
                r_bad_key = await pod_client.get(
                    "/__rp_pod_agent/api/agent/identity",
                    headers={"X-RP-Pod-Agent-Key": "wrong"},
                )
                self.assertEqual(r_bad_key.status, 403)

                # 2. Valid key on /status -> 200
                r_status = await pod_client.get(
                    "/__rp_pod_agent/status",
                    headers={"X-RP-Pod-Agent-Key": "secret-pod-key-123"},
                )
                self.assertEqual(r_status.status, 200)
                st_data = await r_status.json()
                self.assertEqual(st_data["relayVersion"], pod_agent_mod.POD_RELAY_VERSION)
                self.assertEqual(st_data["agent"]["state"], "ready")

                # 3. Valid key forwards HTTP & preserves Authorization (Comfy Cloud JWT) while stripping Origin
                r_id = await pod_client.get(
                    "/__rp_pod_agent/api/agent/identity",
                    headers={
                        "X-RP-Pod-Agent-Key": "secret-pod-key-123",
                        "Authorization": "Bearer comfy-cloud-jwt-xyz",
                        "Origin": "https://evil.example",
                    },
                )
                self.assertEqual(r_id.status, 200)
                self.assertEqual((await r_id.json())["user_id"], "pod-user")
                self.assertEqual(seen_agent_headers[0]["X-Comfy-Agent-Session"], "session-tok-abc")
                self.assertEqual(seen_agent_headers[0]["Authorization"], "Bearer comfy-cloud-jwt-xyz")
                self.assertNotIn("Origin", seen_agent_headers[0])
                self.assertNotIn("X-RP-Pod-Agent-Key", seen_agent_headers[0])

                # 4. WebSocket relay
                async with pod_client.ws_connect(
                    "/__rp_pod_agent/api/agent/events",
                    headers={"X-RP-Pod-Agent-Key": "secret-pod-key-123"},
                ) as ws:
                    first = await ws.receive_json()
                    self.assertEqual(first, {"type": "hello_from_pod_agent"})
                    await ws.send_str("echo-test")
                    self.assertEqual(await ws.receive_str(), "echo-test")
            finally:
                await pod_client.close()
                await pod_server.close()
                await agent_server.close()

    async def test_middleware_isolates_local_drive_and_enforces_same_origin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "config.json"

            # Upstream pod mock
            pod_requests: list[tuple[str, str, dict[str, str]]] = []
            pod_app = web.Application()

            async def pod_agent_handler(request: web.Request) -> web.Response:
                pod_requests.append((request.method, str(request.rel_url), dict(request.headers)))
                return web.json_response({"pod_agent": True, "path": str(request.rel_url)})

            pod_app.router.add_route("*", "/__rp_pod_agent/{tail:.*}", pod_agent_handler)
            pod_server = TestServer(pod_app)
            await pod_server.start_server()
            pod_origin = f"http://{pod_server.host}:{pod_server.port}"

            class _ReadyMgr:
                def get_feature_flag(self):
                    return {"state": "ready"}

                def get_relay_target(self):
                    return ("pod1234", 7860, "", "relay-key-999")

                def start_for_pod(self, *_args, **_kwargs):
                    pass

                async def disconnect(self):
                    pass

            mgr = _ReadyMgr()
            proxy = proxy_mod.PodProxy(
                http_origin_builder=lambda _pid, _port=7860: pod_origin,
                ws_origin_builder=lambda _pid, _port=7860: pod_origin.replace("http://", "ws://"),
                agent_feature_provider=mgr.get_feature_flag,
            )
            api = bridge_api_mod.BridgeAPI(config_path=cfg_path, pod_agent_manager=mgr)  # type: ignore[arg-type]
            middleware, _, _ = PKG.create_bridge_middleware(
                bridge_api=api,
                pod_proxy=proxy,
                pod_agent_manager=mgr,  # type: ignore[arg-type]
            )

            local_hits: list[str] = []
            local_app = web.Application(middlewares=[middleware])

            async def local_agent(request: web.Request) -> web.Response:
                local_hits.append(request.path)
                return web.json_response({"local_agent": True})

            local_app.router.add_route("*", "/api/agent/{tail:.*}", local_agent)
            local_app.router.add_route("*", "/api/workflows", local_agent)
            client = TestClient(TestServer(local_app))
            await client.start_server()

            try:
                # Connect pod -> remote mode
                conn = await client.post("/__rp_bridge/connect", json={"podId": "pod1234"})
                self.assertEqual(conn.status, 200)
                # Ensure no local AGENTS.md was written
                self.assertFalse((tmp_path / "AGENTS.md").exists())

                # Cross-origin POST is rejected with 403 agent_loopback_only
                bad = await client.post(
                    "/api/agent/threads/new/messages",
                    json={"content": "hi"},
                    headers={"Origin": "https://evil.example"},
                )
                self.assertEqual(bad.status, 403)
                self.assertEqual((await bad.json())["code"], "agent_loopback_only")

                # Same-origin POST routes to pod relay with X-RP-Pod-Agent-Key and preserved JWT
                ok = await client.post(
                    "/api/agent/threads/new/messages",
                    json={"content": "hi"},
                    headers={
                        "Origin": f"http://127.0.0.1:{client.port}",
                        "Authorization": "Bearer user-jwt",
                    },
                )
                self.assertEqual(ok.status, 200)
                self.assertTrue((await ok.json())["pod_agent"])
                self.assertEqual(local_hits, [])
                self.assertEqual(pod_requests[-1][1], "/__rp_pod_agent/api/agent/threads/new/messages")
                self.assertEqual(pod_requests[-1][2]["X-RP-Pod-Agent-Key"], "relay-key-999")
                self.assertEqual(pod_requests[-1][2]["Authorization"], "Bearer user-jwt")
            finally:
                await proxy.close()
                await api.client.close()
                await client.close()
                await pod_server.close()

    async def test_pod_agent_manager_fast_path_and_bootstrap_path(self) -> None:
        statuses: list[dict[str, Any]] = []
        installed_on_pod = False
        reboot_called = False

        pod_app = web.Application()

        async def status_handler(request: web.Request) -> web.Response:
            if not installed_on_pod:
                return web.Response(status=404, text="Not found")
            if request.headers.get("X-RP-Pod-Agent-Key") != "key-from-pod":
                return web.json_response({"error": "Forbidden"}, status=403)
            return web.json_response(
                {
                    "ok": True,
                    "relayVersion": pod_agent_mod.POD_RELAY_VERSION,
                    "agent": {"state": "ready"},
                    "ffmpeg": True,
                    "ffprobe": True,
                }
            )

        async def reboot_handler(_request: web.Request) -> web.Response:
            nonlocal installed_on_pod, reboot_called
            reboot_called = True
            installed_on_pod = True
            return web.json_response({"ok": True})

        pod_app.router.add_get("/__rp_pod_agent/status", status_handler)
        pod_app.router.add_post("/v2/manager/reboot", reboot_handler)
        pod_server = TestServer(pod_app)
        await pod_server.start_server()
        pod_origin = f"http://{pod_server.host}:{pod_server.port}"

        exec_commands: list[str] = []

        class _FakeExecutor:
            async def execute(self, pod_id: str, command: str, **_kwargs) -> dict[str, Any]:
                exec_commands.append(command)
                if "__RP_KEY__" in command:
                    return {"ok": True, "output": "__RP_KEY__:key-from-pod\n"}
                if "__RP_RELAY_INSTALLED__" in command:
                    return {"ok": True, "output": "__RP_RELAY_INSTALLED__\n"}
                return {"ok": True, "output": ""}

        async def _on_change(flag: dict[str, Any]) -> None:
            statuses.append(flag)

        mgr = pod_agent_mod.PodAgentManager(
            pod_executor=_FakeExecutor(),  # type: ignore[arg-type]
            http_origin_builder=lambda _pid, _port=7860: pod_origin,
            on_status_change=_on_change,
        )

        try:
            # Bootstrap path: 404 -> install + reboot -> ready
            res1 = await mgr.ensure_pod_agent("podBoot1234", port=7860)
            self.assertTrue(res1["ok"])
            self.assertTrue(reboot_called)
            self.assertEqual(mgr.get_feature_flag(), {"state": "ready"})
            self.assertEqual(statuses, [{"state": "starting"}, {"state": "ready"}])

            # Fast path: already installed -> ready without another reboot
            reboot_called = False
            exec_count_before = len(exec_commands)
            res2 = await mgr.ensure_pod_agent("podBoot1234", port=7860)
            self.assertTrue(res2["ok"])
            self.assertFalse(reboot_called)
            # Key cached in memory, so no install script executed
            self.assertEqual(len(exec_commands), exec_count_before)
        finally:
            await mgr.disconnect()
            await pod_server.close()

    async def test_agent_db_bidirectional_sync_and_ws_trigger(self) -> None:
        import gzip
        import sqlite3
        from aiohttp import WSMsgType

        db_sync_mod = sys.modules["runpod_desktop_pkg.agent_db_sync"]

        def _create_sample_db(path: Path, threads: list[tuple[str, str, str]], messages: list[tuple[str, str, str, str]]) -> None:
            con = sqlite3.connect(str(path))
            try:
                con.execute(
                    "CREATE TABLE agent_threads (id TEXT PRIMARY KEY, workspace_id TEXT, created_by_user_id TEXT, "
                    "workflow_id TEXT, title TEXT, status TEXT, last_message_at TEXT, memory TEXT, create_time TEXT, update_time TEXT)"
                )
                con.execute(
                    "CREATE TABLE agent_messages (id TEXT PRIMARY KEY, thread_id TEXT, seq INTEGER, role TEXT, "
                    "content BLOB, status TEXT, turn_id TEXT, workflow_id TEXT, completed_at TEXT, create_time TEXT)"
                )
                for tid, title, upd in threads:
                    con.execute(
                        "INSERT INTO agent_threads VALUES (?, 'w1', 'u1', 'wf1', ?, 'active', ?, '', ?, ?)",
                        (tid, title, upd, upd, upd),
                    )
                for mid, tid, role, txt in messages:
                    con.execute(
                        "INSERT INTO agent_messages VALUES (?, ?, 1, ?, ?, 'complete', 't1', 'wf1', '2026-11-30T12:00:00Z', '2026-11-30T12:00:00Z')",
                        (mid, tid, role, json.dumps({"text": txt}).encode("utf-8")),
                    )
                con.commit()
            finally:
                con.close()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            local_db = tmp_path / "local" / "agent.db"
            local_db.parent.mkdir(parents=True)
            _create_sample_db(
                local_db,
                [("th-local", "Old Mac Thread", "2026-11-29T10:00:00Z")],
                [("msg-local-1", "th-local", "user", "hello from mac")],
            )

            pod_data_dir = tmp_path / "pod_agent_data"
            pod_data_dir.mkdir()
            key_path = pod_data_dir / ".rp_pod_agent.key"
            key_path.write_text("sync-key-123\n", encoding="utf-8")

            # Load agent_relay from POD_AGENT_RELAY_SOURCE
            relay_path = tmp_path / "agent_relay.py"
            relay_path.write_text(pod_agent_mod.POD_AGENT_RELAY_SOURCE, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("test_pod_agent_relay_sync", relay_path)
            assert spec is not None and spec.loader is not None
            relay_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(relay_mod)

            # Mock comfy-agent WS that emits agent_message_done
            ws_app = web.Application()

            async def agent_ws(request: web.Request) -> web.WebSocketResponse:
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                await ws.send_str(json.dumps({"type": "agent_message_done", "data": {"thread_id": "th-pod"}}))
                async for msg in ws:
                    if msg.type == WSMsgType.CLOSE:
                        break
                return ws

            ws_app.router.add_get("/agent/events", agent_ws)
            ws_server = TestServer(ws_app)
            await ws_server.start_server()

            fake_host = _FakeHost(ws_server.port, "tok-sync")
            pod_app = web.Application()
            relay_mod.register_routes(
                pod_app,
                host_getter=lambda: fake_host,
                key_path_override=str(key_path),
                data_dir_override=str(pod_data_dir),
            )
            pod_server = TestServer(pod_app)
            await pod_server.start_server()
            pod_origin = f"http://{pod_server.host}:{pod_server.port}"

            class _NoOpExec:
                async def execute(self, *_args, **_kwargs):
                    return {"ok": True, "output": "__RP_KEY__:sync-key-123\n"}

            mgr = pod_agent_mod.PodAgentManager(
                pod_executor=_NoOpExec(),  # type: ignore[arg-type]
                http_origin_builder=lambda _pid, _port=7860: pod_origin,
                local_db_path=local_db,
            )

            try:
                # 1. Connect seeds local agent.db onto empty pod
                res = await mgr.ensure_pod_agent("podSync1", port=7860)
                self.assertTrue(res["ok"])
                pod_db = pod_data_dir / "agent.db"
                self.assertTrue(db_sync_mod.has_agent_threads(pod_db))

                # 2. Simulate new thread + message created on pod during chat
                con = sqlite3.connect(str(pod_db))
                con.execute(
                    "INSERT INTO agent_threads VALUES ('th-pod', 'w1', 'u1', 'wf1', 'New Pod Thread', 'active', '2026-11-30T13:00:00Z', 'pod memory', '2026-11-30T13:00:00Z', '2026-11-30T13:00:00Z')"
                )
                con.execute(
                    "INSERT INTO agent_messages VALUES ('msg-pod-1', 'th-pod', 1, 'assistant', ?, 'complete', 't2', 'wf1', '2026-11-30T13:00:00Z', '2026-11-30T13:00:00Z')",
                    (json.dumps({"text": "hello from pod"}).encode("utf-8"),),
                )
                con.commit()
                con.close()

                # 3. Trigger WS relay -> agent_message_done schedules sync_from_pod() into local_db
                proxy = proxy_mod.PodProxy(
                    http_origin_builder=lambda _pid, _port=7860: pod_origin,
                    ws_origin_builder=lambda _pid, _port=7860: pod_origin.replace("http://", "ws://"),
                )
                local_app = web.Application()
                local_app.router.add_get(
                    "/api/agent/events",
                    lambda req: proxy.handle_pod_agent_ws(
                        req,
                        "podSync1",
                        port=7860,
                        relay_key="sync-key-123",
                        on_agent_message_done=mgr.schedule_sync_from_pod,
                    ),
                )
                ws_client = TestClient(TestServer(local_app))
                await ws_client.start_server()
                try:
                    async with ws_client.ws_connect("/api/agent/events") as cws:
                        ev = await cws.receive_json()
                        self.assertEqual(ev["type"], "agent_message_done")
                    # Wait briefly for scheduled background sync_from_pod()
                    for _ in range(30):
                        if mgr._sync_task is not None and mgr._sync_task.done():
                            break
                        await asyncio.sleep(0.05)
                finally:
                    await ws_client.close()
                    await proxy.close()

                # Verify local_db now contains both old Mac thread AND new Pod thread!
                lcon = sqlite3.connect(str(local_db))
                tids = {r[0] for r in lcon.execute("SELECT id FROM agent_threads").fetchall()}
                mids = {r[0] for r in lcon.execute("SELECT id FROM agent_messages").fetchall()}
                lcon.close()
                self.assertEqual(tids, {"th-local", "th-pod"})
                self.assertEqual(mids, {"msg-local-1", "msg-pod-1"})
            finally:
                await mgr.disconnect()
                await pod_server.close()
                await ws_server.close()


if __name__ == "__main__":
    unittest.main()
