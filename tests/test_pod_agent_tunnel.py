"""Tests for pod_agent_tunnel.py: parity, loopback gate HTTP/WS, and MITM WS LLM tunnel."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import sqlite3
import ssl
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, AsyncIterator

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
POD_TUNNEL_FILE = Path(
    os.environ.get("RP_POD_TUNNEL_FILE")
    or "/Users/jnx/Documents/GitHub/ComfyUI-Web-Terminal/pod_agent_tunnel.py"
)
POD_TUNNEL_130_FILE = Path("/Users/jnx/Documents/GitHub/130/custom_nodes/ComfyUI-Web-Terminal/pod_agent_tunnel.py")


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
    spec = importlib.util.spec_from_file_location(mod_name, POD_TUNNEL_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


PKG = _load_package()
cloud_mgr_mod = sys.modules["runpod_desktop_pkg.cloud_agent_manager"]
tunnel_client_mod = sys.modules["runpod_desktop_pkg.llm_tunnel_client"]
sse_mod = sys.modules["runpod_desktop_pkg.llm_providers.anthropic_sse"]
pod_tunnel_mod = _load_pod_tunnel()


class _FakeRouter:
    def get_selection(self) -> dict[str, str]:
        return {"provider": "codex", "model": "", "reasoning": ""}

    async def stream_turn(self, body: dict[str, Any]) -> AsyncIterator[str]:
        emitter = sse_mod.AnthropicStreamEmitter(model=str(body.get("model") or "codex-fake"))
        for ev in emitter.emit_text_delta("Hello from Desktop Codex!"):
            yield ev
        for ev in emitter.finish():
            yield ev


class PodAgentTunnelTests(unittest.IsolatedAsyncioTestCase):
    def test_embedded_source_matches_130_repo_exactly(self):
        on_disk = POD_TUNNEL_FILE.read_text(encoding="utf-8")
        self.assertEqual(cloud_mgr_mod.POD_AGENT_TUNNEL_SOURCE, on_disk)
        if POD_TUNNEL_130_FILE.is_file():
            self.assertEqual(cloud_mgr_mod.POD_AGENT_TUNNEL_SOURCE, POD_TUNNEL_130_FILE.read_text(encoding="utf-8"))

    async def test_loopback_gate_normalizes_http_and_ws_headers(self):
        agent_key = "rp_test_agent_key_12345678901234"
        seen: dict[str, Any] = {}

        async def _agent_http(request: web.Request) -> web.Response:
            seen["http_host"] = request.host
            seen["http_remote"] = request.remote
            seen["http_fetch_site"] = request.headers.get("Sec-Fetch-Site")
            seen["http_xff"] = request.headers.get("X-Forwarded-For")
            seen["http_key_hdr"] = request.headers.get(pod_tunnel_mod.AGENT_KEY_HEADER)
            return web.json_response({"ok": True})

        async def _agent_ws(request: web.Request) -> web.StreamResponse:
            seen["ws_host"] = request.host
            seen["ws_origin"] = request.headers.get("Origin")
            seen["ws_fetch_site"] = request.headers.get("Sec-Fetch-Site")
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_str("ws-ok")
            await ws.close()
            return ws

        mw = pod_tunnel_mod.create_loopback_gate_middleware(agent_key, local_port=8188)
        app = web.Application(middlewares=[mw])
        app.router.add_get("/api/agent/threads", _agent_http)
        app.router.add_get("/api/agent/events", _agent_ws)

        async with TestClient(TestServer(app)) as client:
            # 1) Reject forwarded request lacking valid X-RP-Agent-Key
            denied = await client.get(
                "/api/agent/threads",
                headers={"X-Forwarded-For": "203.0.113.10"},
            )
            self.assertEqual(denied.status, 403)

            # 2) Valid X-RP-Agent-Key strips X-Forwarded-* and normalizes Host & Sec-Fetch-Site
            ok_http = await client.get(
                "/api/agent/threads",
                headers={
                    pod_tunnel_mod.AGENT_KEY_HEADER: agent_key,
                    "X-Forwarded-For": "203.0.113.10",
                    "Sec-Fetch-Site": "cross-site",
                },
            )
            self.assertEqual(ok_http.status, 200)
            self.assertEqual(seen["http_host"], "127.0.0.1:8188")
            self.assertEqual(seen["http_remote"], "127.0.0.1")
            self.assertEqual(seen["http_fetch_site"], "same-origin")
            self.assertIsNone(seen["http_xff"])
            self.assertIsNone(seen["http_key_hdr"])

            # 3) WebSocket upgrade with X-RP-Agent-Key also passes and gets loopback Origin
            async with client.ws_connect(
                "/api/agent/events",
                headers={
                    pod_tunnel_mod.AGENT_KEY_HEADER: agent_key,
                    "Origin": "https://pod123-7860.proxy.runpod.net",
                    "Sec-Fetch-Site": "cross-site",
                },
            ) as ws:
                msg = await ws.receive_str()
                self.assertEqual(msg, "ws-ok")
            self.assertEqual(seen["ws_host"], "127.0.0.1:8188")
            self.assertEqual(seen["ws_origin"], "http://127.0.0.1:8188")
            self.assertEqual(seen["ws_fetch_site"], "same-origin")

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for MITM cert generation")
    async def test_mitm_proxy_stubs_billing_and_streams_llm_via_ws_tunnel(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mgr = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=tmp_path / "agent",
                cert_dir=tmp_path / "certs",
                local_port=8188,
            )
            mitm_port = mgr.ensure_started()
            try:
                app = web.Application()
                mgr.register_on_app(app)

                async with TestClient(TestServer(app)) as pod_client:
                    pod_origin = f"http://127.0.0.1:{pod_client.port}"
                    tunnel_client = tunnel_client_mod.LLMTunnelClient(
                        _FakeRouter(),  # type: ignore[arg-type]
                        http_origin_builder=lambda _pid, _p=7860: pod_origin,
                    )
                    await tunnel_client.start("pod1234567890", port=pod_client.port, agent_key=mgr.agent_key)

                    for _ in range(40):
                        if tunnel_client.is_connected and mgr.hub.is_connected:
                            break
                        await asyncio.sleep(0.05)
                    self.assertTrue(tunnel_client.is_connected)

                    # Now connect via HTTPS CONNECT proxy at 127.0.0.1:mitm_port trusting mgr.mitm.ca_pem
                    ssl_ctx = ssl.create_default_context(cafile=str(mgr.mitm.ca_pem))
                    proxy_url = f"http://127.0.0.1:{mitm_port}"
                    connector = aiohttp.TCPConnector(ssl=ssl_ctx)
                    async with aiohttp.ClientSession(connector=connector) as mitm_sess:
                        async with mitm_sess.get("https://cloud.comfy.org/api/billing/balance", proxy=proxy_url) as b_resp:
                            self.assertEqual(b_resp.status, 200)
                            b_json = await b_resp.json()
                            self.assertEqual(b_json["effective_balance_cents"], 99999900)

                        async with mitm_sess.post(
                            "https://cloud.comfy.org/api/agent/llm/v1/admit",
                            json={},
                            proxy=proxy_url,
                        ) as a_resp:
                            self.assertEqual(a_resp.status, 200)

                        async with mitm_sess.post(
                            "https://cloud.comfy.org/api/agent/llm/v1/messages",
                            json={
                                "model": "claude-sonnet-4-5",
                                "stream": True,
                                "messages": [{"role": "user", "content": "hi"}],
                            },
                            proxy=proxy_url,
                        ) as llm_resp:
                            self.assertEqual(llm_resp.status, 200)
                            sse_text = await llm_resp.text()
                            self.assertIn("Hello from Desktop Codex!", sse_text)
                            self.assertIn("event: message_stop", sse_text)

                    await tunnel_client.stop()
            finally:
                mgr.shutdown()

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for MITM cert generation")
    async def test_ca_bundle_and_set_mode_passthrough_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mgr = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=tmp_path / "agent",
                cert_dir=tmp_path / "certs",
                local_port=8188,
            )
            mgr.ensure_started()
            try:
                self.assertTrue(mgr.mitm.ca_bundle_pem.is_file())
                self.assertIn(mgr.mitm.ca_pem.read_text(encoding="utf-8").strip(), mgr.mitm.ca_bundle_pem.read_text(encoding="utf-8"))

                app = web.Application()
                mgr.register_on_app(app)

                async with TestClient(TestServer(app)) as pod_client:
                    pod_origin = f"http://127.0.0.1:{pod_client.port}"
                    tunnel_client = tunnel_client_mod.LLMTunnelClient(
                        _FakeRouter(),  # type: ignore[arg-type]
                        http_origin_builder=lambda _pid, _p=7860: pod_origin,
                    )
                    await tunnel_client.start("pod1234567890", port=pod_client.port, agent_key=mgr.agent_key)

                    for _ in range(40):
                        if tunnel_client.is_connected and mgr.hub.is_connected:
                            break
                        await asyncio.sleep(0.05)
                    self.assertTrue(tunnel_client.is_connected)

                    await tunnel_client.sync_mode(True)
                    await asyncio.sleep(0.05)
                    st1 = await (await pod_client.get("/__rp_llm_tunnel/status", headers={pod_tunnel_mod.AGENT_KEY_HEADER: mgr.agent_key})).json()
                    self.assertTrue(st1["passthrough"])

                    await tunnel_client.sync_mode(False)
                    await asyncio.sleep(0.05)
                    st2 = await (await pod_client.get("/__rp_llm_tunnel/status", headers={pod_tunnel_mod.AGENT_KEY_HEADER: mgr.agent_key})).json()
                    self.assertFalse(st2["passthrough"])

                    await tunnel_client.stop()
            finally:
                mgr.shutdown()

    def test_legacy_bootstrap_patches_typed_setup_signature(self):
        import re

        sample = (
            "def setup(app: web.Application) -> None:\n"
            "    app.router.add_get('/x', h)\n\n"
            "try:\n"
            "    from . import pod_agent_tunnel as _rp_pat\n"
            "except Exception:\n"
            "    _rp_pat = None\n"
        )
        m = re.search(r"(def setup\([^)]*\)\s*(?:->\s*[^:]+)?\s*:\s*\n)", sample)
        self.assertIsNotNone(m)
        assert m is not None
        patched = sample[: m.end()] + "    if _rp_pat is not None:\n        _rp_pat.setup(app)\n" + sample[m.end() :]
        self.assertIn("def setup(app: web.Application) -> None:\n    if _rp_pat is not None:\n        _rp_pat.setup(app)\n", patched)

    def test_clear_non_anthropic_model_prefs_resets_openai_wire_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "agent.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                PRAGMA user_version = 3;
                CREATE TABLE workflows (id TEXT PRIMARY KEY);
                CREATE TABLE agent_model_preferences (
                    id TEXT PRIMARY KEY, workspace_id TEXT, user_id TEXT, selection_id TEXT
                );
                CREATE TABLE agent_threads (
                    id TEXT PRIMARY KEY,
                    model_selection_id TEXT,
                    model_name TEXT,
                    model_wire TEXT,
                    model_strategy TEXT
                );
                INSERT INTO agent_model_preferences VALUES ('p1', 'w1', 'u1', 'deepseek-v4.1-flash');
                INSERT INTO agent_threads VALUES ('t_oai', 'deepseek-v4.1-flash', 'DeepSeek v4.1 Flash', 'openai_responses', 'explicit');
                INSERT INTO agent_threads VALUES ('t_ant', 'claude-sonnet-5-5', 'Claude Sonnet 5.5', 'anthropic', 'explicit');
                """
            )
            conn.close()

            pod_tunnel_mod._clear_non_anthropic_model_prefs(db_path, thread_id="t_oai")

            conn2 = sqlite3.connect(str(db_path))
            self.assertEqual(conn2.execute("SELECT COUNT(*) FROM agent_model_preferences").fetchone()[0], 0)
            row_oai = conn2.execute(
                "SELECT model_selection_id, model_name, model_wire, model_strategy FROM agent_threads WHERE id='t_oai'"
            ).fetchone()
            row_ant = conn2.execute(
                "SELECT model_selection_id, model_name, model_wire, model_strategy FROM agent_threads WHERE id='t_ant'"
            ).fetchone()
            conn2.close()
            self.assertEqual(row_oai, (None, None, None, None))
            self.assertEqual(row_ant, ("claude-sonnet-5-5", "Claude Sonnet 5.5", "anthropic", "explicit"))

    async def test_loopback_gate_strips_unknown_workflow_id_and_preserves_valid(self):
        agent_key = "rp_test_agent_key_12345678901234"
        with tempfile.TemporaryDirectory() as tmp:
            agent_dir = Path(tmp)
            db_path = agent_dir / "agent.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                PRAGMA user_version = 3;
                CREATE TABLE workflows (id TEXT PRIMARY KEY);
                INSERT INTO workflows (id) VALUES ('wf_valid');
                """
            )
            conn.close()

            received: list[dict[str, Any]] = []

            async def _post_msg(request: web.Request) -> web.Response:
                raw = await request.content.read()
                received.append(json.loads(raw.decode("utf-8")))
                return web.json_response({"ok": True}, status=202)

            mw = pod_tunnel_mod.create_loopback_gate_middleware(agent_key, local_port=8188, agent_dir=agent_dir)
            app = web.Application(middlewares=[mw])
            app.router.add_post("/api/agent/threads/{tid}/messages", _post_msg)

            async with TestClient(TestServer(app)) as client:
                r1 = await client.post(
                    "/api/agent/threads/new/messages",
                    headers={pod_tunnel_mod.AGENT_KEY_HEADER: agent_key},
                    json={"workflow_id": "wf_missing", "content": "ping"},
                )
                self.assertEqual(r1.status, 202)
                self.assertEqual(received[-1], {"content": "ping"})

                r2 = await client.post(
                    "/api/agent/threads/new/messages",
                    headers={pod_tunnel_mod.AGENT_KEY_HEADER: agent_key},
                    json={"workflow_id": "wf_valid", "content": "pong"},
                )
                self.assertEqual(r2.status, 202)
                self.assertEqual(received[-1], {"workflow_id": "wf_valid", "content": "pong"})

                # Large (>256 KiB) JSON payload must not trigger StreamReader high-water HttpParser.pause_reading AssertionError
                large_pad = "x" * (300 * 1024)
                r3 = await client.post(
                    "/api/agent/threads/new/messages",
                    headers={pod_tunnel_mod.AGENT_KEY_HEADER: agent_key},
                    json={"workflow_id": "wf_valid", "content": "big", "workflow_blob": large_pad},
                )
                self.assertEqual(r3.status, 202)
                self.assertEqual(len(received[-1]["workflow_blob"]), 300 * 1024)

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for MITM cert generation")
    async def test_passthrough_mode_persists_across_manager_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            agent_dir = tmp_path / "agent"
            mgr1 = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=agent_dir,
                cert_dir=tmp_path / "certs1",
                local_port=8188,
            )
            self.assertFalse(mgr1.hub.passthrough)
            mgr1.ensure_started()
            try:
                app = web.Application()
                mgr1.register_on_app(app)
                async with TestClient(TestServer(app)) as pod_client:
                    pod_origin = f"http://127.0.0.1:{pod_client.port}"
                    tc = tunnel_client_mod.LLMTunnelClient(
                        _FakeRouter(),  # type: ignore[arg-type]
                        http_origin_builder=lambda _pid, _p=7860: pod_origin,
                    )
                    await tc.start("pod1234567890", port=pod_client.port, agent_key=mgr1.agent_key)
                    for _ in range(40):
                        if tc.is_connected and mgr1.hub.is_connected:
                            break
                        await asyncio.sleep(0.05)
                    self.assertTrue(tc.is_connected)

                    await tc.sync_mode(True)
                    await asyncio.sleep(0.05)
                    self.assertTrue(mgr1.hub.passthrough)
                    await tc.stop()
            finally:
                mgr1.shutdown()

            # New manager on same agent_dir restores passthrough=True immediately on boot
            mgr2 = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=agent_dir,
                cert_dir=tmp_path / "certs2",
                local_port=8188,
            )
            self.assertTrue(mgr2.hub.passthrough)
            pod_tunnel_mod._save_passthrough_mode(agent_dir, False)
            mgr3 = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=agent_dir,
                cert_dir=tmp_path / "certs3",
                local_port=8188,
            )
            self.assertFalse(mgr3.hub.passthrough)

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for MITM cert generation")
    async def test_set_mode_drops_active_cloud_mitm_connections(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mgr = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=tmp_path / "agent",
                cert_dir=tmp_path / "certs",
                local_port=8188,
            )
            mitm_port = mgr.ensure_started()
            try:
                app = web.Application()
                mgr.register_on_app(app)
                async with TestClient(TestServer(app)) as pod_client:
                    pod_origin = f"http://127.0.0.1:{pod_client.port}"
                    tc = tunnel_client_mod.LLMTunnelClient(
                        _FakeRouter(),  # type: ignore[arg-type]
                        http_origin_builder=lambda _pid, _p=7860: pod_origin,
                    )
                    await tc.start("pod1234567890", port=pod_client.port, agent_key=mgr.agent_key)
                    for _ in range(40):
                        if tc.is_connected and mgr.hub.is_connected:
                            break
                        await asyncio.sleep(0.05)
                    self.assertTrue(tc.is_connected)

                    # Open an idle TLS keep-alive connection to cloud.comfy.org through MITM
                    reader, writer = await asyncio.open_connection("127.0.0.1", mitm_port)
                    writer.write(b"CONNECT cloud.comfy.org:443 HTTP/1.1\r\nHost: cloud.comfy.org:443\r\n\r\n")
                    await writer.drain()
                    status_line = await reader.readline()
                    self.assertIn(b"200", status_line)
                    while await reader.readline() not in (b"\r\n", b"\n", b""):
                        pass

                    ssl_ctx = ssl.create_default_context(cafile=str(mgr.mitm.ca_pem))
                    transport = writer.transport
                    protocol = writer._protocol  # type: ignore[attr-defined]
                    loop = asyncio.get_running_loop()
                    tls_transport = await loop.start_tls(
                        transport, protocol, ssl_ctx, server_hostname="cloud.comfy.org"
                    )
                    tls_writer = asyncio.StreamWriter(tls_transport, protocol, reader, loop)

                    for _ in range(20):
                        if len(mgr.mitm._cloud_tasks) >= 1:
                            break
                        await asyncio.sleep(0.02)
                    self.assertGreaterEqual(len(mgr.mitm._cloud_tasks), 1)

                    # Toggling passthrough=True must immediately drop idle keep-alive cloud connections
                    await tc.sync_mode(True)
                    await asyncio.sleep(0.05)
                    eof_data = await asyncio.wait_for(reader.read(1024), timeout=2.0)
                    self.assertEqual(eof_data, b"")
                    tls_writer.close()

                    await tc.stop()
            finally:
                mgr.shutdown()

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for MITM cert generation")
    async def test_mitm_api_user_resolves_real_identity_and_falls_back_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hub = pod_tunnel_mod.TunnelHub()
            fetch_calls: list[tuple[str, dict[str, str]]] = []

            def _fake_fetcher(host: str, hdrs: dict[str, str]) -> dict[str, Any] | None:
                fetch_calls.append((host, dict(hdrs)))
                if hdrs.get("Authorization") == "Bearer real_cloud_jwt":
                    return {"id": "usr_real_999", "email": "real@example.com", "name": "Real User"}
                return None

            mitm = pod_tunnel_mod.CloudMITMProxy(
                hub,
                tmp_path / "certs",
                upstream_user_fetcher=_fake_fetcher,
            )
            mitm_port = mitm.start()
            try:
                ssl_ctx = ssl.create_default_context(cafile=str(mitm.ca_pem))
                proxy_url = f"http://127.0.0.1:{mitm_port}"
                connector = aiohttp.TCPConnector(ssl=ssl_ctx)
                async with aiohttp.ClientSession(connector=connector) as sess:
                    # 1. Guest request without credentials -> local-user stub, no upstream call
                    async with sess.get("https://cloud.comfy.org/api/user", proxy=proxy_url) as r0:
                        self.assertEqual(r0.status, 200)
                        self.assertEqual(r0.headers.get("Connection"), "close")
                        self.assertEqual((await r0.json())["id"], "local-user")
                    self.assertEqual(len(fetch_calls), 0)

                    # Synthetic guest key before any real user -> local-user stub, no upstream call
                    async with sess.get(
                        "https://cloud.comfy.org/api/user",
                        headers={"X-Api-Key": pod_tunnel_mod.GUEST_OFFLINE_API_KEY},
                        proxy=proxy_url,
                    ) as r_guest_pre:
                        self.assertEqual(r_guest_pre.status, 200)
                        self.assertEqual((await r_guest_pre.json())["id"], "local-user")
                    self.assertEqual(len(fetch_calls), 0)

                    # 2. Request with real Authorization -> upstream identity resolved & cached
                    async with sess.get(
                        "https://api.comfy.org/api/user",
                        headers={"Authorization": "Bearer real_cloud_jwt"},
                        proxy=proxy_url,
                    ) as r1:
                        self.assertEqual(r1.status, 200)
                        self.assertEqual((await r1.json())["id"], "usr_real_999")
                    self.assertEqual(len(fetch_calls), 1)

                    async with sess.get(
                        "https://api.comfy.org/api/user",
                        headers={"Authorization": "Bearer real_cloud_jwt"},
                        proxy=proxy_url,
                    ) as r2:
                        self.assertEqual(r2.status, 200)
                        self.assertEqual((await r2.json())["id"], "usr_real_999")
                    self.assertEqual(len(fetch_calls), 1)

                    # Synthetic guest key after real user verified -> reuses usr_real_999, no upstream call
                    async with sess.get(
                        "https://cloud.comfy.org/api/user",
                        headers={"X-Api-Key": pod_tunnel_mod.GUEST_OFFLINE_API_KEY},
                        proxy=proxy_url,
                    ) as r_guest_post:
                        self.assertEqual(r_guest_post.status, 200)
                        self.assertEqual((await r_guest_post.json())["id"], "usr_real_999")
                    self.assertEqual(len(fetch_calls), 1)

                    # 3. Failing upstream lookup -> falls back cleanly to local-user
                    async with sess.get(
                        "https://cloud.comfy.org/api/user",
                        headers={"X-Api-Key": "broken_key"},
                        proxy=proxy_url,
                    ) as r3:
                        self.assertEqual(r3.status, 200)
                        self.assertEqual((await r3.json())["id"], "local-user")
                    self.assertEqual(len(fetch_calls), 2)
            finally:
                mitm.stop()

    async def test_loopback_gate_does_not_inject_guest_key_when_query_token_present(self):
        agent_key = "rp_test_agent_key_12345678901234"
        hub = pod_tunnel_mod.TunnelHub(passthrough=False)
        captured_headers: list[dict[str, str]] = []

        async def _events_handler(request: web.Request) -> web.Response:
            captured_headers.append({k.lower(): v for k, v in request.headers.items()})
            return web.json_response({"ok": True})

        mw = pod_tunnel_mod.create_loopback_gate_middleware(agent_key, local_port=8188, hub=hub)
        app = web.Application(middlewares=[mw])
        app.router.add_get("/api/agent/events", _events_handler)

        async with TestClient(TestServer(app)) as client:
            r_tok = await client.get(
                "/api/agent/events?token=real_jwt_token",
                headers={pod_tunnel_mod.AGENT_KEY_HEADER: agent_key},
            )
            self.assertEqual(r_tok.status, 200)
            self.assertNotIn("x-api-key", captured_headers[-1])

            r_anon = await client.get(
                "/api/agent/events",
                headers={pod_tunnel_mod.AGENT_KEY_HEADER: agent_key},
            )
            self.assertEqual(r_anon.status, 200)
            self.assertEqual(
                captured_headers[-1].get("x-api-key"),
                pod_tunnel_mod.GUEST_OFFLINE_API_KEY,
            )

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for MITM cert generation")
    async def test_mitm_user_profile_persists_real_owner_and_falls_back_from_api_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            agent_dir = tmp_path / "agent"
            hub = pod_tunnel_mod.TunnelHub(passthrough=False)
            calls: list[str] = []

            def _fetcher(host: str, fwd_headers: dict[str, str]):
                calls.append(host)
                # Simulate Comfy Cloud reality: api.comfy.org rejects comfyui-... API key,
                # while cloud.comfy.org returns the real signed-in account.
                if host == "api.comfy.org":
                    return None
                if host == "cloud.comfy.org" and fwd_headers.get("X-Api-Key") == "comfyui-real-key":
                    return {"id": "usr_real_123", "email": "owner@example.com"}
                return None

            mitm1 = pod_tunnel_mod.CloudMITMProxy(
                hub,
                tmp_path / "certs1",
                upstream_user_fetcher=_fetcher,
                agent_dir=agent_dir,
            )
            port1 = mitm1.start()
            try:
                ssl_ctx1 = ssl.create_default_context(cafile=str(mitm1.ca_pem))
                proxy1 = f"http://127.0.0.1:{port1}"
                async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=ssl_ctx1)) as sess:
                    # 1. Guest call before any real key resolves -> pins local-user for this process
                    r1 = await sess.get(
                        "https://cloud.comfy.org/api/user",
                        headers={"X-Api-Key": pod_tunnel_mod.GUEST_OFFLINE_API_KEY},
                        proxy=proxy1,
                    )
                    self.assertEqual((await r1.json())["id"], "local-user")

                    # 2. Real key via api.comfy.org -> falls back to cloud.comfy.org, persists usr_real_123
                    #    on disk for next restart, yet keeps returning local-user consistently for this process.
                    r2 = await sess.get(
                        "https://api.comfy.org/api/user",
                        headers={"X-Api-Key": "comfyui-real-key"},
                        proxy=proxy1,
                    )
                    self.assertEqual((await r2.json())["id"], "local-user")

                    # 3. Cached lookup for the real key must still return pinned local-user
                    r2_cached = await sess.get(
                        "https://api.comfy.org/api/user",
                        headers={"X-Api-Key": "comfyui-real-key"},
                        proxy=proxy1,
                    )
                    self.assertEqual((await r2_cached.json())["id"], "local-user")
                self.assertIn("api.comfy.org", calls)
                self.assertIn("cloud.comfy.org", calls)
            finally:
                mitm1.stop()

            # 4. After pod/ComfyUI reboot, fresh CloudMITMProxy seeds _last_real_user_profile from disk,
            #    so BOTH synthetic guest calls and failing/unverified headers immediately resolve usr_real_123.
            mitm2 = pod_tunnel_mod.CloudMITMProxy(
                hub,
                tmp_path / "certs2",
                upstream_user_fetcher=_fetcher,
                agent_dir=agent_dir,
            )
            port2 = mitm2.start()
            try:
                ssl_ctx2 = ssl.create_default_context(cafile=str(mitm2.ca_pem))
                proxy2 = f"http://127.0.0.1:{port2}"
                async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=ssl_ctx2)) as sess2:
                    r_broken = await sess2.get(
                        "https://cloud.comfy.org/api/user",
                        headers={"X-Api-Key": "broken_key"},
                        proxy=proxy2,
                    )
                    self.assertEqual((await r_broken.json())["id"], "usr_real_123")

                    r_guest = await sess2.get(
                        "https://cloud.comfy.org/api/user",
                        headers={"X-Api-Key": pod_tunnel_mod.GUEST_OFFLINE_API_KEY},
                        proxy=proxy2,
                    )
                    self.assertEqual((await r_guest.json())["id"], "usr_real_123")
            finally:
                mitm2.stop()

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for MITM cert generation")
    async def test_set_mode_toggle_restarts_agent_only_when_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            restarts: list[str] = []

            mgr = pod_tunnel_mod.PodAgentTunnelManager(
                agent_dir=tmp_path / "agent",
                cert_dir=tmp_path / "certs",
                local_port=8188,
            )
            mgr.schedule_agent_restart = lambda reason="": restarts.append(reason) or True  # type: ignore[method-assign]
            mgr.ensure_started()
            try:
                app = web.Application()
                mgr.register_on_app(app)
                async with TestClient(TestServer(app)) as pod_client:
                    pod_origin = f"http://127.0.0.1:{pod_client.port}"
                    tc = tunnel_client_mod.LLMTunnelClient(
                        _FakeRouter(),  # type: ignore[arg-type]
                        http_origin_builder=lambda _pid, _p=7860: pod_origin,
                    )
                    await tc.start("pod1234567890", port=pod_client.port, agent_key=mgr.agent_key)
                    for _ in range(40):
                        if tc.is_connected and mgr.hub.is_connected:
                            break
                        await asyncio.sleep(0.05)

                    # Initial passthrough=False; syncing False should not restart
                    await tc.sync_mode(False)
                    await asyncio.sleep(0.05)
                    self.assertEqual(restarts, [])

                    # Flipping False -> True must schedule comfy-agent restart
                    await tc.sync_mode(True)
                    await asyncio.sleep(0.05)
                    self.assertEqual(len(restarts), 1)

                    # Repeating True -> True must not restart again
                    await tc.sync_mode(True)
                    await asyncio.sleep(0.05)
                    self.assertEqual(len(restarts), 1)

                    await tc.stop()
            finally:
                mgr.shutdown()

    async def test_agent_key_wait_and_refresh_route_prevent_empty_header_race(self):
        proxy_mod = sys.modules["runpod_desktop_pkg.proxy"]
        bridge_mod = sys.modules["runpod_desktop_pkg.bridge_api"]

        class _SlowKeyExecutor:
            async def execute(self, pod_id: str, command: str, cwd: str = "/workspace", timeout_s: float = 30.0):
                await asyncio.sleep(0.15)
                return {"ok": True, "output": "__RP_KEY__:rp_waited_key_1234567890123456"}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app_upstream = web.Application()
            seen_keys: list[str] = []

            async def _agent_threads(request: web.Request) -> web.Response:
                seen_keys.append(request.headers.get("X-RP-Agent-Key", ""))
                return web.json_response({"threads": []})

            async def _status_ok(_request: web.Request) -> web.Response:
                return web.json_response({"ok": True, "version": cloud_mgr_mod.POD_TUNNEL_VERSION})

            app_upstream.router.add_get("/api/agent/threads", _agent_threads)
            app_upstream.router.add_get("/__rp_llm_tunnel/status", _status_ok)

            async with TestClient(TestServer(app_upstream)) as upstream_client:
                pod_origin = f"http://127.0.0.1:{upstream_client.port}"
                mgr = cloud_mgr_mod.CloudAgentManager(
                    pod_executor=_SlowKeyExecutor(),  # type: ignore[arg-type]
                    http_origin_builder=lambda _pid, _p=7860: pod_origin,
                    config_path=tmp_path / "cfg.json",
                    chat_db_path=tmp_path / "chat.db",
                )
                mgr._probe_status = lambda *_a, **_kw: asyncio.sleep(0, result=(200, {"version": cloud_mgr_mod.POD_TUNNEL_VERSION, "mitmPort": 0}))  # type: ignore[method-assign]
                mgr.tunnel_client.start = lambda *_a, **_kw: asyncio.sleep(0)  # type: ignore[method-assign]

                proxy = proxy_mod.PodProxy(
                    http_origin_builder=lambda _pid, _p=7860: pod_origin,
                    agent_key_provider=mgr.get_agent_key,
                    agent_key_waiter=mgr.wait_for_agent_key,
                )
                proxy._ext_cache["/extensions/test.js"] = ({}, b"console.log(1)", "")
                api = bridge_mod.BridgeAPI(
                    config_path=tmp_path / "cfg.json",
                    cloud_agent_manager=mgr,
                    pod_proxy=proxy,
                )
                mw, _, _ = PKG.create_bridge_middleware(
                    bridge_api=api,
                    pod_proxy=proxy,
                    cloud_agent_manager=mgr,
                )
                api.state.mode = "remote"
                api.state.active_pod = {"podId": "abc123def456", "port": upstream_client.port, "token": ""}

                local_app = web.Application(middlewares=[mw])
                try:
                    async with TestClient(TestServer(local_app)) as local_client:
                        mgr.start_for_pod("abc123def456", port=upstream_client.port)
                        self.assertEqual(mgr.get_agent_key(), "")

                        # Proxy request arriving while _ensure_pod_key is in flight must wait and inject key
                        resp = await local_client.get("/api/agent/threads")
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(seen_keys[-1], "rp_waited_key_1234567890123456")

                        # POST /__rp_bridge/agent/refresh clears extension cache and keeps cached key on same pod
                        ref_resp = await local_client.post("/__rp_bridge/agent/refresh")
                        self.assertEqual(ref_resp.status, 200)
                        ref_data = await ref_resp.json()
                        self.assertTrue(ref_data["ok"])
                        self.assertTrue(ref_data["refreshed"])
                        self.assertEqual(proxy._ext_cache, {})
                        self.assertEqual(mgr.get_agent_key(), "rp_waited_key_1234567890123456")
                finally:
                    await mgr.disconnect()
                    await mgr.chat_sync.shutdown()
                    await api.client.close()
                    await proxy.close()

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for MITM cert generation")
    async def test_schedule_agent_restart_resets_single_use_host_supervisor(self):
        import threading
        import types

        class _SingleUseFakeHost:
            def __init__(self) -> None:
                self._stopping = threading.Event()
                self._thread: Any = None
                self._handle: Any = object()
                self._upstream: Any = (41115, "tok")
                self._state: dict[str, Any] = {"state": "ready", "reason": None}

            def _set(self, **fields: Any) -> None:
                self._state.update(fields)

            def status(self) -> dict[str, Any]:
                return dict(self._state)

            def start(self, *, comfy_url: str, comfy_path: str, logger: Any, on_change=None) -> None:
                # Real comfy_agent/host.py bails out if _thread is non-None!
                if self._thread is not None:
                    return

                def _sup() -> None:
                    # Real _supervise() exits immediately if _stopping is set!
                    if self._stopping.is_set():
                        self._set(state="failed", reason="stopped")
                        return
                    self._handle = object()
                    self._upstream = (41116, "tok2")
                    self._set(state="ready", reason=None)
                    if on_change:
                        on_change()

                self._thread = threading.Thread(target=_sup, daemon=True)
                self._thread.start()

            def stop(self) -> None:
                self._stopping.set()
                self._upstream = None
                t = self._thread
                if t is not None and t.is_alive():
                    t.join(timeout=1.0)
                # Note: real host.stop() leaves self._thread set to the finished thread & _stopping set!
                self._set(state="failed", reason="stopped")

        fake_host = _SingleUseFakeHost()
        # Simulate an initial running supervisor thread
        dead_initial = threading.Thread(target=lambda: None, daemon=True)
        dead_initial.start()
        dead_initial.join()
        fake_host._thread = dead_initial

        started_calls: list[tuple[str, str, int]] = []
        fake_loop = asyncio.get_running_loop()

        fake_agent_host_mod = types.ModuleType("app.agent_host")
        fake_agent_host_mod._host = fake_host  # type: ignore[attr-defined]
        fake_agent_host_mod._failure = None  # type: ignore[attr-defined]
        fake_agent_host_mod._publish_flag = lambda: fake_host.status()  # type: ignore[attr-defined]
        fake_agent_host_mod.stop = fake_host.stop  # type: ignore[attr-defined]

        def _start(srv, scheme: str, addr: str, port: int) -> None:
            started_calls.append((scheme, addr, port))
            fake_host.start(comfy_url=f"{scheme}://{addr}:{port}", comfy_path="/workspace/ComfyUI", logger=None)

        fake_agent_host_mod.start = _start  # type: ignore[attr-defined]

        fake_app_pkg = types.ModuleType("app")
        fake_app_pkg.agent_host = fake_agent_host_mod  # type: ignore[attr-defined]

        fake_srv = types.SimpleNamespace(port=8188, loop=fake_loop)
        fake_server_mod = types.ModuleType("server")
        fake_server_mod.PromptServer = types.SimpleNamespace(instance=fake_srv)  # type: ignore[attr-defined]

        saved_mods = {k: sys.modules.get(k) for k in ("app", "app.agent_host", "server")}
        sys.modules["app"] = fake_app_pkg
        sys.modules["app.agent_host"] = fake_agent_host_mod
        sys.modules["server"] = fake_server_mod

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                mgr = pod_tunnel_mod.PodAgentTunnelManager(
                    agent_dir=tmp_path / "agent",
                    cert_dir=tmp_path / "certs",
                    local_port=8188,
                )
                try:
                    ok = mgr.schedule_agent_restart("passthrough mode toggled")
                    self.assertTrue(ok)
                    for _ in range(40):
                        if started_calls and fake_host.status().get("state") == "ready":
                            break
                        await asyncio.sleep(0.05)

                    self.assertEqual(started_calls, [("http", "127.0.0.1", 8188)])
                    self.assertFalse(fake_host._stopping.is_set())
                    self.assertEqual(fake_host.status().get("state"), "ready")
                finally:
                    mgr.shutdown()
        finally:
            for k, orig in saved_mods.items():
                if orig is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = orig


if __name__ == "__main__":
    unittest.main()
