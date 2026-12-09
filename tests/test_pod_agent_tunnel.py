"""Tests for pod_agent_tunnel.py: parity, loopback gate HTTP/WS, and MITM WS LLM tunnel."""

from __future__ import annotations

import asyncio
import importlib.util
import json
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
POD_TUNNEL_FILE = Path("/Users/jnx/Documents/GitHub/130/custom_nodes/ComfyUI-Web-Terminal/pod_agent_tunnel.py")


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


if __name__ == "__main__":
    unittest.main()
