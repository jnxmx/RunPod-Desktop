"""Tests for Desktop LLM Router, clean subprocess env, BridgeAPI LLM endpoints, and Proxy routing."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


PKG = _load_package()
config_mod = sys.modules["runpod_desktop_pkg.config"]
sse_mod = sys.modules["runpod_desktop_pkg.llm_providers.anthropic_sse"]
agy_mod = sys.modules["runpod_desktop_pkg.llm_providers.agy_cli"]
codex_mod = sys.modules["runpod_desktop_pkg.llm_providers.codex_oauth"]
local_oai_mod = sys.modules["runpod_desktop_pkg.llm_providers.local_openai"]
opencode_mod = sys.modules["runpod_desktop_pkg.llm_providers.opencode_cli"]
router_mod = sys.modules["runpod_desktop_pkg.llm_providers.router"]
bridge_api_mod = sys.modules["runpod_desktop_pkg.bridge_api"]
cloud_mgr_mod = sys.modules["runpod_desktop_pkg.cloud_agent_manager"]
proxy_mod = sys.modules["runpod_desktop_pkg.proxy"]


class LLMConfigAndSSETests(unittest.TestCase):
    def test_sanitize_and_persist_agent_llm(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            saved = config_mod.save_config(
                {"agent_llm": {"provider": "CLAUDE", "model": "claude-sonnet-4-5", "reasoning": "HIGH"}},
                config_path=cfg_path,
            )
            self.assertEqual(
                saved["agent_llm"],
                {"provider": "claude", "model": "claude-sonnet-4-5", "reasoning": "high"},
            )
            loaded = config_mod.load_config(cfg_path)
            self.assertEqual(
                loaded["agent_llm"],
                {"provider": "claude", "model": "claude-sonnet-4-5", "reasoning": "high"},
            )

            fallback = config_mod.sanitize_agent_llm(
                {"provider": "unknown_vendor", "model": 123, "reasoning": "invalid"}
            )
            self.assertEqual(fallback, {"provider": "codex", "model": "", "reasoning": ""})

    def test_clean_subprocess_env_scrubs_api_keys(self):
        with mock.patch.dict(
            os.environ,
            {
                "ANTHROPIC_API_KEY": "sk-ant-secret",
                "OPENAI_API_KEY": "sk-openai-secret",
                "RUNPOD_API_KEY": "rpa_secret",
                "COMFY_API_KEY": "comfy_secret",
                "AG_LS_PROXY": "http://127.0.0.1:53129",
                "HOME": str(Path.home()),
            },
            clear=False,
        ):
            env = sse_mod.build_clean_subprocess_env()
            for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "RUNPOD_API_KEY", "COMFY_API_KEY", "AG_LS_PROXY"):
                self.assertNotIn(k, env)

    def test_stream_emitter_and_tool_call_parser(self):
        emitter = sse_mod.AnthropicStreamEmitter(model="codex-test")
        frames = []
        frames.extend(emitter.emit_text_delta("Checking workflow... "))
        frames.extend(emitter.emit_tool_use_complete("get_workflow", {"include_values": True}, tool_id="call_1"))
        frames.extend(emitter.finish())
        joined = "".join(frames)
        self.assertIn("event: message_start", joined)
        self.assertIn('"type": "tool_use"', joined)
        self.assertIn('"stop_reason": "tool_use"', joined)
        self.assertIn("event: message_stop", joined)

        parsed = sse_mod.parse_cli_tool_calls(
            'Before text <comfy_tool_call>{"name": "list_nodes", "input": {"limit": 5}}</comfy_tool_call> After text'
        )
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0], {"type": "text", "text": "Before text"})
        self.assertEqual(parsed[1]["type"], "tool_use")
        self.assertEqual(parsed[1]["name"], "list_nodes")
        self.assertEqual(parsed[1]["input"], {"limit": 5})
        self.assertEqual(parsed[2], {"type": "text", "text": "After text"})

    def test_fast_title_generation_avoids_backend_call(self):
        body = {
            "model": "claude-haiku-4-5",
            "stream": False,
            "system": "Generate a concise 3-5 word title for this conversation.",
            "messages": [{"role": "user", "content": "Fix my SDXL latent upscale workflow connections"}],
        }
        self.assertTrue(sse_mod.is_title_generation_request(body))
        title = sse_mod.generate_fast_title(body)
        self.assertIn("Fix my SDXL", title)

    def test_stage_and_forward_tool_result_images_across_providers(self):
        tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        body = {
            "model": "claude-sonnet-4-5",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect input and tool render"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": tiny_png_b64}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "call_img_1", "name": "view_image", "input": {"idx": 0}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_img_1",
                            "content": [
                                {"type": "text", "text": "Frame 0 rendered"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": tiny_png_b64}},
                            ],
                        }
                    ],
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            staged = sse_mod.stage_turn_images(body, Path(tmp))
            self.assertEqual(len(staged), 2)
            for p in staged.values():
                self.assertTrue(p.is_file())
            prompt = sse_mod.build_cli_prompt(body, staged_images=staged, can_read_staged_files=True)
            self.assertIn("Attached Image file path", prompt)
            self.assertIn("Tool Result Image file path", prompt)
            self.assertNotIn("[image result]", prompt)
            for p in staged.values():
                self.assertIn(str(p), prompt)

        codex_payload = codex_mod._anthropic_to_responses_payload(body, "gpt-5.6-luna", reasoning="high")
        self.assertEqual(codex_payload.get("reasoning"), {"effort": "high"})
        fc_outs = [it for it in codex_payload["input"] if it.get("type") == "function_call_output"]
        self.assertEqual(len(fc_outs), 1)
        self.assertNotIn(tiny_png_b64, fc_outs[0]["output"])
        codex_img_msgs = [
            it
            for it in codex_payload["input"]
            if it.get("type") == "message"
            and isinstance(it.get("content"), list)
            and any(c.get("type") == "input_image" for c in it["content"])
        ]
        self.assertEqual(len(codex_img_msgs), 2)
        self.assertIn(tiny_png_b64, codex_img_msgs[1]["content"][1]["image_url"])

        oai_payload = local_oai_mod._anthropic_to_chat_completions(body, "qwen2.5-vl")
        tool_msgs = [m for m in oai_payload["messages"] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertNotIn(tiny_png_b64, tool_msgs[0]["content"])
        oai_img_msgs = [
            m
            for m in oai_payload["messages"]
            if m.get("role") == "user"
            and isinstance(m.get("content"), list)
            and any(c.get("type") == "image_url" for c in m["content"])
        ]
        self.assertEqual(len(oai_img_msgs), 2)
        self.assertIn(tiny_png_b64, oai_img_msgs[1]["content"][1]["image_url"]["url"])

    def test_probe_codex_readiness_rejects_expired_session(self):
        import base64
        import time

        def _make_jwt(exp: float) -> str:
            hdr = base64.urlsafe_b64encode(b'{"alg":"RS256","typ":"JWT"}').rstrip(b"=").decode("ascii")
            payload = base64.urlsafe_b64encode(json.dumps({"exp": int(exp)}).encode()).rstrip(b"=").decode("ascii")
            return f"{hdr}.{payload}.sig"

        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "auth.json"
            with mock.patch.dict(os.environ, {"CODEX_HOME": tmp}, clear=False):
                # 30-day expired token even with refresh_token -> not ready
                auth_file.write_text(
                    json.dumps(
                        {
                            "tokens": {
                                "access_token": _make_jwt(time.time() - 30 * 86400),
                                "refresh_token": "rt_stale",
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                expired = codex_mod.probe_codex_readiness()
                self.assertFalse(expired["ready"])
                self.assertIn("expired", expired["reason"].lower())

                # Valid token expiring in 1 hour -> ready
                auth_file.write_text(
                    json.dumps(
                        {
                            "tokens": {
                                "access_token": _make_jwt(time.time() + 3600),
                                "refresh_token": "rt_ok",
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                fresh = codex_mod.probe_codex_readiness()
                self.assertTrue(fresh["ready"])

    def test_build_cli_prompt_compacts_large_comfy_payload_and_preserves_user_request(self):
        verbose_tools = [
            {
                "name": f"comfy_tool_{i}",
                "description": ("Very detailed tool documentation explaining every edge case. " * 25).strip(),
                "input_schema": {
                    "type": "object",
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "title": f"ToolInput{i}",
                    "description": "Top level verbose schema doc " * 10,
                    "additionalProperties": False,
                    "required": ["node_id"],
                    "properties": {
                        "node_id": {"type": "string", "description": "Verbose field description " * 20},
                        "title": {"type": "string", "title": "Title field", "description": "Field named title"},
                        "values": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "description": "Verbose item description " * 15,
                                "properties": {"k": {"type": "string", "examples": ["a", "b"]}},
                            },
                        },
                    },
                },
            }
            for i in range(40)
        ]
        target_request = "усиль описание в промпте того что зрачки белые"
        body = {
            "system": ("System rule: inspect ComfyUI workflow JSON carefully.\n" * 3500),
            "tools": verbose_tools,
            "messages": [
                {"role": "user", "content": "тест"},
                {"role": "assistant", "content": "Готов помочь."},
                {"role": "user", "content": target_request},
            ],
        }
        full_prompt = sse_mod.build_cli_prompt(body)
        self.assertGreater(len(full_prompt), 280_000)

        budgeted = sse_mod.build_cli_prompt(body, max_chars=110_000)
        self.assertLessEqual(len(budgeted), 110_000)
        self.assertIn(target_request, budgeted)
        self.assertIn("comfy_tool_0", budgeted)
        self.assertIn("comfy_tool_39", budgeted)
        self.assertIn('"node_id"', budgeted)
        self.assertIn('"title"', budgeted)
        self.assertIn('"required":["node_id"]', budgeted)


class AgyCliTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_agy_turn_passes_effort_and_budgeted_prompt(self):
        captured: dict[str, object] = {}

        class _FakeProc:
            returncode = 0

            async def communicate(self):
                return b"Done updating prompt.", b""

            def kill(self):
                pass

            async def wait(self):
                return 0

        async def _fake_exec(*args, **_kwargs):
            captured["args"] = list(args)
            return _FakeProc()

        body = {
            "system": "System instruction " * 15_000,
            "tools": [],
            "messages": [{"role": "user", "content": "усиль описание в промпте того что зрачки белые"}],
        }
        with mock.patch.dict(os.environ, {"COMFY_AGY_DISABLE_ACP": "1"}, clear=False), mock.patch.object(
            agy_mod, "resolve_agy_bin", return_value="/usr/local/bin/agy"
        ), mock.patch.object(
            agy_mod,
            "list_agy_models",
            return_value=[{"id": "gemini-4-hydrogen-low", "label": "Gemini 4 Hydrogen (Low)"}],
        ), mock.patch.object(agy_mod.asyncio, "create_subprocess_exec", side_effect=_fake_exec):
            chunks = [chunk async for chunk in agy_mod.stream_agy_turn(body, model="gemini-4-hydrogen-low", reasoning="low")]

        args = captured["args"]
        self.assertIsInstance(args, list)
        self.assertNotIn("--effort", args)
        self.assertIn("--model", args)
        self.assertEqual(args[args.index("--model") + 1], "gemini-4-hydrogen-low")
        prompt_idx = args.index("-p")
        prompt_arg = args[prompt_idx + 1]
        expected_budget = 110_000 if os.name == "nt" else 400_000
        self.assertLessEqual(len(prompt_arg), expected_budget)
        self.assertIn("усиль описание в промпте того что зрачки белые", prompt_arg)
        self.assertTrue(any("Done updating prompt." in c for c in chunks))


class BridgeAndProxyRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_bridge_llm_endpoints_and_static_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            mgr = cloud_mgr_mod.CloudAgentManager(config_path=cfg_path)
            api = bridge_api_mod.BridgeAPI(config_path=cfg_path, cloud_agent_manager=mgr)
            mw, _, _ = PKG.create_bridge_middleware(bridge_api=api, cloud_agent_manager=mgr)

            async def _dummy_handler(_req):
                return web.json_response({"agent": {"state": "ready"}, "workflows": True})

            app = web.Application(middlewares=[mw])
            app.router.add_get("/features", _dummy_handler)

            async with TestClient(TestServer(app)) as client:
                # 1) Deployer mode blocks /api/agent/* and strips "agent" from /features
                res_agent = await client.get("/api/agent/threads")
                self.assertEqual(res_agent.status, 404)

                res_feat = await client.get("/features")
                feat_json = await res_feat.json()
                self.assertNotIn("agent", feat_json)

                # 2) Static auth + model selector scripts served
                for script in ("guest_auth.js", "agent_model_selector.js", "topbar.js"):
                    res_js = await client.get(f"/__rp_bridge/{script}")
                    self.assertEqual(res_js.status, 200)
                    self.assertIn("javascript", res_js.headers.get("Content-Type", ""))
                    if script == "agent_model_selector.js":
                        js_txt = await res_js.text()
                        self.assertIn("model-run-chevron", js_txt)
                        self.assertIn("run-mode-chevron", js_txt)

                # 3) Provider discovery & selection
                res_prov = await client.get("/__rp_bridge/llm/providers")
                self.assertEqual(res_prov.status, 200)
                pdata = await res_prov.json()
                self.assertTrue(pdata["ok"])
                self.assertEqual(len(pdata["providers"]), 6)
                for prov in pdata["providers"]:
                    self.assertIsInstance(prov.get("ready"), bool)
                    self.assertIsInstance(prov.get("models"), list)
                    for model_item in prov["models"]:
                        self.assertIsInstance(model_item, dict)
                        self.assertIn("id", model_item)
                        self.assertIn("label", model_item)

                res_sel = await client.post(
                    "/__rp_bridge/llm/select",
                    json={"provider": "antigravity", "model": "gemini-3-pro", "reasoning": "high"},
                )
                self.assertEqual(res_sel.status, 200)
                sdata = await res_sel.json()
                self.assertEqual(
                    sdata["selected"],
                    {"provider": "antigravity", "model": "gemini-3-pro", "reasoning": "high"},
                )

                # 4) Cloud agent status endpoint
                res_st = await client.get("/__rp_bridge/cloud_agent/status")
                self.assertEqual(res_st.status, 200)
                st_json = await res_st.json()
                self.assertEqual(st_json["agent"]["state"], "idle")

    async def test_proxy_html_injection_and_ws_agent_headers(self):
        captured: dict[str, str] = {}

        async def _pod_http(request: web.Request) -> web.Response:
            if request.path == "/":
                return web.Response(
                    text="<html><head><title>Pod</title></head><body><div>UI</div></body></html>",
                    content_type="text/html",
                )
            captured["http_key"] = request.headers.get("X-RP-Agent-Key", "")
            return web.Response(
                text='data: {"type":"ping"}\n\n',
                content_type="text/event-stream",
            )

        async def _pod_ws(request: web.Request) -> web.StreamResponse:
            captured["ws_key"] = request.headers.get("X-RP-Agent-Key", "")
            captured["ws_auth"] = request.headers.get("Authorization", "")
            captured["ws_apikey"] = request.headers.get("X-API-KEY", "")
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_str('{"type":"agent_turn_completed"}')
            await ws.close()
            return ws

        upstream = web.Application()
        upstream.router.add_get("/", _pod_http)
        upstream.router.add_post("/api/agent/threads/1/messages", _pod_http)
        upstream.router.add_get("/api/agent/events", _pod_ws)

        async with TestClient(TestServer(upstream)) as up_client:
            origin = f"http://127.0.0.1:{up_client.port}"
            ws_origin = f"ws://127.0.0.1:{up_client.port}"
            activity_paths: list[str] = []
            proxy = proxy_mod.PodProxy(
                http_origin_builder=lambda _pid, _port=7860: origin,
                ws_origin_builder=lambda _pid, _port=7860: ws_origin,
                agent_key_provider=lambda: "secret_agent_key_1234567890",
                on_agent_turn_activity=lambda p: activity_paths.append(p),
            )

            proxy_app = web.Application()

            async def _h(req: web.Request) -> web.StreamResponse:
                if req.headers.get("Upgrade", "").lower() == "websocket":
                    return await proxy.handle_ws_proxy(req, "abc123def456", port=8188, token="pod_tok")
                return await proxy.handle_http_proxy(req, "abc123def456", port=8188, token="pod_tok")

            proxy_app.router.add_route("*", "/{tail:.*}", _h)

            async with TestClient(TestServer(proxy_app)) as p_client:
                # HTML injection: guest_auth.js after <head>, selector + topbar before </body>
                html_res = await p_client.get("/")
                html_txt = await html_res.text()
                self.assertIn('<script src="/__rp_bridge/guest_auth.js"></script>', html_txt)
                self.assertIn('<script src="/__rp_bridge/agent_model_selector.js"></script>', html_txt)
                self.assertLess(
                    html_txt.index("guest_auth.js"),
                    html_txt.index("<title>Pod</title>"),
                )
                self.assertLess(
                    html_txt.index("agent_model_selector.js"),
                    html_txt.index("</body>"),
                )

                # Agent HTTP POST injects X-RP-Agent-Key and records activity
                sse_res = await p_client.post("/api/agent/threads/1/messages", json={"text": "hi"})
                sse_body = await sse_res.text()
                self.assertEqual(sse_res.status, 200)
                self.assertIn("data:", sse_body)
                self.assertEqual(captured["http_key"], "secret_agent_key_1234567890")
                self.assertIn("/api/agent/threads/1/messages", activity_paths)

                # Agent WS preserves Authorization, X-API-KEY and injects X-RP-Agent-Key
                async with p_client.ws_connect(
                    "/api/agent/events",
                    headers={"Authorization": "Bearer user_jwt", "X-API-KEY": "comfy_key_xyz"},
                ) as ws:
                    msg = await ws.receive_str()
                    self.assertIn("agent_turn_completed", msg)
                self.assertEqual(captured["ws_key"], "secret_agent_key_1234567890")
                self.assertEqual(captured["ws_auth"], "Bearer user_jwt")
                self.assertEqual(captured["ws_apikey"], "comfy_key_xyz")
                self.assertIn("/api/agent/events", activity_paths)

            await proxy.close()

    def test_patch_desktop_host_session_js_allows_guest_fallback(self):
        snippet = (
            "function toSession(e){if(e.status===`disabled`)return{status:`inactive`};"
            "if(e.status===`signed_out`)return{status:`signed_out`};"
            "return{status:`signed_in`,user:{id:e.userId}}}"
        ).encode("utf-8")
        patched = proxy_mod._patch_desktop_host_session_js(snippet, "")
        self.assertIsNotNone(patched)
        assert patched is not None
        txt = patched.decode("utf-8")
        self.assertIn("window.__rpGuestAuthInstalled?{status:\"inactive\"}:{status:\"signed_out\"}", txt)
        self.assertIn("return{status:`signed_in`,user:{id:e.userId}}", txt)

    async def test_extensions_prefetch_and_ram_cache(self):
        hits = {"ext_a": 0, "ext_b": 0}

        async def _up(request: web.Request) -> web.Response:
            if request.path == "/api/extensions":
                return web.json_response(["/extensions/a.js", "/extensions/b.js"])
            if request.path == "/extensions/a.js":
                hits["ext_a"] += 1
                return web.Response(text="console.log('a');", content_type="application/javascript")
            if request.path == "/extensions/b.js":
                hits["ext_b"] += 1
                return web.Response(text="console.log('b');", content_type="application/javascript")
            return web.Response(status=404)

        up_app = web.Application()
        up_app.router.add_get("/{tail:.*}", _up)

        async with TestClient(TestServer(up_app)) as up_client:
            origin = f"http://127.0.0.1:{up_client.port}"
            proxy = proxy_mod.PodProxy(
                http_origin_builder=lambda _pid, _port=7860: origin,
                ws_origin_builder=lambda _pid, _port=7860: origin.replace("http", "ws"),
            )
            p_app = web.Application()
            p_app.router.add_get(
                "/{tail:.*}",
                lambda r: proxy.handle_http_proxy(r, "abc123def456", port=up_client.port),
            )
            async with TestClient(TestServer(p_app)) as p_client:
                res_list = await p_client.get("/api/extensions")
                self.assertEqual(res_list.status, 200)
                await asyncio.sleep(0.15)
                self.assertEqual(hits["ext_a"], 1)
                self.assertEqual(hits["ext_b"], 1)

                r1 = await p_client.get("/extensions/a.js")
                r2 = await p_client.get("/extensions/b.js")
                self.assertEqual(await r1.text(), "console.log('a');")
                self.assertEqual(await r2.text(), "console.log('b');")
                self.assertIn("max-age=3600", r1.headers.get("Cache-Control", ""))
                # Served from RAM cache without additional upstream hits
                self.assertEqual(hits["ext_a"], 1)
                self.assertEqual(hits["ext_b"], 1)
            await proxy.close()

    async def test_boot_warmup_subgraphs_and_i18n_ram_cache(self):
        hits = {"i18n": 0, "sub1": 0, "ext1": 0, "asset1": 0}

        async def _up(request: web.Request) -> web.Response:
            if request.path == "/":
                return web.Response(text="<html><head></head><body>ok</body></html>", content_type="text/html")
            if request.path == "/api/i18n":
                hits["i18n"] += 1
                return web.json_response({"hello": "world"})
            if request.path == "/api/extensions":
                return web.json_response(["/extensions/boot_ext.js"])
            if request.path == "/extensions/boot_ext.js":
                hits["ext1"] += 1
                return web.Response(text="console.log('boot');", content_type="application/javascript")
            if request.path == "/api/global_subgraphs":
                return web.json_response({"deadbeef01": {"name": "Sub1"}})
            if request.path == "/api/global_subgraphs/deadbeef01":
                hits["sub1"] += 1
                return web.json_response({"id": "deadbeef01", "nodes": []})
            if request.path == "/assets/app-1234.js":
                hits["asset1"] += 1
                return web.Response(text="export const x=1;", content_type="application/javascript")
            return web.Response(status=404)

        up_app = web.Application()
        up_app.router.add_get("/{tail:.*}", _up)

        async with TestClient(TestServer(up_app)) as up_client:
            origin = f"http://127.0.0.1:{up_client.port}"
            proxy = proxy_mod.PodProxy(
                http_origin_builder=lambda _pid, _port=7860: origin,
                ws_origin_builder=lambda _pid, _port=7860: origin.replace("http", "ws"),
            )
            p_app = web.Application()
            p_app.router.add_get(
                "/{tail:.*}",
                lambda r: proxy.handle_http_proxy(r, "abc123def456", port=up_client.port),
            )
            async with TestClient(TestServer(p_app)) as p_client:
                # GET / triggers background boot warmup for /api/i18n, /extensions/*, and /api/global_subgraphs/*
                r_root = await p_client.get("/")
                self.assertEqual(r_root.status, 200)
                await asyncio.sleep(0.2)

                self.assertEqual(hits["i18n"], 1)
                self.assertEqual(hits["ext1"], 1)
                self.assertEqual(hits["sub1"], 1)

                r_i18n = await p_client.get("/api/i18n")
                r_sub = await p_client.get("/api/global_subgraphs/deadbeef01")
                r_ext = await p_client.get("/extensions/boot_ext.js")
                self.assertEqual(r_i18n.status, 200)
                self.assertEqual(r_sub.status, 200)
                self.assertEqual(r_ext.status, 200)
                self.assertIn("max-age=300", r_i18n.headers.get("Cache-Control", ""))
                self.assertIn("max-age=3600", r_sub.headers.get("Cache-Control", ""))
                self.assertIn("max-age=3600", r_ext.headers.get("Cache-Control", ""))

                # Asset is cached on first GET and served from RAM on second GET
                r_a1 = await p_client.get("/assets/app-1234.js")
                r_a2 = await p_client.get("/assets/app-1234.js")
                self.assertEqual(await r_a2.text(), "export const x=1;")
                self.assertIn("max-age=86400", r_a1.headers.get("Cache-Control", ""))

                # Zero extra upstream hits for warmed endpoints
                self.assertEqual(hits["i18n"], 1)
                self.assertEqual(hits["ext1"], 1)
                self.assertEqual(hits["sub1"], 1)
                self.assertEqual(hits["asset1"], 1)
            await proxy.close()

    async def test_ram_cache_rejects_502_html_for_js_css_and_recovers(self):
        pod_ready = {"ready": False}
        hits = {"js": 0, "ext": 0, "i18n": 0}

        async def _up(request: web.Request) -> web.Response:
            if request.path == "/assets/main-abc.js":
                hits["js"] += 1
                if not pod_ready["ready"]:
                    return web.Response(text="<html>502 wait page</html>", content_type="text/html")
                return web.Response(text="console.log('main');", content_type="application/javascript")
            if request.path == "/extensions/mod.js":
                hits["ext"] += 1
                if not pod_ready["ready"]:
                    return web.Response(text="<html>502 wait page</html>", content_type="text/html")
                return web.Response(text="console.log('ext');", content_type="application/javascript")
            if request.path == "/api/i18n":
                hits["i18n"] += 1
                if not pod_ready["ready"]:
                    return web.Response(text="<html>502 wait page</html>", content_type="text/html")
                return web.json_response({"ok": True})
            return web.Response(status=404)

        up_app = web.Application()
        up_app.router.add_get("/{tail:.*}", _up)

        async with TestClient(TestServer(up_app)) as up_client:
            origin = f"http://127.0.0.1:{up_client.port}"
            proxy = proxy_mod.PodProxy(
                http_origin_builder=lambda _pid, _port=7860: origin,
                ws_origin_builder=lambda _pid, _port=7860: origin.replace("http", "ws"),
            )
            p_app = web.Application()
            p_app.router.add_get(
                "/{tail:.*}",
                lambda r: proxy.handle_http_proxy(r, "abc123def456", port=up_client.port),
            )
            async with TestClient(TestServer(p_app)) as p_client:
                # Pod still booting -> upstream returns 200 text/html wait page -> proxy returns 503 and does NOT cache
                for path in ("/assets/main-abc.js", "/extensions/mod.js", "/api/i18n"):
                    res = await p_client.get(path)
                    self.assertEqual(res.status, 503)
                    self.assertEqual(res.headers.get("Cache-Control"), "no-store")
                    self.assertNotIn(path, proxy._ext_cache)

                # Pod becomes ready -> very next requests recover cleanly and are cached in RAM
                pod_ready["ready"] = True
                r_js = await p_client.get("/assets/main-abc.js")
                self.assertEqual(r_js.status, 200)
                self.assertEqual(await r_js.text(), "console.log('main');")
                self.assertIn("max-age=86400", r_js.headers.get("Cache-Control", ""))

                r_ext = await p_client.get("/extensions/mod.js")
                self.assertEqual(r_ext.status, 200)
                self.assertEqual(await r_ext.text(), "console.log('ext');")
                self.assertIn("max-age=3600", r_ext.headers.get("Cache-Control", ""))

                r_i18n = await p_client.get("/api/i18n")
                self.assertEqual(r_i18n.status, 200)
                self.assertEqual(await r_i18n.json(), {"ok": True})
                self.assertIn("max-age=300", r_i18n.headers.get("Cache-Control", ""))

                # Second fetch served from RAM cache with zero extra upstream hits
                prev_hits = dict(hits)
                self.assertEqual((await p_client.get("/assets/main-abc.js")).status, 200)
                self.assertEqual((await p_client.get("/extensions/mod.js")).status, 200)
                self.assertEqual((await p_client.get("/api/i18n")).status, 200)
                self.assertEqual(hits, prev_hits)
            await proxy.close()

    async def test_per_client_pod_cookie_sends_clear_site_data_on_pod_switch(self):
        async def _up(request: web.Request) -> web.Response:
            if request.path == "/":
                return web.Response(text="<html><head></head><body>ok</body></html>", content_type="text/html")
            return web.Response(status=404)

        up_app = web.Application()
        up_app.router.add_get("/{tail:.*}", _up)

        async with TestClient(TestServer(up_app)) as up_client:
            origin = f"http://127.0.0.1:{up_client.port}"
            proxy = proxy_mod.PodProxy(
                http_origin_builder=lambda _pid, _port=7860: origin,
                ws_origin_builder=lambda _pid, _port=7860: origin.replace("http", "ws"),
            )
            current_pod = {"id": "poda12345678"}
            p_app = web.Application()
            p_app.router.add_get(
                "/{tail:.*}",
                lambda r: proxy.handle_http_proxy(r, current_pod["id"], port=up_client.port),
            )
            async with TestClient(TestServer(p_app)) as client1, TestClient(TestServer(p_app)) as client2:
                # Both clients hit pod A for the first time -> both receive Clear-Site-Data + rp_pod cookie
                r1_first = await client1.get("/")
                self.assertEqual(r1_first.headers.get("Clear-Site-Data"), '"cache"')
                self.assertEqual(r1_first.cookies["rp_pod"].value, f"poda12345678:{proxy_mod.POD_CACHE_COOKIE_VERSION}")

                r2_first = await client2.get("/")
                self.assertEqual(r2_first.headers.get("Clear-Site-Data"), '"cache"')
                self.assertEqual(r2_first.cookies["rp_pod"].value, f"poda12345678:{proxy_mod.POD_CACHE_COOKIE_VERSION}")

                # Second load from same client with cookie does NOT receive Clear-Site-Data
                r1_second = await client1.get("/")
                self.assertNotIn("Clear-Site-Data", r1_second.headers)

                # Switch pod to B -> both clients receive Clear-Site-Data + updated rp_pod cookie
                current_pod["id"] = "podb87654321"
                r1_pod_b = await client1.get("/")
                r2_pod_b = await client2.get("/")
                self.assertEqual(r1_pod_b.headers.get("Clear-Site-Data"), '"cache"')
                self.assertEqual(r1_pod_b.cookies["rp_pod"].value, f"podb87654321:{proxy_mod.POD_CACHE_COOKIE_VERSION}")
                self.assertEqual(r2_pod_b.headers.get("Clear-Site-Data"), '"cache"')
                self.assertEqual(r2_pod_b.cookies["rp_pod"].value, f"podb87654321:{proxy_mod.POD_CACHE_COOKIE_VERSION}")
            await proxy.close()


class OpenCodeBackendTests(unittest.IsolatedAsyncioTestCase):
    def test_resolve_direct_openai_target_v2_v1_jsonc_and_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "opencode"
            cfg_dir.mkdir()
            (cfg_dir / ".secret_key").write_text("file-resolved-key\n", encoding="utf-8")
            (cfg_dir / "opencode.jsonc").write_text(
                """{
                    // comment with url http://ignored.invalid
                    "providers": {
                        "custom_v2": {
                            "package": "@opencode/ai/providers/openai-compatible",
                            "settings": {
                                "baseURL": "https://example.invalid/v1/",
                                "apiKey": "{file:.secret_key}",
                            },
                            "models": {
                                "alias-a": {"modelID": "upstream-a", "type": "chat"},
                                "resp-only": {"modelID": "upstream-r", "type": "responses"},
                            },
                        },
                        "anthropic_pkg": {
                            "package": "@ai-sdk/anthropic",
                            "settings": {"baseURL": "https://api.anthropic.com/v1", "apiKey": "x"},
                        },
                        "builtin": {"models": {"beam": {}}},
                    },
                    /* legacy v1 block */
                    "provider": {
                        "custom_v1": {
                            "npm": "@ai-sdk/openai-compatible",
                            "options": {
                                "baseURL": "http://127.0.0.1:9001/v1",
                                "apiKey": "{env:RP_TEST_OC_KEY}",
                            },
                        },
                    },
                }""",
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"XDG_CONFIG_HOME": tmp, "RP_TEST_OC_KEY": "env-resolved-key"},
                clear=False,
            ):
                os.environ.pop("OPENCODE_CONFIG", None)
                t_v2 = opencode_mod._resolve_direct_openai_target("custom_v2/alias-a")
                self.assertEqual(
                    t_v2,
                    {
                        "base_url": "https://example.invalid/v1",
                        "model": "upstream-a",
                        "api_key": "file-resolved-key",
                        "headers": {},
                    },
                )
                self.assertIsNone(opencode_mod._resolve_direct_openai_target("custom_v2/resp-only"))
                self.assertIsNone(opencode_mod._resolve_direct_openai_target("anthropic_pkg/claude-sonnet"))
                self.assertIsNone(opencode_mod._resolve_direct_openai_target("builtin/beam"))

                t_v1 = opencode_mod._resolve_direct_openai_target("custom_v1/local-model")
                self.assertEqual(
                    t_v1,
                    {
                        "base_url": "http://127.0.0.1:9001/v1",
                        "model": "local-model",
                        "api_key": "env-resolved-key",
                        "headers": {},
                    },
                )

    def test_build_isolated_opencode_config_strips_mcp_and_absolutizes_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "opencode"
            cfg_dir.mkdir()
            raw_cfg = {
                "lsp": True,
                "mcp": {"servers": {"heavy": {"type": "local", "command": ["node", "x.js"]}}},
                "plugins": ["/tmp/p1"],
                "skills": ["/tmp/s1"],
                "providers": {
                    "p": {
                        "settings": {"baseURL": "https://x.invalid/v1", "apiKey": "{file:.key}"},
                    }
                },
            }
            iso = opencode_mod._build_isolated_opencode_config(raw_cfg, cfg_dir)
            self.assertFalse(iso["lsp"])
            self.assertEqual(iso["mcp"], {"servers": {}})
            self.assertEqual(iso["plugins"], [])
            self.assertEqual(iso["skills"], [])
            self.assertEqual(iso["permissions"], [{"action": "*", "resource": "*", "effect": "deny"}])
            self.assertEqual(
                iso["providers"]["p"]["settings"]["apiKey"],
                f"{{file:{(cfg_dir / '.key').resolve()}}}",
            )
            # Original dict was not mutated
            self.assertEqual(raw_cfg["providers"]["p"]["settings"]["apiKey"], "{file:.key}")

    async def test_stream_opencode_turn_direct_http_fast_path(self):
        captured: list[tuple[str, dict[str, object]]] = []

        async def _fake_chat(request: web.Request) -> web.StreamResponse:
            payload = await request.json()
            captured.append((request.headers.get("Authorization", ""), payload))
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            events = [
                {"choices": [{"delta": {"content": "Working on it."}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {"name": "edit_graph", "arguments": '{"node": 5}'},
                                    }
                                ]
                            }
                        }
                    ]
                },
            ]
            for ev in events:
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", _fake_chat)

        async with TestClient(TestServer(app)) as client:
            with tempfile.TemporaryDirectory() as tmp:
                cfg_dir = Path(tmp) / "opencode"
                cfg_dir.mkdir()
                (cfg_dir / "opencode.json").write_text(
                    json.dumps(
                        {
                            "providers": {
                                "local_srv": {
                                    "package": "@opencode/ai/providers/openai-compatible",
                                    "settings": {
                                        "baseURL": f"http://127.0.0.1:{client.port}/v1",
                                        "apiKey": "secret-token-123",
                                    },
                                    "models": {"fast-chat": {"modelID": "real-fast-chat", "type": "chat"}},
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                body = {
                    "system": "SYSTEM PROMPT VERBATIM",
                    "messages": [{"role": "user", "content": "Adjust node 5"}],
                    "tools": [
                        {
                            "name": "edit_graph",
                            "description": "Edit graph",
                            "input_schema": {"type": "object", "properties": {"node": {"type": "integer"}}},
                        }
                    ],
                }
                with (
                    mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp}, clear=False),
                    mock.patch.object(opencode_mod, "resolve_opencode_bin", side_effect=AssertionError("CLI must not run")),
                ):
                    os.environ.pop("OPENCODE_CONFIG", None)
                    chunks = [c async for c in opencode_mod.stream_opencode_turn(body, model="local_srv/fast-chat")]

        joined = "".join(chunks)
        self.assertEqual(len(captured), 1)
        auth_hdr, req_json = captured[0]
        self.assertEqual(auth_hdr, "Bearer secret-token-123")
        self.assertEqual(req_json["model"], "real-fast-chat")
        self.assertEqual(req_json["messages"][0], {"role": "system", "content": "SYSTEM PROMPT VERBATIM"})
        self.assertEqual(req_json["tools"][0]["function"]["name"], "edit_graph")
        self.assertIn("Working on it.", joined)
        self.assertIn('"name": "edit_graph"', joined)

    async def test_stream_opencode_turn_cli_fallback_is_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "opencode"
            cfg_dir.mkdir()
            (cfg_dir / "opencode.json").write_text(
                json.dumps({"mcp": {"servers": {"extra": {"command": ["x"]}}}, "plugins": ["p"]}),
                encoding="utf-8",
            )
            seen: dict[str, object] = {}

            class _FakeStdout:
                def __init__(self, lines: list[bytes]) -> None:
                    self._lines = list(lines)

                async def readline(self) -> bytes:
                    return self._lines.pop(0) if self._lines else b""

            class _FakeStderr:
                async def read(self) -> bytes:
                    return b""

            class _FakeProc:
                returncode = 0
                stdout = _FakeStdout([json.dumps({"type": "text", "text": "CLI OK"}).encode("utf-8") + b"\n"])
                stderr = _FakeStderr()

                async def wait(self) -> int:
                    return 0

            async def _fake_exec(*args, **kwargs):
                seen["args"] = list(args)
                seen["cwd"] = kwargs.get("cwd")
                env = kwargs.get("env") or {}
                seen["xdg"] = env.get("XDG_CONFIG_HOME")
                iso_file = Path(str(seen["xdg"])) / "opencode" / "opencode.json"
                seen["iso_cfg"] = json.loads(iso_file.read_text(encoding="utf-8"))
                return _FakeProc()

            with (
                mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp}, clear=False),
                mock.patch.object(opencode_mod, "resolve_opencode_bin", return_value="/usr/bin/opencode"),
                mock.patch.object(
                    opencode_mod,
                    "list_opencode_models",
                    return_value=[{"id": "opencode/beam-free", "label": "opencode/beam-free"}],
                ),
                mock.patch.object(opencode_mod.asyncio, "create_subprocess_exec", side_effect=_fake_exec),
            ):
                os.environ.pop("OPENCODE_CONFIG", None)
                chunks = [
                    c
                    async for c in opencode_mod.stream_opencode_turn(
                        {"system": "SYS", "messages": [{"role": "user", "content": "hi"}]},
                        model="opencode/beam-free",
                    )
                ]

        self.assertIn("CLI OK", "".join(chunks))
        self.assertIn("--standalone", seen["args"])
        self.assertTrue(str(seen["cwd"]).endswith("rp-opencode-workdir"))
        self.assertEqual(seen["iso_cfg"]["mcp"], {"servers": {}})
        self.assertEqual(seen["iso_cfg"]["plugins"], [])
        self.assertEqual(seen["iso_cfg"]["permissions"], [{"action": "*", "resource": "*", "effect": "deny"}])


if __name__ == "__main__":
    unittest.main()
