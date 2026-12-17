"""Unit tests for proxy HTML/JS Desktop2 bridge rewriting."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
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


_load_package()
proxy_mod = sys.modules["runpod_desktop_pkg.proxy"]
app_bridge_mod = sys.modules["runpod_desktop_pkg.app_prompt_bridge"]


class ProxyDesktopBridgeTests(unittest.TestCase):
    def test_patch_desktop2_bridge_js_rewrites_property_accesses_only(self) -> None:
        js_sample = (
            b"const a=window.__comfyDesktop2?.downloadModel();"
            b"const b=globalThis.__comfyDesktop2.reportTheme();"
            b"const c=e.__comfyDesktop2.downloadAsset();"
            b"if(!window.__comfyDesktop2Injected){console.log(1)}"
        )
        patched = proxy_mod._patch_desktop2_bridge_js(js_sample)
        self.assertIsNotNone(patched)
        text = patched.decode("utf-8")
        self.assertIn("window.__rpDesktop2Bridge?.downloadModel()", text)
        self.assertIn("globalThis.__rpDesktop2Bridge.reportTheme()", text)
        self.assertIn("e.__rpDesktop2Bridge.downloadAsset()", text)
        self.assertIn("window.__comfyDesktop2Injected", text)
        self.assertNotRegex(text, r"\.__comfyDesktop2\b")

        no_match = b"console.log('ordinary comfy asset');"
        self.assertIsNone(proxy_mod._patch_desktop2_bridge_js(no_match))

    def test_inject_topbar_script_includes_desktop_bridge_and_injected_flag(self) -> None:
        html_doc = b"<!doctype html><html><head><title>Comfy</title></head><body><div id='app'></div></body></html>"
        injected = proxy_mod._inject_topbar_script(html_doc).decode("utf-8")
        self.assertIn("window.__comfyDesktop2Injected = true", injected)
        self.assertIn('/__rp_bridge/pod_desktop_bridge.js', injected)
        self.assertIn('/__rp_bridge/guest_auth.js', injected)
        self.assertIn('/__rp_bridge/topbar.js', injected)

    def test_pod_desktop_bridge_handles_frozen_context_bridge_object(self) -> None:
        node_bin = shutil.which("node")
        if node_bin is None:
            self.skipTest("node is not available")
        bridge_js = REPO_ROOT / "web" / "pod_desktop_bridge.js"
        script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[1], "utf8");
const frozenDesktop2 = Object.freeze({
  isRemote: () => false,
  Auth: Object.freeze({ getState: () => "ok" }),
  downloadModel: () => "local",
  cancelModelDownload: () => "local",
  getDownloadState: () => "local",
  onDownloadProgress: () => () => {},
  downloadTemplateInputAsset: async () => ({ ok: true }),
});

const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  CustomEvent: function CustomEvent(type, detail) {
    return { type, detail };
  },
  fetch: async () => ({ ok: false, json: async () => ({}) }),
  document: {
    readyState: "complete",
    addEventListener: () => {},
  },
  window: null,
};
sandbox.window = {
  __comfyDesktop2: frozenDesktop2,
  dispatchEvent: () => {},
  addEventListener: () => {},
};
sandbox.globalThis = sandbox.window;

vm.runInNewContext(src, sandbox);

const bridge = sandbox.window.__rpDesktop2Bridge;
assert.ok(bridge, "expected __rpDesktop2Bridge to be defined");
assert.strictEqual(bridge.isRemote(), false);
assert.strictEqual(bridge.Auth.getState(), "ok");
assert.notStrictEqual(bridge.downloadModel, frozenDesktop2.downloadModel);
assert.strictEqual("isRemote" in bridge, true);
assert.strictEqual("downloadModel" in bridge, true);
const keys = Object.keys(bridge);
assert.ok(keys.includes("isRemote"));
assert.ok(keys.includes("downloadModel"));
"""
        proc = subprocess.run(
            [node_bin, "-e", script, str(bridge_js)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")


class ProxyViewMirrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_proxy_view_mirrors_app_output_to_local_disk(self) -> None:
        video_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom_test_video"
        non_app_bytes = b"regular-output-image"

        async def upstream_view(req: web.Request) -> web.Response:
            sub = req.query.get("subfolder", "")
            if sub == "apps/video-generator":
                return web.Response(body=video_bytes, content_type="video/mp4")
            return web.Response(body=non_app_bytes, content_type="image/png")

        up_app = web.Application()
        up_app.router.add_get("/view", upstream_view)

        async with TestClient(TestServer(up_app)) as up_client:
            origin = f"http://127.0.0.1:{up_client.port}"
            with tempfile.TemporaryDirectory() as tmp:
                local_out = Path(tmp) / "output"
                proxy = proxy_mod.PodProxy(
                    http_origin_builder=lambda _pid, _port=7860: origin,
                    ws_origin_builder=lambda _pid, _port=7860: origin.replace("http", "ws"),
                    local_output_dir_provider=lambda: local_out,
                )
                p_app = web.Application()
                p_app.router.add_get(
                    "/view",
                    lambda r: proxy.handle_http_proxy(r, "abc123def456", port=up_client.port),
                )
                async with TestClient(TestServer(p_app)) as p_client:
                    res = await p_client.get(
                        "/view?filename=video_00001_.mp4&subfolder=apps/video-generator&type=output"
                    )
                    self.assertEqual(res.status, 200)
                    self.assertEqual(await res.read(), video_bytes)

                    mirrored = local_out / "apps" / "video-generator" / "video_00001_.mp4"
                    self.assertTrue(mirrored.is_file())
                    self.assertEqual(mirrored.read_bytes(), video_bytes)

                    # Non-apps outputs must not be mirrored
                    res2 = await p_client.get("/view?filename=img.png&subfolder=regular&type=output")
                    self.assertEqual(res2.status, 200)
                    self.assertEqual(await res2.read(), non_app_bytes)
                    self.assertFalse((local_out / "regular" / "img.png").exists())

                    # Traversal attempt must not escape output_dir
                    res3 = await p_client.get("/view?filename=../../evil.mp4&subfolder=apps&type=output")
                    self.assertEqual(res3.status, 200)
                    self.assertFalse((Path(tmp) / "evil.mp4").exists())
                await proxy.close()


class ProxyAppJsonBridgeIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_proxy_augments_object_info_queue_and_history_with_json_content_type(self) -> None:
        fail_queue_502 = False
        requested_history_ids: list[str] = []
        virtual_id = "virt-run-123"
        real_id = "real-pod-run-456"

        async def upstream_object_info(_req: web.Request) -> web.Response:
            return web.json_response(
                {
                    "UNETLoader": {
                        "input": {
                            "required": {
                                "unet_name": [["existing.safetensors"], {}],
                            }
                        }
                    }
                }
            )

        async def upstream_queue(_req: web.Request) -> web.Response:
            if fail_queue_502:
                return web.Response(status=502, text="Bad Gateway")
            return web.json_response({"queue_running": [], "queue_pending": []})

        async def upstream_history(req: web.Request) -> web.Response:
            pid = req.match_info["prompt_id"]
            requested_history_ids.append(pid)
            return web.json_response(
                {
                    pid: {
                        "outputs": {"9": {"images": [{"filename": "out.png"}]}},
                        "status": {"status_str": "success", "completed": True, "messages": []},
                    }
                }
            )

        up_app = web.Application()
        up_app.router.add_get("/object_info/UNETLoader", upstream_object_info)
        up_app.router.add_get("/queue", upstream_queue)
        up_app.router.add_get("/history/{prompt_id}", upstream_history)

        async with TestClient(TestServer(up_app)) as up_client:
            origin = f"http://127.0.0.1:{up_client.port}"
            bridge = app_bridge_mod.AppPromptBridge()
            bridge._jobs[virtual_id] = {
                "virtual_id": virtual_id,
                "real_id": "",
                "status": "downloading",
                "prompt_payload": {
                    "prompt": {"1": {"class_type": "UNETLoader", "inputs": {}}},
                    "extra_data": {"comfy_app": {"name": "Remove Background", "seconds": 12}},
                },
            }
            bridge._virtual_to_real[virtual_id] = real_id
            bridge._real_to_virtual[real_id] = virtual_id

            catalog = {
                "rmbg3_int8_convrot.safetensors": {
                    "directory": "diffusion_models",
                    "url": "https://huggingface.co/briaai/RMBG-3.0-Comfy/resolve/main/diffusion_models/rmbg3_int8_convrot.safetensors",
                }
            }
            proxy = proxy_mod.PodProxy(
                http_origin_builder=lambda _pid, _port=7860: origin,
                ws_origin_builder=lambda _pid, _port=7860: origin.replace("http", "ws"),
                app_prompt_bridge=bridge,
                catalog_index_provider=lambda: catalog,
            )

            p_app = web.Application()
            for route in ("/object_info/{node_class}", "/queue", "/history/{prompt_id}"):
                p_app.router.add_get(
                    route,
                    lambda r: proxy.handle_http_proxy(r, "abc123def456", port=up_client.port),
                )

            async with TestClient(TestServer(p_app)) as p_client:
                # 1. /object_info/UNETLoader gets catalog entry despite upstream Content-Type: application/json; charset=utf-8
                oi_resp = await p_client.get("/object_info/UNETLoader")
                self.assertEqual(oi_resp.status, 200)
                oi_data = await oi_resp.json()
                unet_choices = oi_data["UNETLoader"]["input"]["required"]["unet_name"][0]
                self.assertIn("rmbg3_int8_convrot.safetensors", unet_choices)

                # 2. /queue returns virtual_id + extra_data.comfy_app during pod model download
                q_resp = await p_client.get("/queue")
                self.assertEqual(q_resp.status, 200)
                q_data = await q_resp.json()
                running = q_data["queue_running"]
                self.assertEqual(len(running), 1)
                self.assertEqual(running[0][1], virtual_id)
                self.assertEqual(running[0][3]["comfy_app"]["name"], "Remove Background")

                # 3. /queue still returns 200 with virtual_id if upstream pod responds 502 while downloading
                fail_queue_502 = True
                q_502_resp = await p_client.get("/queue")
                self.assertEqual(q_502_resp.status, 200)
                q_502_data = await q_502_resp.json()
                self.assertEqual(q_502_data["queue_running"][0][1], virtual_id)
                fail_queue_502 = False

                # 4. /history/<virtual_id> queries upstream real_id and rewrites key back to virtual_id
                h_resp = await p_client.get(f"/history/{virtual_id}")
                self.assertEqual(h_resp.status, 200)
                h_data = await h_resp.json()
                self.assertEqual(requested_history_ids, [real_id])
                self.assertIn(virtual_id, h_data)
                self.assertNotIn(real_id, h_data)
            await proxy.close()
