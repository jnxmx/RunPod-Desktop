"""Unit tests for proxy HTML/JS Desktop2 bridge rewriting."""

from __future__ import annotations

import importlib.util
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
