"""Unit tests for automatic RunPod selection filtered by Web Terminal availability."""

from __future__ import annotations

import importlib.util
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


_load_package()
pod_selector = sys.modules["runpod_desktop_pkg.pod_selector"]


class PodSelectorTests(unittest.IsolatedAsyncioTestCase):
    def test_extract_primary_http_port(self) -> None:
        self.assertEqual(pod_selector.extract_primary_http_port({"ports": ["7860/http", "8188/tcp"]}), 7860)
        self.assertEqual(pod_selector.extract_primary_http_port({"ports": ["8188/http", "22/tcp"]}), 8188)
        self.assertEqual(pod_selector.extract_primary_http_port({"ports": "9000/http,7860/http"}), 7860)
        self.assertEqual(pod_selector.extract_primary_http_port({}), 7860)

    async def test_selects_most_recent_running_pod_with_web_terminal(self) -> None:
        pods = [
            {"id": "podnoTerm01", "status": "RUNNING", "createdAt": "2026-12-08T18:00:00Z"},
            {"id": "podOldComfy1", "status": "RUNNING", "createdAt": "2026-12-08T10:00:00Z"},
            {"id": "podNewComfy2", "status": "RUNNING", "createdAt": "2026-12-08T12:00:00Z"},
            {"id": "podExited03", "status": "EXITED", "createdAt": "2026-12-08T19:00:00Z"},
        ]

        async def fake_probe(pod_id: str, port: int):
            if pod_id == "podnoTerm01":
                return None  # non-ComfyUI pod without Web Terminal
            if pod_id in ("podOldComfy1", "podNewComfy2", "podExited03"):
                return {"ok": True, "webTerminal": True, "provisioner": True}
            return None

        # When neither has recorded usage, prefers newest created RUNNING Comfy pod (podNewComfy2)
        res = await pod_selector.select_best_pod(pods, {}, probe_fn=fake_probe)
        self.assertIsNotNone(res)
        self.assertEqual(res[0]["id"], "podNewComfy2")

        # When podOldComfy1 was used more recently, prefers podOldComfy1 over podNewComfy2 & podnoTerm01
        res2 = await pod_selector.select_best_pod(
            pods,
            {"podnoTerm01": 9999999999.0, "podOldComfy1": 2000.0, "podNewComfy2": 1000.0},
            probe_fn=fake_probe,
        )
        self.assertIsNotNone(res2)
        self.assertEqual(res2[0]["id"], "podOldComfy1")

    async def test_returns_none_when_zero_qualifying_pods(self) -> None:
        pods = [
            {"id": "podExited01", "status": "EXITED"},
            {"id": "podPlain02", "status": "RUNNING"},
        ]

        async def fake_probe(_pod_id: str, _port: int):
            return None

        res = await pod_selector.select_best_pod(pods, {}, probe_fn=fake_probe)
        self.assertIsNone(res)


class HeadlessMiddlewareIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_headless_app_request_does_not_flip_deployer_mode(self) -> None:
        pkg = sys.modules["runpod_desktop_pkg"]
        bridge_api_mod = sys.modules["runpod_desktop_pkg.bridge_api"]
        config_mod = sys.modules["runpod_desktop_pkg.config"]
        proxy_mod = sys.modules["runpod_desktop_pkg.proxy"]

        upstream_app = web.Application()

        async def handle_node_info(_req: web.Request) -> web.Response:
            return web.json_response({"ImageSDRToHDR": {"input": {"required": {}}}})

        upstream_app.router.add_get("/object_info/ImageSDRToHDR", handle_node_info)

        async with TestClient(TestServer(upstream_app)) as up_client:
            up_origin = f"http://127.0.0.1:{up_client.port}"

            with tempfile.TemporaryDirectory() as tmp:
                cfg_path = Path(tmp) / "config.json"
                config_mod.save_config({"api_key": "rpa_test_key"}, cfg_path)
                api = bridge_api_mod.BridgeAPI(config_path=cfg_path)
                api.client.list_pods = mock.AsyncMock(
                    return_value=[{"id": "podHeadless1", "status": "RUNNING", "ports": ["7860/http"]}]
                )
                proxy = proxy_mod.PodProxy(
                    http_origin_builder=lambda _pid, _port=7860: up_origin,
                    ws_origin_builder=lambda _pid, _port=7860: up_origin.replace("http", "ws"),
                )
                mw, _, _ = pkg.create_bridge_middleware(bridge_api=api, pod_proxy=proxy)

                app = web.Application(middlewares=[mw])
                app.router.add_get("/{tail:.*}", lambda _r: web.Response(text="local"))

                async def fake_select(pods, _used, **_kw):
                    return (pods[0], {"ok": True, "webTerminal": True, "provisioner": True})

                with mock.patch.object(bridge_api_mod, "select_best_pod", side_effect=fake_select):
                    async with TestClient(TestServer(app)) as client:
                        res = await client.get("/object_info/ImageSDRToHDR")
                        self.assertEqual(res.status, 200)
                        body = await res.json()
                        self.assertIn("ImageSDRToHDR", body)

                        # Deployer mode MUST remain active so /__rp_bridge/status and /pod_health never 403
                        st_res = await client.get("/__rp_bridge/status")
                        self.assertEqual(st_res.status, 200)
                        st_data = await st_res.json()
                        self.assertEqual(st_data["mode"], "deployer")
                        self.assertIsNone(api._require_deployer_mode())
