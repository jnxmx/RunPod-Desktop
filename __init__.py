"""Comfy Course Deployer — RunPod Desktop bridge custom node for ComfyUI."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Optional

from aiohttp import web

from .app_prompt_bridge import AppPromptBridge
from .bridge_api import BridgeAPI
from .cloud_agent_manager import CloudAgentManager
from .model_stubs import (
    get_stubs_root,
    initialize_model_stubs,
    load_catalog_index,
    needs_apps_catalog_refresh,
    refresh_model_stubs_if_needed,
    resolve_comfyui_root,
)
from .proxy import PodProxy, _is_agent_route, FEATURES_PATHS
from .runpod_client import RunPodClient

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

LOCAL_HEALTHCHECK_PATHS = frozenset(
    {
        "/system_stats",
        "/queue",
        "/api/system_stats",
        "/api/queue",
    }
)

DEPLOYER_ASSET_PATHS = {
    "/styles.css": "styles.css",
    "/app.js": "app.js",
    "/gpu_data.js": "gpu_data.js",
}


def _is_headless_app_request(request: web.Request) -> bool:
    """Return True for headless Comfy Desktop App / remote execution requests (never Deployer UI)."""
    path = request.path
    if path == "/ws" and bool(request.query.get("clientId")):
        return True
    if request.method == "GET":
        if (path.startswith("/object_info/") and len(path) > len("/object_info/")) or (
            path.startswith("/api/object_info/") and len(path) > len("/api/object_info/")
        ):
            return True
        if path.startswith(("/history/", "/api/history/")) or path in ("/view", "/api/view"):
            return True
    if request.method == "POST" and path in (
        "/prompt",
        "/api/prompt",
        "/upload/image",
        "/api/upload/image",
        "/upload/mask",
        "/api/upload/mask",
    ):
        return True
    return False


def create_bridge_middleware(
    bridge_api: Optional[BridgeAPI] = None,
    pod_proxy: Optional[PodProxy] = None,
    cloud_agent_manager: Optional[CloudAgentManager] = None,
):
    """Build the aiohttp middleware that routes between deployer, remote pod, and healthchecks."""
    agent_mgr = cloud_agent_manager
    if agent_mgr is None and bridge_api is not None:
        agent_mgr = getattr(bridge_api, "cloud_agent_manager", None)

    if agent_mgr is None:
        agent_mgr = CloudAgentManager()

    if bridge_api is not None:
        api = bridge_api
    else:
        api = BridgeAPI(cloud_agent_manager=agent_mgr)

    if pod_proxy is not None:
        proxy = pod_proxy
    else:
        proxy = PodProxy(
            agent_key_provider=agent_mgr.get_agent_key,
            agent_key_waiter=agent_mgr.wait_for_agent_key,
            on_agent_auth_error=lambda: agent_mgr.trigger_refresh(force_key_refresh=True),
            on_agent_turn_activity=lambda _p: agent_mgr.schedule_chat_sync(),
        )
    if getattr(api, "pod_proxy", None) is None:
        api.pod_proxy = proxy

    if getattr(proxy, "_app_prompt_bridge", None) is None:
        proxy._app_prompt_bridge = AppPromptBridge()
    if getattr(proxy, "_catalog_index_provider", None) is None:
        proxy._catalog_index_provider = lambda: load_catalog_index(get_stubs_root(resolve_comfyui_root()))
    if getattr(proxy, "_catalog_refresher", None) is None:
        _refresh_task_holder: dict[str, Optional[asyncio.Task[bool]]] = {"task": None}

        async def _ensure_catalog_fresh(force: bool = False) -> None:
            root = resolve_comfyui_root()
            if not force and not needs_apps_catalog_refresh(get_stubs_root(root)):
                return
            existing = _refresh_task_holder["task"]
            if existing is not None and not existing.done():
                await asyncio.shield(existing)
                return

            async def _run_refresh() -> bool:
                try:
                    return await asyncio.to_thread(
                        refresh_model_stubs_if_needed,
                        root,
                        None,
                        force=force,
                    )
                finally:
                    if _refresh_task_holder["task"] is task:
                        _refresh_task_holder["task"] = None

            task = asyncio.create_task(_run_refresh())
            _refresh_task_holder["task"] = task
            await asyncio.shield(task)

        proxy._catalog_refresher = _ensure_catalog_fresh
    if getattr(proxy, "_pod_capabilities_provider", None) is None:
        proxy._pod_capabilities_provider = api.get_pod_capabilities

    @web.middleware
    async def runpod_desktop_middleware(request: web.Request, handler):
        path = request.path

        if path.startswith("/__rp_bridge/"):
            return await api.handle_bridge_request(request)

        if api.state.mode == "remote":
            pod_id = str((api.state.active_pod or {}).get("podId") or "").strip()
            if not pod_id:
                api.state.mode = "deployer"
            else:
                try:
                    raw_port = int((api.state.active_pod or {}).get("port") or 7860)
                except (TypeError, ValueError):
                    raw_port = 7860
                target_port = raw_port if 1 <= raw_port <= 65535 else 7860
                target_token = str((api.state.active_pod or {}).get("token") or "").strip()
                upgrade = request.headers.get("Upgrade", "").lower()
                if path == "/ws" or upgrade == "websocket":
                    return await proxy.handle_ws_proxy(request, pod_id, port=target_port, token=target_token)
                clear_cache = api.consume_clear_cache_flag() if (request.method == "GET" and path == "/") else False
                return await proxy.handle_http_proxy(
                    request,
                    pod_id,
                    port=target_port,
                    token=target_token,
                    clear_cache=clear_cache,
                )

        # Deployer mode: route headless App requests to qualifying pod without switching global UI mode
        app_bridge = getattr(proxy, "_app_prompt_bridge", None)
        has_active_app_jobs = bool(app_bridge is not None and app_bridge.has_active_runs())
        is_headless_app = _is_headless_app_request(request) or (
            has_active_app_jobs
            and path in ("/queue", "/api/queue", "/history", "/api/history", "/interrupt", "/api/interrupt")
        )
        if is_headless_app:
            headless = await api.resolve_headless_pod()
            if headless is not None:
                h_pod_id = str(headless.get("podId") or "").strip()
                h_port = int(headless.get("port") or 7860)
                h_token = str(headless.get("token") or "").strip()
                upgrade = request.headers.get("Upgrade", "").lower()
                if path == "/ws" or upgrade == "websocket":
                    return await proxy.handle_ws_proxy(request, h_pod_id, port=h_port, token=h_token)
                return await proxy.handle_http_proxy(
                    request,
                    h_pod_id,
                    port=h_port,
                    token=h_token,
                    clear_cache=False,
                )
            if (
                app_bridge is not None
                and app_bridge.has_downloading_jobs()
                and request.method == "GET"
                and path in ("/queue", "/api/queue")
            ):
                fallback_q = app_bridge.augment_queue_response({"queue_running": [], "queue_pending": []})
                return web.json_response(fallback_q, status=200, headers={"Cache-Control": "no-store"})

        # Deployer mode: never expose or run ComfyUI agent locally
        if _is_agent_route(path):
            return web.json_response(
                {"error": "Agent is only available when connected to a RunPod pod."},
                status=404,
            )

        if path in LOCAL_HEALTHCHECK_PATHS:
            return await handler(request)

        if request.method == "GET" and path == "/":
            clear_cache = api.consume_clear_cache_flag()
            return api.serve_deployer_file("index.html", clear_cache=clear_cache)

        if request.method == "GET" and path in DEPLOYER_ASSET_PATHS:
            return api.serve_deployer_file(DEPLOYER_ASSET_PATHS[path])

        if request.method == "GET" and path in FEATURES_PATHS:
            resp = await handler(request)
            if isinstance(resp, web.Response) and resp.body:
                try:
                    data = json.loads(resp.body.decode("utf-8"))
                    if isinstance(data, dict) and "agent" in data:
                        data.pop("agent", None)
                        return web.json_response(
                            data,
                            status=resp.status,
                            headers={"Cache-Control": "no-store"},
                        )
                except Exception:
                    pass
            return resp

        return await handler(request)

    return runpod_desktop_middleware, api, proxy


def _disable_local_comfy_agent() -> None:
    """Stop local app.agent_host and strip 'agent' feature flag in Desktop Deployer mode."""
    try:
        from app import agent_host  # type: ignore

        agent_host.stop()
    except Exception:
        pass
    try:
        from comfy_api import feature_flags  # type: ignore

        feature_flags.SERVER_FEATURE_FLAGS.pop("agent", None)
    except Exception:
        pass


def _install_on_comfy_server() -> None:
    """Attach the bridge middleware to ComfyUI PromptServer when running inside ComfyUI."""
    if os.environ.get("RUNPOD_DESKTOP_DISABLE") == "1":
        return

    try:
        from server import PromptServer
    except ImportError:
        return

    server_instance = getattr(PromptServer, "instance", None)
    app = getattr(server_instance, "app", None)
    if app is None:
        return

    if getattr(app, "_runpod_desktop_installed", False):
        return

    _disable_local_comfy_agent()

    client = RunPodClient()
    cloud_agent_manager = CloudAgentManager()
    proxy = PodProxy(
        agent_key_provider=cloud_agent_manager.get_agent_key,
        agent_key_waiter=cloud_agent_manager.wait_for_agent_key,
        on_agent_auth_error=lambda: cloud_agent_manager.trigger_refresh(force_key_refresh=True),
        on_agent_turn_activity=lambda _p: cloud_agent_manager.schedule_chat_sync(),
    )
    api = BridgeAPI(
        runpod_client=client,
        cloud_agent_manager=cloud_agent_manager,
        pod_proxy=proxy,
    )
    middleware, _, _ = create_bridge_middleware(
        bridge_api=api,
        pod_proxy=proxy,
        cloud_agent_manager=cloud_agent_manager,
    )

    app.middlewares.insert(0, middleware)
    app._runpod_desktop_installed = True

    def _bg_init_stubs() -> None:
        try:
            initialize_model_stubs()
        except Exception:
            pass

    threading.Thread(target=_bg_init_stubs, daemon=True, name="rp-desktop-model-stubs").start()

    async def _cleanup(_app: web.Application) -> None:
        await cloud_agent_manager.disconnect()
        await cloud_agent_manager.chat_sync.shutdown()
        await client.close()
        await proxy.close()

    app.on_shutdown.append(_cleanup)


_install_on_comfy_server()

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "create_bridge_middleware",
]
