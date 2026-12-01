"""Comfy Course Deployer — RunPod Desktop bridge custom node for ComfyUI."""

from __future__ import annotations

import os
from typing import Optional

from aiohttp import web

from .agent_bridge import (
    agent_loopback_refusal_body,
    is_local_agent_path,
    is_trusted_local_agent_request,
)
from .bridge_api import BridgeAPI
from .pod_agent_manager import PodAgentManager
from .proxy import PodProxy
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


def create_bridge_middleware(
    bridge_api: Optional[BridgeAPI] = None,
    pod_proxy: Optional[PodProxy] = None,
    pod_agent_manager: Optional[PodAgentManager] = None,
):
    """Build the aiohttp middleware that routes between deployer, remote pod, and healthchecks."""
    agent_mgr = pod_agent_manager
    if agent_mgr is None and bridge_api is not None:
        agent_mgr = getattr(bridge_api, "pod_agent_manager", None)

    if pod_proxy is not None:
        proxy = pod_proxy
    else:
        if agent_mgr is None:
            agent_mgr = PodAgentManager()
        proxy = PodProxy(agent_feature_provider=agent_mgr.get_feature_flag)
        if agent_mgr._on_status_change is None:
            agent_mgr._on_status_change = proxy.broadcast_agent_status

    if bridge_api is not None:
        api = bridge_api
    else:
        if agent_mgr is None:
            agent_mgr = PodAgentManager(on_status_change=proxy.broadcast_agent_status)
        api = BridgeAPI(pod_agent_manager=agent_mgr)

    @web.middleware
    async def runpod_desktop_middleware(request: web.Request, handler):
        path = request.path

        if path.startswith("/__rp_bridge/"):
            return await api.handle_bridge_request(request)

        if is_local_agent_path(path):
            if api.state.mode == "remote":
                if not is_trusted_local_agent_request(request):
                    return web.json_response(agent_loopback_refusal_body(request), status=403)
                target = agent_mgr.get_relay_target() if agent_mgr is not None else None
                if target is None:
                    return web.Response(
                        status=503,
                        headers={"Retry-After": "2"},
                        text="the pod agent is not ready",
                    )
                target_pod_id, target_port, target_token, relay_key = target
                upgrade = request.headers.get("Upgrade", "").lower()
                if upgrade == "websocket":
                    return await proxy.handle_pod_agent_ws(
                        request,
                        target_pod_id,
                        port=target_port,
                        token=target_token,
                        relay_key=relay_key,
                        on_agent_message_done=getattr(agent_mgr, "schedule_sync_from_pod", None),
                    )
                return await proxy.handle_pod_agent_http(
                    request,
                    target_pod_id,
                    port=target_port,
                    token=target_token,
                    relay_key=relay_key,
                )
            return await handler(request)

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

        # Deployer mode
        if path in LOCAL_HEALTHCHECK_PATHS:
            return await handler(request)

        if request.method == "GET" and path == "/":
            clear_cache = api.consume_clear_cache_flag()
            return api.serve_deployer_file("index.html", clear_cache=clear_cache)

        if request.method == "GET" and path in DEPLOYER_ASSET_PATHS:
            return api.serve_deployer_file(DEPLOYER_ASSET_PATHS[path])

        return await handler(request)

    return runpod_desktop_middleware, api, proxy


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

    client = RunPodClient()
    pod_agent_manager = PodAgentManager()
    proxy = PodProxy(agent_feature_provider=pod_agent_manager.get_feature_flag)
    pod_agent_manager._on_status_change = proxy.broadcast_agent_status
    api = BridgeAPI(
        runpod_client=client,
        pod_agent_manager=pod_agent_manager,
    )
    middleware, _, _ = create_bridge_middleware(
        bridge_api=api,
        pod_proxy=proxy,
        pod_agent_manager=pod_agent_manager,
    )

    app.middlewares.insert(0, middleware)
    app._runpod_desktop_installed = True

    async def _cleanup(_app: web.Application) -> None:
        await pod_agent_manager.disconnect()
        await client.close()
        await proxy.close()

    app.on_shutdown.append(_cleanup)


_install_on_comfy_server()

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "create_bridge_middleware",
]
