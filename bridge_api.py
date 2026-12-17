"""Bridge API endpoints (/ __rp_bridge/*) and runtime mode management."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

import aiohttp
from aiohttp import web

from .config import (
    CONFIG_PATH,
    clear_api_key,
    get_api_key,
    load_config,
    mask_api_key,
    record_pod_activity,
    save_config,
    set_api_key,
)
from .cloud_agent_manager import CloudAgentManager
from .model_stubs import (
    get_stubs_root,
    load_catalog_index,
    register_dynamic_models,
    resolve_comfyui_root,
    sync_comfyui_version,
)
from .pod_selector import extract_primary_http_port, select_best_pod
from .pod_terminal import PodTerminalExecutor, is_loopback_bridge_request
from .proxy import DEFAULT_UPSTREAM_USER_AGENT, build_pod_http_origin
from .runpod_client import RunPodClient, compute_pod_hourly_cost, is_valid_pod_id
from .updater import PluginUpdater
from .workflow_sync import (
    extract_input_filenames_from_workflow,
    extract_models_from_workflow,
    push_workflow_if_missing_on_pod,
    resolve_local_input_dir,
    resolve_local_workflows_dir,
    sync_local_inputs_to_pod,
    sync_workflows_bidirectional,
)

def _read_plugin_version() -> str:
    """Read package version from pyproject.toml so runtime and CNR metadata stay in sync."""
    pyproject = Path(__file__).resolve().parent / "pyproject.toml"
    try:
        text = pyproject.read_text(encoding="utf-8")
        match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
        if match:
            return match.group(1).strip()
    except OSError:
        pass
    return "0.1.5"


PLUGIN_VERSION = _read_plugin_version()
WEB_DIR = Path(__file__).resolve().parent / "web"
DEPLOYER_DIR = WEB_DIR / "deployer"


@dataclass
class BridgeState:
    """In-memory runtime state for the active Comfy Desktop bridge session."""

    mode: str = "deployer"
    active_pod: Optional[dict[str, Any]] = None
    clear_cache_next: bool = False


class BridgeAPI:
    """Serves /__rp_bridge/* endpoints with strict mode-based privilege isolation."""

    def __init__(
        self,
        runpod_client: Optional[RunPodClient] = None,
        config_path: Path = CONFIG_PATH,
        url_opener: Callable[[str], bool] = webbrowser.open,
        updater: Optional[PluginUpdater] = None,
        pod_executor: Optional[PodTerminalExecutor] = None,
        cloud_agent_manager: Optional[CloudAgentManager] = None,
        pod_proxy: Optional[Any] = None,
    ) -> None:
        self.client = runpod_client or RunPodClient()
        self.config_path = config_path
        self.url_opener = url_opener
        self.updater = updater or PluginUpdater()
        self.pod_executor = pod_executor or PodTerminalExecutor()
        self.cloud_agent_manager = cloud_agent_manager or CloudAgentManager(
            pod_executor=self.pod_executor,
            config_path=config_path,
        )
        self.pod_proxy = pod_proxy
        cfg = load_config(self.config_path)
        self.state = BridgeState(
            mode="deployer",
            active_pod=cfg.get("active_pod"),
            clear_cache_next=False,
        )
        self._pods_summary_cache_ts: float = 0.0
        self._pods_summary_cache_data: Optional[dict[str, Any]] = None
        self._pods_summary_backoff_until: float = 0.0
        self._key_meta_cache_key: str = ""
        self._key_meta_cache_ts: float = 0.0
        self._key_meta_cache_data: Optional[dict[str, Any]] = None
        self._connect_lock = asyncio.Lock()
        self._pending_launch: Optional[dict[str, Any]] = None
        self._pod_capabilities: dict[str, dict[str, Any]] = {}
        self._headless_pod_cache: Optional[dict[str, Any]] = None
        self._headless_pod_cache_ts: float = 0.0
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _sync_agent_instructions(
        self,
        active_pod: Optional[dict[str, Any]],
        comfy_url: Optional[str] = None,
    ) -> None:
        # Agent now runs inside the RunPod pod; never write AGENTS.md to the user's local drive.
        return

    def consume_clear_cache_flag(self) -> bool:
        """Return and clear the one-shot Clear-Site-Data cache flag."""
        if self.state.clear_cache_next:
            self.state.clear_cache_next = False
            return True
        return False

    async def handle_bridge_request(self, request: web.Request) -> web.StreamResponse:
        """Dispatch /__rp_bridge/* routes."""
        path = request.path
        method = request.method

        if path == "/__rp_bridge/status" and method == "GET":
            return await self._handle_status(request)

        if path == "/__rp_bridge/plugin_update" and method == "GET":
            return await self._handle_plugin_update(request)

        if path == "/__rp_bridge/pods_summary" and method == "GET":
            return await self._handle_pods_summary(request)

        if path == "/__rp_bridge/config" and method == "POST":
            return await self._handle_config(request)

        if path == "/__rp_bridge/probe_key" and method == "POST":
            return await self._handle_probe_key(request)

        if path == "/__rp_bridge/balance" and method == "GET":
            return await self._handle_balance(request)

        if path.startswith("/__rp_bridge/runpod/v2/"):
            subpath = path[len("/__rp_bridge/runpod/v2/"):]
            return await self._handle_runpod_v2(request, subpath)

        if path.startswith("/__rp_bridge/pod_health/") and method == "GET":
            pod_id = path[len("/__rp_bridge/pod_health/"):]
            return await self._handle_pod_health(request, pod_id)

        if (
            path.startswith("/__rp_bridge/pods/")
            and path.endswith("/logs_ws")
            and method == "GET"
        ):
            pod_id = path[len("/__rp_bridge/pods/"):-len("/logs_ws")].strip("/")
            return await self._handle_pod_logs_ws(request, pod_id)

        if path == "/__rp_bridge/connect" and method == "POST":
            return await self._handle_connect(request)

        if path == "/__rp_bridge/disconnect" and method == "POST":
            return await self._handle_disconnect(request)

        if path == "/__rp_bridge/pod/terminate" and method == "POST":
            return await self._handle_pod_terminate(request)

        if path == "/__rp_bridge/pod/restart" and method == "POST":
            return await self._handle_pod_restart(request)

        if path == "/__rp_bridge/pod/exec" and method == "POST":
            return await self._handle_pod_exec(request)

        if path == "/__rp_bridge/open_url" and method == "POST":
            return await self._handle_open_url(request)

        if path == "/__rp_bridge/auto_download" and method == "POST":
            return await self._handle_auto_download(request)

        if path == "/__rp_bridge/cloud_agent/status" and method == "GET":
            st = (
                self.cloud_agent_manager.get_status()
                if self.cloud_agent_manager is not None
                else {"state": "idle"}
            )
            return web.json_response(
                {"ok": True, "agent": st},
                headers={"Cache-Control": "no-store"},
            )

        if path == "/__rp_bridge/agent/refresh" and method == "POST":
            return await self._handle_agent_refresh(request)

        if path == "/__rp_bridge/llm/providers" and method == "GET":
            if self.cloud_agent_manager is None:
                return web.json_response({"ok": False, "error": "CloudAgentManager unavailable"}, status=503)
            force = request.query.get("refresh") == "1"
            data = await self.cloud_agent_manager.router.list_providers_async(force=force)
            return web.json_response(data, headers={"Cache-Control": "no-store"})

        if path == "/__rp_bridge/llm/select" and method == "POST":
            return await self._handle_llm_select(request)

        if path == "/__rp_bridge/guest_auth.js" and method == "GET":
            return self._serve_static(WEB_DIR / "guest_auth.js", "application/javascript")

        if path == "/__rp_bridge/agent_model_selector.js" and method == "GET":
            return self._serve_static(WEB_DIR / "agent_model_selector.js", "application/javascript")

        if path == "/__rp_bridge/topbar.js" and method == "GET":
            return self._serve_static(WEB_DIR / "topbar.js", "application/javascript")

        if path in ("/__rp_bridge/pod_desktop_bridge.js", "/__rp_bridge/assets/pod_desktop_bridge.js") and method == "GET":
            return self._serve_static(WEB_DIR / "pod_desktop_bridge.js", "application/javascript")

        if path == "/__rp_bridge/reconnecting.html" and method == "GET":
            return self._serve_static(WEB_DIR / "reconnecting.html", "text/html")

        if path == "/__rp_bridge/pending_launch":
            if method == "POST":
                return await self._handle_pending_launch_set(request)
            if method == "GET":
                return await self._handle_pending_launch_get(request)
            if method == "DELETE":
                self._pending_launch = None
                return web.json_response({"ok": True}, headers={"Cache-Control": "no-store"})

        if path == "/__rp_bridge/pending_launch/consume" and method == "POST":
            return await self._handle_pending_launch_consume(request)

        if path == "/__rp_bridge/sync_inputs" and method == "POST":
            return await self._handle_sync_inputs(request)

        if path == "/__rp_bridge/pod_download/start" and method == "POST":
            return await self._handle_pod_download_start(request)

        if path == "/__rp_bridge/pod_download/status" and method == "GET":
            return await self._handle_pod_download_status(request)

        if path == "/__rp_bridge/pod_download/cancel" and method == "POST":
            return await self._handle_pod_download_cancel(request)

        return web.json_response({"error": "Not found"}, status=404)

    def serve_deployer_file(self, rel_path: str, *, clear_cache: bool = False) -> web.Response:
        """Serve a file from web/deployer with no-store headers for HTML/JS."""
        safe_rel = rel_path.lstrip("/") or "index.html"
        target = (DEPLOYER_DIR / safe_rel).resolve()
        try:
            target.relative_to(DEPLOYER_DIR.resolve())
        except ValueError:
            return web.Response(status=403, text="Forbidden")

        if not target.is_file():
            return web.Response(status=404, text="Not found")

        suffix = target.suffix.lower()
        content_type = {
            ".html": "text/html",
            ".css": "text/css",
            ".js": "application/javascript",
            ".json": "application/json",
            ".svg": "image/svg+xml",
        }.get(suffix, "application/octet-stream")

        return self._serve_static(target, content_type, clear_cache=clear_cache)

    def _serve_static(
        self,
        file_path: Path,
        content_type: str,
        *,
        clear_cache: bool = False,
    ) -> web.Response:
        if not file_path.is_file():
            return web.Response(status=404, text="Not found")
        headers = {"Cache-Control": "no-store"}
        if clear_cache:
            headers["Clear-Site-Data"] = '"cache"'
        return web.Response(
            text=file_path.read_text(encoding="utf-8"),
            content_type=content_type,
            charset="utf-8",
            headers=headers,
        )

    def _require_deployer_mode(self) -> Optional[web.Response]:
        if self.state.mode != "deployer":
            return web.json_response(
                {"error": "Endpoint disabled while connected to remote pod."},
                status=403,
            )
        return None

    async def _handle_status(self, _request: web.Request) -> web.Response:
        cfg = load_config(self.config_path)
        api_key = str(cfg.get("api_key") or "")
        return web.json_response(
            {
                "mode": self.state.mode,
                "hasApiKey": bool(api_key),
                "maskedKey": mask_api_key(api_key),
                "customTemplateId": cfg.get("custom_template_id"),
                "activePod": self.state.active_pod,
                "autoDownloadOutputs": bool(cfg.get("auto_download_outputs", True)),
                "version": PLUGIN_VERSION,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_plugin_update(self, request: web.Request) -> web.Response:
        denied = self._require_deployer_mode()
        if denied is not None:
            return denied

        force = str(request.query.get("force") or "").strip().lower() in ("1", "true", "yes")
        data = await self.updater.check_for_updates(PLUGIN_VERSION, force=force)
        return web.json_response(data, headers={"Cache-Control": "no-store"})

    async def _handle_config(self, request: web.Request) -> web.Response:
        denied = self._require_deployer_mode()
        if denied is not None:
            return denied

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Invalid payload"}, status=400)

        if body.get("clearApiKey") is True:
            clear_api_key(self.config_path)
            self._key_meta_cache_key = ""
            self._key_meta_cache_ts = 0.0
            self._key_meta_cache_data = None
        elif isinstance(body.get("apiKey"), str):
            entered = body["apiKey"].strip()
            if entered:
                set_api_key(entered, self.config_path)
            else:
                clear_api_key(self.config_path)
            self._key_meta_cache_key = ""
            self._key_meta_cache_ts = 0.0
            self._key_meta_cache_data = None

        if "customTemplateId" in body:
            tpl = body.get("customTemplateId")
            clean_tpl = tpl.strip() if isinstance(tpl, str) and tpl.strip() else None
            save_config({"custom_template_id": clean_tpl}, self.config_path)

        cfg = load_config(self.config_path)
        api_key = str(cfg.get("api_key") or "")
        return web.json_response(
            {
                "ok": True,
                "hasApiKey": bool(api_key),
                "maskedKey": mask_api_key(api_key),
                "customTemplateId": cfg.get("custom_template_id"),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_probe_key(self, request: web.Request) -> web.Response:
        denied = self._require_deployer_mode()
        if denied is not None:
            return denied

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "authValid": False, "error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "authValid": False, "error": "Invalid payload"}, status=400)

        api_key = str(body.get("apiKey") or "").strip()
        tpl_id = str(body.get("templateId") or "casls01eko").strip() or "casls01eko"
        status, data = await self.client.probe_api_key(api_key, template_id=tpl_id)
        return web.json_response(data, status=status, headers={"Cache-Control": "no-store"})

    async def _handle_balance(self, _request: web.Request) -> web.Response:
        denied = self._require_deployer_mode()
        if denied is not None:
            return denied

        api_key = get_api_key(self.config_path)
        now = time.monotonic()
        need_key_meta = bool(api_key) and (
            api_key != self._key_meta_cache_key or (now - self._key_meta_cache_ts) >= 600.0
        )
        if need_key_meta:
            (status, data), key_meta = await asyncio.gather(
                self.client.fetch_balance(api_key),
                self.client.fetch_api_key_metadata(api_key),
            )
            if key_meta is not None:
                self._key_meta_cache_key = api_key
                self._key_meta_cache_ts = time.monotonic()
                self._key_meta_cache_data = key_meta
        else:
            status, data = await self.client.fetch_balance(api_key)
            key_meta = self._key_meta_cache_data if api_key == self._key_meta_cache_key else None
        if status == 200 and isinstance(data, dict) and key_meta is not None:
            data["keyInfo"] = key_meta
        return web.json_response(data, status=status, headers={"Cache-Control": "no-store"})

    async def _handle_runpod_v2(self, request: web.Request, subpath: str) -> web.StreamResponse:
        denied = self._require_deployer_mode()
        if denied is not None:
            return denied

        api_key = get_api_key(self.config_path)
        return await self.client.proxy_rest_v2(request, subpath, api_key)

    async def _handle_pod_health(self, request: web.Request, pod_id: str) -> web.Response:
        denied = self._require_deployer_mode()
        if denied is not None:
            return denied

        try:
            raw_port = int(request.query.get("port") or 7860)
        except (TypeError, ValueError):
            raw_port = 7860
        port = raw_port if 1 <= raw_port <= 65535 else 7860
        token = str(request.query.get("token") or "").strip()
        status, data = await self.client.check_pod_health(pod_id, port=port, token=token)
        return web.json_response(data, status=status, headers={"Cache-Control": "no-store"})

    async def _handle_pod_logs_ws(self, request: web.Request, pod_id: str) -> web.StreamResponse:
        denied = self._require_deployer_mode()
        if denied is not None:
            return denied

        api_key = get_api_key(self.config_path)
        return await self.client.stream_pod_logs_ws(request, pod_id, api_key)

    async def _handle_pod_exec(self, request: web.Request) -> web.Response:
        if not is_loopback_bridge_request(request):
            return web.json_response({"ok": False, "error": "Loopback access only."}, status=403)

        pod_id = str((self.state.active_pod or {}).get("podId") or "").strip()
        if self.state.mode != "remote" or not is_valid_pod_id(pod_id):
            return web.json_response({"ok": False, "error": "No active RunPod pod connected."}, status=400)

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body."}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "Invalid payload."}, status=400)

        command = body.get("command")
        if not isinstance(command, str) or not command.strip():
            return web.json_response({"ok": False, "error": "Field 'command' must be a non-empty string."}, status=400)

        cwd_raw = body.get("cwd")
        cwd = cwd_raw.strip() if isinstance(cwd_raw, str) and cwd_raw.strip() else "/workspace/ComfyUI"
        timeout_raw = body.get("timeout", 600.0)
        try:
            timeout_s = float(timeout_raw) if timeout_raw is not None else 600.0
        except (TypeError, ValueError):
            timeout_s = 600.0

        result = await self.pod_executor.execute(
            pod_id,
            command,
            cwd=cwd,
            timeout_s=timeout_s,
            extra_secrets=[get_api_key(self.config_path)],
        )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def _handle_connect(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Invalid payload"}, status=400)

        pod_id = str(body.get("podId") or "").strip()
        if not is_valid_pod_id(pod_id):
            return web.json_response({"error": "Invalid podId"}, status=400)

        price_val = body.get("price")
        try:
            price = float(price_val) if price_val is not None else 0.0
        except (TypeError, ValueError):
            price = 0.0

        started_raw = body.get("startedAtMs")
        try:
            started_at_ms = int(float(started_raw)) if started_raw is not None else int(time.time() * 1000)
            if started_at_ms <= 0:
                started_at_ms = int(time.time() * 1000)
        except (TypeError, ValueError):
            started_at_ms = int(time.time() * 1000)

        try:
            active_pods_count = int(body.get("activePodsCount")) if body.get("activePodsCount") is not None else 1
            if active_pods_count < 0:
                active_pods_count = 1
        except (TypeError, ValueError):
            active_pods_count = 1

        try:
            active_pods_hourly = float(body.get("activePodsHourly")) if body.get("activePodsHourly") is not None else price
            if active_pods_hourly < 0:
                active_pods_hourly = price
        except (TypeError, ValueError):
            active_pods_hourly = price

        try:
            raw_port = int(body.get("port") or 7860)
        except (TypeError, ValueError):
            raw_port = 7860
        port_num = raw_port if 1 <= raw_port <= 65535 else 7860
        token = str(body.get("token") or "").strip()

        active_pod = {
            "podId": pod_id,
            "gpuName": str(body.get("gpuName") or "GPU").strip() or "GPU",
            "price": price,
            "cloudType": str(body.get("cloudType") or "COMMUNITY").strip().upper(),
            "port": port_num,
            "token": token,
            "startedAtMs": started_at_ms,
            "activePodsCount": active_pods_count,
            "activePodsHourly": active_pods_hourly,
        }
        await self.activate_pod_connection(active_pod)
        if self.cloud_agent_manager is not None and hasattr(self.cloud_agent_manager, "wait_for_agent_key"):
            with contextlib.suppress(Exception):
                await self.cloud_agent_manager.wait_for_agent_key(timeout_s=2.5)
        return web.json_response({"ok": True, "mode": "remote", "activePod": active_pod})

    def get_pod_capabilities(self, pod_id: str) -> dict[str, Any]:
        """Return cached capability metadata for pod_id."""
        return dict(self._pod_capabilities.get(pod_id) or {})

    def _track_bg_task(self, coro: Awaitable[Any]) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def activate_pod_connection(
        self,
        active_pod: dict[str, Any],
        capabilities: Optional[dict[str, Any]] = None,
    ) -> None:
        """Transition proxy to remote mode for active_pod and schedule background syncs."""
        pod_id = str(active_pod.get("podId") or "").strip()
        port_num = int(active_pod.get("port") or 7860)
        token = str(active_pod.get("token") or "").strip()

        self.state.active_pod = active_pod
        self.state.mode = "remote"
        self.state.clear_cache_next = True
        self._pods_summary_cache_ts = 0.0
        self._pods_summary_cache_data = None
        if isinstance(capabilities, dict):
            self._pod_capabilities[pod_id] = dict(capabilities)

        save_config({"active_pod": active_pod}, self.config_path)
        record_pod_activity(pod_id, config_path=self.config_path)
        if self.cloud_agent_manager is not None:
            self.cloud_agent_manager.start_for_pod(pod_id, port=port_num, token=token)

        async def _post_connect_sync() -> None:
            pod_origin = build_pod_http_origin(pod_id, port_num)
            caps = dict(capabilities) if isinstance(capabilities, dict) else {}
            if not caps:
                try:
                    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3.0)) as session:
                        async with session.get(
                            f"{pod_origin}/api/terminal/capabilities",
                            headers={"User-Agent": DEFAULT_UPSTREAM_USER_AGENT},
                        ) as resp:
                            if resp.status == 200:
                                parsed = await resp.json(content_type=None)
                                if isinstance(parsed, dict):
                                    caps = parsed
                                    self._pod_capabilities[pod_id] = dict(parsed)
                except Exception:
                    pass
            comfy_ver = str(caps.get("comfyVersion") or "").strip()
            if comfy_ver:
                with contextlib.suppress(Exception):
                    sync_comfyui_version(resolve_comfyui_root(), comfy_ver)
            with contextlib.suppress(Exception):
                await sync_workflows_bidirectional(
                    pod_origin,
                    resolve_local_workflows_dir(),
                    token=token,
                )

        with contextlib.suppress(RuntimeError):
            self._track_bg_task(_post_connect_sync())

    async def ensure_connected_pod(self) -> Optional[dict[str, Any]]:
        """Return current connected pod or auto-connect to the most recently active pod with Web Terminal."""
        if self.state.mode == "remote":
            cur = self.state.active_pod or {}
            pid = str(cur.get("podId") or "").strip()
            if is_valid_pod_id(pid):
                return {
                    "podId": pid,
                    "port": int(cur.get("port") or 7860),
                    "token": str(cur.get("token") or ""),
                    "capabilities": self.get_pod_capabilities(pid),
                }

        async with self._connect_lock:
            if self.state.mode == "remote":
                cur = self.state.active_pod or {}
                pid = str(cur.get("podId") or "").strip()
                if is_valid_pod_id(pid):
                    return {
                        "podId": pid,
                        "port": int(cur.get("port") or 7860),
                        "token": str(cur.get("token") or ""),
                        "capabilities": self.get_pod_capabilities(pid),
                    }

            cfg = load_config(self.config_path)
            api_key = str(cfg.get("api_key") or "").strip()
            if not api_key:
                return None

            pods = await self.client.list_pods(api_key)
            if not pods:
                return None

            selected = await select_best_pod(
                pods,
                cfg.get("pod_last_used_at") or {},
                last_active_pod_id=str(cfg.get("last_active_pod_id") or ""),
            )
            if selected is None:
                return None

            pod, caps = selected
            pod_id = str(pod.get("id") or "").strip()
            port_num = extract_primary_http_port(pod)
            gpu_info = pod.get("gpu") if isinstance(pod.get("gpu"), dict) else {}
            gpu_name = str(gpu_info.get("displayName") or gpu_info.get("id") or pod.get("name") or "GPU").strip()
            active_pod = {
                "podId": pod_id,
                "gpuName": gpu_name or "GPU",
                "price": compute_pod_hourly_cost(pod),
                "cloudType": str(pod.get("cloudType") or "COMMUNITY").strip().upper(),
                "port": port_num,
                "token": "",
                "startedAtMs": int(time.time() * 1000),
                "activePodsCount": len(
                    [p for p in pods if str(p.get("status") or "").strip().upper() not in ("EXITED", "TERMINATED")]
                ),
                "activePodsHourly": round(
                    sum(
                        compute_pod_hourly_cost(p)
                        for p in pods
                        if str(p.get("status") or "").strip().upper() not in ("EXITED", "TERMINATED")
                    ),
                    4,
                ),
            }
            await self.activate_pod_connection(active_pod, capabilities=caps)
            return {
                "podId": pod_id,
                "port": port_num,
                "token": "",
                "capabilities": caps,
            }

    async def resolve_headless_pod(self) -> Optional[dict[str, Any]]:
        """Resolve a target pod for headless App requests without leaving deployer mode."""
        if self.state.mode == "remote":
            cur = self.state.active_pod or {}
            pid = str(cur.get("podId") or "").strip()
            if is_valid_pod_id(pid):
                return {
                    "podId": pid,
                    "port": int(cur.get("port") or 7860),
                    "token": str(cur.get("token") or ""),
                    "capabilities": self.get_pod_capabilities(pid),
                }

        now = time.monotonic()
        if (
            self._headless_pod_cache is not None
            and (now - self._headless_pod_cache_ts) < 30.0
        ):
            return self._headless_pod_cache

        async with self._connect_lock:
            if self.state.mode == "remote":
                cur = self.state.active_pod or {}
                pid = str(cur.get("podId") or "").strip()
                if is_valid_pod_id(pid):
                    return {
                        "podId": pid,
                        "port": int(cur.get("port") or 7860),
                        "token": str(cur.get("token") or ""),
                        "capabilities": self.get_pod_capabilities(pid),
                    }
            now = time.monotonic()
            if (
                self._headless_pod_cache is not None
                and (now - self._headless_pod_cache_ts) < 30.0
            ):
                return self._headless_pod_cache

            cfg = load_config(self.config_path)
            api_key = str(cfg.get("api_key") or "").strip()
            if not api_key:
                return None

            pods = await self.client.list_pods(api_key)
            if not pods:
                return None

            selected = await select_best_pod(
                pods,
                cfg.get("pod_last_used_at") or {},
                last_active_pod_id=str(cfg.get("last_active_pod_id") or ""),
            )
            if selected is None:
                return None

            pod, caps = selected
            pod_id = str(pod.get("id") or "").strip()
            port_num = extract_primary_http_port(pod)
            self._pod_capabilities[pod_id] = dict(caps)
            resolved = {
                "podId": pod_id,
                "port": port_num,
                "token": "",
                "capabilities": caps,
            }
            self._headless_pod_cache = resolved
            self._headless_pod_cache_ts = time.monotonic()
            return resolved

    def _active_pod_origin_and_token(self) -> Optional[tuple[str, str, str, bool]]:
        cur = self.state.active_pod
        if self.state.mode != "remote" or not isinstance(cur, dict):
            return None
        pid = str(cur.get("podId") or "").strip()
        if not is_valid_pod_id(pid):
            return None
        port_num = int(cur.get("port") or 7860)
        token = str(cur.get("token") or "").strip()
        caps = self._pod_capabilities.get(pid) or {}
        has_prov = bool(caps.get("provisioner", True))
        return pid, build_pod_http_origin(pid, port_num), token, has_prov

    async def _handle_pending_launch_set(self, request: web.Request) -> web.Response:
        if not is_loopback_bridge_request(request):
            return web.json_response({"ok": False, "error": "Loopback access only."}, status=403)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body."}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "JSON object expected."}, status=400)

        kind = str(body.get("kind") or "graph").strip().lower()
        if kind not in ("graph", "api", "path"):
            kind = "graph"
        payload = body.get("payload")
        name = str(body.get("name") or "").strip()

        if isinstance(payload, dict):
            models = extract_models_from_workflow(payload)
            if models:
                with contextlib.suppress(Exception):
                    register_dynamic_models(models)

        self._pending_launch = {
            "kind": kind,
            "payload": payload,
            "name": name,
            "createdAt": time.time(),
        }

        conn = await self.ensure_connected_pod()
        return web.json_response(
            {
                "ok": True,
                "connected": conn is not None,
                "podId": conn["podId"] if conn else None,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_pending_launch_get(self, _request: web.Request) -> web.Response:
        pending = self._pending_launch
        if pending is None:
            return web.json_response({"ok": True, "pending": False}, headers={"Cache-Control": "no-store"})
        return web.json_response(
            {
                "ok": True,
                "pending": True,
                "kind": pending.get("kind") or "graph",
                "name": pending.get("name") or "",
            },
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_pending_launch_consume(self, request: web.Request) -> web.Response:
        if not is_loopback_bridge_request(request):
            return web.json_response({"ok": False, "error": "Loopback access only."}, status=403)
        pending = self._pending_launch
        self._pending_launch = None
        if pending is None:
            return web.json_response({"ok": True, "pending": False}, headers={"Cache-Control": "no-store"})

        kind = str(pending.get("kind") or "graph")
        payload = pending.get("payload")
        name = str(pending.get("name") or "")

        active = self._active_pod_origin_and_token()
        if active is not None:
            _pid, pod_origin, token, has_prov = active
            if kind == "path" and isinstance(payload, str):
                with contextlib.suppress(Exception):
                    await push_workflow_if_missing_on_pod(
                        pod_origin,
                        payload,
                        resolve_local_workflows_dir(),
                        token=token,
                    )
            if isinstance(payload, dict):
                input_files = extract_input_filenames_from_workflow(payload)
                if input_files:
                    with contextlib.suppress(Exception):
                        await sync_local_inputs_to_pod(
                            pod_origin,
                            resolve_local_input_dir(),
                            input_files,
                            has_provisioner=has_prov,
                            token=token,
                        )

        return web.json_response(
            {
                "ok": True,
                "pending": True,
                "kind": kind,
                "payload": payload,
                "name": name,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_sync_inputs(self, request: web.Request) -> web.Response:
        if not is_loopback_bridge_request(request):
            return web.json_response({"ok": False, "error": "Loopback access only."}, status=403)
        active = self._active_pod_origin_and_token()
        if active is None:
            return web.json_response({"ok": False, "error": "No active pod."}, status=400)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body."}, status=400)
        filenames = body.get("filenames") if isinstance(body, dict) else []
        if not isinstance(filenames, list) or not filenames:
            return web.json_response({"ok": True, "uploaded": [], "skipped": []})
        _pid, pod_origin, token, has_prov = active
        res = await sync_local_inputs_to_pod(
            pod_origin,
            resolve_local_input_dir(),
            filenames,
            has_provisioner=has_prov,
            token=token,
        )
        return web.json_response(res, headers={"Cache-Control": "no-store"})

    async def _handle_pod_download_start(self, request: web.Request) -> web.Response:
        if not is_loopback_bridge_request(request):
            return web.json_response({"ok": False, "error": "Loopback access only."}, status=403)
        active = self._active_pod_origin_and_token()
        if active is None:
            return web.json_response({"ok": False, "error": "No active RunPod pod connected."}, status=400)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body."}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "JSON object expected."}, status=400)

        url = str(body.get("url") or "").strip()
        save_path = str(body.get("savePath") or "").replace("\\", "/").strip()
        filename = str(body.get("filename") or "").strip()
        directory = str(body.get("directory") or "").strip()

        if not filename and save_path:
            filename = save_path.rsplit("/", 1)[-1]
        if not filename and url:
            filename = urlparse(url).path.rsplit("/", 1)[-1]
        if not directory and "/models/" in save_path:
            after_models = save_path.split("/models/", 1)[1]
            directory = after_models.split("/", 1)[0]
        if not directory and filename:
            idx = load_catalog_index(get_stubs_root(resolve_comfyui_root()))
            meta = idx.get(filename)
            if meta and meta.get("directory"):
                directory = meta["directory"]
        directory = directory or "checkpoints"

        _pid, pod_origin, token, has_prov = active
        headers = {"User-Agent": DEFAULT_UPSTREAM_USER_AGENT, "Origin": pod_origin}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        target_path = "/api/terminal/provision/models" if has_prov else "/queue_download"
        payload = {"models": [{"filename": filename, "folder": directory, "url": url}]}

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25.0, connect=10.0)) as session:
            async with session.post(f"{pod_origin}{target_path}", headers=headers, json=payload) as resp:
                data = await resp.json(content_type=None)
                if resp.status == 404 and has_prov:
                    # Pod doesn't have updated ComfyUI-Web-Terminal routes; fall back directly
                    async with session.post(f"{pod_origin}/queue_download", headers=headers, json=payload) as fb:
                        resp = fb
                        data = await fb.json(content_type=None)
                if resp.status >= 400 or not isinstance(data, dict):
                    err = data.get("error") if isinstance(data, dict) else f"HTTP {resp.status}"
                    return web.json_response({"ok": False, "error": str(err)}, status=502)
                queued = data.get("queued") or []
                rejected = data.get("rejected") or []
                if not queued and rejected:
                    err = rejected[0].get("error") if isinstance(rejected[0], dict) else "Download rejected"
                    return web.json_response({"ok": False, "error": str(err), "rejected": rejected}, status=400)
                first = queued[0] if queued and isinstance(queued[0], dict) else {}
                return web.json_response(
                    {
                        "ok": True,
                        "id": str(first.get("download_id") or ""),
                        "filename": str(first.get("filename") or filename),
                        "queued": queued,
                    },
                    headers={"Cache-Control": "no-store"},
                )

    async def _handle_pod_download_status(self, request: web.Request) -> web.Response:
        active = self._active_pod_origin_and_token()
        if active is None:
            return web.json_response({"ok": False, "active": False, "items": []}, status=400)
        ids = str(request.query.get("ids") or "").strip()
        _pid, pod_origin, token, has_prov = active
        headers = {"User-Agent": DEFAULT_UPSTREAM_USER_AGENT, "Origin": pod_origin}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        q = f"?ids={ids}" if ids else ""
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15.0, connect=8.0)) as session:
            if has_prov:
                async with session.get(f"{pod_origin}/api/terminal/provision/status{q}", headers=headers) as resp:
                    if resp.status == 200:
                        data = await resp.json(content_type=None)
                        return web.json_response(data, headers={"Cache-Control": "no-store"})
            async with session.get(f"{pod_origin}/download_status{q}", headers=headers) as resp:
                data = await resp.json(content_type=None)
                downloads = data.get("downloads") if isinstance(data, dict) else {}
                items = []
                is_active = False
                if isinstance(downloads, dict):
                    for did, info in downloads.items():
                        if not isinstance(info, dict):
                            continue
                        st = str(info.get("status") or "unknown").lower()
                        if st in ("queued", "downloading", "verifying", "downloaded"):
                            is_active = True
                        dl_b = float(info.get("downloaded_bytes") or 0)
                        tot_b = float(info.get("total_bytes") or info.get("expected_size") or 0)
                        pct = min(100.0, round(dl_b / tot_b * 100.0, 2)) if tot_b > 0 else (100.0 if st == "completed" else 0.0)
                        items.append(
                            {
                                "id": str(did),
                                "filename": str(info.get("filename") or ""),
                                "folder": str(info.get("folder") or ""),
                                "status": st,
                                "downloaded": int(dl_b),
                                "total": int(tot_b),
                                "percent": pct,
                                **({"error": str(info["error"])} if info.get("error") else {}),
                            }
                        )
                return web.json_response(
                    {"ok": resp.status < 400, "active": is_active, "items": items},
                    headers={"Cache-Control": "no-store"},
                )

    async def _handle_pod_download_cancel(self, request: web.Request) -> web.Response:
        if not is_loopback_bridge_request(request):
            return web.json_response({"ok": False, "error": "Loopback access only."}, status=403)
        active = self._active_pod_origin_and_token()
        if active is None:
            return web.json_response({"ok": False, "error": "No active pod."}, status=400)
        try:
            body = await request.json()
        except Exception:
            body = {}
        _pid, pod_origin, token, has_prov = active
        headers = {"User-Agent": DEFAULT_UPSTREAM_USER_AGENT, "Origin": pod_origin}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15.0, connect=8.0)) as session:
            target = "/api/terminal/provision/cancel" if has_prov else "/cancel_download"
            async with session.post(f"{pod_origin}{target}", headers=headers, json=body if isinstance(body, dict) else {}) as resp:
                data = await resp.json(content_type=None)
                return web.json_response(
                    data if isinstance(data, dict) else {"ok": resp.status < 400},
                    status=resp.status if resp.status < 500 else 502,
                    headers={"Cache-Control": "no-store"},
                )

    async def _handle_disconnect(self, _request: web.Request) -> web.Response:
        self.state.mode = "deployer"
        self.state.clear_cache_next = True
        self._pods_summary_cache_ts = 0.0
        self._pods_summary_cache_data = None
        self._headless_pod_cache = None
        self._headless_pod_cache_ts = 0.0
        if self.cloud_agent_manager is not None:
            await self.cloud_agent_manager.disconnect()
        return web.json_response({"ok": True, "mode": "deployer"})

    async def _handle_pod_terminate(self, _request: web.Request) -> web.Response:
        active = self.state.active_pod
        pod_id = str((active or {}).get("podId") or "").strip()
        if not is_valid_pod_id(pod_id):
            self.state.mode = "deployer"
            self.state.clear_cache_next = True
            self._pods_summary_cache_ts = 0.0
            self._pods_summary_cache_data = None
            self._headless_pod_cache = None
            self._headless_pod_cache_ts = 0.0
            if self.cloud_agent_manager is not None:
                await self.cloud_agent_manager.disconnect()
            return web.json_response({"ok": False, "error": "Нет активного пода."}, status=400)

        api_key = get_api_key(self.config_path)
        status, result = await self.client.terminate_pod(pod_id, api_key)
        if status == 200 and result.get("ok"):
            self.state.active_pod = None
            self.state.mode = "deployer"
            self.state.clear_cache_next = True
            self._pods_summary_cache_ts = 0.0
            self._pods_summary_cache_data = None
            self._headless_pod_cache = None
            self._headless_pod_cache_ts = 0.0
            save_config({"active_pod": None}, self.config_path)
            if self.cloud_agent_manager is not None:
                await self.cloud_agent_manager.disconnect()
        return web.json_response(result, status=status)

    async def _handle_pods_summary(self, _request: web.Request) -> web.Response:
        now = time.monotonic()
        if (
            self._pods_summary_cache_data is not None
            and (now - self._pods_summary_cache_ts) < 55.0
        ):
            return web.json_response(
                self._pods_summary_cache_data,
                headers={"Cache-Control": "no-store"},
            )

        active = self.state.active_pod
        if now < self._pods_summary_backoff_until:
            if self._pods_summary_cache_data is not None:
                return web.json_response(
                    self._pods_summary_cache_data,
                    headers={"Cache-Control": "no-store"},
                )
            summary = None
        else:
            api_key = get_api_key(self.config_path)
            active_pod_id = str((active or {}).get("podId") or "").strip()
            summary = await self.client.fetch_active_pods_summary(api_key, active_pod_id=active_pod_id)
            if summary is None and getattr(self.client, "last_pods_summary_status", 0) == 429:
                self._pods_summary_backoff_until = time.monotonic() + 120.0

        if summary is None:
            fallback_count = 1 if isinstance(active, dict) else 0
            fallback_hourly = 0.0
            if isinstance(active, dict):
                try:
                    fallback_count = max(0, int(active.get("activePodsCount") or 1))
                except (TypeError, ValueError):
                    fallback_count = 1
                try:
                    fallback_hourly = float(
                        active.get("activePodsHourly")
                        if active.get("activePodsHourly") is not None
                        else (active.get("price") or 0.0)
                    )
                except (TypeError, ValueError):
                    fallback_hourly = 0.0
            return web.json_response(
                {
                    "ok": False,
                    "activePodsCount": fallback_count,
                    "activePodsHourly": fallback_hourly,
                    "activePodHourly": None,
                },
                headers={"Cache-Control": "no-store"},
            )

        payload = {"ok": True, **summary}
        self._pods_summary_cache_ts = time.monotonic()
        self._pods_summary_cache_data = payload

        if isinstance(self.state.active_pod, dict):
            self.state.active_pod["activePodsCount"] = summary["activePodsCount"]
            self.state.active_pod["activePodsHourly"] = summary["activePodsHourly"]
            active_pod_hourly = summary.get("activePodHourly")
            if isinstance(active_pod_hourly, (int, float)) and active_pod_hourly > 0:
                self.state.active_pod["price"] = float(active_pod_hourly)

        return web.json_response(payload, headers={"Cache-Control": "no-store"})

    async def _handle_pod_restart(self, _request: web.Request) -> web.Response:
        active = self.state.active_pod
        pod_id = str((active or {}).get("podId") or "").strip()
        if not is_valid_pod_id(pod_id):
            return web.json_response({"ok": False, "error": "Нет активного пода."}, status=400)

        api_key = get_api_key(self.config_path)
        status, result = await self.client.restart_pod(pod_id, api_key)
        return web.json_response(result, status=status)

    async def _handle_open_url(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        url = str((body or {}).get("url") or "").strip() if isinstance(body, dict) else ""
        parsed = urlparse(url)
        if parsed.scheme not in ("https", "http") or not parsed.netloc:
            return web.json_response({"error": "Only valid http(s) URLs are allowed"}, status=400)

        opened = bool(self.url_opener(url))
        return web.json_response({"ok": opened, "url": url})

    async def _handle_auto_download(self, request: web.Request) -> web.Response:
        cfg = load_config(self.config_path)
        current = bool(cfg.get("auto_download_outputs", True))
        enabled = not current
        try:
            body = await request.json()
            if isinstance(body, dict) and isinstance(body.get("enabled"), bool):
                enabled = body["enabled"]
        except Exception:
            pass
        save_config({"auto_download_outputs": enabled}, self.config_path)
        return web.json_response(
            {"ok": True, "autoDownloadOutputs": enabled},
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_agent_refresh(self, _request: web.Request) -> web.Response:
        if self.pod_proxy is not None and hasattr(self.pod_proxy, "clear_extension_cache"):
            with contextlib.suppress(Exception):
                self.pod_proxy.clear_extension_cache()
        refreshed = False
        if self.cloud_agent_manager is not None:
            if hasattr(self.cloud_agent_manager, "trigger_refresh"):
                refreshed = bool(self.cloud_agent_manager.trigger_refresh())
            if hasattr(self.cloud_agent_manager, "schedule_chat_sync"):
                with contextlib.suppress(Exception):
                    self.cloud_agent_manager.schedule_chat_sync(delay_s=0.1)
        st = (
            self.cloud_agent_manager.get_status()
            if self.cloud_agent_manager is not None
            else {"state": "idle"}
        )
        return web.json_response(
            {"ok": True, "refreshed": refreshed, "agent": st},
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_llm_select(self, request: web.Request) -> web.Response:
        if self.cloud_agent_manager is None:
            return web.json_response({"ok": False, "error": "CloudAgentManager unavailable"}, status=503)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "JSON object expected"}, status=400)
        provider = str(body.get("provider") or "").strip().lower()
        model = str(body.get("model") or "").strip()
        reasoning = str(body.get("reasoning") or "").strip().lower()
        selected = self.cloud_agent_manager.router.set_selection(provider, model, reasoning)
        await self.cloud_agent_manager.tunnel_client.sync_mode(selected.get("provider") == "comfy_cloud")
        return web.json_response({"ok": True, "selected": selected}, headers={"Cache-Control": "no-store"})
