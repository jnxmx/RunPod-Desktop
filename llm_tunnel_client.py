"""Persistent WebSocket client connecting Pod CloudMITMProxy to Desktop LLMRouter."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any, Callable, Optional

import aiohttp

from .llm_providers.router import LLMRouter
from .proxy import DEFAULT_UPSTREAM_USER_AGENT, build_pod_http_origin

logger = logging.getLogger("RunPod-Desktop.llm_tunnel")

AGENT_KEY_HEADER = "X-RP-Agent-Key"


class LLMTunnelClient:
    """Maintains a persistent WS tunnel to /__rp_llm_tunnel on the active pod."""

    def __init__(
        self,
        router: LLMRouter,
        *,
        http_origin_builder: Callable[[str, int], str] = build_pod_http_origin,
        on_state_change: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self.router = router
        self._http_origin_builder = http_origin_builder
        self._on_state_change = on_state_change
        self._pod_id = ""
        self._port = 7860
        self._token = ""
        self._agent_key = ""
        self._connected = False
        self._passthrough = False
        self._active_ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._runner_task: Optional[asyncio.Task[None]] = None
        self._active_requests: dict[str, asyncio.Task[None]] = {}
        self._send_lock = asyncio.Lock()
        self._nudge_event = asyncio.Event()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def is_same_target(self, pod_id: str, port: int, token: str, agent_key: str) -> bool:
        return (
            self._pod_id == pod_id
            and self._port == port
            and self._token == token
            and self._agent_key == agent_key
        )

    def nudge(self) -> None:
        """Wake reconnect backoff immediately when ComfyUI on pod finishes rebooting."""
        self._nudge_event.set()

    def _set_connected(self, value: bool) -> None:
        if self._connected != value:
            self._connected = value
            if self._on_state_change is not None:
                with contextlib.suppress(Exception):
                    self._on_state_change(value)

    async def start(
        self,
        pod_id: str,
        *,
        port: int = 7860,
        token: str = "",
        agent_key: str,
    ) -> None:
        await self.stop()
        self._pod_id = pod_id
        self._port = port
        self._token = token
        self._agent_key = agent_key
        self._runner_task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._set_connected(False)
        task = self._runner_task
        self._runner_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        for req_task in list(self._active_requests.values()):
            req_task.cancel()
        for req_task in list(self._active_requests.values()):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await req_task
        self._active_requests.clear()
        self._pod_id = ""
        self._agent_key = ""

    def _build_ws_url(self) -> str:
        origin = self._http_origin_builder(self._pod_id, self._port).rstrip("/")
        if origin.startswith("https://"):
            ws_origin = "wss://" + origin[8:]
        elif origin.startswith("http://"):
            ws_origin = "ws://" + origin[7:]
        else:
            ws_origin = origin
        return f"{ws_origin}/__rp_llm_tunnel"

    async def sync_mode(self, passthrough: bool) -> None:
        self._passthrough = bool(passthrough)
        ws = self._active_ws
        if ws is not None and not ws.closed:
            with contextlib.suppress(Exception):
                await self._send_frame(ws, {"type": "set_mode", "passthrough": self._passthrough})

    async def _send_frame(self, ws: aiohttp.ClientWebSocketResponse, frame: dict[str, Any]) -> None:
        async with self._send_lock:
            if not ws.closed:
                await ws.send_str(json.dumps(frame))

    async def _handle_request(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        req_id: str,
        payload: dict[str, Any],
    ) -> None:
        try:
            async for chunk in self.router.stream_turn(payload):
                if chunk:
                    await self._send_frame(
                        ws,
                        {"type": "llm_sse_chunk", "id": req_id, "data": chunk},
                    )
            await self._send_frame(ws, {"type": "llm_done", "id": req_id})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("LLM tunnel request %s failed: %s", req_id, exc)
            with contextlib.suppress(Exception):
                await self._send_frame(
                    ws,
                    {
                        "type": "llm_error",
                        "id": req_id,
                        "status": 502,
                        "message": str(exc),
                    },
                )
        finally:
            self._active_requests.pop(req_id, None)

    async def _run_loop(self) -> None:
        backoff = 1.0
        while self._pod_id and self._agent_key:
            ws_url = self._build_ws_url()
            origin = self._http_origin_builder(self._pod_id, self._port).rstrip("/")
            headers = {
                AGENT_KEY_HEADER: self._agent_key,
                "User-Agent": DEFAULT_UPSTREAM_USER_AGENT,
                "Origin": origin,
            }
            if self._token:
                headers["Authorization"] = f"Bearer {self._token}"

            timeout = aiohttp.ClientTimeout(total=None, connect=12)
            try:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.ws_connect(
                        ws_url,
                        headers=headers,
                        heartbeat=25.0,
                        max_msg_size=16 * 1024 * 1024,
                    ) as ws:
                        self._active_ws = ws
                        self._set_connected(True)
                        backoff = 1.0
                        with contextlib.suppress(Exception):
                            self._passthrough = self.router.get_selection().get("provider") == "comfy_cloud"
                        await self._send_frame(ws, {"type": "set_mode", "passthrough": self._passthrough})
                        async for msg in ws:
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                try:
                                    frame = json.loads(msg.data)
                                except ValueError:
                                    continue
                                if not isinstance(frame, dict):
                                    continue
                                ftype = frame.get("type")
                                if ftype == "llm_request":
                                    req_id = str(frame.get("id") or "")
                                    payload = frame.get("payload")
                                    if req_id and isinstance(payload, dict):
                                        old = self._active_requests.pop(req_id, None)
                                        if old is not None and not old.done():
                                            old.cancel()
                                        task = asyncio.create_task(self._handle_request(ws, req_id, payload))
                                        self._active_requests[req_id] = task
                                elif ftype == "llm_cancel":
                                    req_id = str(frame.get("id") or "")
                                    task = self._active_requests.pop(req_id, None)
                                    if task is not None and not task.done():
                                        task.cancel()
                            elif msg.type in (
                                aiohttp.WSMsgType.CLOSE,
                                aiohttp.WSMsgType.CLOSING,
                                aiohttp.WSMsgType.CLOSED,
                                aiohttp.WSMsgType.ERROR,
                            ):
                                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("LLM tunnel connection loop error: %s", exc)
            finally:
                self._active_ws = None
                self._set_connected(False)
                for req_task in list(self._active_requests.values()):
                    req_task.cancel()
                self._active_requests.clear()

            self._nudge_event.clear()
            try:
                await asyncio.wait_for(self._nudge_event.wait(), timeout=backoff)
                backoff = 1.0
            except asyncio.TimeoutError:
                backoff = min(backoff * 2.0, 15.0)
