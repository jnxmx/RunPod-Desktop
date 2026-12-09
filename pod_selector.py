"""Automatic pod selection filtered by live ComfyUI-Web-Terminal readiness."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Awaitable, Callable, Optional

import aiohttp

from .proxy import DEFAULT_UPSTREAM_USER_AGENT, build_pod_http_origin
from .runpod_client import is_valid_pod_id

ProbeFn = Callable[[str, int], Awaitable[Optional[dict[str, Any]]]]


def extract_primary_http_port(pod: dict[str, Any]) -> int:
    """Determine the primary ComfyUI HTTP port for a RunPod pod dict."""
    if not isinstance(pod, dict):
        return 7860
    http_ports: list[int] = []

    raw_ports = pod.get("ports")
    if isinstance(raw_ports, str):
        raw_list = [p.strip() for p in raw_ports.split(",") if p.strip()]
    elif isinstance(raw_ports, list):
        raw_list = [str(p).strip() for p in raw_ports if str(p).strip()]
    else:
        raw_list = []

    for spec in raw_list:
        low = spec.lower()
        if "/http" in low or low.isdigit():
            num_part = spec.split("/", 1)[0].strip()
            try:
                pnum = int(num_part)
                if 1 <= pnum <= 65535 and pnum not in http_ports:
                    http_ports.append(pnum)
            except ValueError:
                continue

    runtime = pod.get("runtime")
    if isinstance(runtime, dict) and isinstance(runtime.get("ports"), list):
        for entry in runtime["ports"]:
            if not isinstance(entry, dict):
                continue
            ptype = str(entry.get("type") or "").lower()
            priv = entry.get("privatePort") or entry.get("port")
            if ptype in ("http", "") and priv is not None:
                try:
                    pnum = int(priv)
                    if 1 <= pnum <= 65535 and pnum not in http_ports:
                        http_ports.append(pnum)
                except (TypeError, ValueError):
                    continue

    if 7860 in http_ports:
        return 7860
    if 8188 in http_ports:
        return 8188
    if http_ports:
        return http_ports[0]
    return 7860


def _parse_pod_timestamp(pod: dict[str, Any]) -> float:
    """Extract a sortable timestamp (seconds) from pod metadata."""
    for key in ("lastStartedAt", "createdAt", "startedAt"):
        raw = pod.get(key)
        if isinstance(raw, (int, float)) and raw > 0:
            return float(raw) / 1000.0 if raw > 1e12 else float(raw)
        if isinstance(raw, str) and raw.strip():
            txt = raw.strip().replace("Z", "+00:00")
            try:
                return datetime.fromisoformat(txt).timestamp()
            except ValueError:
                continue
    return 0.0


async def probe_pod_web_terminal(
    pod_id: str,
    port: int = 7860,
    *,
    timeout_s: float = 2.5,
    http_origin_builder: Callable[[str, int], str] = build_pod_http_origin,
    session: Optional[aiohttp.ClientSession] = None,
) -> Optional[dict[str, Any]]:
    """Verify pod runs ComfyUI + ComfyUI-Web-Terminal and return its capabilities.

    Tries /api/terminal/capabilities first, falling back to /terminal or
    /api/terminal/exec for older pods without the new provisioner endpoint.
    """
    if not is_valid_pod_id(pod_id):
        return None

    origin = http_origin_builder(pod_id, port).rstrip("/")
    headers = {
        "User-Agent": DEFAULT_UPSTREAM_USER_AGENT,
        "Origin": origin,
        "Accept": "application/json",
    }
    owns_session = session is None
    if owns_session:
        timeout = aiohttp.ClientTimeout(total=timeout_s, connect=min(2.0, timeout_s))
        session = aiohttp.ClientSession(timeout=timeout)

    try:
        cap_url = f"{origin}/api/terminal/capabilities"
        try:
            async with session.get(cap_url, headers=headers, allow_redirects=False) as resp:
                if resp.status == 200:
                    data = await resp.json(content_type=None)
                    if isinstance(data, dict) and data.get("webTerminal") is True:
                        return {
                            "ok": True,
                            "webTerminal": True,
                            "provisioner": bool(data.get("provisioner", True)),
                            "hfDownloader": bool(data.get("hfDownloader", True)),
                            "comfyVersion": str(data.get("comfyVersion") or ""),
                            "modelsRoot": str(data.get("modelsRoot") or ""),
                            "inputDir": str(data.get("inputDir") or ""),
                        }
                if resp.status in (502, 503, 504):
                    return None
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            return None

        # Fallback for older pods running ComfyUI-Web-Terminal without /capabilities
        term_url = f"{origin}/terminal"
        try:
            async with session.get(term_url, headers=headers, allow_redirects=False) as resp:
                if resp.status == 200:
                    body = await resp.text(errors="replace")
                    if "terminal" in body.lower() or "xterm" in body.lower():
                        return {
                            "ok": True,
                            "webTerminal": True,
                            "provisioner": False,
                            "hfDownloader": True,
                            "comfyVersion": "",
                        }
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass

        exec_url = f"{origin}/api/terminal/exec"
        try:
            async with session.post(exec_url, headers=headers, data=b"{", allow_redirects=False) as resp:
                if resp.status == 400:
                    data = await resp.json(content_type=None)
                    if isinstance(data, dict) and ("ok" in data or "error" in data):
                        return {
                            "ok": True,
                            "webTerminal": True,
                            "provisioner": False,
                            "hfDownloader": True,
                            "comfyVersion": "",
                        }
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            pass

        return None
    finally:
        if owns_session and session is not None and not session.closed:
            await session.close()


async def select_best_pod(
    pods: list[dict[str, Any]],
    pod_last_used_at: dict[str, float],
    probe_fn: Optional[ProbeFn] = None,
    *,
    last_active_pod_id: str = "",
    max_concurrent: int = 5,
) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
    """Return (pod_dict, capabilities_dict) for the most recently active running pod with Web Terminal."""
    running: list[dict[str, Any]] = []
    for pod in pods or []:
        if not isinstance(pod, dict):
            continue
        pid = str(pod.get("id") or "").strip()
        if not is_valid_pod_id(pid):
            continue
        status = str(pod.get("desiredStatus") or pod.get("status") or "").strip().upper()
        # RunPod REST returns desiredStatus or status; accept RUNNING only
        pod_status = str(pod.get("status") or "").strip().upper()
        effective_status = pod_status or status
        if effective_status != "RUNNING":
            continue
        running.append(pod)

    if not running:
        return None

    clean_last_id = (last_active_pod_id or "").strip()

    def _sort_key(pod: dict[str, Any]) -> tuple[float, int, float]:
        pid = str(pod.get("id") or "").strip()
        used_ts = float(pod_last_used_at.get(pid, 0.0) or 0.0)
        is_last_bonus = 1 if (clean_last_id and pid == clean_last_id and used_ts == 0.0) else 0
        created_ts = _parse_pod_timestamp(pod)
        return (used_ts, is_last_bonus, created_ts)

    ordered = sorted(running, key=_sort_key, reverse=True)
    prober = probe_fn or probe_pod_web_terminal
    sem = asyncio.Semaphore(max(1, max_concurrent))

    async def _probe_candidate(pod: dict[str, Any]) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
        pid = str(pod.get("id") or "").strip()
        port = extract_primary_http_port(pod)
        async with sem:
            caps = await prober(pid, port)
        if caps and caps.get("webTerminal"):
            return (pod, caps)
        return None

    results = await asyncio.gather(*(_probe_candidate(p) for p in ordered), return_exceptions=True)
    for res in results:
        if isinstance(res, tuple):
            return res
    return None
