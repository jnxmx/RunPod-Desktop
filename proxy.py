"""Transparent HTTP and WebSocket reverse proxy to the active RunPod pod."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import html
import json
import os
import re
import tempfile
import zlib
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

import aiohttp
from aiohttp import WSMsgType, web

from .runpod_client import is_valid_pod_id

WEB_DIR = Path(__file__).resolve().parent / "web"
RECONNECTING_HTML_PATH = WEB_DIR / "reconnecting.html"

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
    }
)

GUEST_AUTH_SCRIPT_TAG = b'<script src="/__rp_bridge/guest_auth.js"></script>'
POD_DESKTOP_BRIDGE_HEAD_TAGS = (
    b'<script>window.__comfyDesktop2Injected = true;</script>\n'
    b'<script src="/__rp_bridge/pod_desktop_bridge.js"></script>'
)
MODEL_SELECTOR_SCRIPT_TAG = b'<script src="/__rp_bridge/agent_model_selector.js"></script>'
TOPBAR_SCRIPT_TAG = b'<script src="/__rp_bridge/topbar.js"></script>'
HEAD_OPEN_RE = re.compile(rb"(<head\b[^>]*>)", re.IGNORECASE)
BODY_CLOSE_RE = re.compile(rb"</body>", re.IGNORECASE)
FEATURES_PATHS = frozenset({"/features", "/api/features"})
EXTENSIONS_LIST_PATHS = frozenset({"/extensions", "/api/extensions"})
GLOBAL_SUBGRAPHS_LIST_PATHS = frozenset({"/global_subgraphs", "/api/global_subgraphs"})
I18N_PATHS = frozenset({"/i18n", "/api/i18n"})
SYSTEM_STATS_PATHS = frozenset({"/system_stats", "/api/system_stats"})
MAX_EXT_CACHE_ENTRIES = 1600
MAX_EXT_CACHE_BYTES = 96 * 1024 * 1024


POD_CACHE_COOKIE_VERSION = "v3"


def _content_type_matches_path(path: str, content_type: str) -> bool:
    """Reject 502 HTML fallback pages disguised as JS/CSS/JSON/static assets."""
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if path.endswith((".js", ".mjs")):
        return "javascript" in ct or "ecmascript" in ct
    if path.endswith(".css"):
        return ct == "text/css"
    if path in I18N_PATHS or path.startswith("/api/global_subgraphs/") or path.endswith(".json"):
        return "json" in ct
    if path.endswith((".woff2", ".woff", ".ttf", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".ico")):
        return bool(ct) and ct not in ("text/html", "text/plain")
    if path.startswith("/api/"):
        return ct != "text/html"
    return True


def _cache_control_for_path(
    path: str,
    status_code: int = 200,
    content_type: Optional[str] = None,
) -> Optional[str]:
    """Return Cache-Control policy for static and immutable boot assets."""
    if path == "/":
        return "no-store"
    if status_code != 200:
        return None
    if content_type is not None and not _content_type_matches_path(path, content_type):
        return "no-store"
    if path.startswith("/extensions/"):
        return "private, max-age=3600"
    if path.startswith("/api/global_subgraphs/") and len(path) > len("/api/global_subgraphs/"):
        return "private, max-age=3600"
    if path in I18N_PATHS:
        return "private, max-age=300"
    if (
        path.startswith("/assets/")
        and not path.startswith("/assets/desktopHostSession-")
        and path.endswith((".js", ".css", ".woff2", ".woff", ".svg", ".png"))
    ):
        return "public, max-age=86400"
    return None


def _is_ram_cacheable_path(path: str) -> bool:
    """Return True when GET responses for path can be cached in per-pod RAM."""
    return path != "/" and _cache_control_for_path(path, 200) is not None
AGENT_ROUTE_PREFIXES = ("/api/agent", "/api/workflows")
MANAGER_POST_PREFIXES = ("/v2/manager/", "/api/v2/manager/", "/manager/", "/api/manager/")
DEFAULT_UPSTREAM_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)


def _normalize_upstream_user_agent(value: Optional[str]) -> str:
    """Use a browser-like User-Agent so Cloudflare on *.proxy.runpod.net does not 403 CLI clients."""
    ua = (value or "").strip()
    if ua.lower().startswith("mozilla/"):
        return ua
    return DEFAULT_UPSTREAM_USER_AGENT


def build_pod_http_origin(pod_id: str, port: int = 7860) -> str:
    """Return the RunPod proxy HTTPS origin for a pod's target HTTP port."""
    return f"https://{pod_id}-{int(port)}.proxy.runpod.net"


def build_pod_ws_origin(pod_id: str, port: int = 7860) -> str:
    """Return the RunPod proxy WSS origin for a pod's target WebSocket port."""
    return f"wss://{pod_id}-{int(port)}.proxy.runpod.net"


def _rewrite_origin_or_referer(value: str, target_origin: str) -> str:
    """Rewrite local Origin/Referer URLs so Cloudflare/RunPod ingress accepts them."""
    try:
        parsed = urlparse(value)
        if parsed.path or parsed.query:
            suffix = parsed.path or ""
            if parsed.query:
                suffix += f"?{parsed.query}"
            return f"{target_origin}{suffix}"
    except Exception:
        pass
    return target_origin


def _is_agent_route(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in AGENT_ROUTE_PREFIXES)


def _inject_topbar_script(html_bytes: bytes) -> bytes:
    """Inject guest_auth.js + pod_desktop_bridge.js in <head> and model selector + topbar.js before </body>."""
    out = html_bytes
    head_scripts: list[bytes] = []
    if GUEST_AUTH_SCRIPT_TAG not in out:
        head_scripts.append(GUEST_AUTH_SCRIPT_TAG)
    if b"pod_desktop_bridge.js" not in out:
        head_scripts.append(POD_DESKTOP_BRIDGE_HEAD_TAGS)
    if head_scripts:
        combined_head = b"\n".join(head_scripts)
        if HEAD_OPEN_RE.search(out):
            out = HEAD_OPEN_RE.sub(rb"\1\n" + combined_head, out, count=1)
        else:
            out = combined_head + b"\n" + out

    footer_tags = b""
    if MODEL_SELECTOR_SCRIPT_TAG not in out:
        footer_tags += MODEL_SELECTOR_SCRIPT_TAG + b"\n"
    if TOPBAR_SCRIPT_TAG not in out:
        footer_tags += TOPBAR_SCRIPT_TAG
    footer_tags = footer_tags.strip()
    if not footer_tags:
        return out
    if BODY_CLOSE_RE.search(out):
        return BODY_CLOSE_RE.sub(footer_tags + b"\n</body>", out, count=1)
    return out + b"\n" + footer_tags


def _decode_compressed_body(raw: bytes, encoding: str) -> tuple[bytes, bool]:
    """Decode gzip/deflate HTML body when upstream ignores Accept-Encoding: identity."""
    enc = encoding.strip().lower()
    if not enc or enc == "identity":
        return raw, True
    if enc == "gzip":
        return gzip.decompress(raw), True
    if enc == "deflate":
        try:
            return zlib.decompress(raw), True
        except zlib.error:
            return zlib.decompress(raw, -zlib.MAX_WBITS), True
    return raw, False


def normalize_remote_system_stats_body(
    raw_body: bytes,
    content_encoding: str = "",
) -> Optional[bytes]:
    """Ensure remote pod /system_stats reports /workspace/ComfyUI/main.py when argv[0] is relative."""
    try:
        decoded, ok = _decode_compressed_body(raw_body, content_encoding)
        if not ok:
            return None
        data = json.loads(decoded.decode("utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("system"), dict):
            return None
        sys_info = data["system"]
        argv = sys_info.get("argv")
        if isinstance(argv, list) and len(argv) > 0:
            first = str(argv[0] or "").strip()
            if first in ("main.py", "./main.py", "ComfyUI/main.py"):
                sys_info["argv"] = ["/workspace/ComfyUI/main.py", *argv[1:]]
        return json.dumps(data).encode("utf-8")
    except Exception:
        return None


_SIGNED_OUT_SESSION_RE = re.compile(
    r"if\(([A-Za-z_$][\w$]*)\.status===[`'\"]signed_out[`'\"]\)return\{status:[`'\"]signed_out[`'\"]\}"
)


_DESKTOP2_PROP_RE = re.compile(r"(\??\.)__comfyDesktop2\b")


def _patch_desktop2_bridge_js(
    raw_body: bytes,
    content_encoding: str = "",
) -> Optional[bytes]:
    """Redirect __comfyDesktop2 property accesses in proxied assets to __rpDesktop2Bridge."""
    try:
        decoded, ok = _decode_compressed_body(raw_body, content_encoding)
        if not ok:
            return None
        text = decoded.decode("utf-8")
        if "__comfyDesktop2" not in text:
            return None
        patched, count = _DESKTOP2_PROP_RE.subn(r"\1__rpDesktop2Bridge", text)
        if count == 0:
            return None
        return patched.encode("utf-8")
    except Exception:
        return None


def _patch_desktop_host_session_js(
    raw_body: bytes,
    content_encoding: str = "",
) -> Optional[bytes]:
    """Downgrade Electron's signed_out desktopHostSession to inactive when guest shim is active."""
    try:
        decoded, ok = _decode_compressed_body(raw_body, content_encoding)
        if not ok:
            return None
        text = decoded.decode("utf-8")
        patched, count = _SIGNED_OUT_SESSION_RE.subn(
            lambda m: (
                f'if({m.group(1)}.status==="signed_out")'
                'return window.__rpGuestAuthInstalled?{status:"inactive"}:{status:"signed_out"}'
            ),
            text,
            count=1,
        )
        if count == 0:
            return None
        return patched.encode("utf-8")
    except Exception:
        return None


def _wrap_plain_text_with_topbar(body_bytes: bytes, charset: str = "utf-8") -> bytes:
    """Wrap a plain-text document response in HTML so topbar.js can render."""
    text = body_bytes.decode(charset or "utf-8", errors="replace")
    escaped = html.escape(text)
    topbar_tag = TOPBAR_SCRIPT_TAG.decode("utf-8")
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>body{margin:0;padding:16px;background:#0d0e11;color:#e4e5e8;"
        "font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre-wrap;}"
        "pre{margin:0;font:inherit;white-space:pre-wrap;}</style></head>"
        f"<body><pre>{escaped}</pre>{topbar_tag}</body></html>"
    )
    return doc.encode("utf-8")


def _load_reconnecting_html() -> str:
    """Read the fallback reconnecting HTML page from disk."""
    if RECONNECTING_HTML_PATH.exists():
        return RECONNECTING_HTML_PATH.read_text(encoding="utf-8")
    return (
        "<!DOCTYPE html><html lang='ru'><body style='background:#18181b;color:#f4f4f5;"
        "font-family:sans-serif;padding:40px;text-align:center'>"
        "<h2>Под недоступен или перезагружается</h2>"
        "<button onclick=\"fetch('/__rp_bridge/disconnect',{method:'POST'}).then(()=>location.reload())\">"
        "← Вернуться в деплойер</button></body></html>"
    )


class PodProxy:
    """Reusable aiohttp client session proxy for HTTP streaming and WebSockets."""

    def __init__(
        self,
        http_origin_builder: Callable[[str], str] = build_pod_http_origin,
        ws_origin_builder: Callable[[str], str] = build_pod_ws_origin,
        on_ws_text: Optional[Callable[[str, str], None]] = None,
        agent_key_provider: Optional[Callable[[], str]] = None,
        agent_key_waiter: Optional[Callable[[], Awaitable[str]]] = None,
        on_agent_auth_error: Optional[Callable[[], Any]] = None,
        on_agent_turn_activity: Optional[Callable[[str], None]] = None,
        app_prompt_bridge: Optional[Any] = None,
        catalog_index_provider: Optional[Callable[[], dict[str, dict[str, str]]]] = None,
        catalog_refresher: Optional[Callable[[bool], Awaitable[None]]] = None,
        pod_capabilities_provider: Optional[Callable[[str], dict[str, Any]]] = None,
        local_output_dir_provider: Optional[Callable[[], Path]] = None,
    ) -> None:
        self._http_origin_builder = http_origin_builder
        self._ws_origin_builder = ws_origin_builder
        self._on_ws_text = on_ws_text
        self._agent_key_provider = agent_key_provider
        self._agent_key_waiter = agent_key_waiter
        self._on_agent_auth_error = on_agent_auth_error
        self._on_agent_turn_activity = on_agent_turn_activity
        self._app_prompt_bridge = app_prompt_bridge
        self._catalog_index_provider = catalog_index_provider
        self._catalog_refresher = catalog_refresher
        self._pod_capabilities_provider = pod_capabilities_provider
        self._local_output_dir_provider = local_output_dir_provider
        self._session: Optional[aiohttp.ClientSession] = None
        self._ext_cache_pod_id: str = ""
        self._warmed_pod_id: str = ""
        self._ext_cache: dict[str, tuple[dict[str, str], bytes, str]] = {}
        self._ext_cache_bytes: int = 0
        self._ext_inflight: dict[tuple[str, str], asyncio.Task[bool]] = {}
        self._ext_prefetch_sem = asyncio.Semaphore(32)
        self._ext_prefetch_tasks: set[asyncio.Task[None]] = set()
        self._client_ws_by_id: dict[str, set[web.WebSocketResponse]] = {}

    async def _resolve_agent_key(self) -> str:
        """Return cached agent key or await in-flight pod key resolution briefly."""
        agent_key = str(self._agent_key_provider() or "").strip() if self._agent_key_provider is not None else ""
        if not agent_key and self._agent_key_waiter is not None:
            with contextlib.suppress(Exception):
                agent_key = str(await self._agent_key_waiter() or "").strip()
        return agent_key

    async def broadcast_app_ws(self, client_id: str, payload: dict[str, Any]) -> None:
        """Broadcast a synthetic ComfyUI WS event to matching or all connected App WebSocket(s)."""
        text = json.dumps(payload)
        targets: list[web.WebSocketResponse] = []
        if client_id and client_id in self._client_ws_by_id:
            targets = list(self._client_ws_by_id.get(client_id) or ())
        else:
            for s in self._client_ws_by_id.values():
                targets.extend(s)
        for ws in targets:
            if not ws.closed:
                with contextlib.suppress(Exception):
                    await ws.send_str(text)

    def clear_extension_cache(self) -> None:
        """Clear cached static/boot files and cancel background prefetch tasks."""
        for task in list(self._ext_prefetch_tasks):
            if not task.done():
                task.cancel()
        self._ext_prefetch_tasks.clear()
        for task in list(self._ext_inflight.values()):
            if not task.done():
                task.cancel()
        self._ext_inflight.clear()
        self._ext_cache.clear()
        self._ext_cache_bytes = 0
        self._ext_cache_pod_id = ""
        self._warmed_pod_id = ""

    async def get_session(self) -> aiohttp.ClientSession:
        """Return a shared ClientSession with auto_decompress=False for raw pass-through."""
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=100, limit_per_host=64, ssl=True)
            timeout = aiohttp.ClientTimeout(total=None, connect=20, sock_connect=20)
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                auto_decompress=False,
            )
        return self._session

    async def close(self) -> None:
        """Close the shared proxy ClientSession."""
        self.clear_extension_cache()
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    def _serve_cached_extension(
        self,
        request: web.Request,
        path: str,
        clear_cache: bool,
    ) -> Optional[web.Response]:
        entry = self._ext_cache.get(path)
        if entry is None:
            return None
        cached_headers, raw_body, content_encoding = entry
        accept_enc = request.headers.get("Accept-Encoding", "").lower()
        body = raw_body
        headers = dict(cached_headers)
        if content_encoding and content_encoding.lower() not in accept_enc:
            decoded, ok = _decode_compressed_body(raw_body, content_encoding)
            if not ok:
                return None
            body = decoded
            for k in list(headers.keys()):
                if k.lower() in ("content-encoding", "content-length"):
                    del headers[k]
        cc = _cache_control_for_path(path, 200)
        if cc:
            headers["Cache-Control"] = cc
        if clear_cache:
            headers["Clear-Site-Data"] = '"cache"'
        return web.Response(status=200, headers=headers, body=body)

    async def _fetch_and_cache_extension(
        self,
        pod_id: str,
        port: int,
        token: str,
        path: str,
    ) -> bool:
        if self._ext_cache_pod_id != pod_id:
            self.clear_extension_cache()
            self._ext_cache_pod_id = pod_id
        if path in self._ext_cache:
            return True

        inflight_key = (pod_id, path)
        existing = self._ext_inflight.get(inflight_key)
        if existing is not None and not existing.done():
            return await asyncio.shield(existing)

        async def _do_fetch() -> bool:
            target_origin = self._build_http_origin(pod_id, port)
            target_url = f"{target_origin}{path}"
            headers = {
                "Host": urlparse(target_origin).netloc,
                "User-Agent": DEFAULT_UPSTREAM_USER_AGENT,
                "Accept-Encoding": "gzip",
            }
            if token:
                headers["Authorization"] = f"Bearer {token}"
            try:
                session = await self.get_session()
                async with self._ext_prefetch_sem:
                    async with session.get(
                        target_url,
                        headers=headers,
                        allow_redirects=False,
                        timeout=aiohttp.ClientTimeout(total=20, connect=10, sock_read=15),
                    ) as resp:
                        if resp.status != 200:
                            return False
                        if not _content_type_matches_path(path, resp.headers.get("Content-Type", "")):
                            return False
                        raw_body = await resp.read()
                        if self._ext_cache_pod_id != pod_id:
                            return False
                        content_encoding = resp.headers.get("Content-Encoding", "")
                        if path.startswith("/assets/") and path.endswith((".js", ".mjs")):
                            patched_js = _patch_desktop2_bridge_js(raw_body, content_encoding)
                            if patched_js is not None:
                                raw_body = patched_js
                                content_encoding = ""
                        if (
                            len(self._ext_cache) < MAX_EXT_CACHE_ENTRIES
                            and (self._ext_cache_bytes + len(raw_body)) <= MAX_EXT_CACHE_BYTES
                        ):
                            safe_headers = self._build_response_headers(
                                resp.headers,
                                target_origin,
                                drop_encoding=(content_encoding == "" and bool(resp.headers.get("Content-Encoding"))),
                                path=path,
                                clear_cache=False,
                                status_code=200,
                            )
                            for k in list(safe_headers.keys()):
                                if k.lower() == "content-length":
                                    del safe_headers[k]
                            if path not in self._ext_cache:
                                self._ext_cache[path] = (safe_headers, raw_body, content_encoding)
                                self._ext_cache_bytes += len(raw_body)
                        return True
            except Exception:
                return False
            finally:
                self._ext_inflight.pop(inflight_key, None)

        task = asyncio.create_task(_do_fetch())
        self._ext_inflight[inflight_key] = task
        return await asyncio.shield(task)

    def _schedule_paths_prefetch(
        self,
        pod_id: str,
        port: int,
        token: str,
        paths: list[str],
    ) -> None:
        if self._ext_cache_pod_id != pod_id:
            self.clear_extension_cache()
            self._ext_cache_pod_id = pod_id
        targets = [
            p
            for p in paths
            if isinstance(p, str)
            and _is_ram_cacheable_path(p)
            and "?" not in p
            and p not in self._ext_cache
        ][:MAX_EXT_CACHE_ENTRIES]
        if not targets:
            return

        async def _runner() -> None:
            await asyncio.gather(
                *(self._fetch_and_cache_extension(pod_id, port, token, p) for p in targets),
                return_exceptions=True,
            )

        task = asyncio.create_task(_runner())
        self._ext_prefetch_tasks.add(task)
        task.add_done_callback(self._ext_prefetch_tasks.discard)

    def _schedule_extensions_prefetch(
        self,
        pod_id: str,
        port: int,
        token: str,
        paths: list[str],
    ) -> None:
        self._schedule_paths_prefetch(
            pod_id,
            port,
            token,
            [p for p in paths if isinstance(p, str) and p.startswith("/extensions/")],
        )

    def _prefetch_from_json_payload(
        self,
        pod_id: str,
        port: int,
        token: str,
        raw_body: bytes,
        content_encoding: str,
        *,
        kind: str,
    ) -> None:
        with contextlib.suppress(Exception):
            decoded, ok = _decode_compressed_body(raw_body, content_encoding)
            if not ok:
                return
            parsed = json.loads(decoded.decode("utf-8"))
            if kind == "extensions" and isinstance(parsed, list):
                self._schedule_extensions_prefetch(pod_id, port, token, parsed)
            elif kind == "subgraphs" and isinstance(parsed, dict):
                sub_paths = [
                    f"/api/global_subgraphs/{k}"
                    for k in parsed.keys()
                    if isinstance(k, str) and k.strip()
                ]
                self._schedule_paths_prefetch(pod_id, port, token, sub_paths)

    def _schedule_boot_warmup(
        self,
        pod_id: str,
        port: int,
        token: str,
    ) -> None:
        """Warm /api/i18n, /extensions/*, and /api/global_subgraphs/* in background once per pod."""
        if self._warmed_pod_id == pod_id:
            return
        self._warmed_pod_id = pod_id

        async def _fetch_json_and_prefetch(api_path: str, kind: str) -> None:
            target_origin = self._build_http_origin(pod_id, port)
            headers = {
                "Host": urlparse(target_origin).netloc,
                "User-Agent": DEFAULT_UPSTREAM_USER_AGENT,
                "Accept-Encoding": "identity",
            }
            if token:
                headers["Authorization"] = f"Bearer {token}"
            with contextlib.suppress(Exception):
                session = await self.get_session()
                async with session.get(
                    f"{target_origin}{api_path}",
                    headers=headers,
                    allow_redirects=False,
                    timeout=aiohttp.ClientTimeout(total=15, connect=8, sock_read=12),
                ) as resp:
                    if resp.status != 200 or self._ext_cache_pod_id != pod_id:
                        return
                    raw = await resp.read()
                    self._prefetch_from_json_payload(
                        pod_id,
                        port,
                        token,
                        raw,
                        resp.headers.get("Content-Encoding", ""),
                        kind=kind,
                    )

        async def _warmup() -> None:
            await asyncio.gather(
                self._fetch_and_cache_extension(pod_id, port, token, "/api/i18n"),
                _fetch_json_and_prefetch("/api/extensions", "extensions"),
                _fetch_json_and_prefetch("/api/global_subgraphs", "subgraphs"),
                return_exceptions=True,
            )

        task = asyncio.create_task(_warmup())
        self._ext_prefetch_tasks.add(task)
        task.add_done_callback(self._ext_prefetch_tasks.discard)

    def _build_upstream_headers(
        self,
        request: web.Request,
        target_origin: str,
        force_identity: bool = False,
        drop_validators: bool = False,
    ) -> dict[str, str]:
        parsed_target = urlparse(target_origin)
        target_host = parsed_target.netloc
        headers: dict[str, str] = {}
        for k, v in request.headers.items():
            lk = k.lower()
            if lk in HOP_BY_HOP_HEADERS:
                continue
            if drop_validators and lk in ("if-none-match", "if-modified-since"):
                continue
            if lk == "origin":
                headers[k] = target_origin
                continue
            if lk == "referer":
                headers[k] = _rewrite_origin_or_referer(v, target_origin)
                continue
            if lk == "user-agent":
                continue
            if force_identity and lk == "accept-encoding":
                continue
            headers[k] = v

        headers["Host"] = target_host
        headers["User-Agent"] = _normalize_upstream_user_agent(request.headers.get("User-Agent"))
        if force_identity:
            headers["Accept-Encoding"] = "identity"
        return headers

    def _build_response_headers(
        self,
        upstream_headers: "aiohttp.typedefs.CIMultiDictProxy[str]",
        target_origin: str,
        *,
        drop_encoding: bool = False,
        path: str = "",
        clear_cache: bool = False,
        status_code: int = 200,
    ) -> dict[str, str]:
        headers: dict[str, str] = {}
        for k, v in upstream_headers.items():
            lk = k.lower()
            if lk in HOP_BY_HOP_HEADERS:
                continue
            if drop_encoding and lk in ("content-encoding", "content-length"):
                continue
            if lk == "location" and v.startswith(target_origin):
                headers[k] = v[len(target_origin):] or "/"
                continue
            headers[k] = v

        upstream_ct = upstream_headers.get("Content-Type", "")
        cc = _cache_control_for_path(path, status_code, content_type=upstream_ct)
        if cc:
            headers["Cache-Control"] = cc

        if clear_cache:
            headers["Clear-Site-Data"] = '"cache"'
        return headers

    def _reconnecting_response(self, status: int = 503) -> web.Response:
        return web.Response(
            status=status,
            text=_load_reconnecting_html(),
            content_type="text/html",
            charset="utf-8",
            headers={
                "Cache-Control": "no-store",
                "X-RP-Reconnecting": "1",
            },
        )

    def _build_http_origin(self, pod_id: str, port: int = 7860) -> str:
        try:
            return self._http_origin_builder(pod_id, port)
        except TypeError:
            return self._http_origin_builder(pod_id)

    def _build_ws_origin(self, pod_id: str, port: int = 7860) -> str:
        try:
            return self._ws_origin_builder(pod_id, port)
        except TypeError:
            return self._ws_origin_builder(pod_id)

    async def handle_http_proxy(
        self,
        request: web.Request,
        pod_id: str,
        *,
        port: int = 7860,
        token: str = "",
        clear_cache: bool = False,
    ) -> web.StreamResponse:
        """Proxy an HTTP request to the active pod, injecting topbar.js on GET /."""
        if not is_valid_pod_id(pod_id):
            return web.Response(status=400, text="Invalid pod ID")

        target_origin = self._build_http_origin(pod_id, port)
        target_url = f"{target_origin}{request.rel_url}"
        if self._ext_cache_pod_id != pod_id:
            self.clear_extension_cache()
            self._ext_cache_pod_id = pod_id
        if (
            request.method == "GET"
            and _is_ram_cacheable_path(request.path)
            and not request.query_string
        ):
            if clear_cache:
                self.clear_extension_cache()
                self._ext_cache_pod_id = pod_id
            cached_resp = self._serve_cached_extension(request, request.path, clear_cache)
            if cached_resp is not None:
                return cached_resp
            if await self._fetch_and_cache_extension(pod_id, port, token, request.path):
                cached_resp = self._serve_cached_extension(request, request.path, clear_cache)
                if cached_resp is not None:
                    return cached_resp

        is_root_html = request.method == "GET" and request.path == "/"
        is_agent_route = _is_agent_route(request.path)
        is_sse_accept = "text/event-stream" in request.headers.get("Accept", "").lower()
        is_document_nav = request.method == "GET" and not is_agent_route and not is_sse_accept and (
            is_root_html or "text/html" in request.headers.get("Accept", "").lower()
        )
        is_extensions_list = request.method == "GET" and request.path in EXTENSIONS_LIST_PATHS
        is_global_subgraphs_list = request.method == "GET" and request.path in GLOBAL_SUBGRAPHS_LIST_PATHS
        is_system_stats_json = request.method == "GET" and request.path in SYSTEM_STATS_PATHS
        is_desktop_host_js = (
            request.method == "GET"
            and request.path.startswith("/assets/desktopHostSession-")
            and request.path.endswith(".js")
        )
        is_asset_js = (
            request.method == "GET"
            and request.path.startswith("/assets/")
            and request.path.endswith((".js", ".mjs"))
        )

        # AppPromptBridge hooks for Desktop Apps headless routes
        app_bridge = self._app_prompt_bridge
        single_node_class = ""
        if app_bridge is not None and request.method == "GET":
            for prefix in ("/object_info/", "/api/object_info/"):
                if request.path.startswith(prefix) and len(request.path) > len(prefix):
                    single_node_class = request.path[len(prefix) :].strip("/")
                    break
        is_single_node_object_info = bool(single_node_class) and "/" not in single_node_class

        has_bridge_jobs = bool(
            app_bridge is not None
            and (
                app_bridge.has_active_runs()
                if hasattr(app_bridge, "has_active_runs")
                else (
                    getattr(app_bridge, "_jobs", None)
                    or getattr(app_bridge, "_real_to_virtual", None)
                )
            )
        )
        is_app_queue_req = bool(
            has_bridge_jobs and request.method == "GET" and request.path in ("/queue", "/api/queue")
        )
        history_req_id = ""
        is_app_history_req = False
        if app_bridge is not None and request.method == "GET":
            if request.path in ("/history", "/api/history"):
                is_app_history_req = has_bridge_jobs
            else:
                for prefix in ("/history/", "/api/history/"):
                    if request.path.startswith(prefix) and len(request.path) > len(prefix):
                        history_req_id = request.path[len(prefix) :].strip("/")
                        if history_req_id:
                            synth = app_bridge.get_synthetic_history(history_req_id)
                            if synth is not None:
                                return web.json_response(synth, headers={"Cache-Control": "no-store"})
                            resolved_id = app_bridge.resolve_history_prompt_id(history_req_id)
                            if resolved_id != history_req_id:
                                target_url = f"{target_origin}{prefix}{resolved_id}"
                                is_app_history_req = True
                            elif has_bridge_jobs:
                                is_app_history_req = True
                        break

        if app_bridge is not None and request.method == "POST" and request.path in ("/interrupt", "/api/interrupt"):
            caps = self._pod_capabilities_provider(pod_id) if self._pod_capabilities_provider else {}
            await app_bridge.cancel_active_downloads(
                target_origin,
                has_provisioner=bool(caps.get("provisioner", True)),
                token=token,
            )

        pre_read_prompt_bytes: Optional[bytes] = None
        if app_bridge is not None and request.method == "POST" and request.path in ("/prompt", "/api/prompt"):
            pre_read_prompt_bytes = await request.read()
            try:
                parsed_prompt = json.loads(pre_read_prompt_bytes.decode("utf-8"))
            except Exception:
                parsed_prompt = None
            if (
                isinstance(parsed_prompt, dict)
                and isinstance(parsed_prompt.get("extra_data"), dict)
                and "comfy_app" in parsed_prompt["extra_data"]
            ):
                caps = self._pod_capabilities_provider(pod_id) if self._pod_capabilities_provider else {}
                cat_idx = self._catalog_index_provider() if self._catalog_index_provider else {}
                if self._catalog_refresher is not None:
                    from .app_prompt_bridge import extract_prompt_models

                    prompt_models = extract_prompt_models(parsed_prompt.get("prompt"), cat_idx)
                    if any(not m.get("url") for m in prompt_models):
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(self._catalog_refresher(True), timeout=10.0)
                        cat_idx = self._catalog_index_provider() if self._catalog_index_provider else cat_idx
                status_code, resp_json = await app_bridge.handle_app_prompt(
                    parsed_prompt,
                    target_origin,
                    has_provisioner=bool(caps.get("provisioner", True)),
                    catalog_index=cat_idx,
                    ws_broadcaster=self.broadcast_app_ws,
                    token=token,
                )
                return web.json_response(
                    resp_json,
                    status=status_code,
                    headers={"Cache-Control": "no-store"},
                )

        view_mirror_target: Optional[Path] = None
        if request.method == "GET" and request.path in ("/view", "/api/view"):
            q_type = str(request.query.get("type") or "").strip().lower()
            q_sub = str(request.query.get("subfolder") or "").strip()
            q_file = str(request.query.get("filename") or "").strip()
            if q_type in ("", "output") and q_sub and q_file:
                from .workflow_sync import resolve_local_output_dir, resolve_safe_app_output_path

                out_dir = (
                    self._local_output_dir_provider()
                    if self._local_output_dir_provider is not None
                    else resolve_local_output_dir()
                )
                view_mirror_target = resolve_safe_app_output_path(out_dir, q_sub, q_file)

        headers = self._build_upstream_headers(
            request,
            target_origin,
            force_identity=(
                is_document_nav
                or is_extensions_list
                or is_global_subgraphs_list
                or is_system_stats_json
                or is_desktop_host_js
                or is_asset_js
                or is_single_node_object_info
                or is_app_queue_req
                or is_app_history_req
                or (view_mirror_target is not None)
            ),
            drop_validators=(is_desktop_host_js or is_asset_js),
        )
        if token and not any(k.lower() == "authorization" for k in headers):
            headers["Authorization"] = f"Bearer {token}"
        if is_agent_route and (self._agent_key_provider is not None or self._agent_key_waiter is not None):
            agent_key = await self._resolve_agent_key()
            if agent_key:
                headers["X-RP-Agent-Key"] = agent_key

        session = await self.get_session()

        data_arg: Any = None
        if pre_read_prompt_bytes is not None:
            headers.pop("Content-Length", None)
            headers.pop("content-length", None)
            data_arg = pre_read_prompt_bytes
        elif request.method not in ("GET", "HEAD", "OPTIONS") and request.body_exists:
            # aiohttp handles chunked streaming cleanly when Transfer-Encoding/Content-Length
            # are managed by the client request for an async iterable.
            headers.pop("Content-Length", None)
            headers.pop("content-length", None)

            async def _stream_request_body():
                async for chunk in request.content.iter_chunked(65536):
                    yield chunk

            data_arg = _stream_request_body()

        if request.method == "POST" and request.path.startswith(MANAGER_POST_PREFIXES):
            if not any(k.lower() == "origin" for k in headers):
                headers["Origin"] = target_origin
            raw_len = (request.headers.get("Content-Length") or "").strip()
            if data_arg is None or raw_len == "0":
                for k in [k for k in headers if k.lower() in ("content-length", "content-type")]:
                    del headers[k]
                headers["Content-Type"] = "application/json"
                data_arg = b"{}"
            elif not any(k.lower() == "content-type" for k in headers):
                headers["Content-Type"] = "application/json"

        is_sse_or_agent = is_agent_route or is_sse_accept
        try:
            async with session.request(
                request.method,
                target_url,
                headers=headers,
                data=data_arg,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(
                    total=15 if is_root_html else None,
                    connect=15,
                    sock_read=None if is_sse_or_agent else 60,
                ),
            ) as upstream_resp:
                if is_document_nav:
                    if is_root_html and upstream_resp.status in (502, 503, 504):
                        return self._reconnecting_response(status=503)

                    raw_body = await upstream_resp.read()
                    content_type = upstream_resp.headers.get("Content-Type", "").lower()
                    content_encoding = upstream_resp.headers.get("Content-Encoding", "")

                    if "text/html" in content_type or (not content_type and is_root_html):
                        decoded_body, ok = _decode_compressed_body(raw_body, content_encoding)
                        if ok:
                            modified = _inject_topbar_script(decoded_body)
                            expected_cookie = f"{pod_id}:{POD_CACHE_COOKIE_VERSION}"
                            needs_client_clear = (
                                clear_cache
                                or (
                                    is_root_html
                                    and upstream_resp.status == 200
                                    and request.cookies.get("rp_pod") != expected_cookie
                                )
                            )
                            resp_headers = self._build_response_headers(
                                upstream_resp.headers,
                                target_origin,
                                drop_encoding=True,
                                path=request.path,
                                clear_cache=needs_client_clear,
                            )
                            if is_root_html and upstream_resp.status == 200:
                                self._schedule_boot_warmup(pod_id, port, token)
                            resp = web.Response(
                                status=upstream_resp.status,
                                headers=resp_headers,
                                body=modified,
                            )
                            if is_root_html and upstream_resp.status == 200:
                                resp.set_cookie(
                                    "rp_pod",
                                    expected_cookie,
                                    path="/",
                                    samesite="Lax",
                                )
                            return resp
                    elif "text/plain" in content_type:
                        decoded_body, ok = _decode_compressed_body(raw_body, content_encoding)
                        wrapped = _wrap_plain_text_with_topbar(
                            decoded_body if ok else raw_body,
                            upstream_resp.charset or "utf-8",
                        )
                        resp_headers = self._build_response_headers(
                            upstream_resp.headers,
                            target_origin,
                            drop_encoding=True,
                            path=request.path,
                            clear_cache=clear_cache,
                        )
                        for k in list(resp_headers.keys()):
                            if k.lower() == "content-type":
                                del resp_headers[k]
                        resp_headers["Content-Type"] = "text/html; charset=utf-8"
                        return web.Response(
                            status=upstream_resp.status,
                            headers=resp_headers,
                            body=wrapped,
                        )

                    resp_headers = self._build_response_headers(
                        upstream_resp.headers,
                        target_origin,
                        drop_encoding=False,
                        path=request.path,
                        clear_cache=clear_cache,
                    )
                    return web.Response(
                        status=upstream_resp.status,
                        headers=resp_headers,
                        body=raw_body,
                    )

                if is_system_stats_json and upstream_resp.status == 200:
                    raw_body = await upstream_resp.read()
                    content_type = upstream_resp.headers.get("Content-Type", "").lower()
                    content_encoding = upstream_resp.headers.get("Content-Encoding", "")
                    modified_stats = (
                        normalize_remote_system_stats_body(raw_body, content_encoding)
                        if ("json" in content_type or not content_type)
                        else None
                    )
                    if modified_stats is not None:
                        resp_headers = self._build_response_headers(
                            upstream_resp.headers,
                            target_origin,
                            drop_encoding=True,
                            path=request.path,
                            clear_cache=clear_cache,
                        )
                        resp_headers["Cache-Control"] = "no-store"
                        return web.Response(
                            status=upstream_resp.status,
                            headers=resp_headers,
                            body=modified_stats,
                        )

                    resp_headers = self._build_response_headers(
                        upstream_resp.headers,
                        target_origin,
                        drop_encoding=False,
                        path=request.path,
                        clear_cache=clear_cache,
                    )
                    return web.Response(
                        status=upstream_resp.status,
                        headers=resp_headers,
                        body=raw_body,
                    )

                if (
                    (is_desktop_host_js or is_asset_js)
                    and upstream_resp.status == 200
                    and _content_type_matches_path(request.path, upstream_resp.headers.get("Content-Type", ""))
                ):
                    raw_body = await upstream_resp.read()
                    content_encoding = upstream_resp.headers.get("Content-Encoding", "")
                    cur_body = raw_body
                    cur_enc = content_encoding
                    changed = False
                    if is_desktop_host_js:
                        patched_host = _patch_desktop_host_session_js(cur_body, cur_enc)
                        if patched_host is not None:
                            cur_body = patched_host
                            cur_enc = ""
                            changed = True
                    patched_bridge = _patch_desktop2_bridge_js(cur_body, cur_enc)
                    if patched_bridge is not None:
                        cur_body = patched_bridge
                        cur_enc = ""
                        changed = True
                    if changed:
                        resp_headers = self._build_response_headers(
                            upstream_resp.headers,
                            target_origin,
                            drop_encoding=True,
                            path=request.path,
                            clear_cache=clear_cache,
                        )
                        resp_headers["Cache-Control"] = "no-store"
                        return web.Response(
                            status=upstream_resp.status,
                            headers=resp_headers,
                            body=cur_body,
                        )
                    resp_headers = self._build_response_headers(
                        upstream_resp.headers,
                        target_origin,
                        drop_encoding=False,
                        path=request.path,
                        clear_cache=clear_cache,
                    )
                    return web.Response(
                        status=upstream_resp.status,
                        headers=resp_headers,
                        body=raw_body,
                    )

                if (
                    (is_single_node_object_info or is_app_queue_req or is_app_history_req)
                    and app_bridge is not None
                    and upstream_resp.status == 200
                ):
                    raw_body = await upstream_resp.read()
                    content_encoding = upstream_resp.headers.get("Content-Encoding", "")
                    decoded, ok = _decode_compressed_body(raw_body, content_encoding)
                    if ok:
                        with contextlib.suppress(Exception):
                            parsed_json = json.loads(decoded.decode("utf-8"))
                            if is_single_node_object_info:
                                from .app_prompt_bridge import augment_single_node_object_info

                                if self._catalog_refresher is not None:
                                    with contextlib.suppress(Exception):
                                        await asyncio.wait_for(self._catalog_refresher(False), timeout=10.0)
                                cat_idx = self._catalog_index_provider() if self._catalog_index_provider else {}
                                parsed_json = augment_single_node_object_info(
                                    single_node_class,
                                    parsed_json,
                                    cat_idx,
                                )
                            elif is_app_queue_req:
                                parsed_json = app_bridge.augment_queue_response(parsed_json)
                            elif is_app_history_req:
                                parsed_json = app_bridge.rewrite_history_response(parsed_json)
                            resp_headers = self._build_response_headers(
                                upstream_resp.headers,
                                target_origin,
                                drop_encoding=True,
                                path=request.path,
                                clear_cache=clear_cache,
                            )
                            for k in list(resp_headers.keys()):
                                if k.lower() == "content-type":
                                    del resp_headers[k]
                            if is_app_queue_req or is_app_history_req:
                                resp_headers["Cache-Control"] = "no-store"
                            return web.json_response(parsed_json, status=200, headers=resp_headers)
                    resp_headers = self._build_response_headers(
                        upstream_resp.headers,
                        target_origin,
                        drop_encoding=False,
                        path=request.path,
                        clear_cache=clear_cache,
                    )
                    return web.Response(status=upstream_resp.status, headers=resp_headers, body=raw_body)

                if (
                    is_app_queue_req
                    and app_bridge is not None
                    and app_bridge.has_downloading_jobs()
                    and upstream_resp.status != 200
                ):
                    fallback_q = app_bridge.augment_queue_response({"queue_running": [], "queue_pending": []})
                    return web.json_response(fallback_q, status=200, headers={"Cache-Control": "no-store"})

                if (is_extensions_list or is_global_subgraphs_list) and upstream_resp.status == 200:
                    raw_body = await upstream_resp.read()
                    content_encoding = upstream_resp.headers.get("Content-Encoding", "")
                    self._prefetch_from_json_payload(
                        pod_id,
                        port,
                        token,
                        raw_body,
                        content_encoding,
                        kind="extensions" if is_extensions_list else "subgraphs",
                    )
                    resp_headers = self._build_response_headers(
                        upstream_resp.headers,
                        target_origin,
                        drop_encoding=False,
                        path=request.path,
                        clear_cache=clear_cache,
                    )
                    return web.Response(
                        status=upstream_resp.status,
                        headers=resp_headers,
                        body=raw_body,
                    )

                resp_headers = self._build_response_headers(
                    upstream_resp.headers,
                    target_origin,
                    drop_encoding=False,
                    path=request.path,
                    clear_cache=clear_cache,
                    status_code=upstream_resp.status,
                )
                upstream_ct = upstream_resp.headers.get("Content-Type", "").lower()
                if upstream_resp.status == 200 and (
                    _is_ram_cacheable_path(request.path)
                    or (
                        request.path.startswith(("/assets/", "/extensions/"))
                        and request.path.endswith((".js", ".mjs", ".css"))
                    )
                ) and not _content_type_matches_path(request.path, upstream_ct):
                    return web.Response(
                        status=503,
                        text="Upstream pod asset temporarily unavailable",
                        headers={"Cache-Control": "no-store", "Retry-After": "2"},
                    )
                unbuffered = is_agent_route or "text/event-stream" in upstream_ct
                mirror_tmp_path: Optional[str] = None
                mirror_fh: Any = None
                if view_mirror_target is not None and upstream_resp.status == 200:
                    with contextlib.suppress(OSError):
                        view_mirror_target.parent.mkdir(parents=True, exist_ok=True)
                        fd, mirror_tmp_path = tempfile.mkstemp(
                            prefix=".rp_view_",
                            suffix=".tmp",
                            dir=str(view_mirror_target.parent),
                        )
                        mirror_fh = os.fdopen(fd, "wb")

                stream_resp = web.StreamResponse(status=upstream_resp.status, headers=resp_headers)
                await stream_resp.prepare(request)
                stream_ok = False
                try:
                    if unbuffered:
                        async for chunk in upstream_resp.content.iter_any():
                            if chunk:
                                if mirror_fh is not None:
                                    with contextlib.suppress(OSError):
                                        mirror_fh.write(chunk)
                                await stream_resp.write(chunk)
                    else:
                        async for chunk in upstream_resp.content.iter_chunked(65536):
                            if chunk:
                                if mirror_fh is not None:
                                    with contextlib.suppress(OSError):
                                        mirror_fh.write(chunk)
                                await stream_resp.write(chunk)
                    stream_ok = True
                except (ConnectionError, asyncio.CancelledError):
                    pass
                finally:
                    if mirror_fh is not None:
                        with contextlib.suppress(OSError):
                            mirror_fh.close()
                        if stream_ok and mirror_tmp_path is not None:
                            with contextlib.suppress(OSError):
                                os.replace(mirror_tmp_path, view_mirror_target)
                        elif mirror_tmp_path is not None:
                            with contextlib.suppress(OSError):
                                os.unlink(mirror_tmp_path)
                if (
                    is_agent_route
                    and request.method in ("POST", "PUT", "PATCH", "DELETE")
                    and ("/messages" in request.path or "/threads" in request.path)
                    and self._on_agent_turn_activity is not None
                ):
                    with contextlib.suppress(Exception):
                        self._on_agent_turn_activity(request.path)
                return stream_resp
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            if is_app_queue_req and app_bridge is not None and app_bridge.has_downloading_jobs():
                fallback_q = app_bridge.augment_queue_response({"queue_running": [], "queue_pending": []})
                return web.json_response(fallback_q, status=200, headers={"Cache-Control": "no-store"})
            if is_root_html:
                return self._reconnecting_response(status=503)
            return web.Response(status=502, text=f"Upstream pod error: {exc}")

    async def handle_ws_proxy(
        self,
        request: web.Request,
        pod_id: str,
        *,
        port: int = 7860,
        token: str = "",
    ) -> web.StreamResponse:
        """Proxy a bidirectional WebSocket (/ws) preserving TEXT and BINARY frames."""
        if not is_valid_pod_id(pod_id):
            return web.Response(status=400, text="Invalid pod ID")

        http_origin = self._build_http_origin(pod_id, port)
        ws_origin = self._build_ws_origin(pod_id, port)
        target_ws_url = f"{ws_origin}{request.rel_url}"
        parsed_http = urlparse(http_origin)

        ws_headers = {
            "Host": parsed_http.netloc,
            "Origin": http_origin,
            "User-Agent": _normalize_upstream_user_agent(request.headers.get("User-Agent")),
        }
        if "Cookie" in request.headers:
            ws_headers["Cookie"] = request.headers["Cookie"]
        if "Authorization" in request.headers:
            ws_headers["Authorization"] = request.headers["Authorization"]
        elif token:
            ws_headers["Authorization"] = f"Bearer {token}"
        if "X-API-KEY" in request.headers:
            ws_headers["X-API-KEY"] = request.headers["X-API-KEY"]

        is_agent_route = _is_agent_route(request.path)
        if is_agent_route and (self._agent_key_provider is not None or self._agent_key_waiter is not None):
            agent_key = await self._resolve_agent_key()
            if agent_key:
                ws_headers["X-RP-Agent-Key"] = agent_key

        raw_protocols = request.headers.get("Sec-WebSocket-Protocol", "")
        protocols = [p.strip() for p in raw_protocols.split(",") if p.strip()]

        session = await self.get_session()
        is_agent_events_ws = request.path.startswith("/api/agent/")
        ws_client_id = str(request.query.get("clientId") or "").strip()
        client_ws: Optional[web.WebSocketResponse] = None
        try:
            ws_kwargs: dict[str, Any] = {
                "headers": ws_headers,
                "max_msg_size": 0,
                "heartbeat": 30,
                "timeout": aiohttp.ClientTimeout(total=None, connect=20),
            }
            if protocols:
                ws_kwargs["protocols"] = protocols
            async with session.ws_connect(target_ws_url, **ws_kwargs) as upstream_ws:
                client_ws = web.WebSocketResponse(
                    max_msg_size=0,
                    heartbeat=30,
                    protocols=([upstream_ws.protocol] if upstream_ws.protocol else ()),
                )
                await client_ws.prepare(request)
                if not is_agent_route:
                    self._client_ws_by_id.setdefault(ws_client_id, set()).add(client_ws)

                async def _forward_client_to_upstream() -> None:
                    async for msg in client_ws:
                        if msg.type == WSMsgType.TEXT:
                            await upstream_ws.send_str(msg.data)
                        elif msg.type == WSMsgType.BINARY:
                            await upstream_ws.send_bytes(msg.data)
                        elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                            break
                        elif msg.type == WSMsgType.ERROR:
                            break

                async def _forward_upstream_to_client() -> None:
                    async for msg in upstream_ws:
                        if msg.type == WSMsgType.TEXT:
                            out_text = msg.data
                            if self._app_prompt_bridge is not None and not is_agent_route:
                                out_text = self._app_prompt_bridge.rewrite_ws_message(out_text)
                            await client_ws.send_str(out_text)
                            if self._on_ws_text is not None:
                                self._on_ws_text(pod_id, out_text)
                            if (
                                is_agent_events_ws
                                and self._on_agent_turn_activity is not None
                                and (
                                    '"agent_message_done"' in out_text
                                    or '"agent_turn_completed"' in out_text
                                    or '"agent_message_error"' in out_text
                                )
                            ):
                                with contextlib.suppress(Exception):
                                    self._on_agent_turn_activity(request.path)
                        elif msg.type == WSMsgType.BINARY:
                            await client_ws.send_bytes(msg.data)
                        elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                            break
                        elif msg.type == WSMsgType.ERROR:
                            break

                t1 = asyncio.create_task(_forward_client_to_upstream())
                t2 = asyncio.create_task(_forward_upstream_to_client())
                done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
                for task in done:
                    with contextlib.suppress(Exception):
                        await task

                if not upstream_ws.closed:
                    await upstream_ws.close()
                if not client_ws.closed:
                    await client_ws.close()
                return client_ws
        except aiohttp.WSServerHandshakeError as exc:
            if is_agent_route and exc.status == 403 and self._on_agent_auth_error is not None:
                with contextlib.suppress(Exception):
                    self._on_agent_auth_error()
            if client_ws is not None and not client_ws.closed:
                await client_ws.close(code=1013, message=b"Upstream WebSocket unavailable")
                return client_ws
            return web.Response(status=503, text="Upstream WebSocket unavailable")
        except (aiohttp.ClientError, asyncio.TimeoutError):
            if client_ws is not None and not client_ws.closed:
                await client_ws.close(code=1013, message=b"Upstream WebSocket unavailable")
                return client_ws
            return web.Response(status=503, text="Upstream WebSocket unavailable")
        finally:
            if client_ws is not None and not is_agent_route:
                bucket = self._client_ws_by_id.get(ws_client_id)
                if bucket is not None:
                    bucket.discard(client_ws)
                    if not bucket:
                        self._client_ws_by_id.pop(ws_client_id, None)
