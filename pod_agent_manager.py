"""Manages the pod-side ComfyUI-Web-Terminal agent relay lifecycle."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import gzip
import json
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import aiohttp

from .agent_db_sync import (
    has_agent_threads,
    merge_agent_databases,
    resolve_local_agent_db_path,
    snapshot_sqlite_gzip,
)
from .pod_terminal import PodTerminalExecutor
from .proxy import DEFAULT_UPSTREAM_USER_AGENT, build_pod_http_origin
from .runpod_client import is_valid_pod_id

POD_RELAY_VERSION = "3"

# Kept in sync with ComfyUI-Web-Terminal/agent_relay.py so older running pods can be auto-upgraded.
POD_AGENT_RELAY_SOURCE = '"""Pod-side ComfyUI Agent relay embedded in ComfyUI-Web-Terminal.\n\nExposes authenticated /__rp_pod_agent/* routes on ComfyUI\'s PromptServer port\nso RunPod-Desktop can route /api/agent/* and /api/workflows/* directly to the\npod\'s local comfy-agent without ever touching the user\'s local drive.\n"""\n\nfrom __future__ import annotations\n\nimport asyncio\nimport gzip\nimport hmac\nimport logging\nimport os\nimport shutil\nimport sqlite3\nimport sysconfig\nimport tempfile\nimport threading\nimport urllib.parse\nfrom typing import Any, Optional\n\nfrom aiohttp import web\nfrom multidict import CIMultiDict\n\nRELAY_VERSION = "3"\nRELAY_PREFIX = "/__rp_pod_agent"\nKEY_HEADER = "X-RP-Pod-Agent-Key"\nKEY_FILENAME = ".rp_pod_agent.key"\n\n_HOP_HEADERS = frozenset(\n    {\n        "host",\n        "connection",\n        "keep-alive",\n        "upgrade",\n        "transfer-encoding",\n        "content-length",\n        "te",\n        "trailer",\n        "proxy-authorization",\n        "sec-websocket-key",\n        "sec-websocket-version",\n        "sec-websocket-extensions",\n        "sec-websocket-accept",\n    }\n)\n_STRIP_FORWARD_HEADERS = _HOP_HEADERS | frozenset(\n    {\n        "origin",\n        "x-rp-pod-agent-key",\n        "forwarded",\n        "x-forwarded-for",\n        "x-forwarded-host",\n        "x-real-ip",\n    }\n)\n\nlogger = logging.getLogger("ComfyUI-Web-Terminal.agent_relay")\n\n_lock = threading.Lock()\n_host_instance: Any = None\n_key_cache: tuple[str, int, str] = ("", -1, "")  # (path, mtime_ns, value)\n\n\ndef _ensure_standard_path() -> None:\n    """Ensure /usr/local/bin, /usr/bin, /bin are on PATH so ffmpeg/ffprobe are discovered."""\n    current = os.environ.get("PATH", "")\n    parts = [p for p in current.split(os.pathsep) if p]\n    for std_dir in ("/usr/local/bin", "/usr/bin", "/bin"):\n        if std_dir not in parts and os.path.isdir(std_dir):\n            parts.append(std_dir)\n    os.environ["PATH"] = os.pathsep.join(parts)\n\n\ndef _resolve_comfy_path() -> str:\n    try:\n        import folder_paths  # type: ignore\n\n        base = getattr(folder_paths, "base_path", None)\n        if isinstance(base, str) and base.strip() and os.path.isdir(base):\n            return base.strip()\n    except Exception:\n        pass\n    for candidate in (os.environ.get("COMFYUI_PATH"), "/workspace/ComfyUI", os.getcwd()):\n        if isinstance(candidate, str) and candidate.strip() and os.path.isdir(candidate):\n            return candidate.strip()\n    return os.getcwd()\n\n\ndef _resolve_comfy_port() -> int:\n    try:\n        import server  # type: ignore\n\n        inst = getattr(server.PromptServer, "instance", None)\n        port = getattr(inst, "port", None)\n        if isinstance(port, int) and 1 <= port <= 65535:\n            return port\n    except Exception:\n        pass\n    return 8188\n\n\ndef _resolve_agent_data_dir(host: Any = None) -> str:\n    data_dir = str(getattr(host, "_data_dir", "") or "").strip() if host is not None else ""\n    if data_dir:\n        return data_dir\n    try:\n        import folder_paths  # type: ignore\n\n        return str(folder_paths.get_system_user_directory("agent"))\n    except Exception:\n        return os.path.join(_resolve_comfy_path(), "user", "__agent")\n\n\ndef _read_shared_key(key_path: str) -> str:\n    global _key_cache\n    try:\n        st = os.stat(key_path)\n    except OSError:\n        return ""\n    cached_path, cached_mtime, cached_val = _key_cache\n    if cached_path == key_path and cached_mtime == st.st_mtime_ns and cached_val:\n        return cached_val\n    try:\n        with open(key_path, "r", encoding="utf-8") as f:\n            val = f.read().strip()\n    except OSError:\n        return ""\n    if val:\n        _key_cache = (key_path, st.st_mtime_ns, val)\n    return val\n\n\ndef _is_authorized(request: web.Request, key_path: str) -> bool:\n    expected = _read_shared_key(key_path)\n    if not expected:\n        return False\n    provided = str(request.headers.get(KEY_HEADER) or "").strip()\n    if not provided:\n        return False\n    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))\n\n\ndef _get_or_start_host() -> Any:\n    """Return existing app.agent_host._host or start a dedicated AgentHost on the pod."""\n    global _host_instance\n    with _lock:\n        if _host_instance is not None:\n            return _host_instance\n\n        try:\n            from app import agent_host as core_agent_host  # type: ignore\n\n            existing = getattr(core_agent_host, "_host", None)\n            if existing is not None:\n                _host_instance = existing\n                return _host_instance\n        except Exception:\n            pass\n\n        try:\n            from comfy_agent import host as comfy_agent_host  # type: ignore\n        except ImportError:\n            return None\n\n        _ensure_standard_path()\n        os.environ.setdefault("AGENT_SANDBOX_UNENFORCED_OK", "true")\n        if not os.environ.get("COMFY_BIN"):\n            scripts_dir = sysconfig.get_path("scripts") or ""\n            for cli_name in ("comfy-cli-slim", "comfy"):\n                cand = os.path.join(scripts_dir, cli_name) if scripts_dir else ""\n                if cand and os.path.isfile(cand):\n                    os.environ["COMFY_BIN"] = cand\n                    break\n                found = shutil.which(cli_name)\n                if found:\n                    os.environ["COMFY_BIN"] = found\n                    break\n        comfy_path = _resolve_comfy_path()\n        comfy_port = _resolve_comfy_port()\n        comfy_url = f"http://127.0.0.1:{comfy_port}"\n        inst = comfy_agent_host.create()\n        inst.start(\n            comfy_url=comfy_url,\n            comfy_path=comfy_path,\n            logger=logging.getLogger("comfy_agent.pod_relay"),\n        )\n        _host_instance = inst\n        return _host_instance\n\n\ndef _restart_managed_host(stop_existing: bool = True) -> Any:\n    global _host_instance\n    if stop_existing:\n        shutdown()\n    return _get_or_start_host()\n\n\ndef _snapshot_db_gzip(db_path: str) -> Optional[bytes]:\n    if not os.path.isfile(db_path):\n        return None\n    with tempfile.TemporaryDirectory(prefix="rp_pod_export_") as tmp_dir:\n        snap = os.path.join(tmp_dir, "snap.db")\n        src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)\n        dst = sqlite3.connect(snap, timeout=10.0)\n        try:\n            src.backup(dst)\n        finally:\n            dst.close()\n            src.close()\n        with open(snap, "rb") as f:\n            return gzip.compress(f.read(), compresslevel=6)\n\n\ndef _table_columns(con: sqlite3.Connection, schema: str, table: str) -> list[str]:\n    return [str(r[1]) for r in con.execute(f\'PRAGMA "{schema}".table_info("{table}")\').fetchall()]\n\n\ndef _table_exists(con: sqlite3.Connection, schema: str, table: str) -> bool:\n    return (\n        con.execute(\n            f"SELECT 1 FROM \\"{schema}\\".sqlite_master WHERE type=\'table\' AND name=?",\n            (table,),\n        ).fetchone()\n        is not None\n    )\n\n\ndef _merge_or_seed_db(incoming_path: str, target_db_path: str) -> dict[str, Any]:\n    os.makedirs(os.path.dirname(target_db_path), exist_ok=True)\n    need_seed = not os.path.isfile(target_db_path) or os.path.getsize(target_db_path) == 0\n    if not need_seed:\n        try:\n            chk = sqlite3.connect(f"file:{target_db_path}?mode=ro", uri=True, timeout=5.0)\n            try:\n                if not _table_exists(chk, "main", "agent_threads"):\n                    need_seed = True\n                else:\n                    need_seed = chk.execute("SELECT 1 FROM agent_threads LIMIT 1").fetchone() is None\n            finally:\n                chk.close()\n        except sqlite3.Error:\n            need_seed = True\n\n    if need_seed:\n        for suffix in ("-wal", "-shm", "-journal"):\n            wal = target_db_path + suffix\n            if os.path.exists(wal):\n                try:\n                    os.unlink(wal)\n                except OSError:\n                    pass\n        shutil.copyfile(incoming_path, target_db_path)\n        try:\n            os.chmod(target_db_path, 0o600)\n        except OSError:\n            pass\n        return {"ok": True, "action": "seeded"}\n\n    inserted = 0\n    updated = 0\n    con = sqlite3.connect(target_db_path, timeout=15.0)\n    try:\n        con.execute("PRAGMA busy_timeout = 15000")\n        con.execute("ATTACH DATABASE ? AS src_db", (incoming_path,))\n        con.execute("BEGIN IMMEDIATE")\n        try:\n            for table in (\n                "workflows",\n                "agent_messages",\n                "agent_tool_calls",\n                "agent_asks",\n                "agent_skills",\n                "agent_run_mode_preferences",\n                "agent_turn_budget_preferences",\n            ):\n                if not (_table_exists(con, "main", table) and _table_exists(con, "src_db", table)):\n                    continue\n                dst_cols = _table_columns(con, "main", table)\n                src_cols = set(_table_columns(con, "src_db", table))\n                common = [c for c in dst_cols if c in src_cols]\n                if not common or "id" not in common:\n                    continue\n                cols_sql = ", ".join(f\'"{c}"\' for c in common)\n                cur = con.execute(\n                    f\'INSERT OR IGNORE INTO main."{table}" ({cols_sql}) \'\n                    f\'SELECT {cols_sql} FROM src_db."{table}"\'\n                )\n                inserted += max(0, cur.rowcount)\n\n            if _table_exists(con, "main", "agent_threads") and _table_exists(con, "src_db", "agent_threads"):\n                dst_cols = _table_columns(con, "main", "agent_threads")\n                src_cols = set(_table_columns(con, "src_db", "agent_threads"))\n                common = [c for c in dst_cols if c in src_cols]\n                if common and "id" in common:\n                    cols_sql = ", ".join(f\'"{c}"\' for c in common)\n                    cur = con.execute(\n                        f\'INSERT OR IGNORE INTO main.agent_threads ({cols_sql}) \'\n                        f\'SELECT {cols_sql} FROM src_db.agent_threads\'\n                    )\n                    inserted += max(0, cur.rowcount)\n                    upd_cols = [c for c in ("title", "status", "last_message_at", "memory", "update_time") if c in common]\n                    if upd_cols and "update_time" in common:\n                        set_clause = ", ".join(\n                            f\'"{c}" = (SELECT s."{c}" FROM src_db.agent_threads s WHERE s.id = main.agent_threads.id)\'\n                            for c in upd_cols\n                        )\n                        cur = con.execute(\n                            f"""\n                            UPDATE main.agent_threads\n                            SET {set_clause}\n                            WHERE EXISTS (\n                                SELECT 1 FROM src_db.agent_threads s\n                                WHERE s.id = main.agent_threads.id\n                                  AND COALESCE(s.update_time, \'\') > COALESCE(main.agent_threads.update_time, \'\')\n                            )\n                            """\n                        )\n                        updated += max(0, cur.rowcount)\n\n            if _table_exists(con, "main", "workflow_docs") and _table_exists(con, "src_db", "workflow_docs"):\n                dst_cols = _table_columns(con, "main", "workflow_docs")\n                src_cols = set(_table_columns(con, "src_db", "workflow_docs"))\n                common = [c for c in dst_cols if c in src_cols]\n                if common and "id" in common:\n                    cols_sql = ", ".join(f\'"{c}"\' for c in common)\n                    cur = con.execute(\n                        f\'INSERT OR IGNORE INTO main.workflow_docs ({cols_sql}) \'\n                        f\'SELECT {cols_sql} FROM src_db.workflow_docs\'\n                    )\n                    inserted += max(0, cur.rowcount)\n\n            if _table_exists(con, "main", "workflow_drafts") and _table_exists(con, "src_db", "workflow_drafts"):\n                dst_cols = _table_columns(con, "main", "workflow_drafts")\n                src_cols = set(_table_columns(con, "src_db", "workflow_drafts"))\n                common = [c for c in dst_cols if c in src_cols]\n                if common and "id" in common:\n                    cols_sql = ", ".join(f\'"{c}"\' for c in common)\n                    cur = con.execute(\n                        f\'INSERT OR IGNORE INTO main.workflow_drafts ({cols_sql}) \'\n                        f\'SELECT {cols_sql} FROM src_db.workflow_drafts\'\n                    )\n                    inserted += max(0, cur.rowcount)\n\n            con.execute("COMMIT")\n        except Exception:\n            con.execute("ROLLBACK")\n            raise\n    finally:\n        con.close()\n    return {"ok": True, "action": "merged", "inserted": inserted, "updated": updated}\n\n\ndef _resolve_upstream(host: Any, sub_path_qs: str) -> tuple[Optional[str], dict[str, str]] | None:\n    path_only = sub_path_qs.split("?", 1)[0]\n    if not any(\n        path_only == prefix or path_only.startswith(prefix + "/")\n        for prefix in ("/api/agent", "/api/workflows")\n    ):\n        return None\n    segments = urllib.parse.unquote(path_only).split("/")\n    if "." in segments or ".." in segments:\n        return None\n\n    upstream = getattr(host, "_upstream", None)\n    handle = getattr(host, "_handle", None)\n    if upstream is None or handle is None or getattr(handle, "returncode", None) is not None:\n        return None, {}\n    port, token = upstream\n    return f"http://127.0.0.1:{port}{sub_path_qs[len(\'/api\'):]}", {"X-Comfy-Agent-Session": token}\n\n\ndef register_routes(\n    app: web.Application,\n    *,\n    host_getter: Optional[Any] = None,\n    key_path_override: Optional[str] = None,\n    data_dir_override: Optional[str] = None,\n) -> None:\n    """Register /__rp_pod_agent/* routes on an aiohttp application."""\n    if getattr(app, "_rp_pod_agent_registered", False):\n        return\n    app._rp_pod_agent_registered = True  # type: ignore[attr-defined]\n\n    def _get_host() -> Any:\n        return host_getter() if host_getter is not None else _get_or_start_host()\n\n    def _get_data_dir(host: Any) -> str:\n        if data_dir_override:\n            return data_dir_override\n        return _resolve_agent_data_dir(host)\n\n    def _get_key_path(host: Any) -> str:\n        if key_path_override:\n            return key_path_override\n        return os.path.join(_get_data_dir(host), KEY_FILENAME)\n\n    async def handle_status(request: web.Request) -> web.Response:\n        host = _get_host()\n        if not _is_authorized(request, _get_key_path(host)):\n            return web.json_response(\n                {"error": "Forbidden", "code": "pod_agent_forbidden"},\n                status=403,\n            )\n        if host is None:\n            agent_status = {"state": "failed", "reason": "package_missing"}\n        else:\n            try:\n                agent_status = host.status()\n            except Exception:\n                agent_status = {"state": "failed", "reason": "status_error"}\n        return web.json_response(\n            {\n                "ok": True,\n                "relayVersion": RELAY_VERSION,\n                "agent": agent_status,\n                "ffmpeg": bool(shutil.which("ffmpeg")),\n                "ffprobe": bool(shutil.which("ffprobe")),\n            },\n            headers={"Cache-Control": "no-store"},\n        )\n\n    async def handle_db_export(request: web.Request) -> web.Response:\n        host = _get_host()\n        if not _is_authorized(request, _get_key_path(host)):\n            return web.json_response(\n                {"error": "Forbidden", "code": "pod_agent_forbidden"},\n                status=403,\n            )\n        db_path = os.path.join(_get_data_dir(host), "agent.db")\n        gz_bytes = await asyncio.to_thread(_snapshot_db_gzip, db_path)\n        if gz_bytes is None:\n            return web.json_response({"ok": False, "error": "agent.db not found"}, status=404)\n        return web.Response(\n            body=gz_bytes,\n            content_type="application/gzip",\n            headers={"Cache-Control": "no-store"},\n        )\n\n    async def handle_db_sync(request: web.Request) -> web.Response:\n        host = _get_host()\n        if not _is_authorized(request, _get_key_path(host)):\n            return web.json_response(\n                {"error": "Forbidden", "code": "pod_agent_forbidden"},\n                status=403,\n            )\n        raw_gz = await request.read()\n        if not raw_gz:\n            return web.json_response({"ok": False, "error": "Empty payload"}, status=400)\n        try:\n            raw_db = gzip.decompress(raw_gz)\n        except Exception as exc:\n            return web.json_response({"ok": False, "error": f"Invalid gzip payload: {exc}"}, status=400)\n\n        db_path = os.path.join(_get_data_dir(host), "agent.db")\n\n        def _apply() -> dict[str, Any]:\n            with tempfile.TemporaryDirectory(prefix="rp_pod_import_") as tmp_dir:\n                inc_path = os.path.join(tmp_dir, "incoming.db")\n                with open(inc_path, "wb") as f:\n                    f.write(raw_db)\n                chk = sqlite3.connect(f"file:{inc_path}?mode=ro", uri=True, timeout=5.0)\n                try:\n                    if not _table_exists(chk, "main", "agent_threads"):\n                        raise ValueError("Incoming database missing agent_threads table")\n                finally:\n                    chk.close()\n\n                managed = host_getter is None\n                if managed:\n                    shutdown()\n                try:\n                    return _merge_or_seed_db(inc_path, db_path)\n                finally:\n                    if managed:\n                        _restart_managed_host(stop_existing=False)\n\n        try:\n            res = await asyncio.to_thread(_apply)\n        except Exception as exc:\n            return web.json_response({"ok": False, "error": str(exc)}, status=400)\n        return web.json_response(res, headers={"Cache-Control": "no-store"})\n\n    async def handle_proxy(request: web.Request) -> web.StreamResponse:\n        host = _get_host()\n        if not _is_authorized(request, _get_key_path(host)):\n            return web.json_response(\n                {"error": "Forbidden", "code": "pod_agent_forbidden"},\n                status=403,\n            )\n        if host is None:\n            return web.Response(status=503, text="comfy-agent package is not installed on pod")\n\n        rel = str(request.rel_url)\n        if not rel.startswith(RELAY_PREFIX):\n            return web.Response(status=404)\n        sub_path_qs = rel[len(RELAY_PREFIX):]\n\n        target = _resolve_upstream(host, sub_path_qs)\n        if target is None:\n            return web.Response(status=404)\n        url, auth_headers = target\n        status = host.status()\n        if status.get("state") == "failed":\n            return web.Response(\n                status=503,\n                text=f"the pod agent is not available: {status.get(\'reason\')}",\n            )\n        if url is None:\n            return web.Response(\n                status=503,\n                headers={"Retry-After": "2"},\n                text="the pod agent is not ready",\n            )\n\n        from comfy_agent import host as comfy_agent_host  # type: ignore\n\n        forward = CIMultiDict(\n            (k, v)\n            for k, v in request.headers.items()\n            if k.lower() not in _STRIP_FORWARD_HEADERS\n        )\n        for k, v in auth_headers.items():\n            forward[k] = v\n\n        if request.headers.get("Upgrade", "").lower() == "websocket":\n            return await comfy_agent_host._proxy_websocket(request, url, forward)\n        return await comfy_agent_host._proxy_http(request, url, forward)\n\n    app.router.add_get(f"{RELAY_PREFIX}/status", handle_status)\n    app.router.add_get(f"{RELAY_PREFIX}/db/export", handle_db_export)\n    app.router.add_post(f"{RELAY_PREFIX}/db/sync", handle_db_sync)\n    for prefix in (f"{RELAY_PREFIX}/api/agent", f"{RELAY_PREFIX}/api/workflows"):\n        app.router.add_route("*", prefix, handle_proxy)\n        app.router.add_route("*", prefix + "/{tail:.*}", handle_proxy)\n\n\ndef setup(app: web.Application) -> None:\n    """Start pod-local AgentHost (if comfy_agent is installed) and register relay routes."""\n    _ensure_standard_path()\n    _get_or_start_host()\n    register_routes(app)\n\n\ndef shutdown() -> None:\n    """Stop our managed pod-local AgentHost on PromptServer shutdown."""\n    global _host_instance\n    with _lock:\n        inst = _host_instance\n        _host_instance = None\n    if inst is not None:\n        try:\n            inst.stop(10.0)\n        except Exception:\n            pass\n'


class PodAgentManager:
    """Bootstraps and tracks the ComfyUI Agent running inside the active RunPod pod."""

    def __init__(
        self,
        *,
        pod_executor: Optional[PodTerminalExecutor] = None,
        http_origin_builder: Callable[[str, int], str] = build_pod_http_origin,
        on_status_change: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
        local_db_path: Optional[Path] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        self._executor = pod_executor or PodTerminalExecutor()
        self._http_origin_builder = http_origin_builder
        self._on_status_change = on_status_change
        self._local_db_path = local_db_path
        self._config_path = config_path
        self._lock = asyncio.Lock()
        self._sync_lock = asyncio.Lock()
        self._active_pod_id: str = ""
        self._active_port: int = 7860
        self._active_token: str = ""
        self._relay_key: str = ""
        self._status: Optional[dict[str, Any]] = None
        self._bootstrap_task: Optional[asyncio.Task[None]] = None
        self._sync_task: Optional[asyncio.Task[None]] = None
        self._synced_to_pod_ids: set[str] = set()
        self._last_pull_ts: float = 0.0

    def _resolve_local_db(self) -> Path:
        if self._local_db_path is not None:
            return self._local_db_path
        return resolve_local_agent_db_path(self._config_path)

    def get_feature_flag(self) -> Optional[dict[str, Any]]:
        """Return pod agent status for /features and /ws when connected to a pod."""
        if not self._active_pod_id:
            return None
        return dict(self._status) if self._status is not None else {"state": "starting"}

    def get_relay_target(self) -> Optional[tuple[str, int, str, str]]:
        """Return (pod_id, port, token, relay_key) if pod relay is configured."""
        if not self._active_pod_id or not self._relay_key:
            return None
        return (self._active_pod_id, self._active_port, self._active_token, self._relay_key)

    async def _set_status(self, flag: dict[str, Any]) -> None:
        changed = flag != self._status
        self._status = dict(flag)
        if changed and self._on_status_change is not None:
            with contextlib.suppress(Exception):
                await self._on_status_change(dict(flag))

    def start_for_pod(self, pod_id: str, *, port: int = 7860, token: str = "") -> None:
        """Begin ensuring the pod-side agent relay is ready in the background."""
        clean_id = (pod_id or "").strip()
        if not is_valid_pod_id(clean_id):
            return
        if self._bootstrap_task is not None and not self._bootstrap_task.done():
            self._bootstrap_task.cancel()
        self._active_pod_id = clean_id
        self._active_port = port
        self._active_token = token
        self._relay_key = ""
        self._status = {"state": "starting"}
        self._bootstrap_task = asyncio.create_task(
            self.ensure_pod_agent(clean_id, port=port, token=token, force=False)
        )

    async def disconnect(self) -> None:
        """Pull final agent.db updates and clear pod agent state when returning to Deployer mode."""
        if self._bootstrap_task is not None and not self._bootstrap_task.done():
            self._bootstrap_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._bootstrap_task
        self._bootstrap_task = None

        if self._sync_task is not None and not self._sync_task.done():
            with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._sync_task, timeout=8.0)
        self._sync_task = None

        if self._active_pod_id and self._relay_key:
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(self.sync_from_pod(force=True), timeout=8.0)

        self._active_pod_id = ""
        self._active_port = 7860
        self._active_token = ""
        self._relay_key = ""
        self._status = None

    async def _push_local_db_to_pod(
        self,
        pod_id: str,
        port: int,
        token: str,
        relay_key: str,
    ) -> bool:
        local_db = self._resolve_local_db()
        if not has_agent_threads(local_db):
            return False
        gz_bytes = await asyncio.to_thread(snapshot_sqlite_gzip, local_db)
        if not gz_bytes:
            return False
        origin = self._http_origin_builder(pod_id, port).rstrip("/")
        url = f"{origin}/__rp_pod_agent/db/sync"
        headers: dict[str, str] = {
            "User-Agent": DEFAULT_UPSTREAM_USER_AGENT,
            "X-RP-Pod-Agent-Key": relay_key,
            "Content-Type": "application/gzip",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
                async with session.post(url, data=gz_bytes, headers=headers) as resp:
                    if resp.status == 200:
                        data = await resp.json(content_type=None)
                        return bool(isinstance(data, dict) and data.get("ok"))
        except Exception:
            pass
        return False

    async def sync_from_pod(self, *, force: bool = False) -> dict[str, Any]:
        """Download an online gzip snapshot of pod agent.db and merge it into local agent.db."""
        pod_id = self._active_pod_id
        port = self._active_port
        token = self._active_token
        relay_key = self._relay_key
        if not pod_id or not relay_key:
            return {"ok": False, "reason": "not_connected"}

        now = time.monotonic()
        if not force and (now - self._last_pull_ts) < 2.0:
            return {"ok": True, "skipped": True}

        async with self._sync_lock:
            if not self._active_pod_id or not self._relay_key:
                return {"ok": False, "reason": "disconnected"}
            origin = self._http_origin_builder(pod_id, port).rstrip("/")
            url = f"{origin}/__rp_pod_agent/db/export"
            headers: dict[str, str] = {
                "User-Agent": DEFAULT_UPSTREAM_USER_AGENT,
                "X-RP-Pod-Agent-Key": relay_key,
            }
            if token:
                headers["Authorization"] = f"Bearer {token}"
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
                    async with session.get(url, headers=headers) as resp:
                        if resp.status != 200:
                            return {"ok": False, "status": resp.status}
                        gz_bytes = await resp.read()
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

            local_db = self._resolve_local_db()

            def _apply_merge() -> dict[str, int]:
                raw_db = gzip.decompress(gz_bytes)
                with tempfile.TemporaryDirectory(prefix="rp_local_merge_") as tmp_dir:
                    tmp_pod_db = Path(tmp_dir) / "pod_agent.db"
                    tmp_pod_db.write_bytes(raw_db)
                    return merge_agent_databases(tmp_pod_db, local_db)

            try:
                stats = await asyncio.to_thread(_apply_merge)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            self._last_pull_ts = time.monotonic()
            return {"ok": True, **stats}

    def schedule_sync_from_pod(self) -> None:
        """Schedule a background sync_from_pod() call without blocking the WS relay."""
        if not self._active_pod_id or not self._relay_key:
            return
        if self._sync_task is not None and not self._sync_task.done():
            return
        self._sync_task = asyncio.create_task(self.sync_from_pod(force=False))

    async def _probe_status(
        self,
        pod_id: str,
        port: int,
        token: str,
        relay_key: str,
    ) -> tuple[int, Optional[dict[str, Any]]]:
        origin = self._http_origin_builder(pod_id, port).rstrip("/")
        url = f"{origin}/__rp_pod_agent/status"
        headers: dict[str, str] = {
            "User-Agent": DEFAULT_UPSTREAM_USER_AGENT,
            "X-RP-Pod-Agent-Key": relay_key,
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
                async with session.get(url, headers=headers) as resp:
                    if resp.status == 200:
                        data = await resp.json(content_type=None)
                        return resp.status, data if isinstance(data, dict) else None
                    return resp.status, None
        except Exception:
            return 0, None

    async def _ensure_pod_key(self, pod_id: str) -> Optional[str]:
        new_key = secrets.token_urlsafe(32)
        cmd = (
            "python3 - <<'PY'\n"
            "import os\n"
            "root = next((p for p in (os.environ.get('COMFYUI_PATH'), '/workspace/ComfyUI', '/Comfy') if p and os.path.isdir(p)), '/workspace/ComfyUI')\n"
            "agent_dir = os.path.join(root, 'user', '__agent')\n"
            "os.makedirs(agent_dir, exist_ok=True)\n"
            "key_path = os.path.join(agent_dir, '.rp_pod_agent.key')\n"
            "val = ''\n"
            "if os.path.isfile(key_path):\n"
            "    val = open(key_path, encoding='utf-8').read().strip()\n"
            "if not val:\n"
            f"    val = {new_key!r}\n"
            "    with open(key_path, 'w', encoding='utf-8') as f:\n"
            "        f.write(val + '\\n')\n"
            "    os.chmod(key_path, 0o600)\n"
            "print('__RP_KEY__:' + val)\n"
            "PY"
        )
        res = await self._executor.execute(pod_id, cmd, cwd="/workspace", timeout_s=30.0)
        if not res.get("ok"):
            return None
        for line in str(res.get("output") or "").splitlines():
            if line.startswith("__RP_KEY__:"):
                key = line.split(":", 1)[1].strip()
                if key:
                    return key
        return None

    async def _install_and_reboot_pod_relay(self, pod_id: str, port: int, token: str) -> bool:
        relay_b64 = base64.b64encode(POD_AGENT_RELAY_SOURCE.encode("utf-8")).decode("ascii")
        cmd = (
            "python3 - <<'PY'\n"
            "import base64, os, shutil, subprocess, sys, sysconfig\n"
            "root = next((p for p in (os.environ.get('COMFYUI_PATH'), '/workspace/ComfyUI', '/Comfy') if p and os.path.isdir(p)), '/workspace/ComfyUI')\n"
            "wt_dir = os.path.join(root, 'custom_nodes', 'ComfyUI-Web-Terminal')\n"
            "os.makedirs(wt_dir, exist_ok=True)\n"
            "need_pip = []\n"
            "try:\n"
            "    import comfy_agent\n"
            "except ImportError:\n"
            "    need_pip.append('comfy-agent')\n"
            "try:\n"
            "    import comfy_agent_node\n"
            "except ImportError:\n"
            "    need_pip.append('comfy-agent-node')\n"
            "sd = sysconfig.get_path('scripts') or ''\n"
            "has_cli = any(os.path.isfile(os.path.join(sd, n)) for n in ('comfy-cli-slim', 'comfy')) or bool(shutil.which('comfy-cli-slim') or shutil.which('comfy'))\n"
            "if not has_cli:\n"
            "    need_pip.append('comfy-cli-slim')\n"
            "if need_pip:\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-input', *need_pip])\n"
            f"relay_src = base64.b64decode({relay_b64!r}).decode('utf-8')\n"
            "with open(os.path.join(wt_dir, 'agent_relay.py'), 'w', encoding='utf-8') as f:\n"
            "    f.write(relay_src)\n"
            "req_path = os.path.join(wt_dir, 'requirements.txt')\n"
            "if not os.path.isfile(req_path):\n"
            "    with open(req_path, 'w', encoding='utf-8') as f:\n"
            "        f.write('comfy-agent\\ncomfy-cli-slim\\ncomfy-agent-node\\n')\n"
            "ts_path = os.path.join(wt_dir, 'terminal_server.py')\n"
            "if os.path.isfile(ts_path):\n"
            "    txt = open(ts_path, encoding='utf-8').read()\n"
            "    if 'agent_relay.setup' not in txt:\n"
            "        hook = '\\ntry:\\n    from . import agent_relay\\nexcept Exception:\\n    try:\\n        import agent_relay\\n    except Exception:\\n        agent_relay = None\\n'\n"
            "        txt = txt.replace('async def _on_shutdown(_app: web.Application) -> None:\\n    manager.shutdown_all()', 'async def _on_shutdown(_app: web.Application) -> None:\\n    manager.shutdown_all()\\n    if agent_relay is not None:\\n        agent_relay.shutdown()\\n' + hook, 1)\n"
            "        txt = txt.replace('_safe_add_route(app, \"POST\", \"/api/terminal/exec\", api_terminal_exec)', '_safe_add_route(app, \"POST\", \"/api/terminal/exec\", api_terminal_exec)\\n    if agent_relay is not None:\\n        agent_relay.setup(app)', 1)\n"
            "        open(ts_path, 'w', encoding='utf-8').write(txt)\n"
            "print('__RP_RELAY_INSTALLED__')\n"
            "PY"
        )
        res = await self._executor.execute(pod_id, cmd, cwd="/workspace", timeout_s=300.0)
        if not res.get("ok") or "__RP_RELAY_INSTALLED__" not in str(res.get("output") or ""):
            return False

        # Trigger ComfyUI reboot on the pod so PromptServer loads the updated relay
        origin = self._http_origin_builder(pod_id, port).rstrip("/")
        headers: dict[str, str] = {"User-Agent": DEFAULT_UPSTREAM_USER_AGENT}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        rebooted = False
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
                async with session.post(f"{origin}/v2/manager/reboot", json={}, headers=headers) as resp:
                    rebooted = resp.status in (200, 202, 204)
        except Exception:
            rebooted = False
        if not rebooted:
            await self._executor.execute(
                pod_id,
                "pkill -f 'ComfyUI/main.py' || pkill -f 'main.py --' || true",
                cwd="/workspace",
                timeout_s=20.0,
            )
        return True

    async def ensure_pod_agent(
        self,
        pod_id: str,
        *,
        port: int = 7860,
        token: str = "",
        force: bool = False,
    ) -> dict[str, Any]:
        """Ensure ComfyUI-Web-Terminal's agent relay and comfy-agent are running on the pod."""
        clean_id = (pod_id or "").strip()
        if not is_valid_pod_id(clean_id):
            return {"ok": False, "reason": "invalid_pod"}

        async with self._lock:
            self._active_pod_id = clean_id
            self._active_port = port
            self._active_token = token
            await self._set_status({"state": "starting"})

            relay_key = self._relay_key if (self._relay_key and not force) else await self._ensure_pod_key(clean_id)
            if not relay_key:
                await self._set_status({"state": "failed", "reason": "pod_terminal_unavailable"})
                return {"ok": False, "reason": "pod_terminal_unavailable"}
            self._relay_key = relay_key

            code, payload = await self._probe_status(clean_id, port, token, relay_key)
            needs_install = force or code == 404 or not payload or str(payload.get("relayVersion")) != POD_RELAY_VERSION
            if needs_install:
                installed = await self._install_and_reboot_pod_relay(clean_id, port, token)
                if not installed:
                    await self._set_status({"state": "failed", "reason": "relay_install_failed"})
                    return {"ok": False, "reason": "relay_install_failed"}
            else:
                agent_flag = payload.get("agent") if isinstance(payload, dict) else None
                if isinstance(agent_flag, dict) and agent_flag.get("state") in ("ready", "failed"):
                    await self._set_status(agent_flag)
                    if clean_id not in self._synced_to_pod_ids:
                        self._synced_to_pod_ids.add(clean_id)
                        await self._push_local_db_to_pod(clean_id, port, token, relay_key)
                    return {"ok": agent_flag["state"] == "ready", "agent": agent_flag}

            # Wait up to 90s for ComfyUI + pod agent relay to come up, then seed/merge local agent.db once per pod
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 90.0
            pushed_db = clean_id in self._synced_to_pod_ids
            while loop.time() < deadline:
                if self._active_pod_id != clean_id:
                    return {"ok": False, "reason": "disconnected"}
                code, payload = await self._probe_status(clean_id, port, token, relay_key)
                if code == 200 and isinstance(payload, dict) and str(payload.get("relayVersion")) == POD_RELAY_VERSION:
                    if not pushed_db:
                        pushed_db = True
                        self._synced_to_pod_ids.add(clean_id)
                        await self._push_local_db_to_pod(clean_id, port, token, relay_key)
                        await asyncio.sleep(0.5)
                        continue
                    agent_flag = payload.get("agent")
                    if isinstance(agent_flag, dict) and isinstance(agent_flag.get("state"), str):
                        await self._set_status(agent_flag)
                        if agent_flag["state"] in ("ready", "failed"):
                            return {"ok": agent_flag["state"] == "ready", "agent": agent_flag}
                await asyncio.sleep(1.5)

            await self._set_status({"state": "failed", "reason": "timeout"})
            return {"ok": False, "reason": "timeout"}
