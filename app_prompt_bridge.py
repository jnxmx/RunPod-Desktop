"""Virtual queue and WS translation bridge for Comfy Desktop headless Apps.

Allows Comfy Desktop Apps to start runs on the pod without 60s HTTP prompt
timeouts even when large models still need to be downloaded on the pod via
ComfyUI_HuggingFace_Downloader.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import aiohttp
from aiohttp import web

from .proxy import DEFAULT_UPSTREAM_USER_AGENT
from .workflow_sync import extract_input_filenames_from_workflow, sync_local_inputs_to_pod

MODEL_EXTENSIONS: tuple[str, ...] = (
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".gguf",
    ".onnx",
    ".sft",
)

WsBroadcaster = Callable[[str, dict[str, Any]], Awaitable[None]]

# Order matters slightly when merging catalog entries into combo dropdowns
INPUT_KEY_TO_DIRS: dict[str, tuple[str, ...]] = {
    "ckpt_name": ("checkpoints",),
    "checkpoint": ("checkpoints",),
    "unet_name": ("diffusion_models", "unet"),
    "diffusion_model": ("diffusion_models", "unet"),
    "vae_name": ("vae",),
    "clip_name": ("text_encoders", "clip"),
    "clip_name1": ("text_encoders", "clip"),
    "clip_name2": ("text_encoders", "clip"),
    "text_encoder": ("text_encoders", "clip"),
    "clip_vision_name": ("clip_vision",),
    "lora_name": ("loras",),
    "lora": ("loras",),
    "control_net_name": ("controlnet",),
    "upscale_model_name": ("upscale_models",),
    "style_model_name": ("style_models",),
    "audio_encoder": ("audio_encoders",),
    "bg_removal_name": ("background_removal",),
    "conditioning_name": ("embeddings",),
    "model_name": (
        "latent_upscale_models",
        "diffusion_models",
        "upscale_models",
        "checkpoints",
        "loras",
        "model_patches",
    ),
}


def _infer_dirs_for_input(node_class: str, input_key: str) -> tuple[str, ...]:
    low_key = (input_key or "").lower()
    low_node = (node_class or "").lower()
    if "conditioning" in low_node or "conditioning_name" in low_key:
        return ("embeddings",)
    if "backgroundremoval" in low_node or "background_removal" in low_node or "bg_removal" in low_key:
        return ("background_removal",)
    if "latentupscale" in low_node or "latent_upscale" in low_node:
        return ("latent_upscale_models",)
    if "clipvision" in low_node or "clip_vision" in low_node:
        if "clip" in low_key or "model" in low_key:
            return ("clip_vision",)
    if "upscale" in low_node and "model" in low_key:
        return ("upscale_models",)
    if "lora" in low_node and ("lora" in low_key or "model" in low_key):
        return ("loras",)
    if "vae" in low_node and "name" in low_key:
        return ("vae",)
    if "unet" in low_node or "diffusion" in low_node:
        if "model" in low_key or "unet" in low_key:
            return ("diffusion_models", "unet")
    if low_key in INPUT_KEY_TO_DIRS:
        return INPUT_KEY_TO_DIRS[low_key]
    for prefix, dirs in INPUT_KEY_TO_DIRS.items():
        if low_key.startswith(prefix):
            return dirs
    return ("checkpoints", "diffusion_models", "loras", "vae", "text_encoders")


def augment_single_node_object_info(
    node_class: str,
    upstream_json: Any,
    catalog_index: dict[str, dict[str, str]],
) -> Any:
    """Merge known catalog model filenames into single-node /object_info/<NodeClass> responses."""
    if not isinstance(upstream_json, dict) or not catalog_index:
        return upstream_json
    node_def = upstream_json.get(node_class)
    if not isinstance(node_def, dict):
        return upstream_json
    inputs = node_def.get("input")
    if not isinstance(inputs, dict):
        return upstream_json

    out = json.loads(json.dumps(upstream_json))
    out_inputs = out[node_class]["input"]

    for group_name in ("required", "optional"):
        group = out_inputs.get(group_name)
        if not isinstance(group, dict):
            continue
        for input_key, spec in group.items():
            existing: Optional[list[Any]] = None
            if isinstance(spec, list) and len(spec) >= 1 and isinstance(spec[0], list):
                existing = spec[0]
            elif (
                isinstance(spec, list)
                and len(spec) >= 2
                and spec[0] == "COMBO"
                and isinstance(spec[1], dict)
                and isinstance(spec[1].get("options"), list)
            ):
                existing = spec[1]["options"]
            if existing is None:
                continue
            direct_matches = [
                name
                for name, meta in catalog_index.items()
                if isinstance(meta, dict)
                and meta.get("node") == node_class
                and (not meta.get("field") or meta.get("field") == input_key)
            ]
            # Only augment combo lists that have explicit catalog (node, field) tags or look like model selectors
            if not direct_matches and not (
                input_key.lower() in INPUT_KEY_TO_DIRS
                or any(input_key.lower().endswith(s) for s in ("_name", "_model"))
                or any(isinstance(v, str) and v.lower().endswith(MODEL_EXTENSIONS) for v in existing[:10])
            ):
                continue
            allowed_dirs: set[str] = set()
            if direct_matches:
                for dm in direct_matches:
                    d_dir = str((catalog_index.get(dm) or {}).get("directory") or "").strip()
                    if d_dir:
                        allowed_dirs.add(d_dir)
                if (
                    input_key.lower() in INPUT_KEY_TO_DIRS
                    or any(k in node_class.lower() for k in ("conditioning", "backgroundremoval", "latentupscale", "clipvision", "upscale", "lora", "vae", "unet", "diffusion"))
                ):
                    allowed_dirs.update(_infer_dirs_for_input(node_class, input_key))
            else:
                allowed_dirs.update(_infer_dirs_for_input(node_class, input_key))
            seen = set(str(x) for x in existing)
            for name in direct_matches:
                if name not in seen:
                    existing.append(name)
                    seen.add(name)
            for name, meta in catalog_index.items():
                if not isinstance(meta, dict):
                    continue
                mdir = str(meta.get("directory") or "checkpoints").strip()
                if mdir in allowed_dirs and name not in seen:
                    existing.append(name)
                    seen.add(name)
    return out


def extract_prompt_models(
    prompt_dict: Any,
    catalog_index: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    """Extract referenced model specs ({name, directory, url}) from an API prompt dict."""
    if not isinstance(prompt_dict, dict):
        return []
    found: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for node in prompt_dict.values():
        if not isinstance(node, dict):
            continue
        class_type = str(node.get("class_type") or "")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for input_key, val in inputs.items():
            if not isinstance(val, str):
                continue
            clean = val.replace("\\", "/").strip()
            if not clean or not clean.lower().endswith(MODEL_EXTENSIONS):
                continue
            basename = os.path.basename(clean)
            meta = catalog_index.get(clean) or catalog_index.get(basename)
            if meta is not None:
                directory = str(meta.get("directory") or "checkpoints").strip() or "checkpoints"
                url = str(meta.get("url") or "").strip()
            else:
                directory = _infer_dirs_for_input(class_type, str(input_key))[0]
                url = ""
            dedup_key = (directory, basename)
            if dedup_key not in seen:
                seen.add(dedup_key)
                found.append({"name": basename, "directory": directory, "url": url})
    return found


class AppPromptBridge:
    """Manages virtual prompt IDs while missing pod models download before real submission."""

    def __init__(
        self,
        *,
        poll_interval_s: float = 0.75,
        local_input_dir_provider: Optional[Callable[[], Path]] = None,
    ) -> None:
        self._poll_interval_s = poll_interval_s
        self._local_input_dir_provider = local_input_dir_provider
        self._jobs: dict[str, dict[str, Any]] = {}
        self._real_to_virtual: dict[str, str] = {}
        self._virtual_to_real: dict[str, str] = {}
        self._active_pod_prompt_ids: dict[str, float] = {}
        self._synthetic_history: dict[str, dict[str, Any]] = {}
        self._cancelled: set[str] = set()

    def track_pod_prompt(self, prompt_id: str) -> None:
        """Record an active fast-path pod prompt_id so /queue keeps routing to the pod."""
        clean = str(prompt_id or "").strip()
        if clean:
            self._active_pod_prompt_ids[clean] = time.monotonic()

    def untrack_pod_prompt(self, prompt_id: str) -> None:
        """Stop tracking a completed/failed pod prompt_id."""
        clean = str(prompt_id or "").strip()
        if clean:
            self._active_pod_prompt_ids.pop(clean, None)

    def has_active_runs(self) -> bool:
        """Return True if any virtual or fast-path pod prompt run is still active."""
        if self._jobs or self._real_to_virtual:
            return True
        if not self._active_pod_prompt_ids:
            return False
        now = time.monotonic()
        expired = [pid for pid, ts in self._active_pod_prompt_ids.items() if (now - ts) > 7200.0]
        for pid in expired:
            self._active_pod_prompt_ids.pop(pid, None)
        return bool(self._active_pod_prompt_ids)

    def has_downloading_jobs(self) -> bool:
        """Return True if any virtual job is downloading models or submitting to the pod."""
        return any(j.get("status") in ("downloading", "submitting") for j in self._jobs.values())

    def _headers(self, origin: str, token: str = "") -> dict[str, str]:
        headers = {
            "User-Agent": DEFAULT_UPSTREAM_USER_AGENT,
            "Origin": origin.rstrip("/"),
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _build_local_input_dir(self) -> Optional[Path]:
        if self._local_input_dir_provider is not None:
            return self._local_input_dir_provider()
        try:
            from .workflow_sync import resolve_local_input_dir

            return resolve_local_input_dir()
        except Exception:
            return None

    async def handle_app_prompt(
        self,
        prompt_payload: dict[str, Any],
        pod_origin: str,
        *,
        has_provisioner: bool,
        catalog_index: dict[str, dict[str, str]],
        ws_broadcaster: Optional[WsBroadcaster] = None,
        token: str = "",
        local_input_dir: Optional[Path] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Handle POST /prompt from Comfy Desktop Apps, returning immediate virtual_id if downloading."""
        origin = pod_origin.rstrip("/")
        prompt_dict = prompt_payload.get("prompt")
        client_id = str(prompt_payload.get("client_id") or "").strip()

        owns_session = session is None
        if owns_session:
            session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60.0, connect=10.0))

        try:
            # 1. Sync any local input files referenced by the prompt first
            inferred_inputs = extract_input_filenames_from_workflow(prompt_dict)
            eff_input_dir = local_input_dir if local_input_dir is not None else self._build_local_input_dir()
            if inferred_inputs and eff_input_dir is not None and eff_input_dir.is_dir():
                with contextlib.suppress(Exception):
                    await sync_local_inputs_to_pod(
                        origin,
                        eff_input_dir,
                        inferred_inputs,
                        has_provisioner=has_provisioner,
                        token=token,
                        session=session,
                    )

            # 2. Check missing models on pod
            models = extract_prompt_models(prompt_dict, catalog_index)
            downloadable_missing: list[dict[str, Any]] = []
            if has_provisioner and models:
                try:
                    async with session.post(
                        f"{origin}/api/terminal/provision/check",
                        headers=self._headers(origin, token),
                        json={"models": models, "inputs": []},
                    ) as resp:
                        if resp.status == 200:
                            chk = await resp.json(content_type=None)
                            for m in chk.get("missingModels") or []:
                                if isinstance(m, dict) and m.get("url"):
                                    downloadable_missing.append(m)
                except Exception:
                    downloadable_missing = []

            # 3. Fast path: all models present on pod (or no provisioner / no downloadable URLs)
            if not downloadable_missing:
                async with session.post(
                    f"{origin}/prompt",
                    headers={**self._headers(origin, token), "Content-Type": "application/json"},
                    json=prompt_payload,
                ) as resp:
                    try:
                        data = await resp.json(content_type=None)
                    except Exception:
                        data = {"error": await resp.text()}
                    if resp.status == 200 and isinstance(data, dict) and data.get("prompt_id"):
                        self.track_pod_prompt(str(data["prompt_id"]))
                    return resp.status, data if isinstance(data, dict) else {"result": data}

            # 4. Async download path: return virtual_id immediately to beat 60s CALL_TIMEOUT_MS
            virtual_id = str(uuid.uuid4())
            job: dict[str, Any] = {
                "virtual_id": virtual_id,
                "real_id": "",
                "client_id": client_id,
                "pod_origin": origin,
                "token": token,
                "prompt_payload": prompt_payload,
                "models": downloadable_missing,
                "status": "downloading",
                "created_at": time.time(),
                "task": None,
            }
            self._jobs[virtual_id] = job
            task = asyncio.create_task(
                self._run_virtual_job(job, has_provisioner=has_provisioner, ws_broadcaster=ws_broadcaster)
            )
            job["task"] = task
            return 200, {"prompt_id": virtual_id, "number": 0, "node_errors": {}}
        finally:
            if owns_session and session is not None and not session.closed:
                await session.close()

    async def _emit_ws(
        self,
        ws_broadcaster: Optional[WsBroadcaster],
        client_id: str,
        payload: dict[str, Any],
    ) -> None:
        if ws_broadcaster is None:
            return
        with contextlib.suppress(Exception):
            await ws_broadcaster(client_id, payload)

    async def _run_virtual_job(
        self,
        job: dict[str, Any],
        *,
        has_provisioner: bool,
        ws_broadcaster: Optional[WsBroadcaster],
    ) -> None:
        virtual_id = job["virtual_id"]
        client_id = job["client_id"]
        origin = job["pod_origin"]
        token = job["token"]
        headers = self._headers(origin, token)

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60.0, connect=10.0)) as session:
            try:
                # Let Comfy Desktop register prompt_id in ownRuns before WS events arrive.
                await asyncio.sleep(min(0.15, max(0.01, self._poll_interval_s)))
                if virtual_id in self._cancelled:
                    raise asyncio.CancelledError()
                downloading = sum(
                    1 for j in self._jobs.values() if j.get("status") in ("downloading", "submitting")
                )
                await self._emit_ws(
                    ws_broadcaster,
                    client_id,
                    {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": max(1, downloading)}}}},
                )
                await self._emit_ws(
                    ws_broadcaster,
                    client_id,
                    {"type": "execution_start", "data": {"prompt_id": virtual_id}},
                )
                await self._emit_ws(
                    ws_broadcaster,
                    client_id,
                    {"type": "executing", "data": {"node": "runpod_model_download", "prompt_id": virtual_id}},
                )

                queue_models = [
                    {
                        "filename": m["name"],
                        "folder": m.get("directory") or "checkpoints",
                        "url": m["url"],
                    }
                    for m in job["models"]
                ]
                queue_path = "/api/terminal/provision/models" if has_provisioner else "/queue_download"
                async with session.post(
                    f"{origin}{queue_path}",
                    headers=headers,
                    json={"models": queue_models},
                ) as resp:
                    qdata = await resp.json(content_type=None)
                    if resp.status >= 400 or not isinstance(qdata, dict):
                        raise RuntimeError(f"Failed queueing model downloads on pod (HTTP {resp.status})")
                    queued = qdata.get("queued") or []
                    dl_ids = [
                        str(entry["download_id"])
                        for entry in queued
                        if isinstance(entry, dict) and entry.get("download_id")
                    ]

                if dl_ids:
                    ids_q = ",".join(dl_ids)
                    status_path = (
                        f"/api/terminal/provision/status?ids={ids_q}"
                        if has_provisioner
                        else f"/download_status?ids={ids_q}"
                    )
                    while virtual_id not in self._cancelled:
                        await asyncio.sleep(self._poll_interval_s)
                        if virtual_id in self._cancelled:
                            raise asyncio.CancelledError()
                        async with session.get(f"{origin}{status_path}", headers=headers) as st_resp:
                            if st_resp.status != 200:
                                continue
                            st_data = await st_resp.json(content_type=None)

                        if has_provisioner:
                            items = st_data.get("items") or []
                        else:
                            downloads = (st_data or {}).get("downloads") or {}
                            items = [
                                {
                                    "id": did,
                                    "status": str((info or {}).get("status") or "").lower(),
                                    "percent": (
                                        round(
                                            float((info or {}).get("downloaded_bytes") or 0)
                                            / float((info or {}).get("total_bytes") or 1)
                                            * 100.0,
                                            2,
                                        )
                                        if (info or {}).get("total_bytes")
                                        else 0.0
                                    ),
                                    "error": (info or {}).get("error"),
                                }
                                for did, info in downloads.items()
                            ]

                        if not items:
                            continue

                        total_pct = 0.0
                        done_count = 0
                        for item in items:
                            st = str(item.get("status") or "").lower()
                            if st in ("failed", "cancelled", "interrupted"):
                                raise RuntimeError(str(item.get("error") or f"Pod download {st}"))
                            if st == "completed":
                                done_count += 1
                                total_pct += 100.0
                            else:
                                total_pct += float(item.get("percent") or 0.0)

                        avg_pct = int(min(100, round(total_pct / max(1, len(items)))))
                        await self._emit_ws(
                            ws_broadcaster,
                            client_id,
                            {
                                "type": "progress",
                                "data": {
                                    "value": avg_pct,
                                    "max": 100,
                                    "prompt_id": virtual_id,
                                    "node": "runpod_model_download",
                                },
                            },
                        )
                        if done_count >= len(dl_ids):
                            break

                if virtual_id in self._cancelled:
                    raise asyncio.CancelledError()

                job["status"] = "submitting"
                # Submit real prompt to pod now that all models exist on pod
                async with session.post(
                    f"{origin}/prompt",
                    headers={**headers, "Content-Type": "application/json"},
                    json=job["prompt_payload"],
                ) as p_resp:
                    pdata = await p_resp.json(content_type=None)
                    if p_resp.status >= 400 or not isinstance(pdata, dict) or not pdata.get("prompt_id"):
                        raise RuntimeError(f"Pod rejected prompt after model download: {pdata}")
                    real_id = str(pdata["prompt_id"])
                    job["real_id"] = real_id
                    job["status"] = "running"
                    self._real_to_virtual[real_id] = virtual_id
                    self._virtual_to_real[virtual_id] = real_id
            except asyncio.CancelledError:
                job["status"] = "cancelled"
                self._synthetic_history[virtual_id] = {
                    virtual_id: {
                        "prompt": [0, virtual_id, job["prompt_payload"].get("prompt", {}), {}, []],
                        "outputs": {},
                        "status": {"status_str": "error", "completed": False, "messages": []},
                    }
                }
                await self._emit_ws(
                    ws_broadcaster,
                    client_id,
                    {"type": "execution_interrupted", "data": {"prompt_id": virtual_id}},
                )
                self._jobs.pop(virtual_id, None)
            except Exception as exc:
                job["status"] = "error"
                self._synthetic_history[virtual_id] = {
                    virtual_id: {
                        "prompt": [0, virtual_id, job["prompt_payload"].get("prompt", {}), {}, []],
                        "outputs": {},
                        "status": {
                            "status_str": "error",
                            "completed": False,
                            "messages": [["execution_error", {"exception_message": str(exc)}]],
                        },
                    }
                }
                await self._emit_ws(
                    ws_broadcaster,
                    client_id,
                    {
                        "type": "execution_error",
                        "data": {
                            "prompt_id": virtual_id,
                            "node_id": "runpod_model_download",
                            "exception_message": str(exc),
                        },
                    },
                )
                self._jobs.pop(virtual_id, None)

    def rewrite_ws_message(self, msg_text: str) -> str:
        """Translate real_id -> virtual_id and preserve queue_remaining during pod downloads."""
        downloading = sum(
            1 for j in self._jobs.values() if j.get("status") in ("downloading", "submitting")
        )
        has_prompt_refs = bool(self._real_to_virtual or self._active_pod_prompt_ids)
        wants_status = downloading > 0 and '"status"' in msg_text
        wants_prompt = has_prompt_refs and '"prompt_id"' in msg_text
        if not wants_status and not wants_prompt:
            return msg_text
        try:
            payload = json.loads(msg_text)
        except ValueError:
            return msg_text
        if not isinstance(payload, dict):
            return msg_text

        msg_type = str(payload.get("type") or "")
        data = payload.get("data")
        if not isinstance(data, dict):
            return msg_text

        if downloading > 0 and msg_type == "status":
            status_obj = data.get("status")
            if isinstance(status_obj, dict):
                exec_info = status_obj.get("exec_info")
                if not isinstance(exec_info, dict):
                    exec_info = {}
                    status_obj["exec_info"] = exec_info
                cur_rem = exec_info.get("queue_remaining")
                if isinstance(cur_rem, (int, float)):
                    exec_info["queue_remaining"] = max(downloading, int(cur_rem) + downloading)
                else:
                    exec_info["queue_remaining"] = downloading
                return json.dumps(payload)
            return msg_text

        real_id = data.get("prompt_id")
        if not isinstance(real_id, str):
            return msg_text

        is_terminal = (msg_type == "executing" and data.get("node") is None) or msg_type in (
            "execution_success",
            "execution_error",
            "execution_interrupted",
        )
        if is_terminal:
            self.untrack_pod_prompt(real_id)

        virtual_id = self._real_to_virtual.get(real_id)
        if not virtual_id:
            return msg_text

        data["prompt_id"] = virtual_id
        if is_terminal:
            self._jobs.pop(virtual_id, None)
        return json.dumps(payload)

    def augment_queue_response(self, queue_json: Any) -> Any:
        """Include downloading virtual jobs and translate real_id -> virtual_id in /queue."""
        if not isinstance(queue_json, dict):
            return queue_json
        out = json.loads(json.dumps(queue_json))

        for bucket in ("queue_running", "queue_pending"):
            rows = out.get(bucket)
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, list) and len(row) >= 2 and isinstance(row[1], str):
                        virt = self._real_to_virtual.get(row[1])
                        if virt:
                            row[1] = virt

        running = out.get("queue_running")
        if not isinstance(running, list):
            running = []
            out["queue_running"] = running
        existing_ids = {row[1] for row in running if isinstance(row, list) and len(row) >= 2}
        for vid, job in list(self._jobs.items()):
            if job.get("status") in ("downloading", "submitting") and vid not in existing_ids:
                running.append([
                    0,
                    vid,
                    job["prompt_payload"].get("prompt", {}),
                    job["prompt_payload"].get("extra_data") or {},
                    [],
                ])
        return out

    def resolve_history_prompt_id(self, prompt_id: str) -> str:
        """Map a client-requested virtual_id to the real pod prompt_id if present."""
        return self._virtual_to_real.get(prompt_id, prompt_id)

    def get_synthetic_history(self, prompt_id: str) -> Optional[dict[str, Any]]:
        """Return synthetic error/cancelled history for virtual_id that never reached the pod."""
        return self._synthetic_history.get(prompt_id)

    def rewrite_history_response(self, history_json: Any) -> Any:
        """Replace real_id keys with virtual_id in /history responses and untrack finished runs."""
        if not isinstance(history_json, dict):
            return history_json
        for k, v in history_json.items():
            if isinstance(k, str) and v:
                self.untrack_pod_prompt(k)
        if not self._real_to_virtual:
            return history_json
        out: dict[str, Any] = {}
        for k, v in history_json.items():
            virt = self._real_to_virtual.get(k, k)
            out[virt] = v
        return out

    async def cancel_active_downloads(
        self,
        pod_origin: str,
        *,
        has_provisioner: bool,
        token: str = "",
    ) -> None:
        """Cancel any active downloading virtual jobs and forward cancel to pod downloader."""
        has_downloading = False
        for vid, job in list(self._jobs.items()):
            if job.get("status") == "downloading":
                has_downloading = True
                self._cancelled.add(vid)
                task = job.get("task")
                if task is not None and not task.done():
                    task.cancel()
        if has_downloading:
            origin = pod_origin.rstrip("/")
            target = "/api/terminal/provision/cancel" if has_provisioner else "/cancel_download"
            with contextlib.suppress(Exception):
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10.0)) as session:
                    await session.post(
                        f"{origin}{target}",
                        headers=self._headers(origin, token),
                        json={"cancel_all": True},
                    )
