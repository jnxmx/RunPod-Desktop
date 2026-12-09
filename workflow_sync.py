"""Workflow (.json) and input asset (input/) synchronization with active RunPod pods."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import quote

import aiohttp

from .proxy import DEFAULT_UPSTREAM_USER_AGENT

MEDIA_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
    ".mp4",
    ".mov",
    ".webm",
    ".mkv",
    ".avi",
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a",
    ".glb",
    ".gltf",
    ".obj",
    ".ply",
    ".fbx",
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})


def _normalize_media_candidate(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    val = raw.strip()
    if not val or val.startswith(("http://", "https://", "data:", "blob:")):
        return None
    if val.endswith(" [output]") or val.endswith(" [temp]"):
        return None
    if val.endswith(" [input]"):
        val = val[: -len(" [input]")].strip()
    val = val.replace("\\", "/")
    parts = [p for p in val.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts) or val.startswith("/"):
        return None
    clean = "/".join(parts)
    if not clean.lower().endswith(MEDIA_EXTENSIONS):
        return None
    return clean


def extract_input_filenames_from_workflow(graph_or_prompt: Any) -> list[str]:
    """Extract candidate input media filenames from ComfyUI graph JSON or API prompt JSON."""
    if not isinstance(graph_or_prompt, dict):
        return []

    found: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        clean = _normalize_media_candidate(val)
        if clean and clean not in seen:
            seen.add(clean)
            found.append(clean)

    # UI graph format: { "nodes": [ { "type": "...", "widgets_values": [...] } ] }
    nodes = graph_or_prompt.get("nodes")
    if isinstance(nodes, list):
        for node in nodes:
            if not isinstance(node, dict):
                continue
            node_type = str(node.get("type") or "").lower()
            # Skip output/save nodes so output prefixes aren't confused with inputs
            if "save" in node_type or "preview" in node_type:
                continue
            wv = node.get("widgets_values")
            if isinstance(wv, list):
                for item in wv:
                    _add(item)
            elif isinstance(wv, dict):
                for item in wv.values():
                    _add(item)
            # Some template metadata stores inputs/assets
            props = node.get("properties")
            if isinstance(props, dict):
                assets = props.get("assets")
                if isinstance(assets, list):
                    for a in assets:
                        if isinstance(a, dict):
                            _add(a.get("name") or a.get("filename"))

    # API prompt format: { "<id>": { "class_type": "...", "inputs": { ... } } }
    for key, node in graph_or_prompt.items():
        if key in ("nodes", "links", "groups", "config", "extra", "version", "models"):
            continue
        if not isinstance(node, dict):
            continue
        class_type = str(node.get("class_type") or "").lower()
        if "save" in class_type or "preview" in class_type:
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            for val in inputs.values():
                _add(val)

    return found


def extract_models_from_workflow(graph: Any) -> list[dict[str, str]]:
    """Extract {name, url, directory} model metadata entries from ComfyUI graph JSON."""
    if not isinstance(graph, dict):
        return []
    result: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _collect(mods: Any) -> None:
        if not isinstance(mods, list):
            return
        for m in mods:
            if not isinstance(m, dict):
                continue
            name = str(m.get("name") or m.get("filename") or "").strip()
            directory = str(m.get("directory") or m.get("folder") or "checkpoints").strip() or "checkpoints"
            url = str(m.get("url") or "").strip()
            if not name:
                continue
            key = (directory, name)
            if key not in seen:
                seen.add(key)
                result.append({"name": name, "directory": directory, "url": url})

    _collect(graph.get("models"))
    nodes = graph.get("nodes")
    if isinstance(nodes, list):
        for node in nodes:
            if isinstance(node, dict) and isinstance(node.get("properties"), dict):
                _collect(node["properties"].get("models"))
    return result


def resolve_local_input_dir(comfyui_root: Optional[Path] = None) -> Path:
    """Resolve local ComfyUI input directory (<comfyui_root>/input)."""
    if comfyui_root is None:
        try:
            import folder_paths  # type: ignore

            getter = getattr(folder_paths, "get_input_directory", None)
            if callable(getter):
                p = getter()
                if isinstance(p, str) and p.strip():
                    return Path(p).resolve()
        except Exception:
            pass
        comfyui_root = Path(__file__).resolve().parents[2]
    return Path(comfyui_root).resolve() / "input"


def resolve_local_output_dir(comfyui_root: Optional[Path] = None) -> Path:
    """Resolve local ComfyUI output directory (<comfyui_root>/output)."""
    if comfyui_root is None:
        try:
            import folder_paths  # type: ignore

            getter = getattr(folder_paths, "get_output_directory", None)
            if callable(getter):
                p = getter()
                if isinstance(p, str) and p.strip():
                    return Path(p).resolve()
        except Exception:
            pass
        comfyui_root = Path(__file__).resolve().parents[2]
    return Path(comfyui_root).resolve() / "output"


def resolve_safe_app_output_path(
    output_dir: Path,
    subfolder: str,
    filename: str,
) -> Optional[Path]:
    """Resolve safe local path under <output_dir>/apps/... for Desktop App output mirroring."""
    clean_sub = str(subfolder or "").replace("\\", "/").strip().strip("/")
    clean_name = str(filename or "").replace("\\", "/").strip().lstrip("/")
    if not clean_sub or not clean_name:
        return None
    if clean_sub != "apps" and not clean_sub.startswith("apps/"):
        return None
    sub_parts = [p for p in clean_sub.split("/") if p and p != "."]
    name_parts = [p for p in clean_name.split("/") if p and p != "."]
    if not sub_parts or not name_parts:
        return None
    if any(p == ".." for p in sub_parts) or any(p == ".." for p in name_parts):
        return None
    if clean_sub.startswith("/") or clean_name.startswith("/"):
        return None
    base = Path(output_dir).resolve()
    target = (base / Path(*sub_parts) / Path(*name_parts)).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return None
    return target


def resolve_local_workflows_dir(comfyui_root: Optional[Path] = None) -> Path:
    """Resolve local ComfyUI workflows directory (<comfyui_root>/user/default/workflows)."""
    if comfyui_root is None:
        try:
            import folder_paths  # type: ignore

            getter = getattr(folder_paths, "get_user_directory", None)
            if callable(getter):
                p = getter()
                if isinstance(p, str) and p.strip():
                    return (Path(p) / "default" / "workflows").resolve()
        except Exception:
            pass
        comfyui_root = Path(__file__).resolve().parents[2]
    return Path(comfyui_root).resolve() / "user" / "default" / "workflows"


def _find_local_input_file(local_input_dir: Path, rel_name: str) -> Optional[Path]:
    base_resolved = local_input_dir.resolve()
    for candidate_rel in (rel_name, os.path.basename(rel_name)):
        candidate = (base_resolved / candidate_rel).resolve()
        try:
            candidate.relative_to(base_resolved)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    return None


def _build_pod_headers(origin: str, token: str = "") -> dict[str, str]:
    headers = {
        "User-Agent": DEFAULT_UPSTREAM_USER_AGENT,
        "Origin": origin,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


async def sync_local_inputs_to_pod(
    pod_origin: str,
    local_input_dir: Path,
    filenames: Iterable[str],
    *,
    has_provisioner: bool = True,
    token: str = "",
    session: Optional[aiohttp.ClientSession] = None,
) -> dict[str, Any]:
    """Upload missing local input/ assets referenced by a workflow to the active pod."""
    origin = pod_origin.rstrip("/")
    local_input_dir = Path(local_input_dir)
    candidates: list[tuple[str, Path]] = []
    for raw_name in filenames:
        clean = _normalize_media_candidate(raw_name)
        if not clean:
            continue
        local_path = _find_local_input_file(local_input_dir, clean)
        if local_path is not None:
            candidates.append((clean, local_path))

    if not candidates:
        return {"ok": True, "uploaded": [], "skipped": [], "errors": []}

    owns_session = session is None
    if owns_session:
        session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120.0, connect=10.0))

    headers = _build_pod_headers(origin, token)
    to_upload = candidates
    skipped: list[str] = []

    try:
        if has_provisioner:
            try:
                async with session.post(
                    f"{origin}/api/terminal/provision/check",
                    headers=headers,
                    json={"models": [], "inputs": [name for name, _ in candidates]},
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json(content_type=None)
                        missing_set = set(data.get("missingInputs") or [])
                        filtered: list[tuple[str, Path]] = []
                        for name, path in candidates:
                            if name in missing_set:
                                filtered.append((name, path))
                            else:
                                skipped.append(name)
                        to_upload = filtered
            except Exception:
                pass

        uploaded: list[str] = []
        errors: list[str] = []
        for rel_name, local_path in to_upload:
            if "/" in rel_name:
                subfolder, basename = rel_name.rsplit("/", 1)
            else:
                subfolder, basename = "", rel_name
            try:
                payload_bytes = local_path.read_bytes()
            except OSError as exc:
                errors.append(f"{rel_name}: {exc}")
                continue

            did_upload = False
            form = aiohttp.FormData()
            form.add_field("image", payload_bytes, filename=basename)
            form.add_field("type", "input")
            form.add_field("overwrite", "true")
            if subfolder:
                form.add_field("subfolder", subfolder)
            try:
                async with session.post(
                    f"{origin}/upload/image",
                    headers=headers,
                    data=form,
                ) as resp:
                    if resp.status == 200:
                        did_upload = True
                    elif not has_provisioner:
                        errors.append(f"{rel_name}: HTTP {resp.status}")
            except Exception as exc:
                if not has_provisioner:
                    errors.append(f"{rel_name}: {exc}")

            if not did_upload and has_provisioner:
                form = aiohttp.FormData()
                form.add_field("file", payload_bytes, filename=basename)
                try:
                    async with session.post(
                        f"{origin}/api/terminal/provision/upload_input?filename={quote(rel_name, safe='')}",
                        headers=headers,
                        data=form,
                    ) as resp:
                        if resp.status == 200:
                            did_upload = True
                        else:
                            errors.append(f"{rel_name}: HTTP {resp.status}")
                except Exception as exc:
                    errors.append(f"{rel_name}: {exc}")

            if did_upload:
                uploaded.append(rel_name)

        return {"ok": len(errors) == 0, "uploaded": uploaded, "skipped": skipped, "errors": errors}
    finally:
        if owns_session and session is not None and not session.closed:
            await session.close()


def _parse_userdata_list(data: Any) -> list[dict[str, Any]]:
    """Normalize ComfyUI /api/v2/userdata or /api/userdata listings into [{rel_path, modified}]."""
    entries: list[dict[str, Any]] = []
    if not isinstance(data, list):
        return entries
    for item in data:
        if isinstance(item, str):
            rel = item.replace("\\", "/").lstrip("/")
            if rel.startswith("workflows/"):
                rel = rel[len("workflows/"):]
            if rel.lower().endswith(".json"):
                entries.append({"rel_path": rel, "modified": 0.0})
        elif isinstance(item, dict):
            if str(item.get("type") or "").lower() == "directory":
                continue
            raw_path = str(item.get("path") or item.get("name") or "").replace("\\", "/").lstrip("/")
            if raw_path.startswith("workflows/"):
                raw_path = raw_path[len("workflows/"):]
            if not raw_path.lower().endswith(".json"):
                continue
            raw_mod = item.get("modified") or item.get("mtime") or 0.0
            try:
                mod_ts = float(raw_mod)
                if mod_ts > 1e12:
                    mod_ts /= 1000.0
            except (TypeError, ValueError):
                mod_ts = 0.0
            entries.append({"rel_path": raw_path, "modified": mod_ts})
    return entries


async def sync_workflows_bidirectional(
    pod_origin: str,
    local_workflows_dir: Path,
    *,
    token: str = "",
    session: Optional[aiohttp.ClientSession] = None,
) -> dict[str, Any]:
    """Pull newer/missing .json workflows from pod /api/userdata/workflows preserving mtime."""
    origin = pod_origin.rstrip("/")
    local_dir = Path(local_workflows_dir).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    headers = _build_pod_headers(origin, token)

    owns_session = session is None
    if owns_session:
        session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30.0, connect=8.0))

    remote_entries: list[dict[str, Any]] = []
    try:
        listed = False
        for list_url in (
            f"{origin}/api/v2/userdata?path=workflows",
            f"{origin}/api/userdata?dir=workflows&recurse=true&full_info=true",
        ):
            try:
                async with session.get(list_url, headers=headers) as resp:
                    if resp.status == 200:
                        payload = await resp.json(content_type=None)
                        remote_entries = _parse_userdata_list(payload)
                        listed = True
                        break
            except Exception:
                continue

        if not listed:
            return {"ok": False, "downloaded": [], "error": "Failed to list pod workflows"}

        downloaded: list[str] = []
        for entry in remote_entries:
            rel_path = entry["rel_path"]
            parts = [p for p in rel_path.split("/") if p and p != "."]
            if not parts or any(p == ".." for p in parts):
                continue
            target = (local_dir / Path(*parts)).resolve()
            try:
                target.relative_to(local_dir)
            except ValueError:
                continue

            remote_mtime = float(entry.get("modified") or 0.0)
            if target.is_file() and remote_mtime > 0.0:
                try:
                    local_mtime = target.stat().st_mtime
                    if local_mtime >= remote_mtime - 1.0:
                        continue
                except OSError:
                    pass

            userdata_key = quote(f"workflows/{'/'.join(parts)}", safe="")
            try:
                async with session.get(f"{origin}/api/userdata/{userdata_key}", headers=headers) as resp:
                    if resp.status != 200:
                        continue
                    content = await resp.read()
            except Exception:
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".wf_sync.", suffix=".tmp", dir=str(target.parent))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(content)
                os.replace(tmp_name, target)
                if remote_mtime > 0.0:
                    os.utime(target, (remote_mtime, remote_mtime))
                downloaded.append(rel_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

        return {"ok": True, "downloaded": downloaded, "remoteCount": len(remote_entries)}
    finally:
        if owns_session and session is not None and not session.closed:
            await session.close()


async def push_workflow_if_missing_on_pod(
    pod_origin: str,
    rel_path: str,
    local_workflows_dir: Path,
    *,
    token: str = "",
    session: Optional[aiohttp.ClientSession] = None,
) -> bool:
    """Upload a local workflow JSON to the pod if it does not already exist there."""
    origin = pod_origin.rstrip("/")
    clean_rel = str(rel_path or "").replace("\\", "/").lstrip("/")
    if clean_rel.startswith("workflows/"):
        clean_rel = clean_rel[len("workflows/"):]
    parts = [p for p in clean_rel.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        return False
    local_dir = Path(local_workflows_dir).resolve()
    local_file = (local_dir / Path(*parts)).resolve()
    try:
        local_file.relative_to(local_dir)
    except ValueError:
        return False
    if not local_file.is_file():
        return False

    userdata_key = quote(f"workflows/{'/'.join(parts)}", safe="")
    headers = _build_pod_headers(origin, token)
    owns_session = session is None
    if owns_session:
        session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20.0, connect=8.0))

    try:
        try:
            async with session.head(f"{origin}/api/userdata/{userdata_key}", headers=headers) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass

        payload = local_file.read_bytes()
        post_headers = {**headers, "Content-Type": "application/json"}
        async with session.post(
            f"{origin}/api/userdata/{userdata_key}?overwrite=false",
            headers=post_headers,
            data=payload,
        ) as resp:
            return resp.status in (200, 201, 409)
    except Exception:
        return False
    finally:
        if owns_session and session is not None and not session.closed:
            await session.close()
