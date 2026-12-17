"""Zero-byte model stubs and isolated extra_model_paths.yaml management.

Registers <comfyui_root>/.rp_proxy_stubs/models in <comfyui_root>/extra_model_paths.yaml
under the isolated 'runpod_proxy_virtual' section so Comfy Desktop treats known
catalog/template models as already present without downloading gigabytes locally.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import urljoin, urlparse

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - fallback only if PyYAML missing
    yaml = None  # type: ignore

STANDARD_MODEL_SUBDIRS: tuple[str, ...] = (
    "checkpoints",
    "diffusion_models",
    "unet",
    "vae",
    "loras",
    "clip",
    "text_encoders",
    "clip_vision",
    "controlnet",
    "upscale_models",
    "embeddings",
    "style_models",
    "audio_encoders",
    "model_patches",
    "latent_upscale_models",
    "background_removal",
    "photomaker",
    "ipadapter",
    "sams",
    "ultralytics",
)

SEMVER_RE = re.compile(r"^v?(\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?)$")
VERSION_ASSIGN_RE = re.compile(r'(?m)^(__version__\s*=\s*)(["\'])([^"\']*)(["\'])')


def resolve_comfyui_root(default: Optional[Path] = None) -> Path:
    """Resolve the active local ComfyUI root directory (<installPath>/ComfyUI)."""
    if default is not None:
        return Path(default).resolve()
    try:
        import folder_paths  # type: ignore

        base = getattr(folder_paths, "base_path", None)
        if isinstance(base, str) and base.strip():
            return Path(base).resolve()
    except Exception:
        pass
    # Fallback assuming <installPath>/ComfyUI/custom_nodes/ComfyUI-RunPod-Desktop/
    return Path(__file__).resolve().parents[2]


def get_stubs_root(comfyui_root: Optional[Path] = None) -> Path:
    """Return <comfyui_root>/.rp_proxy_stubs/models."""
    root = resolve_comfyui_root(comfyui_root)
    return root / ".rp_proxy_stubs" / "models"


def get_catalog_index_path(stubs_root: Path) -> Path:
    """Return <stubs_root>/catalog_index.json."""
    return stubs_root / "catalog_index.json"


def get_comfy_desktop_support_dir() -> Path:
    """Return the platform-specific Comfy Desktop Electron userData directory."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Comfy Desktop"
    if sys.platform.startswith("win"):
        appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(appdata) / "Comfy Desktop"
    xdg_config = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(xdg_config) / "Comfy Desktop"


def _sanitize_rel_path(raw: str) -> Optional[Path]:
    cleaned = str(raw or "").replace("\\", "/").strip()
    if not cleaned or cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
        return None
    parts = [p for p in cleaned.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        return None
    return Path(*parts)


def ensure_extra_model_paths_yaml(
    comfyui_root: Path,
    stubs_root: Path,
    extra_dirs: Iterable[str] = (),
) -> Path:
    """Idempotently register 'runpod_proxy_virtual' in <comfyui_root>/extra_model_paths.yaml."""
    comfyui_root = Path(comfyui_root).resolve()
    stubs_root = Path(stubs_root).resolve()
    stubs_root.mkdir(parents=True, exist_ok=True)
    yaml_path = comfyui_root / "extra_model_paths.yaml"

    dirs: list[str] = list(STANDARD_MODEL_SUBDIRS)
    seen_dirs = set(dirs)
    for d in extra_dirs:
        rel = _sanitize_rel_path(d)
        if rel is not None:
            d_str = rel.as_posix()
            if d_str not in seen_dirs:
                seen_dirs.add(d_str)
                dirs.append(d_str)

    section: dict[str, Any] = {"base_path": str(stubs_root)}
    for d_str in dirs:
        section[d_str] = f"{d_str}/"

    existing: dict[str, Any] = {}
    if yaml_path.is_file():
        raw_text = yaml_path.read_text(encoding="utf-8", errors="replace")
        if yaml is not None and raw_text.strip():
            try:
                loaded = yaml.safe_load(raw_text)
                if isinstance(loaded, dict):
                    existing = dict(loaded)
            except Exception:
                existing = {}

    if existing.get("runpod_proxy_virtual") == section and yaml_path.is_file():
        return yaml_path

    existing["runpod_proxy_virtual"] = section

    if yaml is not None:
        rendered = yaml.safe_dump(existing, sort_keys=False, allow_unicode=True)
    else:  # pragma: no cover
        lines = ["runpod_proxy_virtual:", f"  base_path: {json.dumps(str(stubs_root))}"]
        for d_str in dirs:
            lines.append(f"  {d_str}: {d_str}/")
        rendered = "\n".join(lines) + "\n"

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".extra_model_paths.", suffix=".tmp", dir=str(yaml_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        os.replace(tmp_name, yaml_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return yaml_path


def ensure_stub_files(
    stubs_root: Path,
    models: Iterable[tuple[str, str]],
) -> int:
    """Create 0-byte stub files for (directory, filename) pairs under stubs_root."""
    stubs_root = Path(stubs_root).resolve()
    stubs_root.mkdir(parents=True, exist_ok=True)
    created = 0
    for directory, filename in models:
        raw_dir = str(directory or "").strip()
        if not raw_dir:
            rel_dir = Path("checkpoints")
        else:
            parsed_dir = _sanitize_rel_path(raw_dir)
            if parsed_dir is None:
                continue
            rel_dir = parsed_dir
        rel_file = _sanitize_rel_path(filename)
        if rel_file is None:
            continue
        target = (stubs_root / rel_dir / rel_file).resolve()
        try:
            target.relative_to(stubs_root)
        except ValueError:
            continue
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(exist_ok=True)
        created += 1
    return created


def _extract_models_from_workflow_obj(
    obj: Any,
    out: dict[str, dict[str, str]],
) -> None:
    """Collect model entries ({directory, filename, url}) from ComfyUI workflow JSON structures."""
    if not isinstance(obj, dict):
        return

    top_models = obj.get("models")
    if isinstance(top_models, list):
        for m in top_models:
            if not isinstance(m, dict):
                continue
            name = str(m.get("name") or m.get("filename") or "").strip()
            directory = str(m.get("directory") or m.get("folder") or "checkpoints").strip() or "checkpoints"
            url = str(m.get("url") or "").strip()
            if name and _sanitize_rel_path(name) is not None:
                prev = out.get(name)
                if prev is None or (url and not prev.get("url")):
                    out[name] = {"directory": directory, "url": url}

    nodes = obj.get("nodes")
    if isinstance(nodes, list):
        for node in nodes:
            if not isinstance(node, dict):
                continue
            props = node.get("properties")
            if not isinstance(props, dict):
                continue
            mods = props.get("models")
            if not isinstance(mods, list):
                continue
            for m in mods:
                if not isinstance(m, dict):
                    continue
                name = str(m.get("name") or m.get("filename") or "").strip()
                directory = str(m.get("directory") or m.get("folder") or "checkpoints").strip() or "checkpoints"
                url = str(m.get("url") or "").strip()
                if name and _sanitize_rel_path(name) is not None:
                    prev = out.get(name)
                    if prev is None or (url and not prev.get("url")):
                        out[name] = {"directory": directory, "url": url}


def load_catalog_index(stubs_root: Path) -> dict[str, dict[str, str]]:
    """Load persisted catalog model index from <stubs_root>/catalog_index.json."""
    index_path = get_catalog_index_path(stubs_root)
    if not index_path.is_file():
        return {}
    try:
        parsed = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            result: dict[str, dict[str, str]] = {}
            for name, meta in parsed.items():
                if isinstance(name, str) and isinstance(meta, dict) and name.strip():
                    result[name] = {
                        "directory": str(meta.get("directory") or "checkpoints"),
                        "url": str(meta.get("url") or ""),
                    }
            return result
    except (OSError, ValueError):
        pass
    return {}


def save_catalog_index(stubs_root: Path, index: dict[str, dict[str, str]]) -> Path:
    """Atomically save the catalog model index to disk."""
    stubs_root = Path(stubs_root).resolve()
    stubs_root.mkdir(parents=True, exist_ok=True)
    index_path = get_catalog_index_path(stubs_root)
    fd, tmp_name = tempfile.mkstemp(prefix=".catalog_index.", suffix=".tmp", dir=str(stubs_root))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(index, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_name, index_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return index_path


def discover_catalog_models_from_desktop_cache(
    support_dir: Optional[Path] = None,
    *,
    include_package_templates: bool = True,
) -> list[tuple[str, str, str]]:
    """Discover (directory, filename, url) model tuples from Comfy Desktop cache and templates."""
    found: dict[str, dict[str, str]] = {}
    desktop_dir = support_dir if support_dir is not None else get_comfy_desktop_support_dir()

    fetch_cache = desktop_dir / "fetch-cache.json"
    if fetch_cache.is_file():
        try:
            raw = json.loads(fetch_cache.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw, dict):
                for entry in raw.values():
                    data = entry.get("data") if isinstance(entry, dict) else entry
                    _extract_models_from_workflow_obj(data, found)
        except (OSError, ValueError):
            pass

    if include_package_templates:
        try:
            spec = importlib.util.find_spec("comfyui_workflow_templates")
            if spec and spec.submodule_search_locations:
                for loc in spec.submodule_search_locations:
                    pkg_root = Path(loc)
                    for json_file in pkg_root.rglob("*.json"):
                        if json_file.stat().st_size > 2 * 1024 * 1024:
                            continue
                        try:
                            parsed = json.loads(json_file.read_text(encoding="utf-8", errors="replace"))
                            _extract_models_from_workflow_obj(parsed, found)
                        except (OSError, ValueError):
                            continue
        except Exception:
            pass

    return [(meta["directory"], name, meta["url"]) for name, meta in sorted(found.items())]


_APP_CONST_STR_RE = re.compile(
    r"\b(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(['\"])([^'\"\n]+)\2"
)
_APP_CONST_OBJ_OPEN_RE = re.compile(
    r"\b(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\{"
)
_OBJ_PROP_STR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(['\"])([^'\"\n]+)\2")
_APP_CONST_REPO_RE = re.compile(
    r"\bconst\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(['\"])([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)\2"
)
_APP_FOLDER_RE = re.compile(r"\bfolder\s*:\s*(['\"])([^'\"]+)\1")
_APP_NAME_RE = re.compile(r"\bname\s*:\s*(['\"])([^'\"]+)\1")
_APP_NAME_IDENT_RE = re.compile(r"\bname\s*:\s*([A-Za-z_][A-Za-z0-9_.]*)\b")
_APP_URL_TEMPLATE_RE = re.compile(r"\burl\s*:\s*`([^`]+)`")
_APP_URL_QUOTED_RE = re.compile(r"\burl\s*:\s*(['\"])([^'\"]+)\1")
_APP_URL_IDENT_RE = re.compile(r"\burl\s*:\s*([A-Za-z_][A-Za-z0-9_.]*)\b")
_APP_KINDS_ENTRY_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\[\s*(['\"])([^'\"]+)\2")
_APP_FILE_OF_CALL_RE = re.compile(
    r"\bfileOf\s*\(\s*(['\"])([A-Za-z_][A-Za-z0-9_]*)\1\s*,\s*(?:`([^`]+)`|(['\"])([^'\"]+)\4)",
    re.S,
)
_APP_WEIGHTS_CALL_RE = re.compile(
    r"\bweights\s*\(\s*(?:(['\"])([^'\"]+)\1|([A-Za-z_][A-Za-z0-9_]*))\s*,\s*(['\"])([^'\"]+)\4\s*,\s*(['\"])([^'\"]+)\6\s*\)"
)
_APP_LORA_CALL_RE = re.compile(
    r"\blora\s*\(\s*(?:(['\"])([^'\"]+)\1|([A-Za-z_][A-Za-z0-9_]*))\s*,\s*(['\"])([^'\"]+)\4\s*\)"
)
_APP_ANIMA_CALL_RE = re.compile(
    r"\banimaModel\s*\([^)]*?(['\"])([^'\"]+\.(?:safetensors|ckpt|pt|pth|bin|gguf|onnx|sft))\1"
)
_APP_SPLIT_LINE_RE = re.compile(r"[^\n]*split_files/[^\n]*")
_APP_REL_JS_IMPORT_RE = re.compile(
    r"""(?:from\s+|import\s*\(\s*|src\s*=\s*)(['"])((?:\./|/apps/)[^'"\s)]+?\.m?js(?:\?[^'"\s)]*)?)\1"""
)
_TEMPLATE_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_.]*)\}")
_MODEL_FILE_EXTS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".sft")
_APPS_SYNC_TTL_S = 12 * 3600
_APPS_SYNC_VERSION = "v3"
_DEFAULT_FILE_OF_KINDS: dict[str, str] = {
    "unet": "diffusion_models",
    "text": "text_encoders",
    "ltxText": "text_encoders",
    "vae": "vae",
    "lora": "loras",
    "ckpt": "checkpoints",
    "upscaler": "latent_upscale_models",
}


def _extract_brace_block_from_open(text: str, open_brace_idx: int, max_scan: int = 4000) -> str:
    """Return contents inside balanced {...} starting at open_brace_idx."""
    n = len(text)
    if open_brace_idx < 0 or open_brace_idx >= n or text[open_brace_idx] != "{":
        return ""
    depth = 0
    limit_right = min(n, open_brace_idx + max_scan)
    for i in range(open_brace_idx, limit_right):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i]
    return ""


def _top_level_object_body(block: str) -> str:
    """Replace nested {...} inside an object literal with spaces so only depth-1 props remain."""
    out: list[str] = []
    depth = 0
    for ch in block:
        if ch == "{":
            depth += 1
            out.append(" ")
        elif ch == "}":
            if depth > 0:
                depth -= 1
            out.append(" ")
        elif depth == 0:
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def _extract_js_string_consts(source_text: str) -> dict[str, str]:
    """Extract top-level string constants and shallow object string properties from JS source."""
    consts: dict[str, str] = {}
    for m in _APP_CONST_STR_RE.finditer(source_text):
        consts[m.group(1)] = m.group(3)
    for m_obj in _APP_CONST_OBJ_OPEN_RE.finditer(source_text):
        obj_name = m_obj.group(1)
        block = _extract_brace_block_from_open(source_text, m_obj.end() - 1)
        if not block:
            continue
        flat = _top_level_object_body(block)
        for m_prop in _OBJ_PROP_STR_RE.finditer(flat):
            consts[f"{obj_name}.{m_prop.group(1)}"] = m_prop.group(3)
    return consts


def _extract_enclosing_object_block(text: str, pos: int, max_scan: int = 1200) -> str:
    """Return the innermost balanced {...} object block enclosing character index pos."""
    n = len(text)
    depth = 0
    start = -1
    limit_left = max(0, pos - max_scan)
    for i in range(pos - 1, limit_left - 1, -1):
        ch = text[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                start = i
                break
            depth -= 1
    if start == -1:
        return ""
    depth = 0
    limit_right = min(n, pos + max_scan)
    for i in range(start, limit_right):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i]
    return ""


def parse_app_page_models(source_text: str) -> list[tuple[str, str, str]]:
    """Extract (directory, filename, resolved_url) model declarations from App HTML/JS sources."""
    if not isinstance(source_text, str) or not source_text:
        return []

    str_consts = _extract_js_string_consts(source_text)

    repo_map: dict[str, str] = {}
    for m in _APP_CONST_REPO_RE.finditer(source_text):
        repo_map[m.group(1)] = m.group(3)

    split_repos: set[str] = set()
    for split_line_m in _APP_SPLIT_LINE_RE.finditer(source_text):
        line = split_line_m.group(0)
        for var_name, repo_val in repo_map.items():
            if re.search(rf"\b{re.escape(var_name)}\b", line) or repo_val in line:
                split_repos.add(repo_val)

    kinds_map: dict[str, str] = dict(_DEFAULT_FILE_OF_KINDS)
    m_kinds = re.search(r"\bKINDS\s*=\s*\{", source_text)
    if m_kinds:
        k_block = _extract_brace_block_from_open(source_text, m_kinds.end() - 1)
        for mk in _APP_KINDS_ENTRY_RE.finditer(k_block):
            kinds_map[mk.group(1)] = mk.group(3).strip()

    found: dict[str, tuple[str, str, str]] = {}

    def _record(directory: str, filename: str, resolved_url: str) -> None:
        if not directory or not filename:
            return
        if _sanitize_rel_path(directory) is None or _sanitize_rel_path(filename) is None:
            return
        if not filename.lower().endswith(_MODEL_FILE_EXTS):
            return
        prev = found.get(filename)
        if prev is None or (resolved_url and not prev[2]):
            found[filename] = (directory, filename, resolved_url)

    def _resolve_template(raw_url: str) -> str:
        expanded = _TEMPLATE_VAR_RE.sub(
            lambda vm: str_consts.get(vm.group(1), vm.group(0)),
            raw_url.strip(),
        )
        return "" if "${" in expanded else expanded

    for m_folder in _APP_FOLDER_RE.finditer(source_text):
        block = _extract_enclosing_object_block(source_text, m_folder.start())
        if not block:
            continue
        directory = m_folder.group(2).strip()

        filename = ""
        m_name = _APP_NAME_RE.search(block)
        if m_name:
            filename = m_name.group(2).strip()
        else:
            m_name_id = _APP_NAME_IDENT_RE.search(block)
            if m_name_id:
                filename = str_consts.get(m_name_id.group(1), "").strip()
        if not filename:
            continue

        resolved_url = ""
        m_tmpl = _APP_URL_TEMPLATE_RE.search(block)
        m_quot = _APP_URL_QUOTED_RE.search(block)
        if m_tmpl:
            resolved_url = _resolve_template(m_tmpl.group(1))
        elif m_quot:
            resolved_url = m_quot.group(2).strip()
        else:
            m_url_id = _APP_URL_IDENT_RE.search(block)
            if m_url_id:
                resolved_url = str_consts.get(m_url_id.group(1), "").strip()

        _record(directory, filename, resolved_url)

    for m_f in _APP_FILE_OF_CALL_RE.finditer(source_text):
        kind = m_f.group(2).strip()
        raw_url = m_f.group(3) if m_f.group(3) is not None else (m_f.group(5) or "")
        resolved_url = _resolve_template(raw_url)
        if not resolved_url or not resolved_url.startswith(("http://", "https://")):
            continue
        folder = kinds_map.get(kind, "")
        filename = resolved_url.split("?", 1)[0].rsplit("/", 1)[-1].strip()
        if folder and filename:
            _record(folder, filename, resolved_url)

    for m_w in _APP_WEIGHTS_CALL_RE.finditer(source_text):
        repo_lit, repo_var, folder, filename = m_w.group(2), m_w.group(3), m_w.group(5).strip(), m_w.group(7).strip()
        repo = repo_lit.strip() if repo_lit else repo_map.get(repo_var or "", "")
        if repo and "/" in repo:
            prefix = "split_files/" if repo in split_repos else ""
            url = f"https://huggingface.co/{repo}/resolve/main/{prefix}{folder}/{filename}"
        else:
            url = ""
        _record(folder, filename, url)

    for m_l in _APP_LORA_CALL_RE.finditer(source_text):
        repo_lit, repo_var, filename = m_l.group(2), m_l.group(3), m_l.group(5).strip()
        repo = repo_lit.strip() if repo_lit else repo_map.get(repo_var or "", "")
        url = f"https://huggingface.co/{repo}/resolve/main/{filename}" if (repo and "/" in repo) else ""
        _record("loras", filename, url)

    anima_repo = repo_map.get("anima", "")
    for m_a in _APP_ANIMA_CALL_RE.finditer(source_text):
        ckpt = m_a.group(2).strip()
        if anima_repo:
            prefix = "split_files/" if anima_repo in split_repos else ""
            url = f"https://huggingface.co/{anima_repo}/resolve/main/{prefix}diffusion_models/{ckpt}"
        else:
            url = ""
        _record("diffusion_models", ckpt, url)

    return sorted(found.values(), key=lambda item: item[1])


def discover_models_from_apps_catalog(
    support_dir: Optional[Path] = None,
    *,
    timeout_s: float = 6.0,
) -> list[tuple[str, str, str]]:
    """Fetch desktop HTML and sibling JS modules listed in apps-catalog.json to extract models."""
    desktop_dir = support_dir if support_dir is not None else get_comfy_desktop_support_dir()
    catalog_file = desktop_dir / "apps-catalog.json"
    if not catalog_file.is_file():
        return []
    try:
        catalog = json.loads(catalog_file.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return []
    if not isinstance(catalog, dict):
        return []

    list_url = str(catalog.get("listUrl") or "https://comfy.org/apps/apps.json").strip()
    origin = "https://comfy.org"
    if list_url.startswith(("http://", "https://")):
        parts = list_url.split("/", 3)
        if len(parts) >= 3:
            origin = f"{parts[0]}//{parts[2]}"

    pages: list[str] = []
    seen_pages: set[str] = set()
    for app_entry in catalog.get("apps") or []:
        if not isinstance(app_entry, dict):
            continue
        page = str(app_entry.get("page") or "").strip()
        if not page:
            continue
        full_url = page if page.startswith(("http://", "https://")) else urljoin(origin + "/", page.lstrip("/"))
        if full_url not in seen_pages:
            seen_pages.add(full_url)
            pages.append(full_url)

    merged: dict[str, tuple[str, str, str]] = {}
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

    def _fetch_text(target_url: str) -> Optional[str]:
        try:
            req = urllib.request.Request(target_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if getattr(resp, "status", 200) != 200:
                    return None
                return resp.read().decode("utf-8", errors="replace")
        except Exception:
            return None

    for page_url in pages:
        page_path = urlparse(page_url).path
        app_dir_path = (page_path.rsplit("/", 1)[0] + "/") if "/" in page_path else "/apps/"
        queue: list[tuple[str, int]] = [(page_url, 0)]
        visited: set[str] = set()
        while queue and len(visited) < 25:
            cur_url, depth = queue.pop(0)
            if cur_url in visited:
                continue
            visited.add(cur_url)
            text = _fetch_text(cur_url)
            if not text:
                continue
            for directory, filename, model_url in parse_app_page_models(text):
                prev = merged.get(filename)
                if prev is None or (model_url and not prev[2]):
                    merged[filename] = (directory, filename, model_url)
            if depth < 2:
                for m_imp in _APP_REL_JS_IMPORT_RE.finditer(text):
                    rel_ref = m_imp.group(2)
                    if rel_ref.startswith("/apps/lib/") or rel_ref.startswith("/apps/ui/"):
                        continue
                    if not (rel_ref.startswith("./") or rel_ref.startswith(app_dir_path)):
                        continue
                    child_url = urljoin(cur_url, rel_ref)
                    if child_url not in visited:
                        queue.append((child_url, depth + 1))

    return sorted(merged.values(), key=lambda item: item[1])


def initialize_model_stubs(
    comfyui_root: Optional[Path] = None,
    support_dir: Optional[Path] = None,
    *,
    fetch_remote_apps: bool = True,
) -> dict[str, Any]:
    """Initialize isolated extra_model_paths.yaml, catalog index, and 0-byte stubs."""
    root = resolve_comfyui_root(comfyui_root)
    stubs_root = get_stubs_root(root)
    index = load_catalog_index(stubs_root)

    discovered = discover_catalog_models_from_desktop_cache(support_dir=support_dir)

    sync_marker = stubs_root / ".apps_catalog_sync_ts"
    should_fetch_apps = fetch_remote_apps
    if should_fetch_apps and sync_marker.is_file():
        try:
            marker_raw = sync_marker.read_text(encoding="utf-8").strip()
            if ":" in marker_raw:
                ver_tag, ts_str = marker_raw.split(":", 1)
                if ver_tag == _APPS_SYNC_VERSION and (time.time() - float(ts_str)) < _APPS_SYNC_TTL_S:
                    should_fetch_apps = False
        except (OSError, ValueError):
            pass

    if should_fetch_apps:
        app_models = discover_models_from_apps_catalog(support_dir=support_dir)
        discovered.extend(app_models)
        if app_models:
            try:
                stubs_root.mkdir(parents=True, exist_ok=True)
                sync_marker.write_text(f"{_APPS_SYNC_VERSION}:{time.time()}", encoding="utf-8")
            except OSError:
                pass

    for directory, name, url in discovered:
        prev = index.get(name)
        if prev is None or (url and not prev.get("url")):
            index[name] = {"directory": directory, "url": url}

    extra_dirs = [meta["directory"] for meta in index.values() if meta.get("directory")]
    yaml_path = ensure_extra_model_paths_yaml(root, stubs_root, extra_dirs=extra_dirs)
    created = ensure_stub_files(
        stubs_root,
        [(meta["directory"], name) for name, meta in index.items()],
    )
    save_catalog_index(stubs_root, index)
    return {
        "yamlPath": str(yaml_path),
        "stubsRoot": str(stubs_root),
        "indexedCount": len(index),
        "createdStubs": created,
    }


def register_dynamic_models(
    models: Iterable[dict[str, Any]],
    comfyui_root: Optional[Path] = None,
) -> int:
    """Persist newly seen template/workflow models into catalog_index.json and create 0-byte stubs."""
    root = resolve_comfyui_root(comfyui_root)
    stubs_root = get_stubs_root(root)
    index = load_catalog_index(stubs_root)
    pairs: list[tuple[str, str]] = []
    extra_dirs: list[str] = []
    index_changed = False

    for m in models:
        if not isinstance(m, dict):
            continue
        name = str(m.get("name") or m.get("filename") or "").strip()
        directory = str(m.get("directory") or m.get("folder") or "checkpoints").strip() or "checkpoints"
        url = str(m.get("url") or "").strip()
        if not name or _sanitize_rel_path(name) is None:
            continue
        pairs.append((directory, name))
        extra_dirs.append(directory)
        prev = index.get(name)
        if prev is None or (url and not prev.get("url")):
            index[name] = {"directory": directory, "url": url}
            index_changed = True

    if pairs:
        ensure_extra_model_paths_yaml(root, stubs_root, extra_dirs=extra_dirs)
        created = ensure_stub_files(stubs_root, pairs)
    else:
        created = 0
    if index_changed:
        save_catalog_index(stubs_root, index)
    return created


def sync_comfyui_version(comfyui_root: Path, pod_version: str) -> bool:
    """Update <comfyui_root>/comfyui_version.py __version__ when pod reports a valid semver."""
    clean = str(pod_version or "").strip()
    m = SEMVER_RE.match(clean)
    if not m:
        return False
    normalized = m.group(1)
    ver_file = Path(comfyui_root).resolve() / "comfyui_version.py"
    if not ver_file.is_file():
        return False
    try:
        text = ver_file.read_text(encoding="utf-8")
    except OSError:
        return False

    cur = VERSION_ASSIGN_RE.search(text)
    if cur is None:
        return False
    if cur.group(3).lstrip("v") == normalized:
        return False

    updated = VERSION_ASSIGN_RE.sub(lambda match: f"{match.group(1)}{match.group(2)}{normalized}{match.group(4)}", text, count=1)
    fd, tmp_name = tempfile.mkstemp(prefix=".comfyui_version.", suffix=".tmp", dir=str(ver_file.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(updated)
        os.replace(tmp_name, ver_file)
        return True
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        return False
