"""Zero-byte model stubs and isolated extra_model_paths.yaml management.

Registers <comfyui_root>/.rp_proxy_stubs/models in <comfyui_root>/extra_model_paths.yaml
under the isolated 'runpod_proxy_virtual' section so Comfy Desktop treats known
catalog/template models as already present without downloading gigabytes locally.
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import re
import sys
import tempfile
import threading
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


def _merge_catalog_entry(
    index: dict[str, dict[str, str]],
    name: str,
    directory: str,
    url: str,
    node: str = "",
    field: str = "",
) -> bool:
    """Merge a model entry into index without overwriting existing non-empty url/node/field."""
    prev = index.get(name)
    if prev is None:
        entry: dict[str, str] = {"directory": directory, "url": url}
        if node:
            entry["node"] = node
        if field:
            entry["field"] = field
        index[name] = entry
        return True
    changed = False
    new_entry = dict(prev)
    if directory and (not new_entry.get("directory") or (url and not new_entry.get("url"))):
        if new_entry.get("directory") != directory:
            new_entry["directory"] = directory
            changed = True
    if url and not new_entry.get("url"):
        new_entry["url"] = url
        changed = True
    if node and not new_entry.get("node"):
        new_entry["node"] = node
        changed = True
    if field and not new_entry.get("field"):
        new_entry["field"] = field
        changed = True
    if changed:
        index[name] = new_entry
    return changed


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
                    entry: dict[str, str] = {
                        "directory": str(meta.get("directory") or "checkpoints"),
                        "url": str(meta.get("url") or ""),
                    }
                    node = str(meta.get("node") or "").strip()
                    field = str(meta.get("field") or "").strip()
                    if node:
                        entry["node"] = node
                    if field:
                        entry["field"] = field
                    result[name] = entry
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
    r"\b(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:(['\"])([^'\"\n]+)\2|`([^`\n]+)`)"
)
_APP_CONST_OBJ_OPEN_RE = re.compile(
    r"\b(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\{"
)
_OBJ_PROP_STR_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:(['\"])([^'\"\n]+)\2|`([^`\n]+)`)"
)
_APP_CONST_REPO_RE = re.compile(
    r"\bconst\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(['\"])([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)\2"
)
_APP_FOLDER_RE = re.compile(r"\bfolder\s*:\s*(['\"])([^'\"]+)\1")
_APP_NODE_RE = re.compile(r"\bnode\s*:\s*(['\"])([A-Za-z0-9_]+)\1")
_APP_FIELD_RE = re.compile(r"\bfield\s*:\s*(['\"])([A-Za-z0-9_]+)\1")
_APP_NAME_RE = re.compile(r"\bname\s*:\s*(['\"])([^'\"]+)\1")
_APP_NAME_TEMPLATE_RE = re.compile(r"\bname\s*:\s*`([^`]+)`")
_APP_NAME_IDENT_RE = re.compile(r"\bname\s*:\s*([A-Za-z_][A-Za-z0-9_.]*)\b")
_APP_URL_TEMPLATE_RE = re.compile(r"\burl\s*:\s*`([^`]+)`")
_APP_URL_QUOTED_RE = re.compile(r"\burl\s*:\s*(['\"])([^'\"]+)\1")
_APP_URL_IDENT_RE = re.compile(r"\burl\s*:\s*([A-Za-z_][A-Za-z0-9_.]*)\b")
_APP_KINDS_ENTRY_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\[\s*(['\"])([^'\"]+)\2"
    r"(?:\s*,\s*(['\"])([^'\"]+)\4(?:\s*,\s*(['\"])([^'\"]+)\6)?)?"
)
_APP_FILE_OF_DEF_RE = re.compile(r"\bfunction\s+fileOf\s*\(")
_APP_FILE_OF_OPEN_RE = re.compile(r"\bfileOf\s*\(")
_APP_ARROW_FACTORY_RE = re.compile(
    r"\b(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\(([^)]*)\)\s*=>\s*\(\s*\{"
)
_APP_FUNC_FACTORY_RE = re.compile(
    r"\bfunction\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{"
)
_APP_RETURN_OBJ_RE = re.compile(r"\breturn\s*\{")
_APP_IDENT_DOTTED_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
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
    r"""(?:from\s+|import\s*\(\s*|src\s*=\s*)(['"])((?:\./|\.\./|/apps/)[^'"\s)]+?\.m?js(?:\?[^'"\s)]*)?)\1"""
)
_TEMPLATE_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_.]*)\}")
_MODEL_FILE_EXTS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".sft")
_APPS_SYNC_TTL_S = 2 * 3600
_APPS_SYNC_VERSION = "v4"
_SYNC_STATE_FILENAME = ".apps_catalog_sync.json"
_SKIPPED_IMPORT_PREFIXES = (
    "/apps/lib/",
    "/apps/ui/",
    "/apps/vendor/",
    "../lib/",
    "../ui/",
    "../vendor/",
)
_REFRESH_LOCK = threading.Lock()
_LAST_FORCE_REFRESH_TS = 0.0
_LAST_FAILED_FETCH_TS = 0.0
_FAILED_FETCH_COOLDOWN_S = 60.0
_FORCE_REFRESH_COOLDOWN_S = 120.0
_DEFAULT_FILE_OF_KINDS: dict[str, tuple[str, str, str]] = {
    "unet": ("diffusion_models", "UNETLoader", "unet_name"),
    "text": ("text_encoders", "CLIPLoader", "clip_name"),
    "ltxText": ("text_encoders", "LTXAVTextEncoderLoader", "text_encoder"),
    "vae": ("vae", "VAELoader", "vae_name"),
    "lora": ("loras", "LoraLoaderModelOnly", "lora_name"),
    "ckpt": ("checkpoints", "CheckpointLoaderSimple", "ckpt_name"),
    "upscaler": ("latent_upscale_models", "LatentUpscaleModelLoader", "model_name"),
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


def _extract_paren_args_from_open(text: str, open_paren_idx: int, max_scan: int = 1000) -> str:
    """Return contents inside balanced (...) respecting quotes, backticks, and escapes."""
    n = len(text)
    if open_paren_idx < 0 or open_paren_idx >= n or text[open_paren_idx] != "(":
        return ""
    depth = 0
    in_quote: Optional[str] = None
    escaped = False
    limit_right = min(n, open_paren_idx + max_scan)
    for i in range(open_paren_idx, limit_right):
        ch = text[i]
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_paren_idx + 1 : i]
    return ""


def _split_js_args(arg_str: str) -> list[str]:
    """Split JS argument list on top-level commas respecting quotes and nested delimiters."""
    args: list[str] = []
    buf: list[str] = []
    paren = 0
    brace = 0
    bracket = 0
    in_quote: Optional[str] = None
    escaped = False
    for ch in arg_str:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_quote is not None:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
            buf.append(ch)
        elif ch == "(":
            paren += 1
            buf.append(ch)
        elif ch == ")":
            paren = max(0, paren - 1)
            buf.append(ch)
        elif ch == "{":
            brace += 1
            buf.append(ch)
        elif ch == "}":
            brace = max(0, brace - 1)
            buf.append(ch)
        elif ch == "[":
            bracket += 1
            buf.append(ch)
        elif ch == "]":
            bracket = max(0, bracket - 1)
            buf.append(ch)
        elif ch == "," and paren == 0 and brace == 0 and bracket == 0:
            item = "".join(buf).strip()
            if item:
                args.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        args.append(tail)
    return args


def _expand_template_str(raw: str, consts: dict[str, str]) -> str:
    expanded = _TEMPLATE_VAR_RE.sub(
        lambda vm: consts.get(vm.group(1), vm.group(0)),
        raw.strip(),
    )
    return "" if "${" in expanded else expanded


def _resolve_js_expr(expr: str, consts: dict[str, str]) -> str:
    """Resolve a simple JS string literal, template literal, or identifier expression."""
    clean = (expr or "").strip()
    if not clean:
        return ""
    if len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in ("'", '"'):
        return clean[1:-1]
    if len(clean) >= 2 and clean[0] == "`" and clean[-1] == "`":
        return _expand_template_str(clean[1:-1], consts)
    if _APP_IDENT_DOTTED_RE.match(clean):
        return consts.get(clean, "")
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
    """Extract top-level string constants and shallow object string properties with template expansion."""
    consts: dict[str, str] = {}
    for m in _APP_CONST_STR_RE.finditer(source_text):
        consts[m.group(1)] = m.group(3) if m.group(3) is not None else (m.group(4) or "")
    for m_obj in _APP_CONST_OBJ_OPEN_RE.finditer(source_text):
        obj_name = m_obj.group(1)
        block = _extract_brace_block_from_open(source_text, m_obj.end() - 1)
        if not block:
            continue
        flat = _top_level_object_body(block)
        for m_prop in _OBJ_PROP_STR_RE.finditer(flat):
            val = m_prop.group(3) if m_prop.group(3) is not None else (m_prop.group(4) or "")
            consts[f"{obj_name}.{m_prop.group(1)}"] = val

    # Fixed-point expand chained template constants (e.g. HF -> TATAMI -> URL)
    for _ in range(4):
        updated = False
        for k, v in list(consts.items()):
            if "${" not in v:
                continue
            new_v = _TEMPLATE_VAR_RE.sub(
                lambda vm: consts.get(vm.group(1), vm.group(0)) if "${" not in consts.get(vm.group(1), "${") else vm.group(0),
                v,
            )
            if new_v != v:
                consts[k] = new_v
                updated = True
        if not updated:
            break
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


def _extract_model_fields_from_object(
    block: str,
    consts: dict[str, str],
) -> Optional[dict[str, str]]:
    """Extract {directory, name, url, node, field} from a JS object literal body."""
    m_folder = _APP_FOLDER_RE.search(block)
    if not m_folder:
        return None
    directory = m_folder.group(2).strip()

    filename = ""
    m_name_q = _APP_NAME_RE.search(block)
    m_name_t = _APP_NAME_TEMPLATE_RE.search(block)
    m_name_id = _APP_NAME_IDENT_RE.search(block)
    if m_name_q:
        filename = m_name_q.group(2).strip()
    elif m_name_t:
        filename = _expand_template_str(m_name_t.group(1), consts)
    elif m_name_id:
        filename = consts.get(m_name_id.group(1), "").strip()
    if not filename or "${" in filename:
        return None

    resolved_url = ""
    m_tmpl = _APP_URL_TEMPLATE_RE.search(block)
    m_quot = _APP_URL_QUOTED_RE.search(block)
    m_url_id = _APP_URL_IDENT_RE.search(block)
    if m_tmpl:
        resolved_url = _expand_template_str(m_tmpl.group(1), consts)
    elif m_quot:
        resolved_url = m_quot.group(2).strip()
    elif m_url_id:
        resolved_url = consts.get(m_url_id.group(1), "").strip()

    m_node = _APP_NODE_RE.search(block)
    m_field = _APP_FIELD_RE.search(block)
    return {
        "directory": directory,
        "name": filename,
        "url": resolved_url,
        "node": m_node.group(2).strip() if m_node else "",
        "field": m_field.group(2).strip() if m_field else "",
    }


def _parse_js_param_list(params_raw: str) -> list[tuple[str, str]]:
    """Parse JS function parameter list into [(name, default_expr), ...]."""
    out: list[tuple[str, str]] = []
    for item in _split_js_args(params_raw):
        if "=" in item:
            pname, default_expr = item.split("=", 1)
            clean_name = pname.strip()
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", clean_name):
                out.append((clean_name, default_expr.strip()))
        else:
            clean_name = item.strip()
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", clean_name):
                out.append((clean_name, ""))
    return out


def parse_app_page_model_specs(source_text: str) -> list[dict[str, str]]:
    """Extract {directory, name, url, node, field} model declarations from App HTML/JS sources."""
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

    kinds_map: dict[str, tuple[str, str, str]] = dict(_DEFAULT_FILE_OF_KINDS)
    m_kinds = re.search(r"\bKINDS\s*=\s*\{", source_text)
    if m_kinds:
        k_block = _extract_brace_block_from_open(source_text, m_kinds.end() - 1)
        for mk in _APP_KINDS_ENTRY_RE.finditer(k_block):
            k_name = mk.group(1)
            k_folder = (mk.group(3) or "").strip()
            k_node = (mk.group(5) or "").strip()
            k_field = (mk.group(7) or "").strip()
            if k_folder:
                prev_k = kinds_map.get(k_name, ("", "", ""))
                kinds_map[k_name] = (
                    k_folder,
                    k_node or prev_k[1],
                    k_field or prev_k[2],
                )

    found: dict[str, dict[str, str]] = {}

    def _record(
        directory: str,
        filename: str,
        resolved_url: str,
        node: str = "",
        field: str = "",
    ) -> None:
        if not directory or not filename:
            return
        if _sanitize_rel_path(directory) is None or _sanitize_rel_path(filename) is None:
            return
        if not filename.lower().endswith(_MODEL_FILE_EXTS):
            return
        _merge_catalog_entry(found, filename, directory, resolved_url, node=node, field=field)

    # Pass A: Direct { folder: '...', name: ..., url: ... } object literals
    for m_folder in _APP_FOLDER_RE.finditer(source_text):
        block = _extract_enclosing_object_block(source_text, m_folder.start())
        if not block:
            continue
        spec = _extract_model_fields_from_object(block, str_consts)
        if spec is not None:
            _record(spec["directory"], spec["name"], spec["url"], node=spec["node"], field=spec["field"])

    # Pass B: fileOf(...) calls (both 2-arg full URL and 3-arg (kind, repo, name, ...))
    file_of_def_spans = {m.start() for m in _APP_FILE_OF_DEF_RE.finditer(source_text)}
    for m_f in _APP_FILE_OF_OPEN_RE.finditer(source_text):
        if any(d <= m_f.start() <= d + 20 for d in file_of_def_spans):
            continue
        open_idx = m_f.end() - 1
        arg_str = _extract_paren_args_from_open(source_text, open_idx)
        if not arg_str:
            continue
        args = _split_js_args(arg_str)
        if len(args) < 2:
            continue
        kind = _resolve_js_expr(args[0], str_consts)
        kind_info = kinds_map.get(kind)
        if not kind_info:
            continue
        folder, node, field = kind_info
        arg1 = _resolve_js_expr(args[1], str_consts)
        if not arg1 or not arg1.startswith(("http://", "https://")):
            continue
        arg1_clean = arg1.split("?", 1)[0]
        if arg1_clean.lower().endswith(_MODEL_FILE_EXTS):
            filename = arg1_clean.rsplit("/", 1)[-1].strip()
            _record(folder, filename, arg1, node=node, field=field)
        elif len(args) >= 3:
            filename = _resolve_js_expr(args[2], str_consts).strip()
            if filename and filename.lower().endswith(_MODEL_FILE_EXTS):
                resolved_url = f"{arg1.rstrip('/')}/{folder}/{filename}"
                _record(folder, filename, resolved_url, node=node, field=field)

    # Pass C: Generic arrow & named function model factories returning { folder: ..., name: ... }
    factories: list[tuple[str, list[tuple[str, str]], str, int]] = []
    for m_arr in _APP_ARROW_FACTORY_RE.finditer(source_text):
        body = _extract_brace_block_from_open(source_text, m_arr.end() - 1)
        if body and _APP_FOLDER_RE.search(body) and (
            _APP_NAME_RE.search(body) or _APP_NAME_TEMPLATE_RE.search(body) or _APP_NAME_IDENT_RE.search(body)
        ):
            params = _parse_js_param_list(m_arr.group(2))
            if params:
                factories.append((m_arr.group(1), params, body, m_arr.start()))
    for m_fn in _APP_FUNC_FACTORY_RE.finditer(source_text):
        fn_body = _extract_brace_block_from_open(source_text, m_fn.end() - 1)
        if not fn_body:
            continue
        m_ret = _APP_RETURN_OBJ_RE.search(fn_body)
        if not m_ret:
            continue
        ret_body = _extract_brace_block_from_open(fn_body, m_ret.end() - 1)
        if ret_body and _APP_FOLDER_RE.search(ret_body) and (
            _APP_NAME_RE.search(ret_body) or _APP_NAME_TEMPLATE_RE.search(ret_body) or _APP_NAME_IDENT_RE.search(ret_body)
        ):
            params = _parse_js_param_list(m_fn.group(2))
            if params:
                factories.append((m_fn.group(1), params, ret_body, m_fn.start()))

    for fn_name, params, ret_body, def_pos in factories:
        call_re = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
        for m_call in call_re.finditer(source_text):
            if def_pos <= m_call.start() <= def_pos + len(fn_name) + 16:
                continue
            arg_str = _extract_paren_args_from_open(source_text, m_call.end() - 1)
            if not arg_str:
                continue
            args = _split_js_args(arg_str)
            local_consts = dict(str_consts)
            for idx, (pname, default_expr) in enumerate(params):
                raw_arg = args[idx] if idx < len(args) else default_expr
                if raw_arg:
                    resolved = _resolve_js_expr(raw_arg, str_consts)
                    if resolved:
                        local_consts[pname] = resolved
            spec = _extract_model_fields_from_object(ret_body, local_consts)
            if spec is not None:
                _record(spec["directory"], spec["name"], spec["url"], node=spec["node"], field=spec["field"])

    # Pass D: weights(repo, folder, filename)
    for m_w in _APP_WEIGHTS_CALL_RE.finditer(source_text):
        repo_lit, repo_var, folder, filename = m_w.group(2), m_w.group(3), m_w.group(5).strip(), m_w.group(7).strip()
        repo = repo_lit.strip() if repo_lit else repo_map.get(repo_var or "", "")
        if repo and "/" in repo:
            prefix = "split_files/" if repo in split_repos else ""
            url = f"https://huggingface.co/{repo}/resolve/main/{prefix}{folder}/{filename}"
        else:
            url = ""
        _record(folder, filename, url)

    # Pass E: lora(repo, filename)
    for m_l in _APP_LORA_CALL_RE.finditer(source_text):
        repo_lit, repo_var, filename = m_l.group(2), m_l.group(3), m_l.group(5).strip()
        repo = repo_lit.strip() if repo_lit else repo_map.get(repo_var or "", "")
        url = f"https://huggingface.co/{repo}/resolve/main/{filename}" if (repo and "/" in repo) else ""
        _record("loras", filename, url, node="LoraLoaderModelOnly", field="lora_name")

    # Pass F: animaModel(..., ckpt)
    anima_repo = repo_map.get("anima", "")
    for m_a in _APP_ANIMA_CALL_RE.finditer(source_text):
        ckpt = m_a.group(2).strip()
        if anima_repo:
            prefix = "split_files/" if anima_repo in split_repos else ""
            url = f"https://huggingface.co/{anima_repo}/resolve/main/{prefix}diffusion_models/{ckpt}"
        else:
            url = ""
        _record("diffusion_models", ckpt, url, node="UNETLoader", field="unet_name")

    return [
        {"name": name, **meta}
        for name, meta in sorted(found.items(), key=lambda item: item[0])
    ]


def parse_app_page_models(source_text: str) -> list[tuple[str, str, str]]:
    """Extract (directory, filename, resolved_url) model declarations from App HTML/JS sources."""
    return [
        (spec["directory"], spec["name"], spec["url"])
        for spec in parse_app_page_model_specs(source_text)
    ]


def _get_sync_state_path(stubs_root: Path) -> Path:
    return stubs_root / _SYNC_STATE_FILENAME


def _catalog_file_sig(support_dir: Optional[Path] = None) -> tuple[float, int]:
    desktop_dir = support_dir if support_dir is not None else get_comfy_desktop_support_dir()
    catalog_file = desktop_dir / "apps-catalog.json"
    try:
        st = catalog_file.stat()
        return (st.st_mtime, st.st_size)
    except OSError:
        return (0.0, 0)


def _read_sync_state(stubs_root: Path) -> dict[str, Any]:
    state_path = _get_sync_state_path(stubs_root)
    if state_path.is_file():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


def _write_sync_state(
    stubs_root: Path,
    *,
    catalog_mtime: float,
    catalog_size: int,
    app_count: int,
) -> None:
    stubs_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _APPS_SYNC_VERSION,
        "ts": time.time(),
        "catalog_mtime": catalog_mtime,
        "catalog_size": catalog_size,
        "app_count": app_count,
    }
    state_path = _get_sync_state_path(stubs_root)
    fd, tmp_name = tempfile.mkstemp(prefix=".apps_sync.", suffix=".tmp", dir=str(stubs_root))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp_name, state_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def needs_apps_catalog_refresh(
    stubs_root: Optional[Path] = None,
    support_dir: Optional[Path] = None,
) -> bool:
    """Return True if apps catalog stubs need syncing due to version, TTL, or apps-catalog.json change."""
    eff_stubs = Path(stubs_root) if stubs_root is not None else get_stubs_root()
    state = _read_sync_state(eff_stubs)
    if state.get("version") != _APPS_SYNC_VERSION:
        return True
    try:
        last_ts = float(state.get("ts") or 0.0)
    except (TypeError, ValueError):
        return True
    if (time.time() - last_ts) >= _APPS_SYNC_TTL_S:
        return True
    cur_mtime, cur_size = _catalog_file_sig(support_dir)
    if cur_size > 0:
        try:
            saved_mtime = float(state.get("catalog_mtime") or 0.0)
            saved_size = int(state.get("catalog_size") or 0)
        except (TypeError, ValueError):
            return True
        if cur_mtime != saved_mtime or cur_size != saved_size:
            return True
    return False


def _collect_app_pages(
    support_dir: Optional[Path],
    *,
    timeout_s: float = 6.0,
) -> tuple[list[str], str]:
    """Collect deduplicated desktop App page URLs from local apps-catalog.json and remote apps.json."""
    desktop_dir = support_dir if support_dir is not None else get_comfy_desktop_support_dir()
    catalog_file = desktop_dir / "apps-catalog.json"
    list_url = "https://comfy.org/apps/apps.json"
    origin = "https://comfy.org"
    pages: list[str] = []
    seen_pages: set[str] = set()

    def _add_catalog_obj(cat: Any) -> None:
        nonlocal list_url, origin
        if not isinstance(cat, dict):
            return
        raw_list_url = str(cat.get("listUrl") or "").strip()
        if raw_list_url.startswith(("http://", "https://")):
            list_url = raw_list_url
            parts = list_url.split("/", 3)
            if len(parts) >= 3:
                origin = f"{parts[0]}//{parts[2]}"
        for app_entry in cat.get("apps") or []:
            if not isinstance(app_entry, dict):
                continue
            page = str(app_entry.get("page") or "").strip()
            if not page:
                continue
            full_url = (
                page if page.startswith(("http://", "https://")) else urljoin(origin + "/", page.lstrip("/"))
            )
            if full_url not in seen_pages:
                seen_pages.add(full_url)
                pages.append(full_url)

    if catalog_file.is_file():
        try:
            _add_catalog_obj(json.loads(catalog_file.read_text(encoding="utf-8", errors="replace")))
        except (OSError, ValueError):
            pass

    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    try:
        req = urllib.request.Request(list_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) == 200:
                _add_catalog_obj(json.loads(resp.read().decode("utf-8", errors="replace")))
    except Exception:
        pass

    return pages, origin


def discover_model_specs_from_apps_catalog(
    support_dir: Optional[Path] = None,
    *,
    timeout_s: float = 6.0,
    max_workers: int = 8,
) -> list[dict[str, str]]:
    """Fetch desktop HTML and JS modules from local & remote Comfy Apps catalogs in parallel."""
    pages, _origin = _collect_app_pages(support_dir, timeout_s=timeout_s)
    if not pages:
        return []

    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    fetched_cache: dict[str, Optional[str]] = {}
    cache_lock = threading.Lock()

    def _fetch_text(target_url: str) -> Optional[str]:
        with cache_lock:
            if target_url in fetched_cache:
                return fetched_cache[target_url]
        result: Optional[str] = None
        try:
            req = urllib.request.Request(target_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if getattr(resp, "status", 200) == 200:
                    result = resp.read().decode("utf-8", errors="replace")
        except Exception:
            result = None
        with cache_lock:
            fetched_cache[target_url] = result
        return result

    def _crawl_app(page_url: str) -> list[dict[str, str]]:
        specs: list[dict[str, str]] = []
        queue: list[tuple[str, int]] = [(page_url, 0)]
        visited: set[str] = set()
        while queue and len(visited) < 40:
            cur_url, depth = queue.pop(0)
            if cur_url in visited:
                continue
            visited.add(cur_url)
            text = _fetch_text(cur_url)
            if not text:
                continue
            specs.extend(parse_app_page_model_specs(text))
            if depth < 3:
                for m_imp in _APP_REL_JS_IMPORT_RE.finditer(text):
                    rel_ref = m_imp.group(2)
                    if rel_ref.startswith(_SKIPPED_IMPORT_PREFIXES):
                        continue
                    child_url = urljoin(cur_url, rel_ref)
                    child_path = urlparse(child_url).path
                    if not child_path.startswith("/apps/"):
                        continue
                    if child_path.startswith(("/apps/lib/", "/apps/ui/", "/apps/vendor/")):
                        continue
                    if child_url not in visited:
                        queue.append((child_url, depth + 1))
        return specs

    merged: dict[str, dict[str, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for app_specs in pool.map(_crawl_app, pages):
            for spec in app_specs:
                _merge_catalog_entry(
                    merged,
                    spec["name"],
                    spec["directory"],
                    spec.get("url", ""),
                    node=spec.get("node", ""),
                    field=spec.get("field", ""),
                )

    return [{"name": name, **meta} for name, meta in sorted(merged.items(), key=lambda item: item[0])]


def discover_models_from_apps_catalog(
    support_dir: Optional[Path] = None,
    *,
    timeout_s: float = 6.0,
) -> list[tuple[str, str, str]]:
    """Fetch desktop HTML and JS modules listed in Comfy Apps catalogs to extract (dir, name, url) tuples."""
    return [
        (spec["directory"], spec["name"], spec.get("url", ""))
        for spec in discover_model_specs_from_apps_catalog(support_dir=support_dir, timeout_s=timeout_s)
    ]


def initialize_model_stubs(
    comfyui_root: Optional[Path] = None,
    support_dir: Optional[Path] = None,
    *,
    fetch_remote_apps: bool = True,
    force_remote_apps: bool = False,
) -> dict[str, Any]:
    """Initialize isolated extra_model_paths.yaml, catalog index, and 0-byte stubs."""
    global _LAST_FAILED_FETCH_TS
    root = resolve_comfyui_root(comfyui_root)
    stubs_root = get_stubs_root(root)
    index = load_catalog_index(stubs_root)

    for directory, name, url in discover_catalog_models_from_desktop_cache(support_dir=support_dir):
        _merge_catalog_entry(index, name, directory, url)

    should_fetch_apps = fetch_remote_apps and (
        force_remote_apps or needs_apps_catalog_refresh(stubs_root, support_dir=support_dir)
    )
    if should_fetch_apps:
        app_specs = discover_model_specs_from_apps_catalog(support_dir=support_dir)
        for spec in app_specs:
            _merge_catalog_entry(
                index,
                spec["name"],
                spec["directory"],
                spec.get("url", ""),
                node=spec.get("node", ""),
                field=spec.get("field", ""),
            )
        if app_specs:
            cur_mtime, cur_size = _catalog_file_sig(support_dir)
            pages, _ = _collect_app_pages(support_dir, timeout_s=3.0)
            _write_sync_state(
                stubs_root,
                catalog_mtime=cur_mtime,
                catalog_size=cur_size,
                app_count=len(pages),
            )
            _LAST_FAILED_FETCH_TS = 0.0
        else:
            _LAST_FAILED_FETCH_TS = time.time()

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


def refresh_model_stubs_if_needed(
    comfyui_root: Optional[Path] = None,
    support_dir: Optional[Path] = None,
    *,
    force: bool = False,
) -> bool:
    """Thread-safely refresh App model stubs when catalog changed, TTL expired, or force=True."""
    global _LAST_FORCE_REFRESH_TS
    root = resolve_comfyui_root(comfyui_root)
    stubs_root = get_stubs_root(root)
    now = time.time()

    if not force:
        if not needs_apps_catalog_refresh(stubs_root, support_dir=support_dir):
            return False
        if _LAST_FAILED_FETCH_TS > 0.0 and (now - _LAST_FAILED_FETCH_TS) < _FAILED_FETCH_COOLDOWN_S:
            return False
    else:
        if _LAST_FORCE_REFRESH_TS > 0.0 and (now - _LAST_FORCE_REFRESH_TS) < _FORCE_REFRESH_COOLDOWN_S:
            return False

    if not _REFRESH_LOCK.acquire(blocking=False):
        return False
    try:
        now = time.time()
        if not force and not needs_apps_catalog_refresh(stubs_root, support_dir=support_dir):
            return False
        if force:
            _LAST_FORCE_REFRESH_TS = now
        initialize_model_stubs(
            comfyui_root=root,
            support_dir=support_dir,
            fetch_remote_apps=True,
            force_remote_apps=force,
        )
        return True
    finally:
        _REFRESH_LOCK.release()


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
        node = str(m.get("node") or "").strip()
        field = str(m.get("field") or "").strip()
        if not name or _sanitize_rel_path(name) is None:
            continue
        pairs.append((directory, name))
        extra_dirs.append(directory)
        if _merge_catalog_entry(index, name, directory, url, node=node, field=field):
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
