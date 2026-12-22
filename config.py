"""Persistent configuration storage for ComfyUI-RunPod-Desktop.

Stores the RunPod API key and deployment settings exclusively on the local
Python backend (never in browser localStorage) so remote ComfyUI extensions
sharing the 127.0.0.1 origin cannot read the API secret.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

PLUGIN_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PLUGIN_DIR / "config.json"

DEFAULT_AGENT_LLM: dict[str, str] = {
    "provider": "codex",
    "model": "",
    "reasoning": "",
}
VALID_AGENT_PROVIDERS = ("comfy_cloud", "codex", "antigravity", "claude", "opencode", "local_openai")
VALID_AGENT_REASONING = ("", "none", "low", "medium", "high", "xhigh")

DEFAULT_CONFIG: dict[str, Any] = {
    "api_key": "",
    "custom_template_id": None,
    "active_pod": None,
    "last_active_pod_id": "",
    "pod_last_used_at": {},
    "mode": "deployer",
    "auto_download_outputs": True,
    "agent_llm": dict(DEFAULT_AGENT_LLM),
}


def sanitize_agent_llm(raw: Any) -> dict[str, str]:
    """Validate and normalize the selected desktop LLM provider, model & reasoning level."""
    cfg = dict(DEFAULT_AGENT_LLM)
    if not isinstance(raw, dict):
        return cfg
    provider = str(raw.get("provider") or "").strip().lower()
    if provider in VALID_AGENT_PROVIDERS:
        cfg["provider"] = provider
    model = raw.get("model")
    if isinstance(model, str):
        cfg["model"] = model.strip()[:120]
    reasoning = str(raw.get("reasoning") or "").strip().lower()
    if reasoning in VALID_AGENT_REASONING:
        cfg["reasoning"] = reasoning
    return cfg


def _sanitize_pod_last_used(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    cleaned: list[tuple[str, float]] = []
    for k, v in raw.items():
        if isinstance(k, str) and k.strip():
            try:
                ts = float(v)
            except (TypeError, ValueError):
                continue
            if ts > 0:
                cleaned.append((k.strip(), ts))
    cleaned.sort(key=lambda item: item[1], reverse=True)
    return dict(cleaned[:50])


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load configuration from disk, returning defaults if missing or invalid."""
    data = {
        "api_key": DEFAULT_CONFIG["api_key"],
        "custom_template_id": DEFAULT_CONFIG["custom_template_id"],
        "active_pod": DEFAULT_CONFIG["active_pod"],
        "last_active_pod_id": DEFAULT_CONFIG["last_active_pod_id"],
        "pod_last_used_at": {},
        "mode": DEFAULT_CONFIG["mode"],
        "auto_download_outputs": DEFAULT_CONFIG["auto_download_outputs"],
        "agent_llm": dict(DEFAULT_AGENT_LLM),
    }
    if not config_path.exists():
        return data
    try:
        raw = config_path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            if isinstance(parsed.get("api_key"), str):
                data["api_key"] = parsed["api_key"].strip()
            tpl = parsed.get("custom_template_id")
            if tpl is None or isinstance(tpl, str):
                data["custom_template_id"] = tpl.strip() if isinstance(tpl, str) and tpl.strip() else None
            pod = parsed.get("active_pod")
            if isinstance(pod, dict) and isinstance(pod.get("podId"), str):
                data["active_pod"] = pod
            last_pod = parsed.get("last_active_pod_id")
            if isinstance(last_pod, str):
                data["last_active_pod_id"] = last_pod.strip()
            data["pod_last_used_at"] = _sanitize_pod_last_used(parsed.get("pod_last_used_at"))
            mode = parsed.get("mode")
            if mode in ("deployer", "remote"):
                data["mode"] = mode
            if isinstance(parsed.get("auto_download_outputs"), bool):
                data["auto_download_outputs"] = parsed["auto_download_outputs"]
            if "agent_llm" in parsed:
                data["agent_llm"] = sanitize_agent_llm(parsed.get("agent_llm"))
    except (OSError, ValueError):
        pass
    return data


def save_config(updates: dict[str, Any], config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Atomically merge and persist configuration updates with restrictive permissions."""
    current = load_config(config_path)
    for key in (
        "api_key",
        "custom_template_id",
        "active_pod",
        "last_active_pod_id",
        "pod_last_used_at",
        "mode",
        "auto_download_outputs",
        "agent_llm",
    ):
        if key in updates:
            current[key] = updates[key]

    if not isinstance(current.get("last_active_pod_id"), str):
        current["last_active_pod_id"] = ""
    current["pod_last_used_at"] = _sanitize_pod_last_used(current.get("pod_last_used_at"))
    if current.get("mode") not in ("deployer", "remote"):
        current["mode"] = "deployer"
    current["agent_llm"] = sanitize_agent_llm(current.get("agent_llm"))

    config_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".config.",
        suffix=".tmp",
        dir=str(config_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(current, f, ensure_ascii=False, indent=2)
            f.write("\n")
        if os.name == "posix":
            os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, config_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return current


def get_api_key(config_path: Path = CONFIG_PATH) -> str:
    """Return the saved RunPod API key or empty string."""
    return str(load_config(config_path).get("api_key") or "").strip()


def set_api_key(api_key: str, config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Persist a trimmed RunPod API key."""
    return save_config({"api_key": api_key.strip()}, config_path=config_path)


def clear_api_key(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Remove the saved RunPod API key."""
    return save_config({"api_key": ""}, config_path=config_path)


def record_pod_activity(
    pod_id: str,
    timestamp: float | None = None,
    config_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    """Record the last active pod ID and timestamp, pruning stale entries beyond 50."""
    clean_id = (pod_id or "").strip()
    if not clean_id:
        return load_config(config_path)
    now = float(timestamp) if timestamp is not None else time.time()
    current = load_config(config_path)
    used_map = dict(current.get("pod_last_used_at") or {})
    used_map[clean_id] = now
    return save_config(
        {"last_active_pod_id": clean_id, "pod_last_used_at": used_map},
        config_path=config_path,
    )


def mask_api_key(api_key: str) -> str:
    """Return a UI-safe masked representation of the API key."""
    key = (api_key or "").strip()
    if not key:
        return ""
    if len(key) <= 10:
        return "*" * len(key)
    return f"{key[:6]}...{key[-4:]}"
