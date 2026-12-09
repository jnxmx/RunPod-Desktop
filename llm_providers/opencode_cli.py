"""OpenCode (`opencode`) CLI backend."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from .anthropic_sse import (
    AnthropicStreamEmitter,
    build_clean_subprocess_env,
    build_cli_prompt,
    parse_cli_tool_calls,
    stage_turn_images,
)


def resolve_opencode_bin() -> Optional[str]:
    found = shutil.which("opencode")
    if found:
        return found
    candidate = Path.home() / ".opencode" / "bin" / "opencode"
    if candidate.is_file():
        return str(candidate)
    return None


def list_opencode_models(opencode_bin: Optional[str] = None) -> list[dict[str, str]]:
    exe = opencode_bin or resolve_opencode_bin()
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "models"],
            capture_output=True,
            text=True,
            timeout=10,
            env=build_clean_subprocess_env(),
        )
        if proc.returncode == 0 and proc.stdout:
            models: list[dict[str, str]] = []
            for line in proc.stdout.splitlines():
                mid = line.strip()
                if not mid or mid.startswith("#") or " " in mid:
                    continue
                models.append({"id": mid, "label": mid})
            return models
    except Exception:
        pass
    return []


def probe_opencode_readiness() -> dict[str, Any]:
    exe = resolve_opencode_bin()
    models = list_opencode_models(exe) if exe else []
    return {
        "id": "opencode",
        "label": "OpenCode",
        "ready": exe is not None and bool(models),
        "reason": "Ready (opencode)" if (exe and models) else ("`opencode` CLI not found" if not exe else "No models configured"),
        "models": models,
    }


def _apply_reasoning_variant(model_id: str, reasoning: str, available_ids: list[str]) -> str:
    if not reasoning or not model_id:
        return model_id
    base = model_id
    for suffix in ("-low", "-medium", "-high", "-xhigh"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    candidate = f"{base}-{reasoning}"
    return candidate if candidate in available_ids else model_id


async def stream_opencode_turn(
    body: dict[str, Any],
    *,
    model: str,
    reasoning: str = "",
) -> AsyncIterator[str]:
    exe = resolve_opencode_bin()
    if not exe:
        raise RuntimeError("`opencode` CLI not found.")
    models = list_opencode_models(exe)
    avail_ids = [m["id"] for m in models]
    selected_model = _apply_reasoning_variant(
        model or (models[0]["id"] if models else ""),
        reasoning,
        avail_ids,
    )
    if not selected_model:
        raise RuntimeError("No OpenCode model selected or available.")

    emitter = AnthropicStreamEmitter(model=selected_model)
    for ev in emitter.start_message():
        yield ev

    with tempfile.TemporaryDirectory(prefix="rp-opencode-") as tmp:
        tmp_dir = Path(tmp)
        staged = stage_turn_images(body, tmp_dir)
        prompt = build_cli_prompt(
            body,
            staged_images=staged,
            can_read_staged_files=True,
            max_chars=120_000,
        )
        args = [
            exe,
            "run",
            "--format",
            "json",
            "--archived",
            "-m",
            selected_model,
        ]
        for img_path in staged.values():
            args.extend(["-f", str(img_path)])
        args.append(prompt)

        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(tmp_dir),
            env=build_clean_subprocess_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        text_parts: list[str] = []
        assert proc.stdout is not None
        try:
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    text_parts.append(line)
                    continue
                etype = ev.get("type")
                if etype == "text":
                    part = ev.get("part")
                    if isinstance(part, dict) and part.get("text"):
                        text_parts.append(str(part["text"]))
                    elif isinstance(ev.get("text"), str):
                        text_parts.append(ev["text"])
                elif etype == "error":
                    err_obj = ev.get("error") or {}
                    raise RuntimeError(str(err_obj.get("message") or err_obj or "OpenCode error"))
            stderr_bytes = await proc.stderr.read() if proc.stderr else b""
            await proc.wait()
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise

    full_text = "".join(text_parts).strip()
    if proc.returncode != 0 and not full_text:
        err_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"opencode exited with {proc.returncode}: {err_text[:300]}")

    for block in parse_cli_tool_calls(full_text):
        if block["type"] == "tool_use":
            for ev in emitter.emit_tool_use_complete(block["name"], block["input"], tool_id=block["id"]):
                yield ev
        else:
            for ev in emitter.emit_text_delta(block["text"]):
                yield ev

    for ev in emitter.finish():
        yield ev
