#!/usr/bin/env python3
"""Standalone stdio-to-HTTP JSON-RPC bridge for external MCP clients (zero external deps)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any, Optional


def _error_payload(req_id: Any, code: int, message: str) -> str:
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        },
        separators=(",", ":"),
    )


def forward_jsonrpc_line(
    raw_line: str,
    endpoint_url: str,
    *,
    timeout: float = 120.0,
) -> Optional[str]:
    """Send one JSON-RPC line to /__rp_mcp/<server> and return a response line if expected."""
    stripped = raw_line.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError as exc:
        return _error_payload(None, -32700, f"Parse error: {exc}")

    req_id = parsed.get("id") if isinstance(parsed, dict) else None
    expects_reply = (
        (isinstance(parsed, dict) and "id" in parsed and parsed["id"] is not None)
        or (isinstance(parsed, list) and any(isinstance(x, dict) and x.get("id") is not None for x in parsed))
    )

    req = urllib.request.Request(
        endpoint_url,
        data=stripped.encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()
            if resp.status == 202 or not body:
                return None
            return body
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        if err_body.startswith("{") or err_body.startswith("["):
            try:
                err_json = json.loads(err_body)
                if isinstance(err_json, dict) and "jsonrpc" in err_json:
                    return json.dumps(err_json, separators=(",", ":"))
                if isinstance(err_json, dict) and err_json.get("error"):
                    return _error_payload(req_id, -32000, str(err_json["error"])) if expects_reply else None
            except ValueError:
                pass
        if expects_reply:
            return _error_payload(req_id, -32000, f"HTTP {exc.code}: {err_body or exc.reason}")
        return None
    except Exception as exc:
        if expects_reply:
            return _error_payload(req_id, -32000, f"MCP bridge connection error: {exc}")
        return None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bridge stdio MCP clients to RunPod-Desktop /__rp_mcp/<server>.")
    parser.add_argument("--server", default="comfyui", help="Configured pod MCP server ID (default: comfyui)")
    parser.add_argument("--host", default="127.0.0.1", help="Comfy Desktop bridge host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Comfy Desktop HTTP port (default: 8000)")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds")
    args = parser.parse_args(argv)

    server_id = str(args.server).strip().lower()
    endpoint = f"http://{args.host}:{int(args.port)}/__rp_mcp/{server_id}"

    for line in sys.stdin:
        reply = forward_jsonrpc_line(line, endpoint, timeout=args.timeout)
        if reply is not None:
            sys.stdout.write(reply + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
