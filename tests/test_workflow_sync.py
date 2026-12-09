"""Unit tests for workflow JSON extraction and bidirectional sync helpers."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_package():
    pkg_name = "runpod_desktop_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module


_load_package()
workflow_sync = sys.modules["runpod_desktop_pkg.workflow_sync"]


class WorkflowSyncUnitTests(unittest.TestCase):
    def test_extract_input_filenames_graph_and_api(self) -> None:
        graph = {
            "nodes": [
                {"type": "LoadImage", "widgets_values": ["cat_ref.png [input]", "image"]},
                {"type": "VHS_LoadVideo", "widgets_values": ["clips/intro.mp4", 8]},
                {"type": "SaveImage", "widgets_values": ["out_preview.png"]},
                {
                    "type": "LoadAudio",
                    "widgets_values": ["voice.wav"],
                    "properties": {
                        "models": [
                            {
                                "name": "wan2.1.safetensors",
                                "directory": "diffusion_models",
                                "url": "https://huggingface.co/example/wan2.1.safetensors",
                            }
                        ]
                    },
                },
            ]
        }
        inputs = workflow_sync.extract_input_filenames_from_workflow(graph)
        self.assertEqual(inputs, ["cat_ref.png", "clips/intro.mp4", "voice.wav"])

        models = workflow_sync.extract_models_from_workflow(graph)
        self.assertEqual(
            models,
            [
                {
                    "name": "wan2.1.safetensors",
                    "directory": "diffusion_models",
                    "url": "https://huggingface.co/example/wan2.1.safetensors",
                }
            ],
        )

        api_prompt = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "portrait.webp"}},
            "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI.png"}},
        }
        self.assertEqual(workflow_sync.extract_input_filenames_from_workflow(api_prompt), ["portrait.webp"])


class WorkflowSyncServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_bidirectional_sync_preserves_mtime(self) -> None:
        remote_mtime = 1700000000.0
        remote_content = b'{"id":"wf-remote","nodes":[]}'

        async def handle_v2_list(_req: web.Request) -> web.Response:
            return web.json_response(
                [
                    {
                        "path": "workflows/demo.json",
                        "name": "demo.json",
                        "type": "file",
                        "modified": remote_mtime,
                    }
                ]
            )

        async def handle_userdata(req: web.Request) -> web.Response:
            return web.Response(body=remote_content, content_type="application/json")

        app = web.Application()
        app.router.add_get("/api/v2/userdata", handle_v2_list)
        app.router.add_get("/api/userdata/{file:.*}", handle_userdata)

        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("")).rstrip("/")
            with tempfile.TemporaryDirectory() as tmp:
                local_dir = Path(tmp) / "workflows"
                res = await workflow_sync.sync_workflows_bidirectional(origin, local_dir)
                self.assertTrue(res["ok"])
                self.assertEqual(res["downloaded"], ["demo.json"])
                synced_file = local_dir / "demo.json"
                self.assertEqual(synced_file.read_bytes(), remote_content)
                self.assertAlmostEqual(os.stat(synced_file).st_mtime, remote_mtime, delta=2.0)

                # Re-running with up-to-date mtime does not re-download
                res2 = await workflow_sync.sync_workflows_bidirectional(origin, local_dir)
                self.assertEqual(res2["downloaded"], [])

    async def test_sync_local_inputs_preserves_subfolder(self) -> None:
        upload_image_calls: list[dict[str, str]] = []
        upload_provision_calls: list[dict[str, str]] = []

        async def handle_check(req: web.Request) -> web.Response:
            body = await req.json()
            return web.json_response({"ok": True, "missingInputs": body.get("inputs") or []})

        async def handle_upload_image(req: web.Request) -> web.Response:
            reader = await req.multipart()
            fields: dict[str, str] = {}
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "image":
                    fields["filename"] = str(part.filename or "")
                    await part.read()
                else:
                    fields[part.name] = await part.text()
            if fields.get("filename", "").endswith(".glb"):
                return web.Response(status=400, text="unsupported extension")
            upload_image_calls.append(fields)
            return web.json_response({"name": fields.get("filename"), "subfolder": fields.get("subfolder", "")})

        async def handle_upload_provision(req: web.Request) -> web.Response:
            fname = str(req.query.get("filename") or "")
            reader = await req.multipart()
            part_filename = ""
            while True:
                part = await reader.next()
                if part is None:
                    break
                part_filename = str(part.filename or "")
                await part.read()
            upload_provision_calls.append({"query_filename": fname, "part_filename": part_filename})
            return web.json_response({"ok": True, "name": fname})

        app = web.Application()
        app.router.add_post("/api/terminal/provision/check", handle_check)
        app.router.add_post("/upload/image", handle_upload_image)
        app.router.add_post("/api/terminal/provision/upload_input", handle_upload_provision)

        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("")).rstrip("/")
            with tempfile.TemporaryDirectory() as tmp:
                input_dir = Path(tmp) / "input"
                (input_dir / "apps").mkdir(parents=True)
                (input_dir / "clips").mkdir(parents=True)
                (input_dir / "meshes").mkdir(parents=True)
                (input_dir / "apps" / "sample.png").write_bytes(b"\x89PNG\r\n")
                (input_dir / "clips" / "intro.mp4").write_bytes(b"mp4data")
                (input_dir / "meshes" / "model.glb").write_bytes(b"glbdata")

                res = await workflow_sync.sync_local_inputs_to_pod(
                    origin,
                    input_dir,
                    ["apps/sample.png", "clips/intro.mp4", "meshes/model.glb"],
                    has_provisioner=True,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["uploaded"], ["apps/sample.png", "clips/intro.mp4", "meshes/model.glb"])

        self.assertEqual(
            upload_image_calls,
            [
                {"filename": "sample.png", "type": "input", "overwrite": "true", "subfolder": "apps"},
                {"filename": "intro.mp4", "type": "input", "overwrite": "true", "subfolder": "clips"},
            ],
        )
        self.assertEqual(
            upload_provision_calls,
            [{"query_filename": "meshes/model.glb", "part_filename": "model.glb"}],
        )
