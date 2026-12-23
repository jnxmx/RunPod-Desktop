"""Unit & integration tests for Comfy Desktop Apps virtual prompt bridge."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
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
app_prompt_bridge = sys.modules["runpod_desktop_pkg.app_prompt_bridge"]


class AppPromptBridgeTests(unittest.IsolatedAsyncioTestCase):
    def test_augment_single_node_object_info(self) -> None:
        upstream = {
            "UNETLoader": {
                "input": {
                    "required": {
                        "unet_name": [["existing.safetensors"], {"tooltip": "model"}],
                        "weight_dtype": [["default", "fp8_e4m3fn"]],
                    }
                }
            }
        }
        catalog = {
            "wan2.1_t2v.safetensors": {
                "directory": "diffusion_models",
                "url": "https://huggingface.co/example/wan2.1_t2v.safetensors",
            },
            "unrelated_lora.safetensors": {
                "directory": "loras",
                "url": "https://huggingface.co/example/lora.safetensors",
            },
        }
        augmented = app_prompt_bridge.augment_single_node_object_info("UNETLoader", upstream, catalog)
        choices = augmented["UNETLoader"]["input"]["required"]["unet_name"][0]
        self.assertIn("existing.safetensors", choices)
        self.assertIn("wan2.1_t2v.safetensors", choices)
        self.assertNotIn("unrelated_lora.safetensors", choices)

    def test_augment_single_node_object_info_supports_v3_combo_schemas(self) -> None:
        catalog = {
            "birefnet.safetensors": {
                "directory": "background_removal",
                "url": "https://huggingface.co/Comfy-Org/BiRefNet/resolve/main/birefnet.safetensors",
            },
            "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors": {
                "directory": "latent_upscale_models",
                "url": "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            },
            "qwen3.5_9b_w4a8_gptq.safetensors": {
                "directory": "text_encoders",
                "url": "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
            },
        }
        bg_upstream = {
            "LoadBackgroundRemovalModel": {
                "input": {
                    "required": {
                        "bg_removal_name": ["COMBO", {"options": []}],
                    }
                }
            }
        }
        up_upstream = {
            "LatentUpscaleModelLoader": {
                "input": {
                    "required": {
                        "model_name": ["COMBO", {"options": []}],
                    }
                }
            }
        }
        ltx_upstream = {
            "LTXAVTextEncoderLoader": {
                "input": {
                    "required": {
                        "text_encoder": ["COMBO", {"options": ["other.safetensors"]}],
                    }
                }
            }
        }
        bg_aug = app_prompt_bridge.augment_single_node_object_info(
            "LoadBackgroundRemovalModel", bg_upstream, catalog
        )
        up_aug = app_prompt_bridge.augment_single_node_object_info(
            "LatentUpscaleModelLoader", up_upstream, catalog
        )
        ltx_aug = app_prompt_bridge.augment_single_node_object_info(
            "LTXAVTextEncoderLoader", ltx_upstream, catalog
        )
        self.assertEqual(
            bg_aug["LoadBackgroundRemovalModel"]["input"]["required"]["bg_removal_name"][1]["options"],
            ["birefnet.safetensors"],
        )
        self.assertEqual(
            up_aug["LatentUpscaleModelLoader"]["input"]["required"]["model_name"][1]["options"],
            ["ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"],
        )
        self.assertIn(
            "qwen3.5_9b_w4a8_gptq.safetensors",
            ltx_aug["LTXAVTextEncoderLoader"]["input"]["required"]["text_encoder"][1]["options"],
        )

    def test_augment_single_node_object_info_conditioning_and_dynamic_node(self) -> None:
        catalog = {
            "marigold_v2_albedo_conditioning.safetensors": {
                "directory": "embeddings",
                "url": "https://huggingface.co/Comfy-Org/Comfy-Tatami/resolve/main/embeddings/marigold_v2_albedo_conditioning.safetensors",
                "node": "ConditioningLoader",
                "field": "conditioning_name",
            },
            "unrelated_ckpt.safetensors": {
                "directory": "checkpoints",
                "url": "https://huggingface.co/example/ckpt.safetensors",
            },
            "future_depth_v1.safetensors": {
                "directory": "depth_models",
                "url": "https://huggingface.co/example/future_depth_v1.safetensors",
                "node": "FutureDepthLoader",
                "field": "depth_weights",
            },
        }
        cond_upstream = {
            "ConditioningLoader": {
                "input": {
                    "required": {
                        "conditioning_name": ["COMBO", {"options": []}],
                    }
                }
            }
        }
        cond_aug = app_prompt_bridge.augment_single_node_object_info(
            "ConditioningLoader", cond_upstream, catalog
        )
        cond_opts = cond_aug["ConditioningLoader"]["input"]["required"]["conditioning_name"][1]["options"]
        self.assertEqual(cond_opts, ["marigold_v2_albedo_conditioning.safetensors"])

        future_upstream = {
            "FutureDepthLoader": {
                "input": {
                    "required": {
                        "depth_weights": ["COMBO", {"options": []}],
                    }
                }
            }
        }
        future_aug = app_prompt_bridge.augment_single_node_object_info(
            "FutureDepthLoader", future_upstream, catalog
        )
        future_opts = future_aug["FutureDepthLoader"]["input"]["required"]["depth_weights"][1]["options"]
        self.assertEqual(future_opts, ["future_depth_v1.safetensors"])

    async def test_virtual_prompt_download_and_id_translation(self) -> None:
        ws_events: list[tuple[str, dict]] = []
        poll_calls = 0
        queued_models = []
        submitted_prompts = []

        async def fake_check(_req: web.Request) -> web.Response:
            return web.json_response(
                {
                    "ok": True,
                    "missingModels": [
                        {
                            "name": "wan2.1_t2v.safetensors",
                            "directory": "diffusion_models",
                            "url": "https://huggingface.co/example/wan2.1_t2v.safetensors",
                        }
                    ],
                }
            )

        async def fake_queue(req: web.Request) -> web.Response:
            body = await req.json()
            queued_models.extend(body.get("models") or [])
            return web.json_response(
                {"ok": True, "queued": [{"download_id": "dl_1", "filename": "wan2.1_t2v.safetensors"}]}
            )

        async def fake_status(_req: web.Request) -> web.Response:
            nonlocal poll_calls
            poll_calls += 1
            if poll_calls == 1:
                return web.json_response(
                    {
                        "ok": True,
                        "active": True,
                        "items": [{"id": "dl_1", "status": "downloading", "percent": 50.0}],
                    }
                )
            return web.json_response(
                {
                    "ok": True,
                    "active": False,
                    "items": [{"id": "dl_1", "status": "completed", "percent": 100.0}],
                }
            )

        async def fake_prompt(req: web.Request) -> web.Response:
            body = await req.json()
            submitted_prompts.append(body)
            return web.json_response({"prompt_id": "real_pod_prompt_999", "number": 1, "node_errors": {}})

        app = web.Application()
        app.router.add_post("/api/terminal/provision/check", fake_check)
        app.router.add_post("/api/terminal/provision/models", fake_queue)
        app.router.add_get("/api/terminal/provision/status", fake_status)
        app.router.add_post("/prompt", fake_prompt)

        bridge = app_prompt_bridge.AppPromptBridge(poll_interval_s=0.02)

        async def broadcaster(client_id: str, payload: dict) -> None:
            ws_events.append((client_id, payload))

        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("")).rstrip("/")
            catalog = {
                "wan2.1_t2v.safetensors": {
                    "directory": "diffusion_models",
                    "url": "https://huggingface.co/example/wan2.1_t2v.safetensors",
                }
            }
            prompt_payload = {
                "client_id": "app-client-1",
                "extra_data": {"comfy_app": {"appId": "video-generator"}},
                "prompt": {
                    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.1_t2v.safetensors"}},
                },
            }
            status_code, resp = await bridge.handle_app_prompt(
                prompt_payload,
                origin,
                has_provisioner=True,
                catalog_index=catalog,
                ws_broadcaster=broadcaster,
            )
            self.assertEqual(status_code, 200)
            virtual_id = resp["prompt_id"]
            self.assertNotEqual(virtual_id, "real_pod_prompt_999")

            # Wait for background download + submission to complete
            for _ in range(50):
                if submitted_prompts:
                    break
                await asyncio.sleep(0.02)

            self.assertEqual(len(queued_models), 1)
            self.assertEqual(len(submitted_prompts), 1)
            self.assertTrue(any(ev[1]["type"] == "progress" for ev in ws_events))

            # Verify WS, history, and queue ID translation
            ws_msg = json.dumps({"type": "executed", "data": {"node": "1", "prompt_id": "real_pod_prompt_999"}})
            rewritten = json.loads(bridge.rewrite_ws_message(ws_msg))
            self.assertEqual(rewritten["data"]["prompt_id"], virtual_id)

            self.assertEqual(bridge.resolve_history_prompt_id(virtual_id), "real_pod_prompt_999")
            hist_rewritten = bridge.rewrite_history_response({"real_pod_prompt_999": {"outputs": {}}})
            self.assertIn(virtual_id, hist_rewritten)
            self.assertNotIn("real_pod_prompt_999", hist_rewritten)

            queue_rewritten = bridge.augment_queue_response(
                {"queue_running": [[1, "real_pod_prompt_999", {}, {}, []]], "queue_pending": []}
            )
            self.assertEqual(queue_rewritten["queue_running"][0][1], virtual_id)

    async def test_fast_path_prompt_tracks_active_run_until_completion(self) -> None:
        async def fake_check(_req: web.Request) -> web.Response:
            return web.json_response({"ok": True, "missingModels": []})

        async def fake_prompt(_req: web.Request) -> web.Response:
            return web.json_response({"prompt_id": "fast_pod_prompt_123", "number": 2, "node_errors": {}})

        app = web.Application()
        app.router.add_post("/api/terminal/provision/check", fake_check)
        app.router.add_post("/prompt", fake_prompt)

        bridge = app_prompt_bridge.AppPromptBridge()
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("")).rstrip("/")
            status_code, resp = await bridge.handle_app_prompt(
                {
                    "client_id": "c1",
                    "extra_data": {"comfy_app": {"appId": "extend-video"}},
                    "prompt": {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors"}}},
                },
                origin,
                has_provisioner=True,
                catalog_index={},
            )
            self.assertEqual(status_code, 200)
            self.assertEqual(resp["prompt_id"], "fast_pod_prompt_123")
            self.assertTrue(bridge.has_active_runs())

            # Terminal WS frame clears active run tracking
            bridge.rewrite_ws_message(
                json.dumps({"type": "execution_success", "data": {"prompt_id": "fast_pod_prompt_123"}})
            )
            self.assertFalse(bridge.has_active_runs())

    def test_rewrite_ws_status_preserves_queue_remaining_while_downloading(self) -> None:
        bridge = app_prompt_bridge.AppPromptBridge()
        status_zero = json.dumps(
            {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 0}}}}
        )
        # No active downloads -> passed through unchanged
        self.assertEqual(bridge.rewrite_ws_message(status_zero), status_zero)

        # Active download job -> queue_remaining elevated to at least downloading count
        bridge._jobs["virt-1"] = {"virtual_id": "virt-1", "status": "downloading"}
        rewritten = json.loads(bridge.rewrite_ws_message(status_zero))
        self.assertEqual(rewritten["data"]["status"]["exec_info"]["queue_remaining"], 1)

        # After download transitions to running/finished -> untouched
        bridge._jobs["virt-1"]["status"] = "running"
        self.assertEqual(bridge.rewrite_ws_message(status_zero), status_zero)
