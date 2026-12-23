"""Unit tests for zero-byte model stubs and extra_model_paths.yaml management."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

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
model_stubs = sys.modules["runpod_desktop_pkg.model_stubs"]


class ModelStubsTests(unittest.TestCase):
    def test_ensure_stub_files_and_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stubs_root = Path(tmp) / ".rp_proxy_stubs" / "models"
            created = model_stubs.ensure_stub_files(
                stubs_root,
                [
                    ("diffusion_models", "wan2.1_t2v_1.3B_fp16.safetensors"),
                    ("vae", "nested/wan_2.1_vae.safetensors"),
                    ("checkpoints", "../escape.safetensors"),
                    ("../bad_dir", "model.safetensors"),
                    ("checkpoints", "/abs/path.safetensors"),
                ],
            )
            self.assertEqual(created, 2)
            p1 = stubs_root / "diffusion_models" / "wan2.1_t2v_1.3B_fp16.safetensors"
            p2 = stubs_root / "vae" / "nested" / "wan_2.1_vae.safetensors"
            self.assertTrue(p1.is_file())
            self.assertEqual(p1.stat().st_size, 0)
            self.assertTrue(p2.is_file())
            self.assertEqual(p2.stat().st_size, 0)
            self.assertFalse((stubs_root / "escape.safetensors").exists())
            self.assertFalse((Path(tmp) / ".rp_proxy_stubs" / "bad_dir").exists())

            # Idempotent second call
            created_again = model_stubs.ensure_stub_files(
                stubs_root,
                [("diffusion_models", "wan2.1_t2v_1.3B_fp16.safetensors")],
            )
            self.assertEqual(created_again, 0)

    def test_extra_model_paths_yaml_preserves_existing_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comfy_root = Path(tmp) / "ComfyUI"
            comfy_root.mkdir(parents=True)
            yaml_path = comfy_root / "extra_model_paths.yaml"
            yaml_path.write_text(
                yaml.safe_dump(
                    {
                        "my_custom_nas": {
                            "base_path": "/Volumes/NAS/models",
                            "checkpoints": "ckpt/",
                        }
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            stubs_root = comfy_root / ".rp_proxy_stubs" / "models"
            out_path = model_stubs.ensure_extra_model_paths_yaml(
                comfy_root, stubs_root, extra_dirs=["custom_dir"]
            )
            self.assertEqual(out_path.resolve(), yaml_path.resolve())
            parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            self.assertIn("my_custom_nas", parsed)
            self.assertEqual(parsed["my_custom_nas"]["base_path"], "/Volumes/NAS/models")
            self.assertIn("runpod_proxy_virtual", parsed)
            self.assertEqual(
                Path(parsed["runpod_proxy_virtual"]["base_path"]).resolve(),
                stubs_root.resolve(),
            )
            self.assertEqual(parsed["runpod_proxy_virtual"]["custom_dir"], "custom_dir/")

    def test_sync_comfyui_version_and_cache_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comfy_root = Path(tmp) / "ComfyUI"
            comfy_root.mkdir(parents=True)
            ver_file = comfy_root / "comfyui_version.py"
            ver_file.write_text('__version__ = "0.42.1"\n', encoding="utf-8")

            self.assertTrue(model_stubs.sync_comfyui_version(comfy_root, "v0.47.3"))
            self.assertEqual(ver_file.read_text(encoding="utf-8"), '__version__ = "0.47.3"\n')
            self.assertFalse(model_stubs.sync_comfyui_version(comfy_root, "0.47.3"))
            self.assertFalse(model_stubs.sync_comfyui_version(comfy_root, "not-a-semver"))

            support_dir = Path(tmp) / "ComfyDesktop"
            support_dir.mkdir(parents=True)
            (support_dir / "fetch-cache.json").write_text(
                json.dumps(
                    {
                        "https://example.com/tpl.json": {
                            "data": {
                                "nodes": [
                                    {
                                        "properties": {
                                            "models": [
                                                {
                                                    "name": "flux_dev.safetensors",
                                                    "directory": "diffusion_models",
                                                    "url": "https://huggingface.co/example/flux_dev.safetensors",
                                                }
                                            ]
                                        }
                                    }
                                ]
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            summary = model_stubs.initialize_model_stubs(
                comfyui_root=comfy_root,
                support_dir=support_dir,
                fetch_remote_apps=False,
            )
            self.assertGreaterEqual(summary["indexedCount"], 1)
            idx = model_stubs.load_catalog_index(model_stubs.get_stubs_root(comfy_root))
            self.assertEqual(idx["flux_dev.safetensors"]["directory"], "diffusion_models")

    def test_parse_app_page_models_resolves_template_urls(self) -> None:
        html_snippet = """
        <script>
        const HF_H3 = 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main'
        const FILES = {
          h3Text: { folder: 'text_encoders', node: 'CLIPLoader', field: 'clip_name', name: 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', url: `${HF_H3}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` },
          pika: { folder: 'loras', name: 'pika_h3_flex_fl2va_v1_bf16.safetensors', url: 'https://huggingface.co/example/pika.safetensors' },
        };
        </script>
        """
        parsed = model_stubs.parse_app_page_models(html_snippet)
        self.assertEqual(
            parsed,
            [
                (
                    "loras",
                    "pika_h3_flex_fl2va_v1_bf16.safetensors",
                    "https://huggingface.co/example/pika.safetensors",
                ),
                (
                    "text_encoders",
                    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                ),
            ],
        )

    def test_parse_app_page_models_weights_and_lora_helpers(self) -> None:
        js_snippet = """
        const anima = 'circlestone-labs/Anima'
        const zImage = 'Comfy-Org/Z-Image-Turbo'
        const moss = 'Comfy-Org/MOSS-Image'
        function weights(repo, folder, name) {
          const prefix = repo === anima || repo === zImage ? 'split_files/' : ''
          return { folder, name, url: `https://huggingface.co/${repo}/resolve/main/${prefix}${folder}/${name}` }
        }
        const mossTurboLora = lora('comfyanonymous/rehost_MOSS', 'moss_sft_4step_lora.safetensors')
        const list = [
          animaModel('Anima', 'anima-preview2.safetensors', 30, 4),
          weights(zImage, 'diffusion_models', 'z_image_turbo_int8_convrot.safetensors'),
          weights(zImage, 'text_encoders', 'qwen_3_4b.safetensors'),
          weights(zImage, 'vae', 'ae.safetensors'),
          weights(moss, 'diffusion_models', 'moss_sft.safetensors'),
        ]
        """
        parsed = model_stubs.parse_app_page_models(js_snippet)
        by_name = {name: (directory, url) for directory, name, url in parsed}
        self.assertEqual(
            by_name["z_image_turbo_int8_convrot.safetensors"],
            (
                "diffusion_models",
                "https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
            ),
        )
        self.assertEqual(
            by_name["qwen_3_4b.safetensors"],
            (
                "text_encoders",
                "https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors",
            ),
        )
        self.assertEqual(
            by_name["ae.safetensors"],
            (
                "vae",
                "https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/vae/ae.safetensors",
            ),
        )
        self.assertEqual(
            by_name["moss_sft.safetensors"],
            (
                "diffusion_models",
                "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_sft.safetensors",
            ),
        )
        self.assertEqual(
            by_name["moss_sft_4step_lora.safetensors"],
            (
                "loras",
                "https://huggingface.co/comfyanonymous/rehost_MOSS/resolve/main/moss_sft_4step_lora.safetensors",
            ),
        )
        self.assertEqual(
            by_name["anima-preview2.safetensors"],
            (
                "diffusion_models",
                "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-preview2.safetensors",
            ),
        )

    def test_parse_app_page_models_identifiers_object_props_and_file_of(self) -> None:
        js_snippet = """
        const LORA = 'qwen-image-2.1-outpaint-v2.safetensors'
        const H3 = { lora: 'minimax-h3-image-outpaint.safetensors' }
        const READER = {
          name: 'qwen3.5_9b_w4a8_gptq.safetensors',
          url: 'https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors'
        }
        const HF = {
          swap: 'https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/main',
          ltx25: 'https://huggingface.co/Lightricks/LTX-2.5/resolve/main',
          ltx23Comfy:
            'https://huggingface.co/Comfy-Org/ltx-2.3/resolve/main/split_files'
        }
        const KINDS = {
          lora: ['loras', 'LoraLoaderModelOnly', 'lora_name'],
          upscaler: ['latent_upscale_models', 'LatentUpscaleModelLoader', 'model_name']
        }
        const EXTEND = [
          { folder: 'loras', node: 'LoraLoaderModelOnly', field: 'lora_name', name: LORA, url: 'https://huggingface.co/ausboss/Qwen-Image-2.1-Outpaint-LoRA/resolve/main/qwen-image-2.1-outpaint-v2.safetensors' },
          { folder: 'loras', node: 'LoraLoaderModelOnly', field: 'lora_name', name: H3.lora, url: `https://huggingface.co/ausboss/MiniMax-H3-Image-Outpaint-LoRA/resolve/main/${H3.lora}` },
          { folder: 'text_encoders', node: 'CLIPLoader', field: 'clip_name', name: READER.name, url: READER.url },
          { folder: 'loras', node: 'LoraLoaderModelOnly', field: 'lora_name', name: 'minimax_h3_character_swap_v1.1_ref2va_fro.safetensors', url: `${HF.swap}/loras/minimax_h3_character_swap_v1.1_ref2va_fro.safetensors` }
        ]
        const VID = {
          up: fileOf('upscaler', `${HF.ltx25}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`, 'upscaler', 123),
          distilled: fileOf(
            'lora',
            `${HF.ltx23Comfy}/loras/ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors`,
            'distilled',
            456
          )
        }
        """
        parsed = model_stubs.parse_app_page_models(js_snippet)
        by_name = {name: (directory, url) for directory, name, url in parsed}
        self.assertEqual(
            by_name["qwen-image-2.1-outpaint-v2.safetensors"],
            (
                "loras",
                "https://huggingface.co/ausboss/Qwen-Image-2.1-Outpaint-LoRA/resolve/main/qwen-image-2.1-outpaint-v2.safetensors",
            ),
        )
        self.assertEqual(
            by_name["minimax-h3-image-outpaint.safetensors"],
            (
                "loras",
                "https://huggingface.co/ausboss/MiniMax-H3-Image-Outpaint-LoRA/resolve/main/minimax-h3-image-outpaint.safetensors",
            ),
        )
        self.assertEqual(
            by_name["qwen3.5_9b_w4a8_gptq.safetensors"],
            (
                "text_encoders",
                "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
            ),
        )
        self.assertEqual(
            by_name["minimax_h3_character_swap_v1.1_ref2va_fro.safetensors"],
            (
                "loras",
                "https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/main/loras/minimax_h3_character_swap_v1.1_ref2va_fro.safetensors",
            ),
        )
        self.assertEqual(
            by_name["ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"],
            (
                "latent_upscale_models",
                "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            ),
        )
        self.assertEqual(
            by_name["ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors"],
            (
                "loras",
                "https://huggingface.co/Comfy-Org/ltx-2.3/resolve/main/split_files/loras/ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors",
            ),
        )

    def test_parse_app_page_model_specs_chained_consts_factories_and_3arg_file_of(self) -> None:
        js_snippet = """
        const HF = 'https://huggingface.co/Comfy-Org'
        const TATAMI = `${HF}/Comfy-Tatami/resolve/main`
        const lora = (map, label) => ({
          folder: 'loras',
          node: 'LoraLoaderModelOnly',
          field: 'lora_name',
          name: `comfy_tatami_${map}.safetensors`,
          label,
          url: `${TATAMI}/loras/comfy_tatami_${map}.safetensors`
        })
        const MATERIAL_MODELS = [
          { folder: 'diffusion_models', node: 'UNETLoader', field: 'unet_name', name: 'qwen_image_edit_2509_int8_convrot.safetensors', url: `${TATAMI}/diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors` },
          lora('basecolor', 'Base color'),
          lora('normal', 'Normal'),
          { folder: 'embeddings', node: 'ConditioningLoader', field: 'conditioning_name', name: 'marigold_v2_albedo_conditioning.safetensors', url: `${TATAMI}/embeddings/marigold_v2_albedo_conditioning.safetensors` }
        ]
        const REPOS = {
          moss: 'https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main',
          ltx25: 'https://huggingface.co/Lightricks/LTX-2.5/resolve/main'
        }
        const KINDS = {
          unet: ['diffusion_models', 'UNETLoader', 'unet_name'],
          upscaler: ['latent_upscale_models', 'LatentUpscaleModelLoader', 'model_name']
        }
        function fileOf(kind, repo, name, label, size) {
          const [folder, node, field] = KINDS[kind]
          return { folder, node, field, name, label, size, url: `${repo}/${folder}/${name}` }
        }
        const FILES = {
          moss: fileOf('unet', REPOS.moss, 'moss_image_sft_int8_convrot.safetensors', 'MOSS', 1),
          up: fileOf('upscaler', `${REPOS.ltx25}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`, 'Up', 2)
        }
        """
        specs = model_stubs.parse_app_page_model_specs(js_snippet)
        by_name = {s["name"]: s for s in specs}

        self.assertEqual(
            by_name["comfy_tatami_basecolor.safetensors"]["url"],
            "https://huggingface.co/Comfy-Org/Comfy-Tatami/resolve/main/loras/comfy_tatami_basecolor.safetensors",
        )
        self.assertEqual(by_name["comfy_tatami_basecolor.safetensors"]["node"], "LoraLoaderModelOnly")
        self.assertEqual(by_name["comfy_tatami_normal.safetensors"]["directory"], "loras")
        self.assertEqual(
            by_name["marigold_v2_albedo_conditioning.safetensors"],
            {
                "name": "marigold_v2_albedo_conditioning.safetensors",
                "directory": "embeddings",
                "url": "https://huggingface.co/Comfy-Org/Comfy-Tatami/resolve/main/embeddings/marigold_v2_albedo_conditioning.safetensors",
                "node": "ConditioningLoader",
                "field": "conditioning_name",
            },
        )
        self.assertEqual(
            by_name["qwen_image_edit_2509_int8_convrot.safetensors"]["url"],
            "https://huggingface.co/Comfy-Org/Comfy-Tatami/resolve/main/diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors",
        )
        self.assertEqual(
            by_name["moss_image_sft_int8_convrot.safetensors"]["url"],
            "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_sft_int8_convrot.safetensors",
        )
        self.assertEqual(by_name["moss_image_sft_int8_convrot.safetensors"]["node"], "UNETLoader")
        self.assertEqual(
            by_name["ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"]["directory"],
            "latent_upscale_models",
        )

    def test_needs_apps_catalog_refresh_detects_catalog_file_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stubs_root = Path(tmp) / "stubs"
            support_dir = Path(tmp) / "support"
            support_dir.mkdir(parents=True)
            cat_file = support_dir / "apps-catalog.json"
            cat_file.write_text('{"apps":[]}', encoding="utf-8")

            self.assertTrue(model_stubs.needs_apps_catalog_refresh(stubs_root, support_dir))
            mtime, size = model_stubs._catalog_file_sig(support_dir)
            model_stubs._write_sync_state(
                stubs_root,
                catalog_mtime=mtime,
                catalog_size=size,
                app_count=0,
            )
            self.assertFalse(model_stubs.needs_apps_catalog_refresh(stubs_root, support_dir))

            # Updating apps-catalog.json immediately triggers refresh without waiting for TTL
            cat_file.write_text('{"apps":[{"slug":"texture-generator"}]}', encoding="utf-8")
            self.assertTrue(model_stubs.needs_apps_catalog_refresh(stubs_root, support_dir))
