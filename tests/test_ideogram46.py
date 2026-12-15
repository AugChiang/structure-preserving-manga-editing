from __future__ import annotations

import importlib.util
import json
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image

from structure_preserving_manga_editing.cli import build_parser, resolve_config

HAS_IDEOGRAM46 = importlib.util.find_spec("diffusers") is not None and hasattr(
    __import__("diffusers"), "Ideogram46Pipeline"
)
needs_ideogram46 = unittest.skipUnless(HAS_IDEOGRAM46, "needs diffusers with Ideogram46Pipeline (diffusers main)")

if HAS_IDEOGRAM46:
    from structure_preserving_manga_editing.ideogram46 import (
        IDEOGRAM46_NUM_INFERENCE_STEPS,
        StructurePreservingIdeogram46Pipeline,
        _pack_quant_state,
        _unpack_quant_state,
        convert_original_state_dict,
        edit_size,
    )

# 13 tapped text-encoder layers of 2 features each.
TEXT_LAYERS, FEATURES_PER_LAYER = 13, 2


class FakeTokenizer:
    """One token per character, so the prompts of a batch differ in length."""

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return {"input_ids": torch.tensor([[ord(character) % 97 for character in text]])}


class FakeTextEncoder(torch.nn.Module):
    """Stands in for Qwen3-VL; `fake_hidden_states` replaces its forward pass."""

    device = torch.device("cpu")
    dtype = torch.float32


def fake_hidden_states(text_encoder, token_ids, attention_mask, pos_2d):
    generator = torch.Generator().manual_seed(int(token_ids.sum()))
    shape = (*token_ids.shape, FEATURES_PER_LAYER)
    return [torch.randn(shape, generator=generator) for _ in range(TEXT_LAYERS)]


def tiny_pipeline() -> StructurePreservingIdeogram46Pipeline:
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Ideogram46Transformer2DModel

    torch.manual_seed(0)
    transformer = Ideogram46Transformer2DModel(
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        intermediate_size=64,
        adaln_dim=16,
        llm_features_dim=TEXT_LAYERS * FEATURES_PER_LAYER,
        mrope_section=(4, 2, 2),
    ).eval()
    vae = AutoencoderKLFlux2(
        block_out_channels=(32, 32, 32, 32),
        layers_per_block=1,
        latent_channels=32,
        norm_num_groups=32,
    ).eval()
    return StructurePreservingIdeogram46Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(),
        vae=vae,
        text_encoder=FakeTextEncoder(),
        tokenizer=FakeTokenizer(),
        transformer=transformer,
        min_image_side=32,
    )


@needs_ideogram46
class ConversionTests(unittest.TestCase):
    def test_bf16_qkv_is_split_and_out_renamed(self) -> None:
        qkv = torch.arange(6 * 2, dtype=torch.float32).reshape(6, 2)
        converted = convert_original_state_dict(
            {
                "layers.0.attention.qkv.weight": qkv,
                "layers.0.attention.o.weight": torch.ones(2, 2),
                "input_proj.bias": torch.zeros(2),
            }
        )
        self.assertEqual(
            sorted(converted),
            [
                "input_proj.bias",
                "layers.0.attention.to_k.weight",
                "layers.0.attention.to_out.0.weight",
                "layers.0.attention.to_q.weight",
                "layers.0.attention.to_v.weight",
            ],
        )
        torch.testing.assert_close(converted["layers.0.attention.to_k.weight"], qkv[2:4])

    def test_nf4_qkv_splits_bytes_and_absmax(self) -> None:
        rows, columns, blocksize = 6, 64, 64
        state = {"quant_type": "nf4", "blocksize": blocksize, "dtype": "bfloat16", "shape": [rows, columns]}
        parts = {
            "layers.3.attention.qkv.weight": torch.arange(rows * columns // 2, dtype=torch.uint8).reshape(-1, 1),
            "layers.3.attention.qkv.weight.absmax": torch.arange(rows * columns // blocksize, dtype=torch.float32),
            "layers.3.attention.qkv.weight.quant_map": torch.linspace(-1, 1, 16),
            "layers.3.attention.qkv.weight.quant_state.bitsandbytes__nf4": _pack_quant_state(state),
            "layers.3.attention.o.weight.absmax": torch.ones(1),
        }
        converted = convert_original_state_dict(parts)
        self.assertIn("layers.3.attention.to_out.0.weight.absmax", converted)
        for index, name in enumerate(("to_q", "to_k", "to_v")):
            key = f"layers.3.attention.{name}.weight"
            self.assertEqual(converted[key].reshape(-1).tolist(), list(range(index * 64, (index + 1) * 64)))
            self.assertEqual(converted[key + ".absmax"].tolist(), [2 * index, 2 * index + 1])
            split_state = _unpack_quant_state(converted[key + ".quant_state.bitsandbytes__nf4"])
            self.assertEqual(split_state["shape"], [2, 64])
            self.assertEqual(split_state["blocksize"], blocksize)

    def test_nf4_split_needs_whole_blocks(self) -> None:
        state = {"quant_type": "nf4", "blocksize": 64, "dtype": "bfloat16", "shape": [3, 32]}
        with self.assertRaises(ValueError):
            convert_original_state_dict(
                {
                    "layers.0.attention.qkv.weight": torch.zeros(48, 1, dtype=torch.uint8),
                    "layers.0.attention.qkv.weight.absmax": torch.zeros(1),
                    "layers.0.attention.qkv.weight.quant_map": torch.zeros(16),
                    "layers.0.attention.qkv.weight.quant_state.bitsandbytes__nf4": _pack_quant_state(state),
                }
            )

    @unittest.skipUnless(torch.cuda.is_available(), "bitsandbytes NF4 needs CUDA")
    def test_nf4_split_dequantizes_to_the_fused_rows(self) -> None:
        import bitsandbytes.functional as bnb

        torch.manual_seed(0)
        weight = torch.randn(3 * 64, 64, dtype=torch.bfloat16, device="cuda")
        data, state = bnb.quantize_4bit(weight, blocksize=64, quant_type="nf4")
        prefix = "layers.0.attention.qkv.weight"
        parts = {prefix: data, **{f"{prefix}.{key}": value for key, value in state.as_dict(packed=True).items()}}
        converted = convert_original_state_dict({key: value.cpu() for key, value in parts.items()})
        fused = bnb.dequantize_4bit(data, state)
        for index, name in enumerate(("to_q", "to_k", "to_v")):
            key = f"layers.0.attention.{name}.weight"
            split_state = bnb.QuantState.from_dict(
                {suffix: converted[key + "." + suffix] for suffix in ("absmax", "quant_map", "quant_state.bitsandbytes__nf4")},
                device=torch.device("cuda"),
            )
            split = bnb.dequantize_4bit(converted[key].cuda(), split_state)
            torch.testing.assert_close(split, fused[index * 64 : (index + 1) * 64], rtol=0, atol=0)


@needs_ideogram46
class EditSizeTests(unittest.TestCase):
    def test_keeps_aspect_ratio_on_the_grid(self) -> None:
        self.assertEqual(edit_size(800, 800, 1024, 32), (1024, 1024))
        width, height = edit_size(1400, 2000, 1024, 32)
        self.assertEqual((width % 32, height % 32), (0, 0))
        self.assertAlmostEqual(width / height, 0.7, delta=0.03)


@needs_ideogram46
class TinyPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (64, 64), color=(200, 200, 200))

    def run_edit(self, correction_steps: int, correction_strength: float = 0.5):
        pipeline = tiny_pipeline()
        calls = []
        original = pipeline.transformer.forward

        def spy(**kwargs):
            calls.append(kwargs)
            return original(**kwargs)

        with (
            mock.patch(
                "diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6._get_text_encoder_hidden_states",
                side_effect=fake_hidden_states,
            ),
            mock.patch.object(pipeline.transformer, "forward", side_effect=spy),
        ):
            image = pipeline.edit(
                self.image,
                "edit the page",
                torch.Generator().manual_seed(0),
                num_inference_steps=3,
                correction_steps=correction_steps,
                correction_strength=correction_strength,
                resolution=64,
            )
        return image, calls

    def test_empty_prompt_runs_only_while_correcting(self) -> None:
        image, calls = self.run_edit(correction_steps=2)
        self.assertEqual(image.size, (64, 64))
        self.assertEqual(image.mode, "RGB")
        self.assertEqual([call["hidden_states"].shape[0] for call in calls], [2, 2, 1])
        first = calls[0]
        # 64x64 pixels: a 4x4 grid of output tokens and a 2x2 grid of reference tokens.
        reference_tokens = (first["indicator"] == 5).sum(dim=1)
        image_tokens = (first["indicator"] == 2).sum(dim=1)
        self.assertEqual(reference_tokens.tolist(), [4, 4])
        self.assertEqual(image_tokens.tolist(), [16, 16])
        # The empty prompt is shorter, so its conditioning is left-padded.
        text_tokens = (first["indicator"] == 3).sum(dim=1).tolist()
        self.assertLess(text_tokens[0], text_tokens[1])
        self.assertEqual((first["segment_ids"][0] == -1).sum().item(), text_tokens[1] - text_tokens[0])
        # The text conditioning is projected beforehand: the transformer gets a 1-wide placeholder.
        self.assertEqual(first["encoder_hidden_states"].shape[-1], 1)
        # The edit-only pass is the second row of the corrected batch.
        torch.testing.assert_close(calls[2]["reference_hidden_states"], first["reference_hidden_states"][1:])

    def test_projected_text_matches_the_transformer(self) -> None:
        pipeline = tiny_pipeline()
        with mock.patch(
            "diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6._get_text_encoder_hidden_states",
            side_effect=fake_hidden_states,
        ):
            embeds, references, position_ids, segment_ids, indicator, cond_len = pipeline.encode_prompt(
                prompt=["", "edit the page"],
                reference_images=[[self.image], [self.image]],
                grid_h=4,
                grid_w=4,
                max_sequence_length=64,
                device=torch.device("cpu"),
            )
        latents = torch.randn(1, 16, 128, generator=torch.Generator().manual_seed(1))
        timestep = torch.tensor(0.3)
        expected = -pipeline.transformer(
            hidden_states=torch.cat([latents.new_zeros(2, cond_len, 128), latents.expand(2, -1, -1)], dim=1),
            timestep=timestep.expand(2),
            encoder_hidden_states=embeds,
            reference_hidden_states=references,
            position_ids=position_ids,
            segment_ids=segment_ids,
            indicator=indicator,
            return_dict=False,
        )[0][:, cond_len:]
        pipeline._attention_kwargs = {}
        text = pipeline._project_text(embeds, indicator)
        actual = pipeline._velocity(latents, timestep, text, references, position_ids, segment_ids, indicator, cond_len)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        # The transformer's own layers are restored afterwards.
        self.assertIsInstance(pipeline.transformer.llm_cond_proj, torch.nn.Linear)

    def test_zero_strength_matches_uncorrected_sampling(self) -> None:
        corrected, _ = self.run_edit(correction_steps=2, correction_strength=0.0)
        plain, _ = self.run_edit(correction_steps=0)
        # Batching with the empty prompt changes float rounding, not the result.
        difference = np.abs(np.asarray(corrected, dtype=int) - np.asarray(plain, dtype=int))
        self.assertLessEqual(difference.max(), 1)

    def test_correction_changes_the_result(self) -> None:
        corrected, _ = self.run_edit(correction_steps=2, correction_strength=0.5)
        plain, _ = self.run_edit(correction_steps=0)
        difference = np.abs(np.asarray(corrected, dtype=int) - np.asarray(plain, dtype=int))
        self.assertGreater(difference.max(), 0)

    def test_source_latents_round_trip_through_the_decoder(self) -> None:
        pipeline = tiny_pipeline()
        pixels = pipeline.image_processor.preprocess(self.image)
        latents = pipeline.vae.encode(pixels).latent_dist.mode()
        packed = pipeline._pack_latents(latents)
        self.assertEqual(packed.shape, (1, 16, 128))
        with mock.patch.object(pipeline.vae, "decode", side_effect=lambda z, return_dict: (z,)):
            # Undoing the packing must give back the VAE latents.
            captured = []
            pipeline.image_processor.postprocess = lambda image, output_type: captured.append(image) or [self.image]
            pipeline._decode(packed, 4, 4)
        torch.testing.assert_close(captured[0], latents, rtol=1e-5, atol=1e-5)

    def test_invalid_arguments(self) -> None:
        pipeline = tiny_pipeline()
        with self.assertRaises(ValueError):
            pipeline.edit(self.image, "edit", torch.Generator(), correction_steps=-1)
        with self.assertRaises(ValueError):
            pipeline.edit(self.image, "edit", torch.Generator(), correction_strength=2.0)


class CliTests(unittest.TestCase):
    def test_defaults(self) -> None:
        args = build_parser("ideogram-4.6").parse_args(["--task", "text-removal", "--input", "input.png"])
        config = resolve_config("ideogram-4.6", args)
        self.assertEqual(config["model_id"], "ideogram-ai/Ideogram-4.6-dev-nf4")
        self.assertEqual(config["num_inference_steps"], 12)
        self.assertIsNone(config["transformer_gguf"])
        self.assertEqual(config["prompt"], "Remove text. Keep everything else unchanged.")
        if HAS_IDEOGRAM46:
            self.assertEqual(IDEOGRAM46_NUM_INFERENCE_STEPS, 12)

    def test_rejects_a_gguf_transformer(self) -> None:
        args = build_parser("ideogram-4.6").parse_args(
            ["--task", "text-removal", "--input", "input.png", "--transformer-gguf", "q8.gguf"]
        )
        with self.assertRaises(ValueError):
            resolve_config("ideogram-4.6", args)


if __name__ == "__main__":
    unittest.main()
