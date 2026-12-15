from __future__ import annotations

import tempfile
import unittest
from unittest import mock

import torch
from torch import nn

from structure_preserving_manga_editing import flux3_klein
from structure_preserving_manga_editing.fast import FP8Linear, convert_linears_to_fp8, fp8_is_supported
from structure_preserving_manga_editing.flux3_klein import (
    FLUX3_TEXT_EMBED_DIM,
    DiskCachedPromptEncoder,
    PromptEmbeddings,
)


class FakeEncoder:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def enable_low_vram(self, device):
        return self

    def to(self, device):
        return self

    def encode(self, prompt: str) -> PromptEmbeddings:
        self.prompts.append(prompt)
        seed = len(prompt)
        return PromptEmbeddings(torch.randn(1, 80, FLUX3_TEXT_EMBED_DIM, generator=torch.Generator().manual_seed(seed)))


class DiskCachedPromptEncoderTests(unittest.TestCase):
    def test_encoder_is_loaded_only_on_a_cache_miss(self) -> None:
        fake = FakeEncoder()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(
            flux3_klein.Qwen3VLPromptEncoder, "from_pretrained", return_value=fake
        ) as load:
            first = DiskCachedPromptEncoder("model", folder)
            stored = first.encode("Remove text.")
            first.encode("Remove text.")
            first.release()
            self.assertEqual(fake.prompts, ["Remove text."])

            second = DiskCachedPromptEncoder("model", folder)
            restored = second.encode("Remove text.")
            self.assertEqual(load.call_count, 1)
            self.assertTrue(torch.equal(stored.embeds, restored.embeds))

            # Another model must not reuse the entry.
            DiskCachedPromptEncoder("other-model", folder).encode("Remove text.")
            self.assertEqual(load.call_count, 2)


class ConvertTests(unittest.TestCase):
    def test_cpu_keeps_dense_layers(self) -> None:
        model = nn.Sequential(nn.Linear(32, 64, bias=False))
        reference = model[0].weight.detach().clone()
        convert_linears_to_fp8(model, ("",), "cpu", torch.float32)
        self.assertIsInstance(model[0], nn.Linear)
        self.assertTrue(torch.equal(model[0].weight, reference))


@unittest.skipUnless(torch.cuda.is_available() and fp8_is_supported("cuda"), "needs an FP8-capable GPU")
class FP8LinearTests(unittest.TestCase):
    def test_matches_dense_linear(self) -> None:
        torch.manual_seed(0)
        weight = torch.randn(256, 512, device="cuda") * 0.02
        bias = torch.randn(256, device="cuda")
        layer = FP8Linear(weight, bias, torch.bfloat16)
        # Activations with a few outlier tokens, as in diffusion transformers.
        x = torch.randn(3, 40, 512, device="cuda", dtype=torch.bfloat16)
        x[0, :4] *= 50
        expected = torch.nn.functional.linear(x.float(), weight, bias)
        actual = layer(x).float()
        self.assertEqual(actual.shape, (3, 40, 256))
        error = (actual - expected).norm() / expected.norm()
        self.assertLess(error.item(), 0.05)

    def test_conversion_selects_prefixes(self) -> None:
        model = nn.ModuleDict({"blocks": nn.Sequential(nn.Linear(64, 64)), "head": nn.Linear(64, 64)})
        convert_linears_to_fp8(model, ("blocks",), "cuda")
        self.assertIsInstance(model["blocks"][0], FP8Linear)
        self.assertIsInstance(model["head"], nn.Linear)
        self.assertEqual(model["head"].weight.dtype, torch.float32)  # untouched dense layer


if __name__ == "__main__":
    unittest.main()
