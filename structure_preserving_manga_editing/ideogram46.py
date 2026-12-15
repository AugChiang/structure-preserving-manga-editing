# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified to implement the trajectory correction described
# in Algorithm 1 of "Inference-time Trajectory Optimization for
# Structure-Preserving Manga Image Editing." The conditioning layout, schedule
# and latent packing follow the Diffusers Ideogram 4.6 pipeline (diffusers main
# at commit a83cd62, `diffusers/pipelines/ideogram4_6/pipeline_ideogram4_6.py`).

"""Ideogram 4.6 dev integration for inference-time trajectory correction.

Ideogram 4.6 dev differs from the other backends in ways that matter here:

- it runs without classifier-free guidance: one transformer pass per step for
  the edit, plus an empty-prompt pass while Algorithm 1 is active;
- the transformer predicts the velocity toward the data (``data - noise``), the
  opposite sign of the Diffusers flow convention used by ``core.py``;
- the input image enters as a reference image, packed at a coarser patch size
  (4) than the output latents (2), so the Algorithm 1 anchor is a separate VAE
  encoding of the input in the output-latent layout; and
- the sampler is a 12-step resolution-aware logit-normal schedule.

The nf4 checkpoint (``ideogram-ai/Ideogram-4.6-dev-nf4``) stores the
transformer in Ideogram's original layout, with fused ``attention.qkv`` and
``attention.o`` projections, as bitsandbytes NF4 weights without a
``quantization_config``. :func:`load_transformer` converts it once to the
Diffusers layout (``to_q``/``to_k``/``to_v``/``to_out.0``) and caches it.
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path

import torch

try:
    from diffusers import Ideogram46Pipeline
    from diffusers.models.transformers.transformer_ideogram4_6 import LLM_TOKEN_INDICATOR
    from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 import _logit_normal_sigmas, _resolution_aware_mu
    from diffusers.utils.torch_utils import randn_tensor
except ImportError as error:  # pragma: no cover - depends on the installed diffusers
    raise ImportError(
        "The Ideogram 4.6 backend needs Diffusers with `Ideogram46Pipeline` (diffusers main, not 0.42.1): "
        "see environment-ideogram46.yml."
    ) from error

from .core import apply_trajectory_correction, correction_is_active

IDEOGRAM46_NUM_INFERENCE_STEPS = 12
IDEOGRAM46_RESOLUTION = 1024

# Original-layout Linear layers the nf4 checkpoint keeps in bf16.
_KEEP_BF16_FILE = "nf4_keep_bf16.json"
_NF4_STATE_SUFFIX = ".quant_state.bitsandbytes__nf4"
_QKV = re.compile(r"^(layers\.\d+\.attention\.)qkv\.weight(.*)$")
_OUT = re.compile(r"^(layers\.\d+\.attention\.)o\.(.*)$")


def _unpack_quant_state(tensor: torch.Tensor) -> dict:
    return json.loads(bytes(tensor.cpu().numpy()).decode("utf-8"))


def _pack_quant_state(state: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(state).encode("utf-8")), dtype=torch.uint8)


def _split_qkv(prefix: str, parts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Split one fused ``qkv`` weight, given as ``{suffix: tensor}``, into ``to_q``/``to_k``/``to_v``.

    A bf16 weight is split along its rows. An NF4 weight is quantized block by
    block over the flattened row-major matrix, so whenever a third of the
    matrix is a whole number of blocks, its packed bytes and its absmax values
    split the same way and the weights are never dequantized.
    """
    names = ("to_q", "to_k", "to_v")
    weight = parts[""]
    if _NF4_STATE_SUFFIX not in parts:
        if weight.shape[0] % 3:
            raise ValueError(f"{prefix}qkv.weight has {weight.shape[0]} rows, not a multiple of 3")
        chunks = weight.chunk(3, dim=0)
        return {f"{prefix}{name}.weight": chunk.contiguous() for name, chunk in zip(names, chunks)}

    state = _unpack_quant_state(parts[_NF4_STATE_SUFFIX])
    if state.get("quant_type") != "nf4" or any(key.startswith("nested") for key in state):
        raise ValueError(f"{prefix}qkv.weight: only plain (not double-quantized) NF4 weights can be split")
    rows, columns = state["shape"]
    blocksize = state["blocksize"]
    elements = rows // 3 * columns
    if rows % 3 or elements % blocksize or elements % 2:
        raise ValueError(f"{prefix}qkv.weight {rows}x{columns} does not split into whole NF4 blocks")
    data = weight.reshape(-1)
    absmax = parts[".absmax"]
    if data.numel() * 2 != rows * columns or absmax.numel() * blocksize != rows * columns:
        raise ValueError(f"{prefix}qkv.weight: packed data and absmax do not match its shape")

    byte_count, block_count = elements // 2, elements // blocksize
    split_state = _pack_quant_state({**state, "shape": [rows // 3, columns]})
    converted = {}
    for index, name in enumerate(names):
        key = f"{prefix}{name}.weight"
        converted[key] = data[index * byte_count : (index + 1) * byte_count].reshape(-1, 1).clone()
        converted[key + ".absmax"] = absmax[index * block_count : (index + 1) * block_count].clone()
        converted[key + ".quant_map"] = parts[".quant_map"].clone()
        converted[key + _NF4_STATE_SUFFIX] = split_state.clone()
    return converted


def convert_original_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename an original-layout Ideogram 4.6 transformer state dict to the Diffusers layout.

    ``attention.qkv`` becomes ``to_q``/``to_k``/``to_v`` and ``attention.o``
    becomes ``to_out.0``; every other key already matches.
    """
    converted = {}
    fused: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in state_dict.items():
        if match := _QKV.match(key):
            fused.setdefault(match.group(1), {})[match.group(2)] = tensor
        elif match := _OUT.match(key):
            converted[f"{match.group(1)}to_out.0.{match.group(2)}"] = tensor
        else:
            converted[key] = tensor
    for prefix, parts in fused.items():
        converted.update(_split_qkv(prefix, parts))
    return converted


def nf4_quantization_config(keep_bf16: list[str], dtype: torch.dtype) -> dict:
    """The ``quantization_config`` the nf4 checkpoint would carry if Diffusers had saved it."""
    return {
        "quant_method": "bitsandbytes",
        "load_in_4bit": True,
        "load_in_8bit": False,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": str(dtype).removeprefix("torch."),
        "bnb_4bit_quant_storage": "uint8",
        "bnb_4bit_use_double_quant": False,
        "llm_int8_skip_modules": keep_bf16,
    }


def _convert_checkpoint(source: Path, destination: Path, dtype: torch.dtype) -> None:
    from huggingface_hub import save_torch_state_dict
    from safetensors.torch import load_file

    state_dict = {}
    for shard in sorted(source.glob("*.safetensors")):
        state_dict.update(load_file(shard))
    state_dict = convert_original_state_dict(state_dict)

    destination.mkdir(parents=True, exist_ok=True)
    save_torch_state_dict(
        state_dict,
        destination,
        filename_pattern="diffusion_pytorch_model{suffix}.safetensors",
        max_shard_size="5GB",
    )
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    keep_bf16 = json.loads((source / _KEEP_BF16_FILE).read_text(encoding="utf-8"))["bf16_linears"]
    config["quantization_config"] = nf4_quantization_config(keep_bf16, dtype)
    # Written last: its presence marks a complete conversion.
    (destination / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_transformer(model_id: str, dtype: torch.dtype, cache_dir: Path):
    """Load the transformer of ``model_id``, converting an original-layout nf4 checkpoint once.

    A Diffusers-layout transformer (e.g. ``ideogram-ai/Ideogram-4.6-dev``) is
    loaded as is. The converted nf4 transformer is cached under
    ``cache_dir/<repository>/<revision>``.
    """
    from diffusers import Ideogram46Transformer2DModel

    local = Path(model_id)
    if local.is_dir():
        source = local / "transformer"
        destination = cache_dir / local.resolve().name / "local"
    else:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(model_id, allow_patterns=["transformer/*"]))
        source = snapshot / "transformer"
        destination = cache_dir / model_id.replace("/", "--") / snapshot.name

    if not (source / _KEEP_BF16_FILE).is_file():
        return Ideogram46Transformer2DModel.from_pretrained(source, torch_dtype=dtype)
    if not (destination / "config.json").is_file():
        print(f"Converting the nf4 transformer to the Diffusers layout in {destination} (once)")
        _convert_checkpoint(source, destination, dtype)
    return Ideogram46Transformer2DModel.from_pretrained(destination, torch_dtype=dtype)


def load_ideogram46_pipeline(config: dict, dtype: torch.dtype, cache_dir: Path = Path(".cache") / "ideogram46"):
    """Load the editing pipeline for a CLI ``config`` (``model_id``, ``device``, ``low_vram``)."""
    pipeline = StructurePreservingIdeogram46Pipeline.from_pretrained(
        config["model_id"],
        transformer=load_transformer(config["model_id"], dtype, cache_dir),
        torch_dtype=dtype,
    )
    if config["low_vram"]:
        # The NF4 models move as a whole: keep each in CPU memory while it is idle.
        pipeline.enable_model_cpu_offload(device=config["device"])
    else:
        pipeline.to(config["device"])
    return pipeline


def edit_size(width: int, height: int, resolution: int, multiple: int) -> tuple[int, int]:
    """Size near ``resolution``² pixels with the aspect ratio of ``width``x``height``, in steps of ``multiple``."""
    aspect_ratio = width / height
    new_width = max(multiple, round((resolution * resolution * aspect_ratio) ** 0.5 / multiple) * multiple)
    new_height = max(multiple, round(new_width / aspect_ratio / multiple) * multiple)
    return new_width, new_height


class _Precomputed(torch.nn.Module):
    """Stands in for a layer whose output is already known."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self.value = value

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.value


class StructurePreservingIdeogram46Pipeline(Ideogram46Pipeline):
    """A one-image Ideogram 4.6 dev editing pipeline implementing Algorithm 1.

    The transformer normalizes and projects the 53,248-wide text features at
    every sequence position, although only the few text tokens carry any, and
    at every step, although they do not depend on the timestep. At one
    megapixel that is a 1.1 GB input per prompt and several GB of
    intermediates. This pipeline projects the text tokens once and passes the
    result to the transformer through :meth:`_text_conditioning`.
    """

    @torch.no_grad()
    def _project_text(self, embeds: torch.Tensor, indicator: torch.Tensor) -> torch.Tensor:
        """``llm_cond_proj(llm_cond_norm(embeds))`` at the text tokens, zero elsewhere."""
        transformer = self.transformer
        hook = getattr(transformer, "_hf_hook", None)
        if hook is not None:
            # Under model CPU offload: load the transformer (and offload the text encoder) now.
            hook.pre_forward(transformer)
        text = indicator == LLM_TOKEN_INDICATOR
        features = embeds[text].to(transformer.dtype)
        projected = transformer.llm_cond_proj(transformer.llm_cond_norm(features))
        output = projected.new_zeros(*embeds.shape[:2], projected.shape[-1])
        output[text] = projected
        return output

    @contextmanager
    def _text_conditioning(self, projected: torch.Tensor):
        """Make the transformer's text conditioning layers return ``projected``."""
        transformer = self.transformer
        norm, projection = transformer.llm_cond_norm, transformer.llm_cond_proj
        transformer.llm_cond_norm, transformer.llm_cond_proj = torch.nn.Identity(), _Precomputed(projected)
        try:
            yield
        finally:
            transformer.llm_cond_norm, transformer.llm_cond_proj = norm, projection

    def _pack_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """``(1, C, H, W)`` VAE latents -> normalized ``(1, H/2 * W/2, 4C)`` output-image tokens."""
        batch, channels, height, width = latents.shape
        patch = self.patch_size
        latents = latents.view(batch, channels, height // patch, patch, width // patch, patch)
        # (patch row, patch col, channel) fastest-last, as the pipeline's decoder unpacks them.
        latents = latents.permute(0, 2, 4, 3, 5, 1).reshape(batch, -1, channels * patch * patch)
        mean, std = self._bn_stats(latents)
        return (latents - mean) / std

    def _bn_stats(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bn = self.vae.bn
        mean = bn.running_mean.view(1, 1, -1).to(latents.device, latents.dtype)
        std = torch.sqrt(bn.running_var + self.vae.config.batch_norm_eps).view(1, 1, -1)
        return mean, std.to(latents.device, latents.dtype)

    def _decode(self, latents: torch.Tensor, grid_h: int, grid_w: int):
        mean, std = self._bn_stats(latents)
        latents = latents * std + mean
        patch = self.patch_size
        channels = latents.shape[-1] // (patch * patch)
        latents = latents.view(1, grid_h, grid_w, patch, patch, channels).permute(0, 5, 1, 3, 2, 4)
        latents = latents.reshape(1, channels, grid_h * patch, grid_w * patch)
        image = self.vae.decode(latents.to(self.vae.dtype), return_dict=False)[0].float()
        return self.image_processor.postprocess(image, output_type="pil")[0]

    def _velocity(self, latents, timestep, text, references, position_ids, segment_ids, indicator, cond_len):
        """Diffusers-convention velocity (``noise - data``) for each prompt of the batch.

        ``text`` is the projected text conditioning from :meth:`_project_text`.
        """
        batch = text.shape[0]
        padding = latents.new_zeros(batch, cond_len, latents.shape[-1])
        packed = torch.cat([padding, latents.expand(batch, -1, -1)], dim=1)
        with self._text_conditioning(text):
            output = self.transformer(
                hidden_states=packed.to(self.transformer.dtype),
                timestep=timestep.expand(batch).to(self.transformer.dtype),
                # Only masked by the transformer: the projection is already done.
                encoder_hidden_states=text.new_zeros(*text.shape[:2], 1),
                reference_hidden_states=references,
                position_ids=position_ids,
                segment_ids=segment_ids,
                indicator=indicator,
                attention_kwargs=self.attention_kwargs,
                return_dict=False,
            )[0]
        # The model predicts `data - noise`; the scheduler and core.py expect `noise - data`.
        return -output[:, cond_len:].to(torch.float32)

    @torch.no_grad()
    def edit(
        self,
        input_image,
        prompt: str,
        generator: torch.Generator,
        num_inference_steps: int = IDEOGRAM46_NUM_INFERENCE_STEPS,
        correction_steps: int = 3,
        correction_strength: float = 0.01,
        resolution: int = IDEOGRAM46_RESOLUTION,
    ):
        if correction_steps < 0:
            raise ValueError("correction_steps must be non-negative")
        if not 0.0 <= correction_strength <= 1.0:
            raise ValueError("correction_strength must be between 0 and 1")

        device = self._execution_device
        self._attention_kwargs = {}
        self._interrupt = False

        # One size for the reference image and the output, on the reference
        # token grid, so that the reference needs no further resizing and the
        # Algorithm 1 anchor lines up with the output latents.
        image = input_image.convert("RGB")
        width, height = edit_size(image.width, image.height, resolution, self._reference_pixels_per_side)
        self._check_image_size("The edited image", width, height)
        image = image.resize((width, height), resample=3)  # bicubic, as the pipeline resizes references
        grid_h = height // (self.vae_scale_factor * self.patch_size)
        grid_w = width // (self.vae_scale_factor * self.patch_size)

        # Row 0: the empty prompt (Algorithm 1 reconstruction), row 1: the edit.
        # Both see the input image; their conditioning is left-padded to one length.
        embeds, references, position_ids, segment_ids, indicator, cond_len = self.encode_prompt(
            prompt=["", prompt],
            reference_images=[[image], [image]],
            grid_h=grid_h,
            grid_w=grid_w,
            max_sequence_length=self.config.max_sequence_length,
            device=device,
        )
        pixels = self.image_processor.preprocess(image).to(device=device, dtype=self.vae.dtype)
        source_latents = self._pack_latents(self.vae.encode(pixels).latent_dist.mode().to(torch.float32))

        text = self._project_text(embeds, indicator)
        del embeds
        both = (text, references.to(self.transformer.dtype), position_ids, segment_ids, indicator)
        edit_only = tuple(tensor[1:] for tensor in both)
        latents = randn_tensor(source_latents.shape, generator=generator, device=device, dtype=torch.float32)

        mu = _resolution_aware_mu(height=height, width=width, base_mu=self.config.mu, alpha=self.config.alpha)
        sigmas = _logit_normal_sigmas(num_inference_steps, mu, std=self.config.std, device=device)
        self.scheduler.set_timesteps(sigmas=sigmas.tolist(), device=device)
        self.scheduler.set_begin_index(0)
        timesteps = self.scheduler.timesteps
        num_train_timesteps = self.scheduler.config.num_train_timesteps

        with self.progress_bar(total=len(timesteps)) as progress_bar:
            for step_index, timestep in enumerate(timesteps):
                # Model time: 0 is noise, 1 is data.
                model_time = 1.0 - timestep.float() / num_train_timesteps
                if correction_is_active(step_index, correction_steps):
                    velocity = self._velocity(latents, model_time, *both, cond_len)
                    empty_velocity, edit_velocity = velocity.chunk(2)
                    latents = apply_trajectory_correction(
                        latents,
                        source_latents,
                        empty_velocity,
                        self.scheduler,
                        timestep,
                        correction_strength,
                    )
                else:
                    edit_velocity = self._velocity(latents, model_time, *edit_only, cond_len)
                latents = self.scheduler.step(edit_velocity, timestep, latents, return_dict=False)[0]
                progress_bar.update()

        result = self._decode(latents, grid_h, grid_w)
        self.maybe_free_model_hooks()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result.convert("RGB")
