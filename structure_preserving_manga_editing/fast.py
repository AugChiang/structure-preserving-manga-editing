"""Speed-ups for a 12 GB Ada GPU (e.g. RTX 4070) that keep the model resident.

- :class:`FP8Linear` runs a linear layer on the FP8 tensor cores. Weights are
  stored in ``float8_e4m3fn`` with one scale per matrix; activations are
  quantized on the fly with one scale per token. Ada only supports tensor-wise
  scales in ``torch._scaled_mm``, so the per-token scales are applied to the
  product afterwards, which is mathematically the same as row-wise scaling.
- :func:`convert_linears_to_fp8` replaces the linear layers of selected
  submodules (GGUF-quantized or plain) and dequantizes every other GGUF layer
  to the compute dtype once, so no layer dequantizes on every call.
"""

from __future__ import annotations

import torch
from torch import nn

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max


def _quantize_rows(x: torch.Tensor, scale_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each row of a 2D tensor to FP8; return ``(values, scales)``.

    The scales are rounded to ``scale_dtype`` before dividing, so multiplying
    them back in that dtype restores the values without a systematic bias.
    """
    amax = torch.linalg.vector_norm(x, ord=float("inf"), dim=-1, keepdim=True)
    scale = (amax / FP8_MAX).clamp_(min=1e-12).to(scale_dtype)
    return (x / scale).to(FP8_DTYPE), scale


def fp8_is_supported(device: torch.device | str = "cuda") -> bool:
    """FP8 tensor cores need compute capability 8.9 (Ada) or newer."""
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 9)


class FP8Linear(nn.Module):
    """A bias-free or biased linear layer with FP8 weights and FP8 matmuls."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, out_dtype: torch.dtype) -> None:
        super().__init__()
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]
        self.out_dtype = out_dtype
        # One scale per weight matrix, passed straight to the matmul. FP8 keeps
        # a per-value exponent, so a tensor-wise scale loses little precision.
        weight = weight.float()
        scale = (weight.abs().amax() / FP8_MAX).clamp(min=1e-12)
        self.register_buffer("qweight", (weight / scale).to(FP8_DTYPE))
        self.register_buffer("weight_scale", scale.reshape(()))
        self.register_buffer("bias", None if bias is None else bias.to(out_dtype))
        self.register_buffer("_one", torch.ones((), device=weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, self.in_features)
        qx, x_scale = _quantize_rows(x, self.out_dtype)
        # bf16 output: the unscaled product is at most 448**2 * in_features,
        # far inside its range, and the scales only shift the exponent.
        out = torch._scaled_mm(qx, self.qweight.t(), self._one, self.weight_scale, out_dtype=self.out_dtype)
        out = out.mul_(x_scale)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, fp8"


def _dense_weight(module: nn.Linear, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """The layer's weight in ``dtype`` on ``device``, dequantized there if it is GGUF."""
    from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor

    return dequantize_gguf_tensor(module.weight.to(device)).to(dtype)


@torch.no_grad()
def convert_linears_to_fp8(
    model: nn.Module,
    fp8_prefixes: tuple[str, ...],
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Move ``model`` to ``device`` with FP8 linears under ``fp8_prefixes``.

    Every other GGUF linear becomes a plain ``nn.Linear`` in ``dtype``. Layers are
    converted one at a time on the GPU, so peak memory stays near the final size.
    """
    from diffusers.quantizers.gguf.utils import GGUFLinear

    device = torch.device(device)
    use_fp8 = fp8_is_supported(device)
    # Hold (parent, name) pairs only: a reference to an old layer would keep its
    # weights alive until the loop ends and double the peak memory.
    targets = [
        (f"{name}.{child_name}" if name else child_name, module, child_name)
        for name, module in model.named_modules()
        for child_name, child in module.named_children()
        if isinstance(child, nn.Linear)
    ]
    for full_name, module, child_name in targets:
        child = getattr(module, child_name)
        weight = _dense_weight(child, device, dtype)
        bias = None if child.bias is None else child.bias.to(device, dtype)
        fits = weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0
        if use_fp8 and fits and full_name.startswith(fp8_prefixes):
            replacement = FP8Linear(weight, bias, dtype)
        elif isinstance(child, GGUFLinear):
            replacement = nn.Linear(weight.shape[1], weight.shape[0], bias is not None, device=device, dtype=dtype)
            replacement.weight.copy_(weight)
            if bias is not None:
                replacement.bias.copy_(bias)
        else:
            continue
        setattr(module, child_name, replacement)
        del weight, bias, child, replacement
    model.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model
