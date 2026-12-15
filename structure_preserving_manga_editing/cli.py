"""Shared command-line interface for the demos."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from .tasks import (
    FLUX3_KLEIN_MODEL_ID,
    FLUX_MODEL_ID,
    IDEOGRAM46_MODEL_ID,
    QWEN_IMAGE21_MODEL_ID,
    QWEN_IMAGE21_TRANSFORMER_GGUF,
    TASKS,
)

QWEN_IMAGE21_BACKEND = "qwen-image-2.1"
IDEOGRAM46_BACKEND = "ideogram-4.6"

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def _relative_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise argparse.ArgumentTypeError("paths must be relative to the project directory")
    return path


def build_parser(backend: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Run the proposed {backend} demo on an image or a folder of images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument(
        "--input",
        required=True,
        type=_relative_path,
        help="Input image, or folder of images, relative to the repository root.",
    )
    parser.add_argument(
        "--output",
        type=_relative_path,
        default=Path("outputs"),
        help="Output folder. Each result keeps the name of its input image.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="Default to: cuda",default="cuda")
    parser.add_argument("--model-id")
    parser.add_argument("--correction-steps", help="Number of correction steps, default to: 3.", type=int, default=3)
    parser.add_argument("--correction-strength", help="Correction strength, default to: 0.01.", type=float, default=0.01)
    parser.add_argument(
        "--transformer-gguf",
        help="Local path or Hugging Face URL of a GGUF-quantized transformer "
        "that replaces the transformer of --model-id.",
    )
    parser.add_argument(
        "--low-vram",
        action="store_true",
        help="Stream the transformer from CPU memory. FLUX 3 also streams its text "
        "encoder; the other backends load it in 4-bit NF4 and offload the other "
        "models while they are idle. Ideogram 4.6 (already NF4) offloads each model "
        "while it is idle.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="Number of denoising steps. Defaults to the backend's checkpoint value "
        "(FLUX 3 Klein: 16, or 4 with --fast; Ideogram 4.6: 12).",
    )
    if backend == "flux3-klein":
        parser.add_argument(
            "--fast",
            action="store_true",
            help="Keep the transformer on the GPU with FP8 matmuls and cuDNN attention, "
            "cache the prompt embeddings under .cache/ so the text encoder is loaded only "
            "once per prompt, and default to 4 steps. Needs an Ada (RTX 40) or newer GPU "
            "for FP8 and a GGUF transformer to fit in 12 GB.",
        )
        parser.add_argument(
            "--mask",
            type=_relative_path,
            help="Edit mask, relative to the repository root: white marks the area the "
            "model may change, black is kept. For a folder --input, a separate folder "
            "holding a mask with the same file name for every image.",
        )
        parser.add_argument(
            "--mask-feather",
            type=float,
            default=2.0,
            help="Gaussian blur radius, in pixels, of the mask edge when the result is "
            "pasted back onto the input. 0 gives a hard edge.",
        )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the resolved configuration without loading a model.",
    )
    if backend == QWEN_IMAGE21_BACKEND:
        parser.set_defaults(transformer_gguf=QWEN_IMAGE21_TRANSFORMER_GGUF)
        parser.add_argument(
            "--kv-cache",
            action="store_true",
            help="Cache the text and condition-image keys and values after the first "
            "step. Faster, but needs several GB of extra VRAM.",
        )
    return parser


def resolve_config(backend: str, args: argparse.Namespace) -> dict:
    task = TASKS[args.task]
    input_path = args.input
    output_path = args.output or Path("outputs")
    model_id = args.model_id
    if model_id is None:
        model_id = {
            "flux-kontext": FLUX_MODEL_ID,
            "flux3-klein": FLUX3_KLEIN_MODEL_ID,
            QWEN_IMAGE21_BACKEND: QWEN_IMAGE21_MODEL_ID,
            IDEOGRAM46_BACKEND: IDEOGRAM46_MODEL_ID,
        }.get(backend, task.qwen_model_id)

    if input_path.is_absolute() or output_path.is_absolute():
        raise ValueError("input and output paths must be relative")
    if args.correction_steps < 0:
        raise ValueError("correction_steps must be non-negative")
    if not 0.0 <= args.correction_strength <= 1.0:
        raise ValueError("correction_strength must be between 0 and 1")
    fast = getattr(args, "fast", False)
    if fast and getattr(args, "low_vram", False):
        raise ValueError("--fast and --low-vram are mutually exclusive")
    num_inference_steps = getattr(args, "steps", None)
    if num_inference_steps is not None and num_inference_steps < 1:
        raise ValueError("steps must be positive")
    if num_inference_steps is None:
        num_inference_steps = 4 if fast else {
            "flux-kontext": 28,
            "flux3-klein": 16,
            QWEN_IMAGE21_BACKEND: 35,
            IDEOGRAM46_BACKEND: 12,
        }.get(backend, 40)
    if backend == IDEOGRAM46_BACKEND and getattr(args, "transformer_gguf", None):
        raise ValueError("the ideogram-4.6 backend does not take a GGUF transformer")
    mask_path = getattr(args, "mask", None)
    mask_feather = getattr(args, "mask_feather", 2.0)
    if mask_path is not None and mask_path.is_absolute():
        raise ValueError("mask paths must be relative")
    if mask_feather < 0:
        raise ValueError("mask_feather must be non-negative")
    prompt = task.prompt
    if backend == "flux3-klein" and task.flux3_prompt:
        prompt = task.flux3_prompt

    return {
        "backend": backend,
        "task": args.task,
        "prompt": prompt,
        "input": str(input_path),
        "output": str(output_path),
        "model_id": model_id,
        "seed": args.seed,
        "device": args.device,
        "correction_steps": args.correction_steps,
        "correction_strength": args.correction_strength,
        "num_inference_steps": num_inference_steps,
        "transformer_gguf": getattr(
            args,
            "transformer_gguf",
            QWEN_IMAGE21_TRANSFORMER_GGUF if backend == QWEN_IMAGE21_BACKEND else None,
        ),
        "low_vram": getattr(args, "low_vram", False),
        **(
            {
                "fast": fast,
                "mask": None if mask_path is None else str(mask_path),
                "mask_feather": mask_feather,
            }
            if backend == "flux3-klein"
            else {}
        ),
        **({"kv_cache": getattr(args, "kv_cache", False)} if backend == QWEN_IMAGE21_BACKEND else {}),
    }


def load_pipeline(pipeline_class, transformer_class, text_encoder_name: str, config: dict, dtype):
    """Load a pipeline, optionally with a GGUF transformer and low-VRAM settings."""
    kwargs = {"torch_dtype": dtype}
    if config["transformer_gguf"]:
        from diffusers import GGUFQuantizationConfig

        kwargs["transformer"] = transformer_class.from_single_file(
            config["transformer_gguf"],
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            config=config["model_id"],
            subfolder="transformer",
            torch_dtype=dtype,
        )
    if config["low_vram"]:
        from diffusers import PipelineQuantizationConfig

        kwargs["quantization_config"] = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": dtype,
            },
            components_to_quantize=[text_encoder_name],
        )

    pipeline = pipeline_class.from_pretrained(config["model_id"], **kwargs)
    if config["low_vram"]:
        enable_low_vram_offload(pipeline, config["device"])
    else:
        pipeline.to(config["device"])
    return pipeline


def enable_low_vram_offload(pipeline, device: str) -> None:
    """Stream the transformer layer by layer and offload the other models when idle.

    Whole-model offloading leaves too little headroom on 12 GB GPUs, so the
    transformer weights stay in CPU memory and are prefetched leaf by leaf.
    Weights are pinned on the fly because Windows cannot page-lock a whole
    20B transformer at once.
    """
    import torch
    from accelerate import cpu_offload_with_hook

    pipeline.transformer.enable_group_offload(
        onload_device=device,
        offload_device="cpu",
        offload_type="leaf_level",
        use_stream=True,
        low_cpu_mem_usage=True,
    )
    hook = None
    for name in pipeline.model_cpu_offload_seq.split("->"):
        component = getattr(pipeline, name, None)
        if name != "transformer" and isinstance(component, torch.nn.Module):
            _, hook = cpu_offload_with_hook(component, device, prev_module_hook=hook)


def collect_jobs(input_path: Path, output_dir: Path) -> list[tuple[Path, Path]]:
    """Pair each input image with its output path before loading large model checkpoints."""
    if input_path.is_dir():
        images = sorted(
            path
            for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise FileNotFoundError(f"no images found in folder: {input_path}")
    elif input_path.is_file():
        images = [input_path]
    else:
        raise FileNotFoundError(f"input image or folder not found: {input_path}")

    jobs = [(image, output_dir / image.name) for image in images]
    for image, output in jobs:
        if output.resolve() == image.resolve():
            raise ValueError(f"output would overwrite its input: {image}")
    return jobs


def collect_masks(
    input_path: Path, jobs: list[tuple[Path, Path]], mask_path: Path | None
) -> list[Path | None]:
    """Find the mask of each job.

    A file ``--input`` takes a mask file. A folder ``--input`` takes a mask
    folder holding, for every image, a mask with the same file name
    (``pages/page01.png`` -> ``masks/page01.png``).
    """
    if mask_path is None:
        return [None] * len(jobs)
    if not input_path.is_dir():
        if not mask_path.is_file():
            raise FileNotFoundError(f"an image --input needs a mask image, not found: {mask_path}")
        return [mask_path]
    if not mask_path.is_dir():
        raise FileNotFoundError(f"a folder --input needs a mask folder, not found: {mask_path}")
    if mask_path.resolve() == input_path.resolve():
        raise ValueError("the mask folder must differ from the input folder")
    # Compare names exactly: Windows would also match a name in another case.
    mask_names = {path.name for path in mask_path.iterdir() if path.is_file()}
    missing = [image.name for image, _ in jobs if image.name not in mask_names]
    if missing:
        raise FileNotFoundError(f"no mask with the same name in {mask_path} for: {', '.join(missing)}")
    return [mask_path / image.name for image, _ in jobs]


def load_mask(path: Path, size: tuple[int, int]) -> Image.Image:
    """Load a mask as a binary ``L`` image (255 = editable) of the given size."""
    mask = Image.open(path)
    if mask.mode in ("RGBA", "LA") or "transparency" in mask.info:
        alpha = mask.convert("RGBA").getchannel("A")
        if alpha.getextrema() != (255, 255):
            # A mask painted on a transparent layer: opaque pixels are editable.
            mask = alpha
    mask = mask.convert("L")
    if mask.size != size:
        print(f"  resizing mask {path} from {mask.size} to {size}")
        mask = mask.resize(size, Image.Resampling.NEAREST)
    return mask.point(lambda value: 255 if value > 127 else 0)


def composite_with_mask(original: Image.Image, edited: Image.Image, mask: Image.Image, feather: float) -> Image.Image:
    """Keep ``original`` outside the mask; ``feather`` blurs the seam (pixels)."""
    if feather > 0:
        from PIL import ImageFilter

        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(edited, original, mask)


def run_cli(backend: str) -> None:
    args = build_parser(backend).parse_args()
    config = resolve_config(backend, args)
    jobs = collect_jobs(Path(config["input"]), Path(config["output"]))
    masks = collect_masks(
        Path(config["input"]), jobs, Path(config["mask"]) if config.get("mask") else None
    )

    if args.dry_run:
        config["jobs"] = [[str(image), str(output)] for image, output in jobs]
        if config.get("mask"):
            config["masks"] = [None if mask is None else str(mask) for mask in masks]
        print(json.dumps(config, indent=2, sort_keys=True))
        return

    import numpy as np
    import torch

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])

    device = config["device"]
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    if backend == "flux3-klein":
        from .flux3_klein import StructurePreservingFlux3KleinPipeline

        pipeline = StructurePreservingFlux3KleinPipeline.from_pretrained(
            config["model_id"],
            torch_dtype=dtype,
            transformer_gguf=config["transformer_gguf"],
            prompt_cache_dir=Path(".cache") / "flux3_prompt_embeds" if config["fast"] else None,
        )
        if config["fast"]:
            pipeline.enable_fast(device, [config["prompt"]])
        elif config["low_vram"]:
            pipeline.enable_low_vram(device)
        else:
            pipeline.to(device)
    elif backend == "flux-kontext":
        from diffusers import FluxTransformer2DModel

        from .flux_kontext import StructurePreservingFluxKontextPipeline

        pipeline = load_pipeline(
            StructurePreservingFluxKontextPipeline,
            FluxTransformer2DModel,
            "text_encoder_2",
            config,
            dtype,
        )
    elif backend == IDEOGRAM46_BACKEND:
        from .ideogram46 import load_ideogram46_pipeline

        pipeline = load_ideogram46_pipeline(config, dtype)
    elif backend == QWEN_IMAGE21_BACKEND:
        from diffusers import QwenImage21Transformer2DModel

        from .qwen_image21 import StructurePreservingQwenImage21Pipeline

        pipeline = load_pipeline(
            StructurePreservingQwenImage21Pipeline,
            QwenImage21Transformer2DModel,
            "text_encoder",
            config,
            dtype,
        )
    else:
        from diffusers import QwenImageTransformer2DModel

        from .qwen_image_edit import StructurePreservingQwenImageEditPipeline

        pipeline = load_pipeline(
            StructurePreservingQwenImageEditPipeline,
            QwenImageTransformer2DModel,
            "text_encoder",
            config,
            dtype,
        )

    for index, ((input_path, output_path), mask_path) in enumerate(zip(jobs, masks), start=1):
        print(f"[{index}/{len(jobs)}] {input_path}" + (f" (mask {mask_path})" if mask_path else ""))
        image = Image.open(input_path).convert("RGB")
        mask = load_mask(mask_path, image.size) if mask_path else None
        if mask is not None and mask.getbbox() is None:
            print(f"  mask {mask_path} is empty: copying the input unchanged")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)
            continue
        # Reseed per image so that each result does not depend on the folder contents.
        generator = torch.Generator(device=device).manual_seed(config["seed"])
        model_input = image
        if backend == "flux3-klein":
            # The FLUX 3 pipeline encodes images at their given size, so scale
            # to about one megapixel here as the other pipelines do internally.
            aspect_ratio = image.width / image.height
            width = round((1024 * 1024 * aspect_ratio) ** 0.5 / 16) * 16
            height = round(width / aspect_ratio / 16) * 16
            model_input = image.resize((width, height), Image.Resampling.LANCZOS)
        extra = {"use_kv_cache": config["kv_cache"]} if backend == QWEN_IMAGE21_BACKEND else {}
        if mask is not None:
            extra["mask"] = mask.resize(model_input.size, Image.Resampling.NEAREST)
        result = pipeline.edit(
            model_input,
            config["prompt"],
            generator,
            num_inference_steps=config["num_inference_steps"],
            correction_steps=config["correction_steps"],
            correction_strength=config["correction_strength"],
            **extra,
        )
        # The model runs near one megapixel; restore the input resolution.
        if result.size != image.size:
            result = result.resize(image.size, Image.Resampling.LANCZOS)
        if mask is not None:
            # Undo the VAE round trip and resizing outside the mask.
            result = composite_with_mask(image, result, mask, config["mask_feather"])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.save(output_path)
        print(f"Saved result to {output_path}")
