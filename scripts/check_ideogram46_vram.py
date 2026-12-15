"""Check that the Ideogram 4.6 dev (nf4) pipeline fits in GPU memory.

Runs one text-removal edit (12 steps, 3 corrected) of a page and reports load
time, edit time, peak VRAM and the peak of the CUDA cache. Without --input the
page is blank and 1024 by 1024 pixels.

Examples (from the repository root):

    python scripts/check_ideogram46_vram.py --low-vram
    python scripts/check_ideogram46_vram.py
    python scripts/check_ideogram46_vram.py --low-vram --steps 4   # quick check
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from structure_preserving_manga_editing.ideogram46 import (  # noqa: E402
    IDEOGRAM46_NUM_INFERENCE_STEPS,
    load_ideogram46_pipeline,
)
from structure_preserving_manga_editing.tasks import IDEOGRAM46_MODEL_ID, TASKS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--low-vram", action="store_true", help="offload each model while it is idle")
    parser.add_argument("--steps", type=int, default=IDEOGRAM46_NUM_INFERENCE_STEPS)
    parser.add_argument("--input", help="page to edit (default: a blank 1024x1024 page)")
    parser.add_argument("--output", default="outputs/check_ideogram46_vram.png")
    args = parser.parse_args()

    config = {"model_id": IDEOGRAM46_MODEL_ID, "low_vram": args.low_vram, "device": "cuda"}
    start = time.time()
    pipeline = load_ideogram46_pipeline(config, torch.bfloat16)
    load_seconds = time.time() - start

    image = Image.open(args.input).convert("RGB") if args.input else Image.new("RGB", (1024, 1024), "white")
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    result = pipeline.edit(
        image,
        TASKS["text-removal"].prompt,
        torch.Generator("cuda").manual_seed(0),
        num_inference_steps=args.steps,
    )
    torch.cuda.synchronize()
    print(
        f"{torch.cuda.get_device_name(0)} | low_vram={args.low_vram} steps={args.steps} | "
        f"load {load_seconds:.0f}s | edit {time.time() - start:.1f}s | "
        f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB | "
        f"peak cache {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB"
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
