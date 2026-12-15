# Inference-time Trajectory Optimization for Structure-Preserving Manga Image Editing

[![arXiv](https://img.shields.io/badge/arXiv-2603.27790-b31b1b.svg)](https://arxiv.org/abs/2603.27790)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Official implementation of [**Inference-time Trajectory Optimization for
Structure-Preserving Manga Image Editing**](https://arxiv.org/abs/2603.27790).

## Overview

Pretrained image-editing models can unintentionally alter the structure and
appearance of manga images. This repository implements a training-free sampler
correction that encourages an edit trajectory to reconstruct its input under
an empty prompt. The method:

- changes only the inference trajectory and does not update model parameters;
- adds the empty-prompt prediction as a batched model input during early steps;
- supports FLUX.1 Kontext and Qwen Image Edit; and
- is demonstrated on text removal and screentone synthesis.

No manga images, model weights, or font files are distributed in this
repository.

## Installation

Python 3.11 and a CUDA-capable PyTorch installation are recommended. From the
repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The tested package versions are pinned in `requirements.txt`.

## Model Access

Authenticate with Hugging Face before running the demos:

```bash
hf auth login
```

The default checkpoints are:

- [FLUX.1 Kontext [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
  for both tasks;
- [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509)
  for text removal; and
- [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
  for screentone synthesis.

FLUX.1 Kontext [dev] is gated and requires accepting its access conditions.
Its model weights are subject to the FLUX.1 [dev] Non-Commercial License.
Qwen Image Edit 2509 and 2511 are provided under Apache License 2.0. Always
review the current model cards and terms before use.

## Demo

Run all commands from the repository root. Input and output paths must be
relative to this directory. `--input` accepts a single image or a folder, in
which case every `.png`, `.jpg`, `.jpeg`, `.webp` and `.bmp` image directly
inside it is edited with one model load. Inputs are converted to RGB and
processed at about one megapixel with their aspect ratio preserved; a square
input is processed at 1024-by-1024 pixels as in the paper. Each result is
resized back to the size of its input.

Text removal with FLUX.1 Kontext:

```bash
python demo_flux_kontext.py \
  --task text-removal \
  --input path/to/input.png
```

Screentone synthesis with FLUX.1 Kontext:

```bash
python demo_flux_kontext.py \
  --task screentone-synthesis \
  --input path/to/line_art.png
```

Text removal with Qwen Image Edit 2509:

```bash
python demo_qwen_image_edit.py \
  --task text-removal \
  --input path/to/input.png
```

Screentone synthesis with Qwen Image Edit 2511:

```bash
python demo_qwen_image_edit.py \
  --task screentone-synthesis \
  --input path/to/line_art.png
```

Results are written to the `outputs/` folder under the same file names as
their inputs. The task selects the exact experimental prompt, Qwen checkpoint,
and number of inference steps. Both demos also accept:

```text
--output RELATIVE_FOLDER
--seed INTEGER
--device DEVICE
--model-id MODEL_ID
--correction-steps INTEGER
--correction-strength FLOAT
```

Use `--dry-run` to validate and print the resolved configuration without
loading a model:

```bash
python demo_flux_kontext.py \
  --task text-removal \
  --input path/to/input.png \
  --dry-run
```

The default prompts are:

```text
Text removal:
Remove text. Keep everything else unchanged.

Screentone synthesis:
Convert the line art into a finished Japanese black and white monochrome manga image.
```

### Run Quantized Model on Consumer GPU

The full-precision checkpoints need far more VRAMs. 
Two optional flags reduce memory use: `--transformer-gguf` replaces the transformer with a GGUF-quantized one, 
and `--low-vram` loads the text encoder in 4-bit NF4,
keeps the transformer weights in CPU memory and streams them to the GPU layer by layer, 
and offloads the other models while they are idle. 
The transformer therefore needs CPU RAM rather than VRAM. 
Install the extra dependencies first:

```bash
python -m pip install gguf bitsandbytes
```

FLUX.1 Kontext with a Q4_K_S transformer (6.8 GB) fits comfortably:

```bash
python demo_flux_kontext.py \
  --task text-removal \
  --input path/to/input.png \
  --transformer-gguf https://huggingface.co/QuantStack/FLUX.1-Kontext-dev-GGUF/blob/main/flux1-kontext-dev-Q4_K_S.gguf \
  --low-vram
```

For Qwen Image Edit, pick the GGUF that matches the task's checkpoint. 
Q4_K_M needs about 13 GB of free CPU RAM; use Q3_K_S if RAM is short:

```bash
python demo_qwen_image_edit.py \
  --task text-removal \
  --input path/to/input.png \
  --transformer-gguf https://huggingface.co/QuantStack/Qwen-Image-Edit-2509-GGUF/blob/main/Qwen-Image-Edit-2509-Q4_K_M.gguf \
  --low-vram

python demo_qwen_image_edit.py \
  --task screentone-synthesis \
  --input path/to/line_art.png \
  --transformer-gguf https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/blob/main/qwen-image-edit-2511-Q4_K_M.gguf \
  --low-vram
```

Quantized results may differ from those reported in the paper.

## FLUX 3 Image Klein

[FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein)
is a 5.6B step-distilled editing model (16 steps, no guidance). 
It is a flow-map model: 
each transformer call also receives the time the step jumps to. 
During the correction steps, the empty-prompt branch jumps straight to the terminal time, 
which is the one-step reconstruction Algorithm 1 uses. 
The edit branch keeps the regular next-step target.

The pipeline loads the official text encoder, Qwen3-VL-4B-Instruct (`text_encoder/`, 8.9 GB), 
together with the transformer and the VAE. 
Each batch encodes its task prompt and the empty prompt `""` once. 
The recommended prompt upsampler, a Qwen3.5-9B fine-tune, is not integrated; 
the paper's exact task prompts are used without upsampling.

FLUX 3 needs a newer Diffusers than the pinned paper environment, 
so it uses its own conda environment, `spme`, which it shares with the Qwen-Image 2.1
backend:

```bash
conda env create -f environment.yml
conda activate spme
python scripts/download_flux3_weights.py
```

The download script fetches the BFL text encoder, transformer and VAE and the Q8_0 GGUF. 
It and the commands below also work on Windows 11 (Anaconda Prompt). 
In PowerShell, put each command on one line instead of using `\` line continuations.

The FLUX 3 Image Klein weights are released under the FLUX Kommunity License
(non-commercial use, with a commercial-output exception for Qualifying Users).
Accept the access conditions on the model page first.

### Quantized Transformers for Consumer GPU (tested on RTX 4070)

| Transformer | Size | Runs on RTX 4070 | Notes |
| --- | --- | --- | --- |
| BF16 (official) | 11.1 GB | with `--low-vram` only | streamed from CPU RAM |
| [unsloth Q8_0 GGUF](https://huggingface.co/unsloth/flux-3-image-klein-GGUF) | 6.1 GB | yes | recommended default |
| [unsloth Q4_K_M GGUF](https://huggingface.co/unsloth/flux-3-image-klein-GGUF) | 3.7 GB | yes | more headroom, lower quality |
| BFL `variants/fp8r` | 6.3 GB | hardware yes | BFL's own format; no Diffusers loader |
| BFL `variants/nvfp4` | 5.3 GB | no | needs a Blackwell GPU |

Other GGUF builds exist (for example `leejet/flux-3-image-klein-GGUF`), 
as do Nunchaku SVDQuant and ComfyUI INT8 builds. 
Only the unsloth GGUFs were tested with this code.

```bash
python demo_flux3_klein.py \
  --task text-removal \
  --input path/to/folder \
  --transformer-gguf https://huggingface.co/unsloth/flux-3-image-klein-GGUF/blob/main/flux-3-image-klein-Q8_0.gguf \
  --low-vram
```

`--low-vram` streams the text encoder and the transformer from CPU memory,
which needs about 16 GB of free system RAM with the Q8_0 transformer. 
Without it, all models sit on the GPU. 
On an RTX 4070 12 GB under Windows 11, for example, 
this command edited a 900-by-1300 and a 1024-by-1024 page in about 130 s in total, 
including model loading, with either the Q8_0 or the Q4_K_M transformer. 
The peak allocation was 4.1 GiB and the CUDA cache peaked at 7.3 GiB. 
Like the other backends, FLUX 3 processes each input at about one megapixel and resizes the result back to the input size.

For text removal, FLUX 3 uses a more explicit prompt than the paper's (`flux3_prompt` in `tasks.py`). 
With the short prompt "Remove text. Keep everything else unchanged.", 
it guesses what counts as text and removed only some lettering, or whole balloons, depending on the seed. 
The other backends keep the paper's prompts. 
Results still vary with `--seed`: on the test pages
the explicit prompt removed all lettering in every run, 
but sometimes also erased hatching or a balloon, so try a couple of seeds.

The correction defaults (3 steps, strength 0.01) are kept from FLUX.1 Kontext.
On the 16-step FLUX 3 schedule they have no visible effect. 
Strength 0.1 cancels the edit, 
and values in between change which elements get edited rather than keeping the structure.

### Fast mode (`--fast`, RTX 40 series or newer)

At 1024 by 1024 pixels, each transformer call costs about 120 TFLOP, so
`--low-vram` is limited by compute rather than by streaming the weights.
`--fast` reduces that cost and keeps every model on the GPU:

- the transformer stays on the GPU with FP8 weights (from the GGUF, about
  5.8 GiB) and FP8 tensor-core matmuls, about twice the bf16 matmul rate on
  Ada;
- attention uses the cuDNN kernel (this PyTorch build for Windows has no
  FlashAttention), about 1.8 times faster than the default kernel;
- the prompt embeddings are cached under `.cache/flux3_prompt_embeds/`, so the
  8.9 GB text encoder is loaded only the first time a prompt is used;
- the VAE runs in bf16, the two branches of a corrected step run one after the
  other, and the peak stays near 8 GiB allocated (Windows pages VRAM to system
  memory beyond that, which slows every step); and
- the default is 4 steps instead of 16. `--steps` sets another count.

```bash
python demo_flux3_klein.py --task text-removal --input path/to/folder --transformer-gguf https://huggingface.co/unsloth/flux-3-image-klein-GGUF/blob/main/flux-3-image-klein-Q8_0.gguf --fast
```

Measured on an RTX 4070 12 GB under Windows 11 with the Q8_0 GGUF on one
1024-by-1024 page. Other desktop applications used about 2 GB of VRAM, and
the times vary by about 20% between runs:

| Mode | Steps / correction steps | Per page (model loaded) | 1 page incl. loading | 4 pages incl. loading |
| --- | --- | --- | --- | --- |
| `--low-vram` | 16 / 3 | 51–59 s | 76 s | 260 s |
| `--fast` | 16 / 3 | 37 s | | |
| `--fast` | 8 / 3 | 22 s | | |
| `--fast` (default) | 4 / 3 | 14–21 s | 33–35 s (44 s on first use of a prompt) | 97 s |
| `--fast --correction-steps 1` | 4 / 1 | 14–16 s | | |
| `--fast --steps 1 --correction-steps 1` | 1 / 1 | 6 s | | |

At 16 steps, `--fast` matches `--low-vram` to 40 dB PSNR. FP8 changes the
result very little; fewer steps change it more. On the test page, 4 and
8 steps removed all of the lettering and kept the characters' eyes, which the
16-step run erased. With 1 or 2 steps, faint traces of a sound effect
remained. Check the step count on your own pages.

FP8 needs compute capability 8.9 (Ada, RTX 40 series) or newer. On older
GPUs, `--fast` keeps the transformer in bf16, which does not fit 12 GB.

### Limiting the edit to a region (`--mask`)

`--mask` takes a mask image in which white marks the area FLUX 3 may change
and black the area it must keep. A PNG with transparency also works: its
opaque pixels are editable. For an image `--input`, pass a mask image. For a
folder `--input`, pass a separate mask folder that holds, for every image, a
mask with the same file name, extension and case included
(`pages/page01.jpg` -> `masks/page01.jpg`). If any mask is missing, the run
stops before loading the model and lists the images without one. A mask with
a different size is resized to its image.

```bash
python demo_flux3_klein.py --task text-removal --input page.png --mask page_mask.png --fast --transformer-gguf https://huggingface.co/unsloth/flux-3-image-klein-GGUF/blob/main/flux-3-image-klein-Q8_0.gguf
```

The mask works at two levels:

- During sampling, after each step, the latent tokens outside the mask are
  reset to the input latents noised to the next flow time, so the last step
  leaves them equal to the input. The model still sees the whole page and
  blends the edit into its surroundings. A token is editable when any pixel of
  its 16-by-16 patch is, so the generated area extends up to 16 px past the
  mask edge.
- After decoding, the result is pasted onto the input image through the
  full-resolution mask, so the pixels outside the mask are exactly those of
  the input, without the VAE round trip or the resize to one megapixel.
  `--mask-feather` (default 2 px) blurs the seam; 0 gives a hard edge.

## Qwen-Image 2.1 (chatrlabs quantized transformer)

The `qwen-image-2.1` backend (`demo_qwen_image21.py`) runs Algorithm 1 on
[Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1). 
Its transformer is replaced by the GGUF build of
[chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized),
a community rank-128 LoRA merge into the 7B Qwen-Image 2.1 transformer. 
The text encoder (Qwen3-VL-8B, 17.5 GB), processor and VAE come from the base repository.
The base BF16 transformer (14 GB) is never downloaded.

Sampling follows the model card: 35 steps and true CFG 5.0. 
The empty-prompt branch is both the CFG negative and the Algorithm 1 reconstruction velocity.
Diffusers encodes `""` as `" "`, which is the negative prompt the card recommends. 
Both prompts run in one batch. 
The paper's task prompts and the correction defaults (3 steps, strength 0.01) are unchanged.

It uses the same `spme` conda environment as FLUX 3 (`environment.yml`, which includes `bitsandbytes`):

```bash
conda env create -f environment.yml
conda activate spme
python scripts/download_qwen21_weights.py              # base components + Q8_0 (~27 GB)
```

The Q8_0 GGUF is the default transformer. 
Pass `--transformer-gguf` to use another build, for example
`https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/blob/main/qwen-image-2.1-step90000-Q5_K_M.gguf`.
On a low VRAM GPU, always pass `--low-vram`. 
It loads the text encoder in NF4, streams the transformer from CPU memory, 
and offloads the text encoder and the VAE while they are idle. Without it, the 17.5 GB text encoder alone does not
fit.

```bash
python demo_qwen_image21.py --task text-removal --input path/to/folder --low-vram
python demo_qwen_image21.py --task screentone-synthesis --input path/to/line_art.png --low-vram
```

`--kv-cache` caches the keys and values of the text and condition-image tokens after the first step, 
so later steps only recompute the target tokens. 
It is faster, but the cache holds K/V for 32 blocks × 2 branches and needs several extra GB of VRAM. 
It is therefore off by default.

Measured on an RTX 4070 12 GB under Windows 11 with
`scripts/check_qwen21_vram.py`. 
The run used `--low-vram`, the Q8_0 GGUF and no KV cache, and edited one 1024-by-1024 page:

| Steps | Load | Edit | Peak allocated | Peak CUDA cache |
| --- | --- | --- | --- | --- |
| 4 (quick check) | 23 s | 124 s | 7.46 GiB | 8.42 GiB |
| 35 (default) | 25 s | 332 s | 7.46 GiB | 8.42 GiB |

Each step takes about 6.6 s. 
The fixed cost of about 100 s is mostly the NF4 Qwen3-VL-8B text encoder reading the page, plus the VAE. 
The peak does not grow with the number of steps. 
The smaller Q5_K_M and Q4_K_M builds were not measured.

The chatrlabs weights are released under the **Qwen Research License Agreement** (non-commercial research and evaluation only). 
The checkpoint is an "uncensored" fine-tune and ships without a prompt filter or output safety checker. 
Review both model cards before use. 
Quantized results may differ from the paper's.

## Ideogram 4.6 dev (nf4)

The `ideogram-4.6` backend (`demo_ideogram4p6.py`) runs Algorithm 1 on
[Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4), using
the nf4 checkpoint (`ideogram-ai/Ideogram-4.6-dev-nf4`, about 11 GB downloaded):
a 9B transformer and the Qwen3-VL text encoder, both in bitsandbytes NF4.

The checkpoint is **gated**. Accept its license on the model page, then set
`HF_TOKEN` (or run `hf auth login`).

The model samples in 12 steps without classifier-free guidance, so the edit costs
one transformer pass per step. During the first `--correction-steps` steps an
empty-prompt pass is batched alongside it for the Algorithm 1 reconstruction
velocity. Both passes see the page as a reference image. The page is processed
at about one megapixel (both sides multiples of 32) and resized back. The
paper's task prompts and correction defaults (3 steps, strength 0.01) are
unchanged. With 12 steps, though, those 3 corrected steps are a quarter of the
trajectory.

`Ideogram46Pipeline` is only in Diffusers `main`, so this backend has its own
environment, with Diffusers pinned to a commit:

```bash
conda env create -f environment-ideogram46.yml
conda activate spme-ideogram46
python demo_ideogram4p6.py --task text-removal --input path/to/page.png --low-vram
python demo_ideogram4p6.py --task screentone-synthesis --input path/to/folder --low-vram
```

The nf4 repository stores the transformer in Ideogram's original layout, with
fused `attention.qkv` and `attention.o` projections and no
`quantization_config`, which Diffusers cannot load. On the first run, the
backend converts it to the Diffusers layout under `.cache/ideogram46/` (5.3 GB).
It splits the fused NF4 weights without dequantizing them. On a 12 GB GPU, pass
`--low-vram`, which keeps each model in CPU memory while it is idle. Without it,
the text encoder and the transformer (4.7 GB and 4.8 GB in NF4) stay on the GPU
together.

The transformer normalizes and projects the text features at every position of
the sequence (1.1 GB per prompt at one megapixel) and at every step. The backend
projects the text tokens once instead and gives the transformer the result. The
velocities are the same.

Measured on an RTX 4070 12 GB under Windows 11 with
`scripts/check_ideogram46_vram.py --low-vram`, editing one 1024-by-1024 page
(text removal, 3 corrected steps):

| Steps | Load | Edit | Peak allocated | Peak CUDA cache |
| --- | --- | --- | --- | --- |
| 4 (quick check) | 11 s | 26 s | 8.87 GiB | 9.17 GiB |
| 12 (default) | 11 s | 50 s | 8.87 GiB | 9.17 GiB |

The peak is while the text encoder reads the page, so it does not grow with the
number of steps. The first run also spends about a minute on the conversion.

The Ideogram 4.6 weights are released under the **Ideogram 4.6 Non-Commercial
License**. Review the model card before use.

## Dataset Reproduction

The demos above operate on user-provided images. 
This section is a separate, optional procedure for reconstructing the two experimental datasets from Manga109-s. 
Dataset preparation is not required to run a demo.

### Prepare Manga109-s

Download [Manga109-s](https://manga109.github.io/manga109-project-website/en/)
manually and arrange it as follows:

```text
data/Manga109s/
  annotations/
    TITLE.xml
  images/
    TITLE/
      000.jpg
      ...
```

Manga109-s is not included here and remains subject to its own terms. 
In particular, do not commit derived manga crops to this repository.

All preprocessing commands use sorted input order. 
Synthetic text placement and font selection use seed 0 by default.

### Text-removal dataset

1. Extract candidate crops that do not overlap Manga109-s `text` boxes:

   ```bash
   python preprocessing/text_removal/extract_clean_patches.py
   ```

2. Inspect candidates and mark crops that still contain text:

   ```bash
   python preprocessing/text_removal/annotate_text_presence.py --start-unlabeled
   ```

   In the browser, Up marks “has text,” Down marks “no text,” Left and Right
   navigate, and `S` saves.

3. Copy the accepted text-free crops:

   ```bash
   python preprocessing/text_removal/select_no_text.py
   ```

4. Download the 24 fonts listed in
   `preprocessing/text_removal/fonts.txt`:

   ```bash
   python preprocessing/text_removal/download_fonts.py
   ```

5. Render synthetic vertical text and its exact pixel mask:

   ```bash
   python preprocessing/text_removal/render_synthetic_text.py \
     --save-mask \
     --mask-dir data/derived/text_removal/masks
   ```

Manual inspection produced 3,204 accepted crops in the paper. Reproducing the
exact count requires applying the same human acceptance criterion.

### Screentone-synthesis dataset

The six experiment titles are listed in
`preprocessing/screentone_synthesis/titles.txt`.

1. Extract body bounding boxes from those titles:

   ```bash
   python preprocessing/screentone_synthesis/extract_body_patches.py
   ```

2. Convert the finished crops to structural line images:

   ```bash
   python preprocessing/screentone_synthesis/extract_line_art.py
   ```

The crop settings produce 1,355 pairs. The second command downloads
[p1atdev/MangaLineExtraction-hf](https://huggingface.co/p1atdev/MangaLineExtraction-hf)
through Transformers and executes its remote model code. 
Review that code and its MIT License before setting `trust_remote_code=True`.

## Testing

Run the lightweight CPU test suite with:

```bash
python -m unittest discover -s tests -v
```

Validate all four task configurations with any local image:

```bash
python demo_flux_kontext.py --task text-removal --input path/to/input.png --dry-run
python demo_flux_kontext.py --task screentone-synthesis --input path/to/input.png --dry-run
python demo_qwen_image_edit.py --task text-removal --input path/to/input.png --dry-run
python demo_qwen_image_edit.py --task screentone-synthesis --input path/to/input.png --dry-run
```

The FLUX 3 and Qwen-Image 2.1 tests (`tests/test_flux3_klein.py`,
`tests/test_qwen_image21.py`) need the `spme` environment (`environment.yml`).
They run tiny, randomly initialized transformers and VAEs on the CPU, so no
weights are downloaded. The Ideogram 4.6 tests (`tests/test_ideogram46.py`) do
the same in the `spme-ideogram46` environment and are skipped elsewhere. One of
them checks the NF4 weight split on a GPU when there is one.

## Citation

If this work is useful in your research, please cite:

```bibtex
@misc{furuta2026inference,
  title         = {Inference-time Trajectory Optimization for Structure-Preserving Manga Image Editing},
  author        = {Ryosuke Furuta},
  year          = {2026},
  eprint        = {2603.27790},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2603.27790}
}
```

## Third-party Components

This repository uses Diffusers and externally downloaded model and font
resources. Their licenses are independent of this repository's license. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for source links and
applicable terms.

## License

The original code in this repository is released under the
[Apache License 2.0](LICENSE). This license does not apply to pretrained model
weights, Manga109-s, downloaded fonts, or other third-party materials.

## Acknowledgements

The initial implementation was developed based on the
[FlowChef codebase](https://github.com/FlowChef/FlowChef). We thank the
FlowChef authors for making their work available.
