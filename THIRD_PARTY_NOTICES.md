# Third-Party Notices

The Apache License 2.0 in this repository covers only the original project
code and the project's modifications to permissively licensed source. It does
not change the terms of dependencies, downloaded models, datasets, or fonts.
No model weights, Manga109-s images, or font binaries are distributed here.

## Hugging Face Diffusers

The model-specific sampler integrations in
`structure_preserving_manga_editing/flux_kontext.py`,
`structure_preserving_manga_editing/flux3_klein.py`,
`structure_preserving_manga_editing/qwen_image_edit.py`,
`structure_preserving_manga_editing/qwen_image21.py`, and
`structure_preserving_manga_editing/ideogram46.py` are modified from the
corresponding Hugging Face Diffusers pipelines.

- Source: <https://github.com/huggingface/diffusers>
- License: Apache License 2.0
- License text: <https://github.com/huggingface/diffusers/blob/main/LICENSE>
- FLUX pipeline copyright: Copyright 2025 Black Forest Labs and The
  HuggingFace Team. All rights reserved.
- Qwen Image pipeline copyright: Copyright 2025 Qwen-Image Team and The
  HuggingFace Team. All rights reserved.
- Ideogram 4.6 pipeline copyright: Copyright 2026 Ideogram AI and The
  HuggingFace Team. All rights reserved.

The required copyright and license notices are retained in the modified files.

## Pretrained Models

The following checkpoints are downloaded separately at runtime:

- `black-forest-labs/FLUX.1-Kontext-dev`
  - Model card: <https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev>
  - Terms: FLUX.1 [dev] Non-Commercial License
- `black-forest-labs/flux-3-image-klein` (transformer and VAE only; its
  bundled Qwen3-VL-4B-Instruct text encoder is not downloaded)
  - Model card: <https://huggingface.co/black-forest-labs/flux-3-image-klein>
  - Terms: FLUX Kommunity License
- `unsloth/flux-3-image-klein-GGUF` (optional quantized transformer)
  - Model card: <https://huggingface.co/unsloth/flux-3-image-klein-GGUF>
  - Terms: those of the FLUX 3 Image Klein weights it is derived from
- `Qwen/Qwen-Image-Edit-2509`
  - Model card: <https://huggingface.co/Qwen/Qwen-Image-Edit-2509>
  - License: Apache License 2.0
- `Qwen/Qwen-Image-Edit-2511`
  - Model card: <https://huggingface.co/Qwen/Qwen-Image-Edit-2511>
  - License: Apache License 2.0
- `Qwen/Qwen-Image-2.1` (text encoder, processor, VAE and scheduler; the
  BF16 transformer is not downloaded)
  - Model card: <https://huggingface.co/Qwen/Qwen-Image-2.1>
  - Terms: those published with the checkpoint
- `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized` (quantized transformer
  of the `qwen-image-2.1` backend; a community LoRA merge into Qwen-Image 2.1)
  - Model card:
    <https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized>
  - Terms: Qwen Research License Agreement (non-commercial research and
    evaluation only)
- `ideogram-ai/Ideogram-4.6-dev-nf4` (gated; NF4 transformer, text encoder,
  tokenizer, VAE and scheduler of the `ideogram-4.6` backend; the transformer
  is converted locally to the Diffusers layout and is not redistributed)
  - Model card: <https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4>
  - Terms: Ideogram 4.6 Non-Commercial License

Users are responsible for reviewing and complying with the current terms
published with each checkpoint.

## Manga Line Extraction

The optional screentone preprocessing script downloads and executes
`p1atdev/MangaLineExtraction-hf` with Transformers remote-code loading.

- Source and model card:
  <https://huggingface.co/p1atdev/MangaLineExtraction-hf>
- License: MIT

The external model source and weights are not included in this repository.

## Fonts

`preprocessing/text_removal/download_fonts.py` downloads fonts from:

- Google Fonts: <https://github.com/google/fonts>
- Noto CJK: <https://github.com/notofonts/noto-cjk>

The selected Google Fonts are provided under either the SIL Open Font License
1.1 or Apache License 2.0, as identified by their upstream directories. Noto
CJK fonts are provided under the SIL Open Font License 1.1. Font binaries and
their license files are not distributed in this repository; users must review
the upstream license files when downloading them.

## Manga109-s

The preprocessing scripts expect users to obtain Manga109-s separately.

- Dataset website and terms:
  <https://manga109.github.io/manga109-project-website/en/>

Manga109-s and crops derived from it are not included in this repository.
