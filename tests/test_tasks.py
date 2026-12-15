from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from structure_preserving_manga_editing.cli import (
    build_parser,
    collect_jobs,
    collect_masks,
    composite_with_mask,
    load_mask,
    resolve_config,
)
from structure_preserving_manga_editing.tasks import TASKS


def arguments(task: str) -> argparse.Namespace:
    return argparse.Namespace(
        task=task,
        input=Path("input.png"),
        output=None,
        seed=0,
        device="cuda",
        model_id=None,
        correction_steps=3,
        correction_strength=0.01,
        dry_run=True,
    )


class TaskTests(unittest.TestCase):
    def test_prompts_are_exact(self) -> None:
        self.assertEqual(
            TASKS["text-removal"].prompt,
            "Remove text. Keep everything else unchanged.",
        )
        self.assertEqual(
            TASKS["screentone-synthesis"].prompt,
            "Convert the line art into a finished Japanese black and white monochrome manga image.",
        )

    def test_qwen_models_are_task_specific(self) -> None:
        text = resolve_config("qwen-image-edit", arguments("text-removal"))
        tone = resolve_config("qwen-image-edit", arguments("screentone-synthesis"))
        self.assertEqual(text["model_id"], "Qwen/Qwen-Image-Edit-2509")
        self.assertEqual(tone["model_id"], "Qwen/Qwen-Image-Edit-2511")
        self.assertEqual(text["num_inference_steps"], 40)

    def test_flux_defaults(self) -> None:
        config = resolve_config("flux-kontext", arguments("text-removal"))
        self.assertEqual(config["model_id"], "black-forest-labs/FLUX.1-Kontext-dev")
        self.assertEqual(config["num_inference_steps"], 28)
        self.assertEqual(config["output"], "outputs")

    def test_flux3_klein_defaults(self) -> None:
        config = resolve_config("flux3-klein", arguments("text-removal"))
        self.assertEqual(config["model_id"], "black-forest-labs/flux-3-image-klein")
        self.assertEqual(config["num_inference_steps"], 16)
        self.assertEqual(config["output"], "outputs")

    def test_flux3_fast_defaults_to_four_steps(self) -> None:
        args = arguments("text-removal")
        args.fast = True
        config = resolve_config("flux3-klein", args)
        self.assertTrue(config["fast"])
        self.assertEqual(config["num_inference_steps"], 4)
        args.steps = 8
        self.assertEqual(resolve_config("flux3-klein", args)["num_inference_steps"], 8)

    def test_steps_override_and_validation(self) -> None:
        args = arguments("text-removal")
        args.steps = 10
        self.assertEqual(resolve_config("flux-kontext", args)["num_inference_steps"], 10)
        args.steps = 0
        with self.assertRaises(ValueError):
            resolve_config("flux-kontext", args)

    def test_fast_excludes_low_vram(self) -> None:
        args = arguments("text-removal")
        args.fast, args.low_vram = True, True
        with self.assertRaises(ValueError):
            resolve_config("flux3-klein", args)

    def test_fast_flag_is_flux3_only(self) -> None:
        self.assertTrue(build_parser("flux3-klein").parse_args(["--task", "text-removal", "--input", "a.png", "--fast"]).fast)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            build_parser("flux-kontext").parse_args(["--task", "text-removal", "--input", "a.png", "--fast"])

    def test_only_flux3_uses_its_own_prompt(self) -> None:
        task = TASKS["text-removal"]
        for backend in ("flux-kontext", "qwen-image-edit"):
            self.assertEqual(resolve_config(backend, arguments("text-removal"))["prompt"], task.prompt)
        self.assertEqual(
            resolve_config("flux3-klein", arguments("text-removal"))["prompt"], task.flux3_prompt
        )
        # Tasks without a FLUX 3 prompt fall back to the paper's prompt.
        tone = resolve_config("flux3-klein", arguments("screentone-synthesis"))
        self.assertEqual(tone["prompt"], TASKS["screentone-synthesis"].prompt)

    def test_low_vram_options(self) -> None:
        default = resolve_config("qwen-image-edit", arguments("text-removal"))
        self.assertIsNone(default["transformer_gguf"])
        self.assertFalse(default["low_vram"])

        args = build_parser("qwen-image-edit").parse_args(
            [
                "--task",
                "text-removal",
                "--input",
                "input.png",
                "--transformer-gguf",
                "https://huggingface.co/a/b/blob/main/model.gguf",
                "--low-vram",
            ]
        )
        config = resolve_config("qwen-image-edit", args)
        self.assertEqual(config["transformer_gguf"], "https://huggingface.co/a/b/blob/main/model.gguf")
        self.assertTrue(config["low_vram"])

    def test_input_is_required(self) -> None:
        parser = build_parser("flux-kontext")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--task", "text-removal"])

    def test_absolute_paths_are_rejected(self) -> None:
        parser = build_parser("flux-kontext")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "--task",
                    "text-removal",
                    "--input",
                    str(Path.cwd() / "invalid.png"),
                ]
            )

    def test_missing_input_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.png"
            with self.assertRaises(FileNotFoundError):
                collect_jobs(missing, Path("outputs"))

    def test_existing_input_file_keeps_its_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "input.png"
            image.touch()
            self.assertEqual(
                collect_jobs(image, Path("outputs")),
                [(image, Path("outputs") / "input.png")],
            )

    def test_folder_input_collects_sorted_images(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in ("b.jpg", "a.PNG", "notes.txt"):
                (folder / name).touch()
            (folder / "nested").mkdir()
            self.assertEqual(
                collect_jobs(folder, Path("outputs")),
                [
                    (folder / "a.PNG", Path("outputs") / "a.PNG"),
                    (folder / "b.jpg", Path("outputs") / "b.jpg"),
                ],
            )

    def test_folder_without_images_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                collect_jobs(Path(directory), Path("outputs"))

    def test_mask_flags_are_flux3_only(self) -> None:
        args = build_parser("flux3-klein").parse_args(
            ["--task", "text-removal", "--input", "a.png", "--mask", "m.png", "--mask-feather", "0"]
        )
        config = resolve_config("flux3-klein", args)
        self.assertEqual(config["mask"], "m.png")
        self.assertEqual(config["mask_feather"], 0.0)
        self.assertIsNone(resolve_config("flux3-klein", arguments("text-removal"))["mask"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            build_parser("flux-kontext").parse_args(["--task", "text-removal", "--input", "a.png", "--mask", "m.png"])

    def test_folder_masks_need_the_same_file_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            images, masks = Path(directory) / "images", Path(directory) / "masks"
            images.mkdir()
            masks.mkdir()
            for name in ("a.jpg", "b.png"):
                (images / name).touch()
            (masks / "a.jpg").touch()
            (masks / "b.jpg").touch()  # another extension does not count
            jobs = collect_jobs(images, Path("outputs"))
            self.assertEqual(collect_masks(images, jobs, None), [None, None])
            with self.assertRaisesRegex(FileNotFoundError, "b.png"):
                collect_masks(images, jobs, masks)
            (masks / "b.png").touch()
            self.assertEqual(collect_masks(images, jobs, masks), [masks / "a.jpg", masks / "b.png"])
            # A folder input needs a mask folder, and the folders must differ.
            with self.assertRaises(FileNotFoundError):
                collect_masks(images, jobs, masks / "a.jpg")
            with self.assertRaises(ValueError):
                collect_masks(images, jobs, images)

    def test_file_input_needs_a_mask_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image, mask = Path(directory) / "a.png", Path(directory) / "mask.png"
            image.touch()
            mask.touch()
            jobs = collect_jobs(image, Path("outputs"))
            self.assertEqual(collect_masks(image, jobs, mask), [mask])
            with self.assertRaises(FileNotFoundError):
                collect_masks(image, jobs, Path(directory))

    def test_load_mask_and_composite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            opaque = Image.new("RGBA", (4, 2), (0, 0, 0, 255))
            opaque.putpixel((0, 0), (255, 255, 255, 255))
            opaque.save(path)
            mask = load_mask(path, (8, 4))
            self.assertEqual(mask.size, (8, 4))
            self.assertEqual(mask.getbbox(), (0, 0, 2, 2))

            layer = Image.new("RGBA", (4, 2), (0, 0, 0, 0))
            layer.putpixel((3, 1), (255, 0, 0, 255))
            layer.save(path)
            self.assertEqual(load_mask(path, (4, 2)).getbbox(), (3, 1, 4, 2))

        original = Image.new("RGB", (8, 4), (10, 10, 10))
        edited = Image.new("RGB", (8, 4), (200, 200, 200))
        result = composite_with_mask(original, edited, mask, feather=0)
        self.assertEqual(result.getpixel((0, 0)), (200, 200, 200))
        self.assertEqual(result.getpixel((7, 3)), (10, 10, 10))

    def test_output_cannot_overwrite_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "input.png"
            image.touch()
            with self.assertRaises(ValueError):
                collect_jobs(image, Path(directory))


if __name__ == "__main__":
    unittest.main()
