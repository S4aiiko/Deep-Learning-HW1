from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL import JpegImagePlugin  # noqa: F401

from .utils import load_json


FONT = ImageFont.load_default()
PAGE_SIZE = (1240, 1754)
MARGIN = 70


def _new_page(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    page = Image.new("RGB", PAGE_SIZE, color=(252, 251, 248))
    draw = ImageDraw.Draw(page)
    draw.text((MARGIN, 42), title, fill=(20, 20, 20), font=FONT)
    draw.line((MARGIN, 72, PAGE_SIZE[0] - MARGIN, 72), fill=(80, 80, 80), width=2)
    return page, draw, 110


def _draw_paragraph(
    draw: ImageDraw.ImageDraw,
    text: str,
    y: int,
    width_chars: int = 120,
    line_height: int = 18,
) -> int:
    for line in textwrap.wrap(text, width=width_chars):
        draw.text((MARGIN, y), line, fill=(25, 25, 25), font=FONT)
        y += line_height
    return y + 12


def _paste_scaled(page: Image.Image, image_path: Path, box: tuple[int, int, int, int]) -> None:
    if not image_path.exists():
        return
    image = Image.open(image_path).convert("RGB")
    left, top, right, bottom = box
    image.thumbnail((right - left, bottom - top), Image.Resampling.LANCZOS)
    x = left + (right - left - image.width) // 2
    y = top + (bottom - top - image.height) // 2
    page.paste(image, (x, y))


def _top_confusion_observation(matrix: np.ndarray, class_names: list[str]) -> str:
    if matrix.size == 0:
        return "No confusion-matrix observation is available."
    probe = matrix.copy().astype(np.int64)
    np.fill_diagonal(probe, 0)
    row, col = np.unravel_index(np.argmax(probe), probe.shape)
    count = int(probe[row, col])
    if count == 0:
        return "The test confusion matrix has no off-diagonal errors in the exported run."
    return (
        f"The largest off-diagonal confusion in the exported run is "
        f"{class_names[row]} -> {class_names[col]} ({count} samples). "
        "These mistakes can be inspected together with the error gallery when writing the final discussion."
    )


def build_pdf_report(
    train_dir: str | Path,
    eval_dir: str | Path,
    output_pdf: str | Path,
) -> Path:
    train_dir = Path(train_dir)
    eval_dir = Path(eval_dir)
    history = load_json(train_dir / "history.json")
    manifest = load_json(train_dir / "splits.json")
    metrics = load_json(eval_dir / "test_metrics.json")
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    class_names = list(manifest["class_names"])

    pages: list[Image.Image] = []

    page, draw, y = _new_page("EuroSAT Three-Layer MLP Experiment Report")
    y = _draw_paragraph(
        draw,
        (
            "This report is generated from the exported experiment artifacts. "
            "The classifier is a three-linear-layer MLP trained from scratch with a custom NumPy-based automatic "
            "differentiation engine, SGD, exponential step learning-rate decay, cross-entropy loss, and L2 weight decay."
        ),
        y,
    )
    y = _draw_paragraph(
        draw,
        (
            f"Best validation accuracy: {float(history['best_val_accuracy']):.4f}; "
            f"best epoch: {int(history['best_epoch'])}; "
            f"test accuracy: {float(metrics['accuracy']):.4f}; "
            f"test loss: {float(metrics['loss']):.4f}."
        ),
        y,
    )
    y = _draw_paragraph(
        draw,
        "The exported figures below can be reused directly in the final PDF submission and supplemented with classroom-specific discussion.",
        y,
    )
    _paste_scaled(page, train_dir / "figures" / "loss_curve.png", (MARGIN, y + 20, PAGE_SIZE[0] - MARGIN, 820))
    _paste_scaled(page, train_dir / "figures" / "val_accuracy_curve.png", (MARGIN, 850, PAGE_SIZE[0] - MARGIN, 1460))
    pages.append(page)

    page, draw, y = _new_page("Evaluation and Confusion Matrix")
    y = _draw_paragraph(draw, _top_confusion_observation(matrix, class_names), y)
    _paste_scaled(page, eval_dir / "confusion_matrix.png", (MARGIN, y + 10, PAGE_SIZE[0] - MARGIN, 1260))
    y = 1290
    y = _draw_paragraph(
        draw,
        "Use the confusion matrix to discuss systematic category overlap, such as scenes with similar color, repetitive texture, or elongated linear structures.",
        y,
    )
    pages.append(page)

    page, draw, y = _new_page("Weights and Error Analysis")
    y = _draw_paragraph(
        draw,
        (
            "The first-layer hidden weights are reshaped into RGB image grids. "
            "Inspect whether several filters emphasize green vegetation, blue water, or repeated local intensity patterns."
        ),
        y,
    )
    _paste_scaled(page, train_dir / "figures" / "first_layer_weights.png", (MARGIN, y + 10, PAGE_SIZE[0] - MARGIN, 700))
    y = 740
    y = _draw_paragraph(
        draw,
        (
            "The error gallery below contains misclassified test samples. "
            "When finishing the final report, describe visible causes for confusion in a few representative images."
        ),
        y,
    )
    _paste_scaled(page, eval_dir / "error_gallery.png", (MARGIN, y + 10, PAGE_SIZE[0] - MARGIN, 1500))
    pages.append(page)

    output = Path(output_pdf)
    output.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(output, save_all=True, append_images=pages[1:])
    return output
