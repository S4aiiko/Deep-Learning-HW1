from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import load_image
from .model import MLPClassifier
from .utils import ensure_dir


FONT = ImageFont.load_default()


def _draw_axes(draw: ImageDraw.ImageDraw, bounds: tuple[int, int, int, int], title: str) -> None:
    left, top, right, bottom = bounds
    draw.rectangle(bounds, outline=(40, 40, 40), width=2)
    draw.text((left, top - 18), title, fill=(20, 20, 20), font=FONT)
    draw.line((left, bottom, right, bottom), fill=(40, 40, 40), width=2)
    draw.line((left, top, left, bottom), fill=(40, 40, 40), width=2)


def _scale_points(
    values: list[float],
    bounds: tuple[int, int, int, int],
    y_min: float | None = None,
    y_max: float | None = None,
) -> list[tuple[int, int]]:
    left, top, right, bottom = bounds
    if not values:
        return []
    y_min = min(values) if y_min is None else y_min
    y_max = max(values) if y_max is None else y_max
    if np.isclose(y_min, y_max):
        y_max = y_min + 1.0
    x_span = max(right - left, 1)
    y_span = max(bottom - top, 1)
    points = []
    for idx, value in enumerate(values):
        x = left + int(idx * x_span / max(len(values) - 1, 1))
        normalized = (value - y_min) / (y_max - y_min)
        y = bottom - int(normalized * y_span)
        points.append((x, y))
    return points


def _format_tick(value: float, as_percent: bool = False) -> str:
    if as_percent:
        return f"{value * 100:.0f}%"
    if abs(value) >= 10:
        return f"{value:.0f}"
    return f"{value:.2f}"


def _draw_line_chart(
    image: Image.Image,
    title: str,
    bounds: tuple[int, int, int, int],
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    y_min: float,
    y_max: float,
    y_label: str,
    x_label: str = "Epoch",
    y_as_percent: bool = False,
) -> None:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = bounds
    draw.text((left, 22), title, fill=(18, 18, 18), font=FONT)
    draw.rectangle(bounds, outline=(35, 35, 35), width=2)

    y_ticks = np.linspace(y_min, y_max, 6)
    for tick in y_ticks:
        normalized = (tick - y_min) / max(y_max - y_min, 1e-8)
        y = bottom - int(normalized * (bottom - top))
        draw.line((left, y, right, y), fill=(218, 218, 214), width=1)
        draw.line((left - 5, y, left, y), fill=(35, 35, 35), width=2)
        label = _format_tick(float(tick), as_percent=y_as_percent)
        draw.text((left - 54, y - 6), label, fill=(35, 35, 35), font=FONT)

    epochs = max((len(values) for _, values, _ in series), default=0)
    if epochs > 0:
        if epochs <= 8:
            x_ticks = list(range(1, epochs + 1))
        else:
            step = max(1, int(np.ceil(epochs / 5)))
            x_ticks = list(range(1, epochs + 1, step))
            if x_ticks[-1] != epochs:
                x_ticks.append(epochs)

        for epoch in x_ticks:
            x = left + int((epoch - 1) * (right - left) / max(epochs - 1, 1))
            draw.line((x, bottom, x, bottom + 5), fill=(35, 35, 35), width=2)
            draw.text((x - 6, bottom + 12), str(epoch), fill=(35, 35, 35), font=FONT)

    draw.text(((left + right) // 2 - 18, bottom + 38), x_label, fill=(35, 35, 35), font=FONT)
    draw.text((16, (top + bottom) // 2), y_label, fill=(35, 35, 35), font=FONT)

    for label, values, color in series:
        points = _scale_points(values, bounds, y_min=y_min, y_max=y_max)
        if len(points) >= 2:
            draw.line(points, fill=color, width=3)
        for point in points:
            x, y = point
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline=(255, 255, 255))

    legend_x = left + 8
    legend_y = top + 10
    for label, _, color in series:
        draw.rectangle((legend_x, legend_y + 3, legend_x + 18, legend_y + 12), fill=color)
        draw.text((legend_x + 26, legend_y), label, fill=(20, 20, 20), font=FONT)
        legend_x += 150


def draw_history_curves(history: dict[str, object], output_dir: str | Path) -> tuple[Path, Path]:
    output = ensure_dir(output_dir)
    train_loss = [float(v) for v in history["train_loss"]]
    val_loss = [float(v) for v in history["val_loss"]]
    val_acc = [float(v) for v in history["val_accuracy"]]

    loss_img = Image.new("RGB", (960, 540), color=(248, 248, 245))
    loss_bounds = (92, 62, 910, 440)
    raw_min = min(train_loss + val_loss)
    raw_max = max(train_loss + val_loss)
    padding = max((raw_max - raw_min) * 0.08, 0.05)
    y_min = max(0.0, raw_min - padding)
    y_max = raw_max + padding
    _draw_line_chart(
        loss_img,
        title="Figure 2. Training and Validation Loss",
        bounds=loss_bounds,
        series=[
            ("Train Loss", train_loss, (32, 122, 180)),
            ("Validation Loss", val_loss, (205, 76, 51)),
        ],
        y_min=y_min,
        y_max=y_max,
        y_label="Loss",
    )
    loss_path = output / "loss_curve.png"
    loss_img.save(loss_path)

    acc_img = Image.new("RGB", (960, 540), color=(248, 248, 245))
    acc_bounds = (92, 62, 910, 440)
    acc_min = max(0.0, min(val_acc) - 0.05)
    acc_max = min(1.0, max(val_acc) + 0.05)
    _draw_line_chart(
        acc_img,
        title="Figure 3. Validation Accuracy",
        bounds=acc_bounds,
        series=[("Validation Accuracy", val_acc, (37, 133, 89))],
        y_min=acc_min,
        y_max=acc_max,
        y_label="Accuracy",
        y_as_percent=True,
    )
    acc_path = output / "val_accuracy_curve.png"
    acc_img.save(acc_path)
    return loss_path, acc_path


def draw_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
) -> Path:
    matrix = np.asarray(matrix, dtype=np.float32)
    size = 920
    margin_left = 220
    margin_top = 120
    cell = max(38, (size - margin_left - 40) // max(len(class_names), 1))
    width = margin_left + cell * len(class_names) + 40
    height = margin_top + cell * len(class_names) + 60
    image = Image.new("RGB", (width, height), color=(250, 249, 246))
    draw = ImageDraw.Draw(image)
    max_value = float(matrix.max()) if matrix.size else 1.0
    max_value = max(max_value, 1.0)

    draw.text((margin_left, 30), "Predicted Class", fill=(25, 25, 25), font=FONT)
    draw.text((20, margin_top - 26), "True Class", fill=(25, 25, 25), font=FONT)

    for i, name in enumerate(class_names):
        y = margin_top + i * cell + cell // 3
        draw.text((10, y), name[:22], fill=(25, 25, 25), font=FONT)
        x = margin_left + i * cell
        draw.text((x, margin_top - 18), name[:8], fill=(25, 25, 25), font=FONT)

    for row in range(len(class_names)):
        for col in range(len(class_names)):
            value = matrix[row, col]
            intensity = int(245 - 180 * (value / max_value))
            color = (intensity, intensity + 8, 247)
            left = margin_left + col * cell
            top = margin_top + row * cell
            draw.rectangle((left, top, left + cell, top + cell), fill=color, outline=(120, 120, 120))
            draw.text(
                (left + 6, top + cell // 3),
                str(int(value)),
                fill=(20, 20, 20),
                font=FONT,
            )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    return output


def save_confusion_matrix_csv(matrix: np.ndarray, class_names: list[str], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        handle.write("," + ",".join(class_names) + "\n")
        for name, row in zip(class_names, matrix.tolist()):
            handle.write(name + "," + ",".join(str(int(value)) for value in row) + "\n")
    return output


def visualize_first_layer_weights(
    model: MLPClassifier,
    image_size: int,
    output_path: str | Path,
    max_filters: int = 16,
) -> Path:
    filters = model.fc1.weight.data
    count = min(max_filters, filters.shape[1])
    columns = int(np.ceil(np.sqrt(count)))
    rows = int(np.ceil(count / columns))
    tile = image_size
    padding = 10
    canvas = Image.new(
        "RGB",
        (columns * tile + (columns + 1) * padding, rows * tile + (rows + 1) * padding),
        color=(246, 246, 242),
    )

    for idx in range(count):
        filter_rgb = filters[:, idx].reshape(image_size, image_size, 3)
        low = float(filter_rgb.min())
        high = float(filter_rgb.max())
        normalized = (filter_rgb - low) / max(high - low, 1e-8)
        image = Image.fromarray(np.clip(normalized * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        x = padding + (idx % columns) * (tile + padding)
        y = padding + (idx // columns) * (tile + padding)
        canvas.paste(image, (x, y))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output


def draw_error_gallery(
    errors: Iterable[dict[str, str | int]],
    output_path: str | Path,
    image_size: int,
    max_items: int = 12,
    columns: int = 3,
) -> Path:
    chosen = list(errors)[:max_items]
    if not chosen:
        chosen = [
            {
                "path": "",
                "true_class": "No errors",
                "pred_class": "No errors",
            }
        ]

    thumb = 150
    text_height = 36
    padding = 14
    rows = int(np.ceil(len(chosen) / columns))
    width = columns * thumb + (columns + 1) * padding
    height = rows * (thumb + text_height) + (rows + 1) * padding
    canvas = Image.new("RGB", (width, height), color=(249, 248, 244))
    draw = ImageDraw.Draw(canvas)

    for idx, item in enumerate(chosen):
        col = idx % columns
        row = idx // columns
        x = padding + col * (thumb + padding)
        y = padding + row * (thumb + text_height + padding)
        path = str(item.get("path", ""))
        if path:
            image = Image.fromarray((load_image(path, image_size) * 255).astype(np.uint8), mode="RGB")
            image = image.resize((thumb, thumb), Image.Resampling.BILINEAR)
        else:
            image = Image.new("RGB", (thumb, thumb), color=(220, 220, 220))
        canvas.paste(image, (x, y))
        text = f"T:{str(item.get('true_class', ''))[:11]}\nP:{str(item.get('pred_class', ''))[:11]}"
        draw.multiline_text((x, y + thumb + 4), text, fill=(25, 25, 25), font=FONT, spacing=2)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output
