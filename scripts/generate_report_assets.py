from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT = ImageFont.load_default()


def load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, headers: list[str], rows: Iterable[Iterable[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def draw_table_png(
    path: Path,
    title: str,
    headers: list[str],
    rows: list[list[object]],
    column_widths: list[int] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if column_widths is None:
        column_widths = []
        for col, header in enumerate(headers):
            values = [str(row[col]) for row in rows]
            max_len = max([len(str(header))] + [len(value) for value in values])
            column_widths.append(max(86, min(190, max_len * 8 + 28)))

    row_height = 34
    title_height = 48
    width = sum(column_widths) + 2
    height = title_height + row_height * (len(rows) + 1) + 2
    image = Image.new("RGB", (width, height), color=(252, 251, 248))
    draw = ImageDraw.Draw(image)

    draw.text((12, 16), title, fill=(20, 20, 20), font=FONT)
    y = title_height
    x = 1
    for header, col_width in zip(headers, column_widths):
        draw.rectangle((x, y, x + col_width, y + row_height), fill=(228, 233, 239), outline=(120, 120, 120))
        draw.text((x + 8, y + 11), str(header), fill=(20, 20, 20), font=FONT)
        x += col_width

    for row_idx, row in enumerate(rows):
        y = title_height + row_height * (row_idx + 1)
        x = 1
        fill = (248, 248, 245) if row_idx % 2 == 0 else (238, 241, 238)
        for value, col_width in zip(row, column_widths):
            draw.rectangle((x, y, x + col_width, y + row_height), fill=fill, outline=(150, 150, 150))
            text = str(value)
            if len(text) > 22:
                text = text[:19] + "..."
            draw.text((x + 8, y + 11), text, fill=(20, 20, 20), font=FONT)
            x += col_width

    image.save(path)


def split_statistics(train_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    splits = load_json(train_dir / "splits.json")
    class_names = list(splits["class_names"])
    rows: list[list[object]] = []
    totals = {"train": 0, "val": 0, "test": 0}
    for label, name in enumerate(class_names):
        train_count = sum(1 for item in splits["splits"]["train"] if item["label"] == label)
        val_count = sum(1 for item in splits["splits"]["val"] if item["label"] == label)
        test_count = sum(1 for item in splits["splits"]["test"] if item["label"] == label)
        total = train_count + val_count + test_count
        totals["train"] += train_count
        totals["val"] += val_count
        totals["test"] += test_count
        rows.append([name, train_count, val_count, test_count, total])
    rows.append(["Total", totals["train"], totals["val"], totals["test"], sum(totals.values())])

    headers = ["Class", "Train", "Validation", "Test", "Total"]
    csv_path = output_dir / "table1_dataset_split.csv"
    png_path = output_dir / "table1_dataset_split.png"
    write_csv(csv_path, headers, rows)
    draw_table_png(png_path, "Table 1. EuroSAT Dataset Split", headers, rows)
    return csv_path, png_path


def search_summary(search_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    results = load_json(search_dir / "search_results.json")
    rows: list[list[object]] = []
    for item in results:
        rows.append(
            [
                item["trial"],
                item["learning_rate"],
                item["hidden_dim"],
                item["weight_decay"],
                item["activation"],
                item["best_epoch"],
                f"{float(item['best_val_accuracy']) * 100:.2f}%",
            ]
        )
    headers = ["Trial", "LR", "Hidden", "Weight Decay", "Activation", "Best Epoch", "Best Val Acc"]
    csv_path = output_dir / "table2_hyperparameter_search.csv"
    png_path = output_dir / "table2_hyperparameter_search.png"
    write_csv(csv_path, headers, rows)
    draw_table_png(
        png_path,
        "Table 2. Hyperparameter Search Results",
        headers,
        rows,
        column_widths=[70, 80, 80, 118, 98, 96, 118],
    )
    return csv_path, png_path


def per_class_accuracy(eval_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    metrics = load_json(eval_dir / "test_metrics.json")
    class_names = list(metrics["class_names"])
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    rows: list[list[object]] = []
    for idx, name in enumerate(class_names):
        total = int(matrix[idx].sum())
        correct = int(matrix[idx, idx])
        accuracy = correct / total if total else 0.0
        rows.append([name, total, correct, f"{accuracy * 100:.2f}%"])

    headers = ["Class", "Test Samples", "Correct", "Accuracy"]
    csv_path = output_dir / "table3_per_class_accuracy.csv"
    png_path = output_dir / "table3_per_class_accuracy.png"
    write_csv(csv_path, headers, rows)
    draw_table_png(png_path, "Table 3. Per-Class Test Accuracy", headers, rows)
    return csv_path, png_path


def model_structure(train_dir: Path, output_dir: Path) -> Path:
    bundle = np.load(train_dir / "best_model.npz", allow_pickle=False)
    metadata = json.loads(str(bundle["metadata_json"].item()))
    config = metadata["training_config"]
    input_dim = int(config["image_size"]) * int(config["image_size"]) * 3
    hidden_dim = int(config["hidden_dim"])
    num_classes = len(metadata["class_names"])
    activation = str(config["activation"]).upper()

    path = output_dir / "figure1_model_structure.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1180, 360), color=(252, 251, 248))
    draw = ImageDraw.Draw(image)
    draw.text((30, 26), "Figure 1. Three-Layer MLP Model Structure", fill=(20, 20, 20), font=FONT)

    boxes = [
        ("Input\n32 x 32 x 3\n3072 dims", 50),
        (f"Linear 1\n3072 -> {hidden_dim}\n{activation}", 300),
        (f"Linear 2\n{hidden_dim} -> {hidden_dim}\n{activation}", 550),
        (f"Linear 3\n{hidden_dim} -> {num_classes}\nLogits", 800),
        ("Softmax\nCross-Entropy\n10 classes", 1010),
    ]
    y0, y1 = 110, 250
    for idx, (label, x0) in enumerate(boxes):
        x1 = x0 + 155
        draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=(232, 239, 238), outline=(75, 95, 96), width=2)
        lines = label.split("\n")
        for line_idx, line in enumerate(lines):
            draw.text((x0 + 14, y0 + 26 + line_idx * 24), line, fill=(20, 20, 20), font=FONT)
        if idx < len(boxes) - 1:
            arrow_start = (x1 + 12, (y0 + y1) // 2)
            arrow_end = (boxes[idx + 1][1] - 14, (y0 + y1) // 2)
            draw.line((arrow_start, arrow_end), fill=(40, 40, 40), width=3)
            draw.polygon(
                [
                    (arrow_end[0], arrow_end[1]),
                    (arrow_end[0] - 10, arrow_end[1] - 6),
                    (arrow_end[0] - 10, arrow_end[1] + 6),
                ],
                fill=(40, 40, 40),
            )

    draw.text(
        (50, 300),
        f"Training config: hidden_dim={hidden_dim}, activation={config['activation']}, lr={config['learning_rate']}, "
        f"weight_decay={config['weight_decay']}, epochs={config['epochs']}",
        fill=(35, 35, 35),
        font=FONT,
    )
    image.save(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tables and figures referenced by the experiment report.")
    parser.add_argument("--train-dir", default="outputs/train_default")
    parser.add_argument("--eval-dir", default="outputs/eval_default")
    parser.add_argument("--search-dir", default="outputs/search_default")
    parser.add_argument("--output-dir", default="outputs/report_assets")
    args = parser.parse_args()

    train_dir = Path(args.train_dir)
    eval_dir = Path(args.eval_dir)
    search_dir = Path(args.search_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    generated = [
        model_structure(train_dir, output_dir),
        *split_statistics(train_dir, output_dir),
        *search_summary(search_dir, output_dir),
        *per_class_accuracy(eval_dir, output_dir),
    ]
    print("Generated report assets:")
    for path in generated:
        print(path.resolve())


if __name__ == "__main__":
    main()
