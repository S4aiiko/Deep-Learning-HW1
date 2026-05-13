from __future__ import annotations

import argparse
from pathlib import Path

from mlp_eurosat.data import ImageBatchLoader, load_split_manifest
from mlp_eurosat.evaluate import evaluate
from mlp_eurosat.model import MLPClassifier
from mlp_eurosat.utils import load_checkpoint, save_json
from mlp_eurosat.visualize import (
    draw_confusion_matrix,
    draw_error_gallery,
    save_confusion_matrix_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved EuroSAT MLP checkpoint on the test split.")
    parser.add_argument("--checkpoint", default="outputs/train_default/best_model.npz")
    parser.add_argument("--splits", default="outputs/train_default/splits.json")
    parser.add_argument("--output-dir", default="outputs/eval_default")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-error-images", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state, metadata = load_checkpoint(args.checkpoint)
    class_names, splits = load_split_manifest(args.splits)
    config = metadata["training_config"]
    model = MLPClassifier(
        input_dim=int(config["image_size"]) * int(config["image_size"]) * 3,
        hidden_dim=int(config["hidden_dim"]),
        num_classes=len(class_names),
        activation=str(config["activation"]),
        seed=int(config["seed"]),
    )
    model.load_state_dict(state)
    test_split = splits["test"]
    test_loader = ImageBatchLoader(
        paths=test_split.paths,
        labels=test_split.labels,
        image_size=int(config["image_size"]),
        batch_size=args.batch_size,
        shuffle=False,
        seed=int(config["seed"]),
    )
    result = evaluate(
        model=model,
        loader=test_loader,
        num_classes=len(class_names),
        class_names=class_names,
        collect_errors=True,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "loss": result.loss,
        "accuracy": result.accuracy,
        "confusion_matrix": result.confusion_matrix.tolist(),
        "class_names": class_names,
        "misclassified_count": len(result.misclassified),
    }
    save_json(output / "test_metrics.json", payload)
    save_json(output / "misclassified.json", result.misclassified)
    save_confusion_matrix_csv(result.confusion_matrix, class_names, output / "confusion_matrix.csv")
    draw_confusion_matrix(result.confusion_matrix, class_names, output / "confusion_matrix.png")
    draw_error_gallery(
        result.misclassified,
        output / "error_gallery.png",
        image_size=int(config["image_size"]),
        max_items=args.max_error_images,
    )

    print(f"test_loss={result.loss:.4f}")
    print(f"test_accuracy={result.accuracy:.4f}")
    print("confusion_matrix=")
    for row in result.confusion_matrix.tolist():
        print(" ".join(f"{int(value):4d}" for value in row))
    print(f"evaluation_artifacts={output.resolve()}")


if __name__ == "__main__":
    main()
