from __future__ import annotations

import argparse
from pathlib import Path

from mlp_eurosat.data import (
    ImageBatchLoader,
    build_index,
    save_split_manifest,
    stratified_split,
    subset_from_indices,
)
from mlp_eurosat.model import MLPClassifier
from mlp_eurosat.train import TrainingConfig, fit
from mlp_eurosat.utils import load_json
from mlp_eurosat.visualize import draw_history_curves, visualize_first_layer_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a from-scratch three-layer MLP on EuroSAT.")
    parser.add_argument("--data-root", default="EuroSAT_RGB")
    parser.add_argument("--output-dir", default="outputs/train_default")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.8)
    parser.add_argument("--lr-decay-step", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--activation", choices=["relu", "sigmoid", "tanh"], default="relu")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-class", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        lr_decay_gamma=args.lr_decay_gamma,
        lr_decay_step=args.lr_decay_step,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        activation=args.activation,
        image_size=args.image_size,
        seed=args.seed,
    )
    index = build_index(args.data_root)
    split = stratified_split(index, seed=args.seed, max_per_class=args.max_per_class)
    save_split_manifest(output / "splits.json", index=index, split=split)
    train_split = subset_from_indices(index, split.train)
    val_split = subset_from_indices(index, split.val)

    train_loader = ImageBatchLoader(
        paths=train_split.paths,
        labels=train_split.labels,
        image_size=config.image_size,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.seed,
    )
    val_loader = ImageBatchLoader(
        paths=val_split.paths,
        labels=val_split.labels,
        image_size=config.image_size,
        batch_size=config.batch_size,
        shuffle=False,
        seed=config.seed,
    )
    model = MLPClassifier(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        num_classes=index.num_classes,
        activation=config.activation,
        seed=config.seed,
    )
    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        output_dir=output,
        class_names=index.class_names,
    )
    history = load_json(output / "history.json")
    figures = output / "figures"
    draw_history_curves(history, figures)
    visualize_first_layer_weights(
        model=model,
        image_size=config.image_size,
        output_path=figures / "first_layer_weights.png",
    )
    print(f"training_artifacts={output.resolve()}")


if __name__ == "__main__":
    main()
