from __future__ import annotations

import argparse
from pathlib import Path

from mlp_eurosat.data import build_index, save_split_manifest, stratified_split, subset_from_indices
from mlp_eurosat.search import run_grid_search
from mlp_eurosat.train import TrainingConfig


def parse_float_list(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_int_list(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def parse_str_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grid-search MLP hyperparameters on EuroSAT.")
    parser.add_argument("--data-root", default="EuroSAT_RGB")
    parser.add_argument("--output-dir", default="outputs/search_default")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.8)
    parser.add_argument("--lr-decay-step", type=int, default=4)
    parser.add_argument("--learning-rates", default="0.02,0.05")
    parser.add_argument("--hidden-dims", default="64,128")
    parser.add_argument("--weight-decays", default="0.0001,0.0005")
    parser.add_argument("--activations", default="relu,tanh")
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    index = build_index(args.data_root)
    split = stratified_split(index, seed=args.seed, max_per_class=args.max_per_class)
    save_split_manifest(output / "splits.json", index=index, split=split)
    train_split = subset_from_indices(index, split.train)
    val_split = subset_from_indices(index, split.val)
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        lr_decay_gamma=args.lr_decay_gamma,
        lr_decay_step=args.lr_decay_step,
        seed=args.seed,
    )
    results = run_grid_search(
        train_split=train_split,
        val_split=val_split,
        class_names=index.class_names,
        base_config=config,
        output_dir=output,
        learning_rates=parse_float_list(args.learning_rates),
        hidden_dims=parse_int_list(args.hidden_dims),
        weight_decays=parse_float_list(args.weight_decays),
        activations=parse_str_list(args.activations),
        max_trials=args.max_trials,
    )
    if results:
        print(f"best_trial={results[0]}")


if __name__ == "__main__":
    main()
