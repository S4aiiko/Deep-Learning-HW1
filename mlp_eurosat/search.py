from __future__ import annotations

from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from typing import Iterable

from .data import ImageBatchLoader, ManifestSplit
from .model import MLPClassifier
from .train import TrainingConfig, fit
from .utils import ensure_dir, save_csv, save_json


def run_grid_search(
    train_split: ManifestSplit,
    val_split: ManifestSplit,
    class_names: list[str],
    base_config: TrainingConfig,
    output_dir: str | Path,
    learning_rates: Iterable[float],
    hidden_dims: Iterable[int],
    weight_decays: Iterable[float],
    activations: Iterable[str],
    max_trials: int | None = None,
) -> list[dict[str, object]]:
    output = ensure_dir(output_dir)
    results: list[dict[str, object]] = []

    combos = list(product(learning_rates, hidden_dims, weight_decays, activations))
    if max_trials is not None:
        combos = combos[:max_trials]

    for trial_id, (lr, hidden_dim, weight_decay, activation) in enumerate(combos, start=1):
        config = replace(
            base_config,
            learning_rate=float(lr),
            hidden_dim=int(hidden_dim),
            weight_decay=float(weight_decay),
            activation=str(activation),
            seed=base_config.seed + trial_id,
        )
        trial_dir = ensure_dir(output / f"trial_{trial_id:03d}")
        print(
            f"[grid] trial={trial_id:03d} "
            f"lr={config.learning_rate} hidden_dim={config.hidden_dim} "
            f"weight_decay={config.weight_decay} activation={config.activation}"
        )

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
            num_classes=len(class_names),
            activation=config.activation,
            seed=config.seed,
        )
        history = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            output_dir=trial_dir,
            class_names=class_names,
            extra_metadata={"search_trial": trial_id},
        )
        row = {
            "trial": trial_id,
            "learning_rate": config.learning_rate,
            "hidden_dim": config.hidden_dim,
            "weight_decay": config.weight_decay,
            "activation": config.activation,
            "best_epoch": history.best_epoch,
            "best_val_accuracy": history.best_val_accuracy,
            "checkpoint": str((trial_dir / "best_model.npz").resolve()),
        }
        results.append(row)
        save_json(output / "search_results.json", results)
        save_csv(output / "search_results.csv", results)

    results.sort(key=lambda item: float(item["best_val_accuracy"]), reverse=True)
    save_json(output / "search_results.json", results)
    save_csv(output / "search_results.csv", results)
    if results:
        save_json(output / "best_trial.json", results[0])
    return results
