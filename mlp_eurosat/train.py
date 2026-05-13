from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .autograd import Tensor, cross_entropy
from .data import ImageBatchLoader
from .evaluate import evaluate
from .model import MLPClassifier
from .optim import SGD
from .utils import ensure_dir, save_checkpoint, save_json


@dataclass
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 0.05
    lr_decay_gamma: float = 0.8
    lr_decay_step: int = 5
    weight_decay: float = 1e-4
    hidden_dim: int = 128
    activation: str = "relu"
    image_size: int = 32
    seed: int = 42

    @property
    def input_dim(self) -> int:
        return self.image_size * self.image_size * 3


@dataclass
class TrainingHistory:
    train_loss: list[float]
    train_accuracy: list[float]
    val_loss: list[float]
    val_accuracy: list[float]
    learning_rate: list[float]
    best_epoch: int
    best_val_accuracy: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def learning_rate_for_epoch(config: TrainingConfig, epoch_index: int) -> float:
    exponent = epoch_index // max(config.lr_decay_step, 1)
    return config.learning_rate * (config.lr_decay_gamma**exponent)


def l2_penalty(model: MLPClassifier) -> Tensor:
    penalty: Tensor | None = None
    for name, param in model.named_parameters():
        if not name.endswith("weight"):
            continue
        term = (param * param).sum()
        penalty = term if penalty is None else penalty + term
    if penalty is None:
        return Tensor(0.0)
    return penalty


def train_one_epoch(
    model: MLPClassifier,
    loader: ImageBatchLoader,
    optimizer: SGD,
    weight_decay: float,
) -> tuple[float, float]:
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for x, y, _ in loader:
        optimizer.zero_grad()
        logits = model(Tensor(x))
        loss = cross_entropy(logits, y)
        if weight_decay > 0:
            loss = loss + (0.5 * weight_decay) * l2_penalty(model)
        loss.backward()
        optimizer.step()

        pred = logits.data.argmax(axis=1)
        batch_size = y.shape[0]
        total_loss += loss.item() * batch_size
        total_correct += int((pred == y).sum())
        total_count += batch_size

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


def fit(
    model: MLPClassifier,
    train_loader: ImageBatchLoader,
    val_loader: ImageBatchLoader,
    config: TrainingConfig,
    output_dir: str | Path,
    class_names: list[str],
    extra_metadata: dict[str, Any] | None = None,
) -> TrainingHistory:
    output = ensure_dir(output_dir)
    checkpoint_path = output / "best_model.npz"
    optimizer = SGD(model.parameters(), lr=config.learning_rate)

    train_loss: list[float] = []
    train_accuracy: list[float] = []
    val_loss: list[float] = []
    val_accuracy: list[float] = []
    learning_rates: list[float] = []

    best_state: dict[str, np.ndarray] | None = None
    best_val = -1.0
    best_epoch = -1

    for epoch in range(config.epochs):
        optimizer.lr = learning_rate_for_epoch(config, epoch)
        current_train_loss, current_train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            weight_decay=config.weight_decay,
        )
        val_result = evaluate(
            model=model,
            loader=val_loader,
            num_classes=len(class_names),
            class_names=class_names,
            collect_errors=False,
        )

        train_loss.append(current_train_loss)
        train_accuracy.append(current_train_acc)
        val_loss.append(val_result.loss)
        val_accuracy.append(val_result.accuracy)
        learning_rates.append(optimizer.lr)

        if val_result.accuracy > best_val:
            best_val = val_result.accuracy
            best_epoch = epoch + 1
            best_state = model.state_dict()
            metadata = {
                "training_config": asdict(config),
                "class_names": class_names,
                "best_epoch": best_epoch,
                "best_val_accuracy": best_val,
            }
            if extra_metadata:
                metadata.update(extra_metadata)
            save_checkpoint(checkpoint_path, model, metadata=metadata)

        print(
            f"epoch={epoch + 1:03d} "
            f"lr={optimizer.lr:.6f} "
            f"train_loss={current_train_loss:.4f} "
            f"train_acc={current_train_acc:.4f} "
            f"val_loss={val_result.loss:.4f} "
            f"val_acc={val_result.accuracy:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    history = TrainingHistory(
        train_loss=train_loss,
        train_accuracy=train_accuracy,
        val_loss=val_loss,
        val_accuracy=val_accuracy,
        learning_rate=learning_rates,
        best_epoch=best_epoch,
        best_val_accuracy=best_val,
    )
    save_json(output / "history.json", history.to_dict())
    return history
