from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .autograd import Tensor, cross_entropy
from .data import ImageBatchLoader
from .model import MLPClassifier


@dataclass
class EvaluationResult:
    loss: float
    accuracy: float
    confusion_matrix: np.ndarray
    y_true: list[int]
    y_pred: list[int]
    paths: list[str]
    misclassified: list[dict[str, str | int]]


def build_confusion_matrix(y_true: list[int], y_pred: list[int], num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        matrix[truth, pred] += 1
    return matrix


def evaluate(
    model: MLPClassifier,
    loader: ImageBatchLoader,
    num_classes: int,
    class_names: list[str],
    collect_errors: bool = True,
) -> EvaluationResult:
    total_loss = 0.0
    total_count = 0
    total_correct = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    paths: list[str] = []
    errors: list[dict[str, str | int]] = []

    for x, y, batch_paths in loader:
        logits = model(Tensor(x))
        loss = cross_entropy(logits, y)
        pred = logits.data.argmax(axis=1).astype(np.int64)

        batch_size = y.shape[0]
        total_loss += loss.item() * batch_size
        total_count += batch_size
        total_correct += int((pred == y).sum())
        y_true.extend(y.tolist())
        y_pred.extend(pred.tolist())
        paths.extend(str(path) for path in batch_paths)

        if collect_errors:
            for path, truth, guess in zip(batch_paths, y.tolist(), pred.tolist()):
                if truth != guess:
                    errors.append(
                        {
                            "path": str(Path(path).resolve()),
                            "true_label": int(truth),
                            "pred_label": int(guess),
                            "true_class": class_names[int(truth)],
                            "pred_class": class_names[int(guess)],
                        }
                    )

    confusion = build_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    return EvaluationResult(
        loss=total_loss / max(total_count, 1),
        accuracy=total_correct / max(total_count, 1),
        confusion_matrix=confusion,
        y_true=y_true,
        y_pred=y_pred,
        paths=paths,
        misclassified=errors,
    )
