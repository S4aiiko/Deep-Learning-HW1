from __future__ import annotations

import numpy as np

from mlp_eurosat.autograd import Tensor, cross_entropy
from mlp_eurosat.model import MLPClassifier


def finite_difference(loss_fn, param: np.ndarray, index: tuple[int, ...], eps: float = 1e-3) -> float:
    original = float(param[index])
    param[index] = original + eps
    plus = loss_fn()
    param[index] = original - eps
    minus = loss_fn()
    param[index] = original
    return (plus - minus) / (2.0 * eps)


def main() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 6)).astype(np.float32)
    y = np.asarray([0, 1, 2, 1], dtype=np.int64)
    model = MLPClassifier(input_dim=6, hidden_dim=5, num_classes=3, activation="tanh", seed=3)
    logits = model(Tensor(x))
    loss = cross_entropy(logits, y)
    loss.backward()

    probe = model.fc1.weight
    check_index = (0, 0)
    analytic = float(probe.grad[check_index])

    def current_loss() -> float:
        return cross_entropy(model(Tensor(x)), y).item()

    numeric = finite_difference(current_loss, probe.data, check_index)
    error = abs(analytic - numeric)
    print(f"analytic_grad={analytic:.6f}")
    print(f"numeric_grad={numeric:.6f}")
    print(f"absolute_error={error:.6e}")
    if error > 5e-3:
        raise SystemExit("Gradient check failed.")


if __name__ == "__main__":
    main()
