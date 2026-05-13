from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .autograd import Parameter, Tensor


class Module:
    def parameters(self) -> list[Parameter]:
        return [param for _, param in self.named_parameters()]

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Parameter]]:
        for name, value in vars(self).items():
            full_name = f"{prefix}{name}"
            if isinstance(value, Parameter):
                yield full_name, value
            elif isinstance(value, Module):
                yield from value.named_parameters(prefix=f"{full_name}.")

    def state_dict(self) -> dict[str, np.ndarray]:
        return {name: param.data.copy() for name, param in self.named_parameters()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        for name, param in self.named_parameters():
            if name not in state:
                raise KeyError(f"Missing parameter in state_dict: {name}")
            if param.data.shape != state[name].shape:
                raise ValueError(
                    f"Shape mismatch for {name}: expected {param.data.shape}, got {state[name].shape}"
                )
            param.data[...] = state[name].astype(np.float32)


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator, name: str) -> None:
        limit = np.sqrt(6.0 / float(in_features + out_features))
        weight = rng.uniform(-limit, limit, size=(in_features, out_features)).astype(np.float32)
        bias = np.zeros((1, out_features), dtype=np.float32)
        self.weight = Parameter(weight, name=f"{name}.weight")
        self.bias = Parameter(bias, name=f"{name}.bias")

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias


@dataclass(frozen=True)
class MLPShape:
    input_dim: int
    hidden_dim: int
    num_classes: int


class MLPClassifier(Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        activation: str = "relu",
        seed: int = 42,
    ) -> None:
        if activation not in {"relu", "sigmoid", "tanh"}:
            raise ValueError("activation must be one of: relu, sigmoid, tanh.")
        rng = np.random.default_rng(seed)
        self.shape = MLPShape(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes)
        self.activation_name = activation
        self.fc1 = Linear(input_dim, hidden_dim, rng, name="fc1")
        self.fc2 = Linear(hidden_dim, hidden_dim, rng, name="fc2")
        self.fc3 = Linear(hidden_dim, num_classes, rng, name="fc3")

    def activate(self, tensor: Tensor) -> Tensor:
        if self.activation_name == "relu":
            return tensor.relu()
        if self.activation_name == "sigmoid":
            return tensor.sigmoid()
        return tensor.tanh()

    def __call__(self, x: Tensor) -> Tensor:
        x = self.activate(self.fc1(x))
        x = self.activate(self.fc2(x))
        return self.fc3(x)
