from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np


ArrayLike = np.ndarray | float | int


def _as_float_array(data: ArrayLike) -> np.ndarray:
    return np.asarray(data, dtype=np.float32)


def _sum_to_shape(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if grad.shape == shape:
        return grad

    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        parents: Sequence["Tensor"] = (),
        backward: Callable[[], None] | None = None,
        name: str | None = None,
    ) -> None:
        self.data = _as_float_array(data)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data, dtype=np.float32) if requires_grad else None
        self.parents = tuple(parents)
        self._backward = backward or (lambda: None)
        self.name = name

    def __hash__(self) -> int:
        return id(self)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def item(self) -> float:
        return float(self.data.reshape(-1)[0])

    def zero_grad(self) -> None:
        if self.requires_grad:
            self.grad = np.zeros_like(self.data, dtype=np.float32)

    def backward(self, grad: np.ndarray | None = None) -> None:
        if not self.requires_grad:
            return

        if grad is None:
            if self.data.size != 1:
                raise ValueError("grad must be provided for non-scalar tensors.")
            grad = np.ones_like(self.data, dtype=np.float32)

        topo: list[Tensor] = []
        visited: set[Tensor] = set()

        def build(node: Tensor) -> None:
            if node not in visited:
                visited.add(node)
                for parent in node.parents:
                    build(parent)
                topo.append(node)

        build(self)
        self.grad = self.grad + grad.astype(np.float32)
        for node in reversed(topo):
            node._backward()

    def __add__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other = ensure_tensor(other)
        out = Tensor(
            self.data + other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            parents=(self, other),
        )

        def backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad = self.grad + _sum_to_shape(out.grad, self.shape)
            if other.requires_grad:
                other.grad = other.grad + _sum_to_shape(out.grad, other.shape)

        out._backward = backward
        return out

    def __radd__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self + other

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self + (-ensure_tensor(other))

    def __rsub__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return ensure_tensor(other) + (-self)

    def __mul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other = ensure_tensor(other)
        out = Tensor(
            self.data * other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            parents=(self, other),
        )

        def backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                local = out.grad * other.data
                self.grad = self.grad + _sum_to_shape(local, self.shape)
            if other.requires_grad:
                local = out.grad * self.data
                other.grad = other.grad + _sum_to_shape(local, other.shape)

        out._backward = backward
        return out

    def __rmul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self * other

    def __truediv__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other = ensure_tensor(other)
        return self * other.pow(-1.0)

    def pow(self, exponent: float) -> "Tensor":
        out = Tensor(
            self.data**exponent,
            requires_grad=self.requires_grad,
            parents=(self,),
        )

        def backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self.grad = self.grad + out.grad * exponent * (self.data ** (exponent - 1.0))

        out._backward = backward
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        other = ensure_tensor(other)
        out = Tensor(
            self.data @ other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            parents=(self, other),
        )

        def backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad = self.grad + out.grad @ other.data.T
            if other.requires_grad:
                other.grad = other.grad + self.data.T @ out.grad

        out._backward = backward
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            parents=(self,),
        )

        def backward() -> None:
            if out.grad is None or not self.requires_grad:
                return

            grad = out.grad
            if axis is not None and not keepdims:
                axes: Iterable[int]
                axes = (axis,) if isinstance(axis, int) else axis
                for ax in sorted(axes):
                    grad = np.expand_dims(grad, axis=ax)
            self.grad = self.grad + np.broadcast_to(grad, self.shape)

        out._backward = backward
        return out

    def mean(self) -> "Tensor":
        return self.sum() / float(self.data.size)

    def reshape(self, *shape: int) -> "Tensor":
        out = Tensor(
            self.data.reshape(*shape),
            requires_grad=self.requires_grad,
            parents=(self,),
        )

        def backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self.grad = self.grad + out.grad.reshape(self.shape)

        out._backward = backward
        return out

    def relu(self) -> "Tensor":
        out = Tensor(
            np.maximum(self.data, 0.0),
            requires_grad=self.requires_grad,
            parents=(self,),
        )

        def backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self.grad = self.grad + out.grad * (self.data > 0.0)

        out._backward = backward
        return out

    def sigmoid(self) -> "Tensor":
        data = 1.0 / (1.0 + np.exp(-np.clip(self.data, -40.0, 40.0)))
        out = Tensor(data, requires_grad=self.requires_grad, parents=(self,))

        def backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self.grad = self.grad + out.grad * out.data * (1.0 - out.data)

        out._backward = backward
        return out

    def tanh(self) -> "Tensor":
        out = Tensor(np.tanh(self.data), requires_grad=self.requires_grad, parents=(self,))

        def backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self.grad = self.grad + out.grad * (1.0 - out.data**2)

        out._backward = backward
        return out


class Parameter(Tensor):
    def __init__(self, data: ArrayLike, name: str | None = None) -> None:
        super().__init__(data, requires_grad=True, name=name)


def ensure_tensor(value: ArrayLike | Tensor) -> Tensor:
    if isinstance(value, Tensor):
        return value
    return Tensor(value, requires_grad=False)


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    targets = np.asarray(targets, dtype=np.int64)
    if logits.data.ndim != 2:
        raise ValueError("cross_entropy expects logits with shape [batch, classes].")
    if targets.ndim != 1 or targets.shape[0] != logits.data.shape[0]:
        raise ValueError("targets must be a 1D label array with one entry per sample.")

    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    batch_idx = np.arange(targets.shape[0])
    losses = -np.log(np.clip(probs[batch_idx, targets], 1e-12, None))
    out = Tensor(losses.mean(), requires_grad=logits.requires_grad, parents=(logits,))

    def backward() -> None:
        if out.grad is None or not logits.requires_grad:
            return
        grad_logits = probs.copy()
        grad_logits[batch_idx, targets] -= 1.0
        grad_logits /= targets.shape[0]
        logits.grad = logits.grad + grad_logits * out.grad

    out._backward = backward
    return out
