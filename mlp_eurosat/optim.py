from __future__ import annotations

from .autograd import Parameter


class SGD:
    def __init__(self, params: list[Parameter], lr: float) -> None:
        if lr <= 0:
            raise ValueError("Learning rate must be positive.")
        self.params = params
        self.lr = lr

    def zero_grad(self) -> None:
        for param in self.params:
            param.zero_grad()

    def step(self) -> None:
        for param in self.params:
            if param.grad is None:
                continue
            param.data -= self.lr * param.grad
