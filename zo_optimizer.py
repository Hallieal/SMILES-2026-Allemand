from typing import Callable

import torch
import torch.nn as nn


class ZeroOrderOptimizer:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.025,
        eps: float = 0.02,
        perturbation_mode: str = "rademacher",
        num_directions: int = 4,
    ) -> None:
        self.model = model
        self.lr = lr
        self.eps = eps
        self.perturbation_mode = perturbation_mode
        self.num_directions = num_directions

        # I tried fc.weight + fc.bias first, but the SPSA estimate was very noisy.
        # After a better head init, changing only class biases is much safer.
        self.layer_names = ["fc.bias"]

        self.t = 0
        self.m = {}
        self.v = {}
        self.beta1 = 0.80
        self.beta2 = 0.95
        self.max_step_norm = 0.50

        for p in self.model.parameters():
            p.requires_grad_(False)

    def _active_params(self) -> dict[str, nn.Parameter]:
        params = dict(self.model.named_parameters())
        missing = [name for name in self.layer_names if name not in params]
        if missing:
            raise KeyError(f"No such parameters: {missing}")
        return {name: params[name] for name in self.layer_names}

    def _direction(self, p: torch.Tensor) -> torch.Tensor:
        if self.perturbation_mode == "gaussian":
            u = torch.randn_like(p)
            n = u.norm()
            if n > 0:
                u = u / n * (p.numel() ** 0.5)
            return u

        # +-1 noise is the usual SPSA trick. It also behaved a bit more stable
        # than Gaussian noise for the small bias vector.
        return torch.empty_like(p).bernoulli_(0.5).mul_(2).sub_(1)

    def _estimate_grad(
        self,
        loss_fn: Callable[[], float],
        params: dict[str, nn.Parameter],
    ) -> dict[str, torch.Tensor]:
        grads = {name: torch.zeros_like(p) for name, p in params.items()}

        with torch.no_grad():
            for _ in range(self.num_directions):
                dirs = {name: self._direction(p) for name, p in params.items()}

                for name, p in params.items():
                    p.add_(self.eps * dirs[name])
                loss_plus = float(loss_fn())

                for name, p in params.items():
                    p.sub_(2 * self.eps * dirs[name])
                loss_minus = float(loss_fn())

                # put parameters back exactly where they were
                for name, p in params.items():
                    p.add_(self.eps * dirs[name])

                c = (loss_plus - loss_minus) / (2 * self.eps)
                for name in grads:
                    grads[name].add_(c * dirs[name] / self.num_directions)

        return grads

    def _make_update(self, grads: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.t += 1
        updates = {}

        for name, g in grads.items():
            if name not in self.m:
                self.m[name] = torch.zeros_like(g)
                self.v[name] = torch.zeros_like(g)

            self.m[name].mul_(self.beta1).add_(g, alpha=1 - self.beta1)
            self.v[name].mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)

            m_hat = self.m[name] / (1 - self.beta1**self.t)
            v_hat = self.v[name] / (1 - self.beta2**self.t)
            upd = self.lr * m_hat / (v_hat.sqrt() + 1e-8)

            n = upd.norm()
            if n > self.max_step_norm:
                upd = upd * (self.max_step_norm / (n + 1e-12))
            updates[name] = upd

        return updates

    @staticmethod
    def _add_update(
        params: dict[str, nn.Parameter],
        updates: dict[str, torch.Tensor],
        sign: float,
    ) -> None:
        with torch.no_grad():
            for name, p in params.items():
                p.add_(updates[name], alpha=sign)

    def step(self, loss_fn: Callable[[], float]) -> float:
        params = self._active_params()
        with torch.no_grad():
            loss0 = float(loss_fn())

        grads = self._estimate_grad(loss_fn, params)
        updates = self._make_update(grads)

        # descent step
        self._add_update(params, updates, -1.0)

        # Small safeguard: if this batch got worse, undo the update. This is not
        # perfect, but it helped because the budget is tiny and every bad step hurts.
        with torch.no_grad():
            loss1 = float(loss_fn())
        if loss1 > loss0:
            self._add_update(params, updates, +1.0)
            self.lr *= 0.85
        else:
            self.lr *= 1.01

        return loss0
