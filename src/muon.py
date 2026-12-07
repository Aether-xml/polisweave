import math
import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """T4 (FP16) sayısal taşmalarına karşı Newton-Schulz adımlarını daima FP32'de yürütür."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(Optimizer):
    def __init__(self, params, lr: float = 0.015, momentum: float = 0.95, weight_decay: float = 0.02, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g, dtype=torch.float32)
                buf = state["momentum_buffer"]
                buf.lerp_(g.float(), 1.0 - beta)
                upd = g.float().lerp_(buf, beta)  # Nesterov momentum
                orth = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd > 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(orth.to(p.dtype), alpha=-lr * scale)
        return loss
