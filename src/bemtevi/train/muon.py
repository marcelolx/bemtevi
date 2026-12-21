"""Hybrid Muon optimizer (5-step Newton-Schulz spectral orthogonalization for 2D/3D
hidden kernels + decoupled AdamW for embeddings, Engram tables, norms, and biases).

Used to train Whistle PT-BR v6 (`18.54%` full 909-clip FLEURS WER, beating v5_soup
4-for-4 across all 2,418 clean + speaker-sim clips with zero `.cact` runtime overhead).
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class HybridMuon(Optimizer):
    """Apply Muon orthogonalization to 2D/3D hidden matrices and AdamW to all other params."""

    def __init__(
        self,
        muon_params: list[torch.nn.Parameter],
        adamw_params: list[torch.nn.Parameter],
        lr_muon: float = 1.2e-3,
        lr_adamw: float = 3.5e-5,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        groups = [
            {"params": muon_params, "is_muon": True, "lr": lr_muon, "momentum": momentum, "nesterov": nesterov, "weight_decay": weight_decay},
            {"params": adamw_params, "is_muon": False, "lr": lr_adamw, "betas": betas, "eps": eps, "weight_decay": weight_decay},
        ]
        super().__init__(groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["is_muon"]:
                beta = group["momentum"]
                nesterov = group["nesterov"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(beta).add_(g)
                    u = g.add(buf, alpha=beta) if nesterov else buf
                    if u.ndim in (2, 3):
                        orth = zeropower_via_newtonschulz5(u)
                        rms_scale = max(1.0, u.shape[-2] / u.shape[-1]) ** 0.5
                    else:
                        orth = u / (u.norm() + 1e-7)
                        rms_scale = 1.0
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * rms_scale)
            else:
                b1, b2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["step"] += 1
                    t = st["step"]
                    m, v = st["m"], st["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = m / (1.0 - b1 ** t)
                    v_hat = v / (1.0 - b2 ** t)
                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss

