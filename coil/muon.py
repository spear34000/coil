"""Muon optimizer (momentum + Newton-Schulz orthogonalized update) for 2-D weight matrices.

Reference: K. Jordan et al., "Muon: An optimizer for hidden layers in neural networks" (2024).
Embeddings, the (tied) LM head, norms, gates and other 1-D parameters stay on AdamW.
"""
import torch


@torch.no_grad()
def newton_schulz5(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + eps)
    tr = X.size(0) > X.size(1)
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if tr else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                                      weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(g["momentum"]).add_(p.grad)
                u = p.grad.add(buf, alpha=g["momentum"]) if g["nesterov"] else buf
                u = newton_schulz5(u, g["ns_steps"])
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


def split_params(model, legacy=False):
    """2-D hidden matrices -> Muon; embeddings, head, 1-D params -> AdamW.

    Per-loop gains/gates (Coil g1, g2, s, ib, a: tagged _no_muon) are vectors stacked over loops, not matrices,
    and routers/gates with a single output row are vectors too: both go to AdamW. legacy=True reproduces the
    runs before 2027-01-01, which sent every 2-D parameter (including the per-loop vectors) to Muon."""
    skip = {id(model.tok.weight), id(model.pos.weight), id(model.head.weight)}
    muon, adam = [], []
    for p in model.parameters():
        if legacy:
            is_mat = p.dim() == 2 and id(p) not in skip
        else:
            is_mat = (p.dim() == 2 and id(p) not in skip and min(p.shape) > 1
                      and not getattr(p, "_no_muon", False))
        (muon if is_mat else adam).append(p)
    return muon, adam
