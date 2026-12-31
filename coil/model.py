"""Coil: CPU-first looped transformer.

Topology: prelude (unique) -> core (shared, looped R times) -> coda (unique)

Coil additions over a vanilla looped transformer:
  1. Input anchoring   : core input = h_k + inject (prelude output re-injected every loop)
  2. Damped update     : h_{k+1} = h_k + a_k * (core(h_k + inject) - h_k),  a_k = sigmoid per channel, per loop
  3. Shared-basis loop modulation (SBLM):
        W_up(k) x = W_up x + U (s_k * (V x))   U,V shared across loops (cache-resident), s_k in R^r per loop
        + per-loop RMSNorm gains
  4. Elastic-depth training: R ~ Uniform{Rmin..Rmax} per step
  5. Convergence exit at inference: token stops looping when ||h_k - h_{k-1}|| / ||h_{k-1}|| < eps
  6. (option) First-loop KV sharing: loops k>=2 reuse K,V of loop 1 -> KV cache size independent of R
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x, gain=None):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        w = self.w if gain is None else self.w * gain
        return x * w


class Attention(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, kv=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        if kv is None:
            k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
            v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        else:
            k, v = kv
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D)), (k, v)


class Block(nn.Module):
    """Pre-norm block. Optional per-loop modulation (gains + shared-basis low-rank delta on MLP up)."""

    def __init__(self, d, nh, ffn_mult=4, n_loops_mod=0, rank=8, act="gelu", topk=0.0):
        super().__init__()
        # brain-inspired sparse firing: act="relu2" gives naturally sparse units; topk>0 keeps only the
        # strongest fraction of MLP units per token (k-winners-take-all, i.e. lateral inhibition)
        self.act, self.topk, self.last_active = act, topk, None
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = Attention(d, nh)
        self.up = nn.Linear(d, ffn_mult * d, bias=False)
        self.down = nn.Linear(ffn_mult * d, d, bias=False)
        self.n_loops_mod = n_loops_mod
        if n_loops_mod:
            self.g1 = nn.Parameter(torch.ones(n_loops_mod, d))
            self.g2 = nn.Parameter(torch.ones(n_loops_mod, d))
            self.U = nn.Parameter(torch.randn(ffn_mult * d, rank) / math.sqrt(rank))
            self.V = nn.Parameter(torch.randn(rank, d) / math.sqrt(d))
            self.s = nn.Parameter(torch.zeros(n_loops_mod, rank))  # zero init -> starts as plain shared block

    def forward(self, x, k=0, kv=None):
        if self.n_loops_mod:
            ki = min(k, self.n_loops_mod - 1)
            g1, g2 = self.g1[ki], self.g2[ki]
        else:
            g1 = g2 = None
        a, kv_out = self.attn(self.n1(x, g1), kv)
        x = x + a
        h = self.n2(x, g2)
        u = self.up(h)
        if self.n_loops_mod:
            u = u + ((h @ self.V.t()) * self.s[ki]) @ self.U.t()
        a = F.relu(u).square() if self.act == "relu2" else F.gelu(u)
        if self.topk > 0:
            k = max(1, int(self.topk * a.shape[-1]))
            thr = a.abs().topk(k, dim=-1).values[..., -1:]
            a = a * (a.abs() >= thr)
        if not self.training:
            self.last_active = (a != 0).float().mean().item()
        x = x + self.down(a)
        return x, kv_out


class LM(nn.Module):
    """kind: 'dense' | 'loop' (vanilla) | 'coil'"""

    def __init__(self, vocab, d=128, nh=4, ctx=128, kind="coil", n_layers=6,
                 n_pre=1, n_core=1, n_post=1, R=4, Rmin=2, Rmax=6, rank=8,
                 kv_share=False, damp=True, modulate=True, inject=True, cr=0.0, cr_rho=0.5, inject_init=0.0,
                 inject_decay=0.65, mlp_act="gelu", mlp_topk=0.0):
        """inject: 0 none | 1 plain h+x | 2 learned per-loop/channel gate (init inject_init)
                   3 fixed schedule h + inject_init*inject_decay**k * x (not learned)
                   4 normalized h + g_k * RMSNorm(x), g_k learned per loop/channel (init inject_init)"""
        super().__init__()
        self.kind, self.R, self.Rmin, self.Rmax = kind, R, Rmin, Rmax
        self.kv_share, self.damp, self.inject = kv_share, damp, int(inject)
        self.inject_on = True  # two-phase training switches injection off for phase 1
        self.cr, self.cr_rho = cr, cr_rho  # contraction regularizer
        self.aux = torch.zeros(())
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        if kind == "dense":
            self.layers = nn.ModuleList([Block(d, nh, act=mlp_act, topk=mlp_topk) for _ in range(n_layers)])
        else:
            nm = Rmax if (kind == "coil" and modulate) else 0
            self.pre = nn.ModuleList([Block(d, nh, act=mlp_act, topk=mlp_topk) for _ in range(n_pre)])
            self.core = nn.ModuleList([Block(d, nh, n_loops_mod=nm, rank=rank, act=mlp_act, topk=mlp_topk) for _ in range(n_core)])
            self.post = nn.ModuleList([Block(d, nh, act=mlp_act, topk=mlp_topk) for _ in range(n_post)])
            if kind == "coil" and inject in (2, 4):
                # learned per-loop, per-channel injection gate; inject_init=0 starts as no injection, 1 as full injection
                self.ib = nn.Parameter(torch.full((Rmax, d), float(inject_init)))
            if kind == "coil" and inject == 3:
                sched = [float(inject_init) * float(inject_decay) ** k for k in range(Rmax)]
                self.register_buffer("isched", torch.tensor(sched), persistent=False)
            if kind == "coil" and damp:
                # alpha = sigmoid(a); init a=1.0 -> alpha~0.73
                self.a = nn.Parameter(torch.full((Rmax, d), 1.0))
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    @staticmethod
    def inj_norm(x, eps=1e-6):
        # weightless RMSNorm: the per-loop/channel gate ib already supplies the scale
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    def core_step(self, h, inj, k, kvs):
        ki = min(k, self.Rmax - 1)
        if self.kind == "coil" and not self.inject_on:
            x = h
        elif self.kind == "coil" and self.inject == 2:
            x = h + self.ib[ki] * inj
        elif self.kind == "coil" and self.inject == 3:
            x = h + self.isched[ki] * inj
        elif self.kind == "coil" and self.inject == 4:
            x = h + self.ib[ki] * self.inj_norm(inj)
        elif self.kind == "coil" and self.inject:
            x = h + inj
        else:
            x = h
        new_kvs = []
        for j, blk in enumerate(self.core):
            kv_in = kvs[j] if (kvs is not None) else None
            x, kv = blk(x, k=k, kv=kv_in)
            new_kvs.append(kv)
        if self.kind == "coil" and self.damp:
            ki = min(k, self.Rmax - 1)
            alpha = torch.sigmoid(self.a[ki])
            x = h + alpha * (x - h)
        return x, new_kvs

    def forward(self, idx, R=None, exit_eps=None, return_stats=False):
        B, T = idx.shape
        h = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        stats = {}
        if self.kind == "dense":
            for blk in self.layers:
                h, _ = blk(h)
        else:
            for blk in self.pre:
                h, _ = blk(h)
            inj = h
            R = R or self.R
            shared_kv = None
            active = torch.ones(B, T, 1, dtype=torch.bool, device=idx.device)
            loops_used = torch.zeros(B, T, device=idx.device)
            deltas = []
            prev_rel = None
            pen = []
            for k in range(R):
                kvs = shared_kv if (self.kv_share and k > 0) else None
                h_new, kv = self.core_step(h, inj, k, kvs)
                if self.kv_share and k == 0:
                    shared_kv = kv
                if exit_eps is not None:
                    rel = (h_new - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-6)
                    deltas.append(rel.mean().item())
                    h_new = torch.where(active, h_new, h)
                    loops_used += active.squeeze(-1).float()
                    active = active & (rel.unsqueeze(-1) >= exit_eps)
                elif return_stats:
                    rel = (h_new - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-6)
                    deltas.append(rel.mean().item())
                if self.training and self.cr > 0:
                    rel_t = ((h_new - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-6)).mean()
                    if prev_rel is not None:
                        # hinge: want delta_{k+1} <= rho * delta_k  (empirical contraction factor q <= rho)
                        pen.append(F.relu(rel_t - self.cr_rho * prev_rel.detach()))
                    prev_rel = rel_t
                h = h_new
            self.aux = torch.stack(pen).mean() if pen else torch.zeros(())
            stats["loops_used"] = loops_used.mean().item() if exit_eps is not None else R
            stats["deltas"] = deltas
            for blk in self.post:
                h, _ = blk(h)
        logits = self.head(self.nf(h))
        return (logits, stats) if return_stats or exit_eps is not None else logits

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
