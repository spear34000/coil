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

Arena competitors (same prelude -> shared core x R -> coda topology, re-implemented from the papers):
  rrt    : Relaxed Recursive Transformer (Bae et al. 2024) - per-loop LoRA on every linear of the shared block
  huginn : Huginn (Geiping et al. 2025) - random initial state, adapter([s, e]), log-normal-Poisson random depth,
           truncated backprop through the last k loops
  mor    : Mixture-of-Recursions (Bae et al. 2025) - expert-choice router per recursion, hierarchical top-k with a
           capacity schedule in training, sigmoid router with BCE aux loss and threshold 0.5 (causal) at inference
  ouro   : Ouro / LoopLM (Zhu et al. 2025) - per-loop exit gate, loss = sum_k p_k CE_k - beta * H(p), coda + head
           applied after every loop, exit when the exit CDF passes q at inference
"""
import math
from contextlib import nullcontext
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


class LoopLoRA(nn.Module):
    """Per-loop low-rank delta for one Linear (RRT): y += B_k A_k x. B zero-init -> starts as the shared layer."""

    def __init__(self, n_loops, d_in, d_out, rank):
        super().__init__()
        self.A = nn.Parameter(torch.randn(n_loops, rank, d_in) / math.sqrt(d_in))
        self.B = nn.Parameter(torch.zeros(n_loops, d_out, rank))

    def forward(self, x, k):
        k = min(k, self.A.shape[0] - 1)
        return (x @ self.A[k].t()) @ self.B[k].t()


def _no_muon(p):
    p._no_muon = True  # per-loop gains/gates: vectors stacked over loops, not matrices -> AdamW
    return p


class Attention(nn.Module):
    """fw_heads > 0: the last fw_heads heads are decayed fast-weight (retention, RetNet-style) heads instead of
    softmax heads: y = RMSNorm(((Q K^T / sqrt(hd)) * D) V), D[t,s] = gamma_h^(t-s) for s <= t, fixed
    gamma_h = 1 - 2^(-5-h). Recurrent form S_t = gamma S_{t-1} + k_t v_t^T, y_t = q_t S_t: O(hd^2) state per
    head at decode instead of a KV cache that grows with the context."""

    def __init__(self, d, nh, lora_loops=0, lora_rank=0, fw_heads=0):
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.lora = lora_loops > 0
        if self.lora:
            self.lqkv = LoopLoRA(lora_loops, d, 3 * d, lora_rank)
            self.lo = LoopLoRA(lora_loops, d, d, lora_rank)
        self.fw = int(fw_heads)
        if self.fw:
            assert 0 < self.fw <= nh
            lg = torch.log1p(-torch.pow(2.0, -5.0 - torch.arange(self.fw, dtype=torch.float32)))
            self.register_buffer("fw_loggamma", lg, persistent=False)
            self.fw_norm = nn.Parameter(torch.ones(self.fw * self.hd))  # per-head RMSNorm gain (1-D -> AdamW)

    def retention(self, q, k, v):
        T = q.shape[2]
        t = torch.arange(T, device=q.device)
        diff = (t[:, None] - t[None, :]).to(q.dtype)
        D = torch.where(diff >= 0, torch.exp(self.fw_loggamma[:, None, None] * diff.clamp(min=0)),
                        torch.zeros((), dtype=q.dtype, device=q.device))  # (fw, T, T)
        y = ((q @ k.transpose(-1, -2)) * (self.hd ** -0.5) * D) @ v  # (B, fw, T, hd)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
        return y * self.fw_norm.view(1, self.fw, 1, self.hd)

    def forward(self, x, kv=None, loop=0):
        B, T, D = x.shape
        qkv = self.qkv(x)
        if self.lora:
            qkv = qkv + self.lqkv(x, loop)
        q, k, v = qkv.split(D, dim=-1)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        if kv is None:
            k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
            v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        else:
            k, v = kv
        if self.fw:
            ns = self.nh - self.fw
            yr = self.retention(q[:, ns:], k[:, ns:], v[:, ns:])
            if ns:
                ys = F.scaled_dot_product_attention(q[:, :ns], k[:, :ns], v[:, :ns], is_causal=True)
                yr = torch.cat([ys, yr], 1)
            y = yr.transpose(1, 2).reshape(B, T, D)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        out = self.o(y)
        if self.lora:
            out = out + self.lo(y, loop)
        return out, (k, v)


class Block(nn.Module):
    """Pre-norm block. Optional per-loop modulation (gains + shared-basis low-rank delta on MLP up)."""

    def __init__(self, d, nh, ffn_mult=4, n_loops_mod=0, rank=8, act="gelu", topk=0.0, lora_loops=0, lora_rank=0,
                 fw_heads=0):
        super().__init__()
        # brain-inspired sparse firing: act="relu2" gives naturally sparse units; topk>0 keeps only the
        # strongest fraction of MLP units per token (k-winners-take-all, i.e. lateral inhibition)
        self.act, self.topk, self.last_active = act, topk, None
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = Attention(d, nh, lora_loops, lora_rank, fw_heads)
        self.up = nn.Linear(d, ffn_mult * d, bias=False)
        self.down = nn.Linear(ffn_mult * d, d, bias=False)
        self.lora = lora_loops > 0
        if self.lora:
            self.lup = LoopLoRA(lora_loops, d, ffn_mult * d, lora_rank)
            self.ldown = LoopLoRA(lora_loops, ffn_mult * d, d, lora_rank)
        self.n_loops_mod = n_loops_mod
        if n_loops_mod:
            self.g1 = _no_muon(nn.Parameter(torch.ones(n_loops_mod, d)))
            self.g2 = _no_muon(nn.Parameter(torch.ones(n_loops_mod, d)))
            self.U = nn.Parameter(torch.randn(ffn_mult * d, rank) / math.sqrt(rank))
            self.V = nn.Parameter(torch.randn(rank, d) / math.sqrt(d))
            self.s = _no_muon(nn.Parameter(torch.zeros(n_loops_mod, rank)))  # zero init -> starts as plain shared block

    def forward(self, x, k=0, kv=None):
        if self.n_loops_mod:
            ki = min(k, self.n_loops_mod - 1)
            g1, g2 = self.g1[ki], self.g2[ki]
        else:
            g1 = g2 = None
        a, kv_out = self.attn(self.n1(x, g1), kv, loop=k)
        x = x + a
        h = self.n2(x, g2)
        u = self.up(h)
        if self.lora:
            u = u + self.lup(h, k)
        if self.n_loops_mod:
            u = u + ((h @ self.V.t()) * self.s[ki]) @ self.U.t()
        a = F.relu(u).square() if self.act == "relu2" else F.gelu(u)
        if self.topk > 0:
            nk = max(1, int(self.topk * a.shape[-1]))
            thr = a.abs().topk(nk, dim=-1).values[..., -1:]
            a = a * (a.abs() >= thr)
        if not self.training:
            self.last_active = (a != 0).float().mean().item()
        dn = self.down(a)
        if self.lora:
            dn = dn + self.ldown(a, k)
        x = x + dn
        return x, kv_out


class LM(nn.Module):
    """kind: 'dense' | 'loop' (vanilla) | 'coil' | arena: 'rrt' | 'huginn' | 'mor' | 'ouro'"""

    LOOPED = ("loop", "coil", "rrt", "huginn", "mor", "ouro")

    def __init__(self, vocab, d=128, nh=4, ctx=128, kind="coil", n_layers=6,
                 n_pre=1, n_core=1, n_post=1, R=4, Rmin=2, Rmax=6, rank=8,
                 kv_share=False, damp=True, modulate=True, inject=True, cr=0.0, cr_rho=0.5, inject_init=0.0,
                 inject_decay=0.65, mlp_act="gelu", mlp_topk=0.0,
                 lora_rank=4, huginn_bptt=8, mor_caps=None, mor_aux=0.1, ouro_beta=0.1, ouro_q=0.5,
                 deep_sup=0.0, coil_lora=False, deep_sup_frac=1.0, neuromod=0, fw_heads=0):
        """inject: 0 none | 1 plain h+x | 2 learned per-loop/channel gate (init inject_init)
                   3 fixed schedule h + inject_init*inject_decay**k * x (not learned)
                   4 normalized h + g_k * RMSNorm(x), g_k learned per loop/channel (init inject_init)
        deep_sup: (coil) weight of the mean per-loop CE through coda + head (Ouro-style deep supervision)
        coil_lora: (coil) add RRT-style per-loop LoRA (rank lora_rank) on every linear of the core
        deep_sup_frac: fraction of positions (random each step) whose per-loop CE is computed; the coda still
                       sees the whole sequence. <1 keeps the extra LM-head cost down at large vocab.
        neuromod: (coil, damp) B6 neuromodulation: per-token, per-loop scalar gain on the damped core update,
                  gamma_k(h) = 1 + tanh(w_k . RMSNorm(h) + b_k) from the position's own state (causal),
                  w_k, b_k zero-init -> gamma = 1 (identical to the plain model at init).
                  2: ablation without context, gamma_k = 1 + tanh(b_k).
        fw_heads: (looped kinds) number of shared-core attention heads replaced by decayed fast-weight
                  (retention) heads; prelude/coda keep softmax attention. 0 = unchanged."""
        super().__init__()
        assert kind == "dense" or kind in self.LOOPED, kind
        self.kind, self.R, self.Rmin, self.Rmax = kind, R, Rmin, Rmax
        self.kv_share, self.damp, self.inject = kv_share, damp, int(inject)
        self.inject_on = True  # two-phase training switches injection off for phase 1
        self.cr, self.cr_rho = cr, cr_rho  # contraction regularizer
        self.huginn_bptt, self.mor_caps, self.mor_aux = huginn_bptt, mor_caps, mor_aux
        self.ouro_beta, self.ouro_q, self.deep_sup, self.deep_sup_frac = ouro_beta, ouro_q, deep_sup, deep_sup_frac
        self.aux = torch.zeros(())
        self.neuromod, self.nm_log = int(neuromod), None
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        blk = lambda **kw: Block(d, nh, act=mlp_act, topk=mlp_topk, **kw)
        if kind == "dense":
            self.layers = nn.ModuleList([blk() for _ in range(n_layers)])
        else:
            nm = Rmax if (kind == "coil" and modulate) else 0
            use_lora = kind == "rrt" or (kind == "coil" and coil_lora)
            lora = dict(lora_loops=Rmax, lora_rank=lora_rank) if use_lora else {}
            self.pre = nn.ModuleList([blk() for _ in range(n_pre)])
            fw = dict(fw_heads=fw_heads) if fw_heads else {}
            self.core = nn.ModuleList([blk(n_loops_mod=nm, rank=rank, **lora, **fw) for _ in range(n_core)])
            self.post = nn.ModuleList([blk() for _ in range(n_post)])
            if kind == "coil" and inject in (2, 4):
                # learned per-loop, per-channel injection gate; inject_init=0 starts as no injection, 1 as full injection
                self.ib = _no_muon(nn.Parameter(torch.full((Rmax, d), float(inject_init))))
            if kind == "coil" and inject == 3:
                sched = [float(inject_init) * float(inject_decay) ** k for k in range(Rmax)]
                self.register_buffer("isched", torch.tensor(sched), persistent=False)
            if kind == "coil" and damp:
                # alpha = sigmoid(a); init a=1.0 -> alpha~0.73
                self.a = _no_muon(nn.Parameter(torch.full((Rmax, d), 1.0)))
            if self.neuromod:
                assert kind == "coil" and damp, "neuromod gates the damped coil update"
                if self.neuromod == 1:
                    self.nm_w = _no_muon(nn.Parameter(torch.zeros(Rmax, d)))
                self.nm_b = nn.Parameter(torch.zeros(Rmax))
            if kind == "huginn":
                self.adapter = nn.Linear(2 * d, d, bias=False)
            if kind == "mor":
                self.router = nn.ModuleList([nn.Linear(d, 1, bias=True) for _ in range(Rmax)])
            if kind == "ouro":
                self.gate = nn.Linear(d, 1, bias=True)
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    @staticmethod
    def inj_norm(x, eps=1e-6):
        # weightless RMSNorm: the per-loop/channel gate ib already supplies the scale
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    # ------------------------------------------------------------------ helpers
    def mor_cap(self, k, R):
        """training capacity (fraction of tokens) at recursion k: default linear R/R, (R-1)/R, ..., 1/R"""
        if self.mor_caps:
            return self.mor_caps[min(k, len(self.mor_caps) - 1)]
        return (R - k) / R

    @staticmethod
    def sample_depth(rng, mean, sigma=0.5, cap=16):
        """Huginn: tau ~ N(log(mean) - sigma^2/2, sigma), r ~ Poisson(e^tau) + 1 (E[r] = mean + 1)"""
        tau = rng.normal(math.log(mean) - 0.5 * sigma ** 2, sigma)
        return int(min(cap, rng.poisson(math.exp(tau)) + 1))

    def readout(self, h):
        for blk in self.post:
            h, _ = blk(h)
        return self.head(self.nf(h))

    def nm_gain(self, h, ki):
        """B6: context-dependent global gain (B,T,1) in (0, 2), from each position's own loop-input state"""
        if self.neuromod == 2:  # ablation: the same gain without context, one learned scalar per loop
            g = (1 + torch.tanh(self.nm_b[ki])).expand(h.shape[:-1])
        else:
            g = 1 + torch.tanh(self.inj_norm(h) @ self.nm_w[ki] + self.nm_b[ki])
        if self.nm_log is not None:
            self.nm_log.append([g.mean().item(), g.std().item(), g.min().item(), g.max().item()])
        return g.unsqueeze(-1)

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
        elif self.kind == "huginn":
            x = self.adapter(torch.cat([h, inj], dim=-1))
        else:
            x = h
        new_kvs = []
        for j, blk in enumerate(self.core):
            kv_in = kvs[j] if (kvs is not None) else None
            x, kv = blk(x, k=k, kv=kv_in)
            new_kvs.append(kv)
        if self.kind == "coil" and self.damp:
            alpha = torch.sigmoid(self.a[ki])
            if self.neuromod:
                alpha = alpha * self.nm_gain(h, ki)
            x = h + alpha * (x - h)
        return x, new_kvs

    # ------------------------------------------------------------------ forward
    def forward(self, idx, R=None, exit_eps=None, return_stats=False, targets=None, exit_q=None, x_add=None,
                kd_logp=None, kd_alpha=0.0):
        """targets given -> returns the training loss (CE + any auxiliary terms) instead of logits.
        kd_logp: (B, T, V) teacher log-probs (coil, train.py --distill): the final-loop CE becomes
        (1 - kd_alpha) * CE + kd_alpha * KL(teacher || student); per-loop deep-supervision CE is unchanged.
        exit_eps: convergence exit (any looped kind). exit_q: Ouro exit-CDF threshold.
        MoR always routes (top-k in training, threshold 0.5 at eval).
        x_add: (B, T, d) added to the input embedding (retro.py: retrieved-neighbour features)."""
        B, T = idx.shape
        h = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        if x_add is not None:
            h = h + x_add
        stats = {}
        aux = []
        if self.kind == "dense":
            for blk in self.layers:
                h, _ = blk(h)
            logits = self.head(self.nf(h))
            if targets is not None:
                return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return (logits, stats) if return_stats or exit_eps is not None else logits

        for blk in self.pre:
            h, _ = blk(h)
        inj = h
        R = R or self.R
        if self.kind == "huginn":
            if self.training:
                h = torch.randn_like(inj) * inj.detach().pow(2).mean(-1, keepdim=True).sqrt()
            else:  # deterministic eval: fixed-seed noise
                g = torch.Generator(device="cpu").manual_seed(0)
                h = torch.randn(inj.shape, generator=g).to(inj) * inj.pow(2).mean(-1, keepdim=True).sqrt()
        shared_kv = None
        active = torch.ones(B, T, 1, dtype=torch.bool, device=idx.device)
        loops_used = torch.zeros(B, T, device=idx.device)
        deltas, pen, prev_rel = [], [], None
        per_loop_logits, gates = [], []
        sup = []  # per-loop CE (ouro, coil deep supervision)
        for k in range(R):
            kvs = shared_kv if (self.kv_share and k > 0) else None
            trunc = self.kind == "huginn" and self.training and k < R - self.huginn_bptt
            with torch.no_grad() if trunc else nullcontext():
                h_new, kv = self.core_step(h, inj, k, kvs)
            if self.kv_share and k == 0:
                shared_kv = kv
            if self.kind == "mor":
                score = self.router[min(k, self.Rmax - 1)](h).squeeze(-1)  # (B,T) logit
                g = torch.sigmoid(score)
                elig = active.squeeze(-1)
                if self.training:
                    cap = self.mor_cap(k, R)
                    nsel = max(1, int(math.ceil(cap * T)))
                    masked = score.detach().masked_fill(~elig, float("-inf"))
                    top = masked.topk(nsel, dim=-1).indices
                    sel = torch.zeros_like(elig).scatter_(1, top, True) & elig
                    if self.mor_aux > 0:
                        s_aux = self.router[min(k, self.Rmax - 1)](h.detach()).squeeze(-1)
                        aux.append(self.mor_aux * F.binary_cross_entropy_with_logits(
                            s_aux[elig], sel[elig].float()))
                else:
                    sel = elig & ((g > 0.5) | (k == 0))
                upd = (sel.float() * g).unsqueeze(-1)
                h_new = h + upd * (h_new - h)
                loops_used += sel.float()
                active = sel.unsqueeze(-1)
            elif exit_eps is not None:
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
            if self.kind == "ouro":
                gates.append(torch.sigmoid(self.gate(h).squeeze(-1)))
                if targets is not None or exit_q is not None:
                    per_loop_logits.append(self.readout(h))
            elif self.kind == "coil" and self.deep_sup > 0 and targets is not None and k < R - 1:
                if self.deep_sup_frac >= 1:
                    lg = self.readout(h)
                    sup.append(F.cross_entropy(lg.view(-1, lg.size(-1)), targets.view(-1)))
                else:
                    hh = h
                    for blk in self.post:
                        hh, _ = blk(hh)
                    pos = torch.randperm(T, device=h.device)[:max(1, int(T * self.deep_sup_frac))]
                    lg = self.head(self.nf(hh[:, pos]))
                    sup.append(F.cross_entropy(lg.reshape(-1, lg.size(-1)), targets[:, pos].reshape(-1)))
        self.aux = torch.stack(pen).mean() if pen else torch.zeros(())
        stats["loops_used"] = loops_used.mean().item() if (exit_eps is not None or self.kind == "mor") else R
        stats["deltas"] = deltas

        if self.kind == "ouro" and (targets is not None or exit_q is not None):
            # exit distribution p_k = lambda_k prod_{j<k}(1 - lambda_j), remaining mass on the last loop
            lam = torch.stack(gates, -1)  # (B,T,R)
            lam = torch.cat([lam[..., :-1], torch.ones_like(lam[..., -1:])], -1)
            surv = torch.cumprod(torch.cat([torch.ones_like(lam[..., :1]), 1 - lam[..., :-1]], -1), -1)
            p = lam * surv
            if targets is not None:
                ce = torch.stack([F.cross_entropy(lg.view(-1, lg.size(-1)), targets.view(-1), reduction="none")
                                  .view(B, T) for lg in per_loop_logits], -1)
                ent = -(p * (p + 1e-9).log()).sum(-1)
                return (p * ce).sum(-1).mean() - self.ouro_beta * ent.mean()
            # inference: exit at the first loop where the exit CDF >= q
            cdf = p.cumsum(-1)
            k_exit = (cdf < exit_q).sum(-1).clamp(max=R - 1)  # (B,T)
            L = torch.stack(per_loop_logits, -2)  # (B,T,R,V)
            logits = L.gather(2, k_exit[..., None, None].expand(B, T, 1, L.size(-1))).squeeze(2)
            stats["loops_used"] = (k_exit.float() + 1).mean().item()
            return logits, stats

        logits = self.readout(h)
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if kd_logp is not None:
                V = logits.size(-1)
                kl = F.kl_div(F.log_softmax(logits.view(-1, V), -1), kd_logp.reshape(-1, V),
                              reduction="batchmean", log_target=True)
                self.last_ce, self.last_kl = loss.detach(), kl.detach()
                loss = (1 - kd_alpha) * loss + kd_alpha * kl
            if sup:
                loss = loss + self.deep_sup * torch.stack(sup).mean()
            if self.cr > 0:
                loss = loss + self.cr * self.aux
            if aux:
                loss = loss + torch.stack(aux).sum()
            return loss
        return (logits, stats) if return_stats or exit_eps is not None or self.kind == "mor" else logits

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
