"""Shared helpers for the external-memory experiments (knn_lm.py, retro.py)."""
import json, os
import numpy as np
import torch
import torch.nn.functional as F
from coil.model import LM


def load_run(d, name):
    """a train.py run (json args + .pt weights) -> (model in eval mode, json log)"""
    j = json.load(open(os.path.join(d, name + ".json"))); g = j["args"]
    m = LM(256, d=g["d"], ctx=g["ctx"], kind=g["kind"], n_layers=g["n_layers"], R=g["R"], Rmin=g["Rmin"],
           Rmax=g["Rmax"], n_pre=g.get("n_pre", 1), n_core=g.get("n_core", 1), n_post=g.get("n_post", 1),
           kv_share=bool(g["kv_share"]), damp=bool(g["damp"]), modulate=bool(g["modulate"]), inject=g["inject"],
           inject_init=g.get("inject_init", 0.0), mlp_act=g.get("mlp_act", "gelu"), lora_rank=g.get("lora_rank", 4),
           coil_lora=bool(g.get("coil_lora", 0)))
    m.load_state_dict(torch.load(os.path.join(d, name + ".pt"), map_location="cpu")); m.eval()
    return m, j


@torch.no_grad()
def features(m, x, R):
    """(normalized hidden state fed to the head, log-probs) at every position, trained depth, no exit"""
    h = m.tok(x) + m.pos(torch.arange(x.shape[1]))
    if m.kind == "dense":
        for blk in m.layers:
            h, _ = blk(h)
    else:
        for blk in m.pre:
            h, _ = blk(h)
        inj = h
        for k in range(R):
            h, _ = m.core_step(h, inj, k, None)
        for blk in m.post:
            h, _ = blk(h)
    z = m.nf(h)
    return z, F.log_softmax(m.head(z), -1)


def window_starts(n, ctx):
    """datastore windows over the first n bytes: stride ctx/2, each window contributes its last ctx/2 positions
    (the first window all ctx), so key i is the hidden state at text position i (value: byte i+1) and every key
    but the first ctx/2 has at least ctx/2 bytes of context"""
    half = ctx // 2
    starts = np.arange(0, n - ctx - 1, half)
    return starts, np.where(starts == 0, 0, half)


def window_hashes(b, L=32):
    """rolling polynomial hash (uint64, wraps) of every L-byte window of b"""
    P = np.uint64(1099511628211)
    b = b.astype(np.uint64); h = np.zeros(len(b) - L + 1, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(L):
            h = h * P + b[j:len(b) - L + 1 + j]
    return h


def seen_mask(ref_hashes, va, ixs, ctx, L=32):
    """ref_hashes: np.unique(window_hashes(reference text)). For each validation window va[i:i+ctx] (i in ixs), True at
    the positions whose L bytes ending at the target byte (L-1 bytes of context + target) occur in the reference text:
    those can be recalled verbatim, the rest need generalization. Returns a flat bool tensor (len(ixs) * ctx)."""
    masks = []
    for i in ixs:  # window k of va[i+2-L : i+ctx+1] ends at target index i+1+k
        if i + 2 - L < 0:
            masks.append(np.zeros(ctx, bool)); continue
        vh = window_hashes(va[i + 2 - L:i + ctx + 1], L)
        j = np.searchsorted(ref_hashes, vh).clip(max=len(ref_hashes) - 1)
        masks.append(ref_hashes[j] == vh)
    return torch.from_numpy(np.concatenate(masks))
