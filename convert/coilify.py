"""Convert a pretrained Hugging Face decoder (Llama/Qwen/Mistral-style layer layout) into a Coil-shaped model.

Prelude = first n_pre layers (kept exact), Coda = last n_post layers (kept exact).
The middle layers are grouped into `c = M / share` shared slots. Each slot's weights are the
average of its member layers (Relaxed Recursive "Average" init); each member keeps a rank-r
correction (truncated SVD of its residual to the average) = a per-loop LoRA. Norm weights stay
per-loop (they are tiny).

grouping:
  cycle : slot j <- layers j, j+c, j+2c, ...   (the core stack is looped `share` times, as in Coil)
  block : slot j <- layers j*share ... j*share+share-1   (each slot repeats in place)

For quality measurement the converted weights are written back as W_shared + B@A, which computes
exactly what the Coil execution computes; unique-parameter counts are reported analytically.
"""
import torch

LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def _get(mod, path):
    for p in path.split("."):
        mod = getattr(mod, p)
    return mod


def groups_for(M, share, grouping):
    assert M % share == 0, f"middle layers {M} not divisible by share {share}"
    c = M // share
    if grouping == "cycle":
        return [[j + k * c for k in range(share)] for j in range(c)]
    return [[j * share + k for k in range(share)] for j in range(c)]


@torch.no_grad()
def coilify(model, n_pre=2, n_post=2, share=2, rank=0, grouping="cycle", rank_mode="fixed"):
    """In-place. rank_mode: 'fixed' = same rank for every matrix;
    'energy' = rank so that the kept singular values hold `rank`% of the residual energy (rank in 1..100)."""
    layers = model.model.layers
    L = len(layers)
    mid = list(range(n_pre, L - n_post))
    groups = [[mid[i] for i in g] for g in groups_for(len(mid), share, grouping)]
    stats = {"dense_params": sum(p.numel() for p in model.parameters()), "lora_params": 0,
             "removed_params": 0, "ranks": []}
    for g in groups:
        for name in LINEARS:
            Ws = [_get(layers[i], name).weight.data.float() for i in g]
            avg = torch.stack(Ws).mean(0)
            stats["removed_params"] += avg.numel() * (len(g) - 1)
            for i, W in zip(g, Ws):
                delta = W - avg
                r = 0
                if rank_mode == "fixed" and rank > 0:
                    r = min(rank, min(delta.shape))
                    U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                elif rank_mode == "energy" and rank > 0:
                    U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                    e = (S ** 2).cumsum(0) / (S ** 2).sum()
                    r = int((e < rank / 100).sum().item()) + 1
                if r > 0:
                    approx = (U[:, :r] * S[:r]) @ Vh[:r]
                    stats["lora_params"] += r * (delta.shape[0] + delta.shape[1])
                else:
                    approx = 0
                stats["ranks"].append(r)
                _get(layers[i], name).weight.data.copy_((avg + approx).to(W.dtype))
    stats["unique_params"] = stats["dense_params"] - stats["removed_params"] + stats["lora_params"]
    stats["groups"] = groups
    return stats
