"""Measure how much quality a training-free Coil conversion keeps.

  python convert/eval_coilify.py --model Qwen/Qwen3-0.6B-Base --text data/wt_val.txt \
      --configs "2:2:2:0:cycle,2:2:2:64:cycle,2:2:4:256:cycle" --out results/convert/qwen3_0.6b.json
config = n_pre:n_post:share:rank:grouping   (rank may be e.g. e90 for 90% residual energy)
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coilify import coilify

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
p.add_argument("--text", default="data/wt_val.txt")
p.add_argument("--configs", required=True)
p.add_argument("--nseq", type=int, default=16)
p.add_argument("--seqlen", type=int, default=512)
p.add_argument("--threads", type=int, default=2)
p.add_argument("--out", default="")
a = p.parse_args()
torch.set_num_threads(a.threads)

from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
orig = {k: v.clone() for k, v in model.state_dict().items() if ".layers." in k}

text = open(a.text, encoding="utf-8", errors="ignore").read()
ids = tok(text[:400_000], return_tensors="pt").input_ids[0]
step = (len(ids) - a.seqlen - 1) // a.nseq
seqs = torch.stack([ids[i * step:i * step + a.seqlen] for i in range(a.nseq)])


@torch.no_grad()
def ppl():
    nll, n = 0.0, 0
    for s in seqs.split(1):
        out = model(s, labels=s)
        nll += out.loss.item() * s.numel(); n += s.numel()
    return math.exp(nll / n)


rows = []
t = time.time(); base = ppl()
L = len(model.model.layers)
rows.append(dict(config="original", ppl=base, unique_params=sum(p.numel() for p in model.parameters()), sec=time.time() - t))
print(rows[-1], flush=True)
for cfg in a.configs.split(","):
    n_pre, n_post, share, rank, grouping = cfg.split(":")
    mode, r = ("energy", int(rank[1:])) if rank.startswith("e") else ("fixed", int(rank))
    model.load_state_dict(orig, strict=False)
    t = time.time()
    st = coilify(model, int(n_pre), int(n_post), int(share), r, grouping, mode)
    v = ppl()
    rows.append(dict(config=cfg, ppl=v, ppl_ratio=v / base, unique_params=st["unique_params"],
                     param_ratio=st["unique_params"] / st["dense_params"],
                     mean_rank=sum(st["ranks"]) / len(st["ranks"]), sec=time.time() - t))
    print(rows[-1], flush=True)
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"model": a.model, "layers": L, "nseq": a.nseq, "seqlen": a.seqlen, "rows": rows}, open(a.out, "w"), indent=1)
