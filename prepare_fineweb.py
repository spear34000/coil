"""Tokenize FineWeb-Edu (sample-10BT) with the GPT-2 tokenizer into uint16 memmaps.

  python prepare_fineweb.py --tokens 1e9 --out data/fwe
writes data/fwe/train.bin, data/fwe/val.bin (val = first --val_docs documents, never in train).
Streams from the Hub, so no full download is needed. ~2 bytes per token on disk.
"""
import argparse, os, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--tokens", type=float, default=1e9, help="train tokens to write")
p.add_argument("--val_docs", type=int, default=2000)
p.add_argument("--out", default="data/fwe")
p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
p.add_argument("--config", default="sample-10BT")
p.add_argument("--batch_docs", type=int, default=512)
a = p.parse_args()

import tiktoken
from datasets import load_dataset

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token
os.makedirs(a.out, exist_ok=True)
ds = load_dataset(a.dataset, name=a.config, split="train", streaming=True)


def write(path, docs_iter, limit_tokens=None, limit_docs=None):
    cap = int(limit_tokens) if limit_tokens else 50_000_000
    arr = np.memmap(path + ".tmp", dtype=np.uint16, mode="w+", shape=(cap,))
    n, nd, buf, t0 = 0, 0, [], time.time()

    def flush(buf):
        nonlocal n
        for ids in enc.encode_ordinary_batch(buf, num_threads=os.cpu_count() or 4):
            ids = ids + [EOT]
            take = min(len(ids), cap - n)
            arr[n:n + take] = ids[:take]
            n += take
            if n >= cap:
                return True
        return False

    done = False
    for doc in docs_iter:
        buf.append(doc["text"]); nd += 1
        if len(buf) >= a.batch_docs:
            done = flush(buf); buf = []
            if nd % (a.batch_docs * 20) == 0:
                print(f"{path}: {n/1e6:.1f}M tokens, {nd} docs, {n/(time.time()-t0)/1e3:.0f}k tok/s", flush=True)
        if done or (limit_docs and nd >= limit_docs):
            break
    if buf and not done:
        flush(buf)
    arr.flush(); del arr
    final = np.memmap(path, dtype=np.uint16, mode="w+", shape=(n,))
    final[:] = np.memmap(path + ".tmp", dtype=np.uint16, mode="r", shape=(n,))
    final.flush(); os.remove(path + ".tmp")
    print(f"wrote {path}: {n:,} tokens from {nd:,} docs", flush=True)
    return nd


it = iter(ds)
write(os.path.join(a.out, "val.bin"), it, limit_docs=a.val_docs)   # first docs -> val
write(os.path.join(a.out, "train.bin"), it, limit_tokens=a.tokens)  # the rest -> train

os._exit(0)  # skip datasets streaming teardown, which prints a harmless ArrowInvalid traceback
