"""Download the datasets used in the experiments into ./data.

  python prepare_data.py tiny   # Tiny Shakespeare, 1.1 MB (round 1)
  python prepare_data.py wiki   # WikiText-103 raw, first 60 MB train bytes + validation (round 2)
"""
import sys, os, urllib.request

os.makedirs("data", exist_ok=True)
what = sys.argv[1] if len(sys.argv) > 1 else "tiny"
if what == "tiny":
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", "data/tiny.txt")
    print("data/tiny.txt")
elif what == "wiki":
    import pyarrow.parquet as pq
    base = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/"
    for remote, local, dst, limit in [("train-00000-of-00002.parquet", "data/wt103.parquet", "data/wt_train.txt", 60_000_000),
                                      ("validation-00000-of-00001.parquet", "data/wt103_val.parquet", "data/wt_val.txt", None)]:
        urllib.request.urlretrieve(base + remote, local)
        t = "".join(pq.read_table(local).column("text").to_pylist())
        b = (t[:limit] if limit else t).encode("utf-8", errors="ignore")
        open(dst, "wb").write(b)
        print(dst, len(b), "bytes")
