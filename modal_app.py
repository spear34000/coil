"""Run Coil commands on a Modal GPU.

  COIL_GPU=T4 modal run modal_app.py --cmd "python bench_gpu.py"
  COIL_GPU=cpu modal run modal_app.py --cmd "python prepare_fineweb.py --tokens 1e9 --out /vol/fwe"
  COIL_GPU=L4 modal run modal_app.py --cmd "python train_gpu.py --preset 60m --data /vol/fwe --out /vol/runs/x ..."

Files written under /vol persist in the Modal volume "coil-data"; fetch them with
  modal volume get coil-data runs/x ./out
Credentials come from MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in the environment (GitHub secrets in CI).
"""
import os
import subprocess

import modal

GPU = os.environ.get("COIL_GPU", "T4")
GPU = None if GPU.lower() in ("", "none", "cpu") else GPU  # COIL_GPU=cpu: data prep without paying for a GPU
TIMEOUT_H = float(os.environ.get("COIL_TIMEOUT_H", "2"))
CPU = float(os.environ.get("COIL_CPU", "4"))          # tokenization and the batch loader need real cores
MEM_MB = int(os.environ.get("COIL_MEM_MB", "8192"))

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy", "tiktoken", "datasets", "pyarrow")
         .add_local_dir(".", "/root/coil", ignore=["data", "data/**", "runs*", ".git", "**/*.pt", "results/**"]))
vol = modal.Volume.from_name("coil-data", create_if_missing=True)
app = modal.App("coil")


@app.function(gpu=GPU, cpu=CPU, memory=MEM_MB, image=image, volumes={"/vol": vol}, timeout=int(TIMEOUT_H * 3600))
def run(cmd: str):
    print("gpu", GPU, "cmd", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd="/root/coil")
    vol.commit()
    if r.returncode:
        raise SystemExit(r.returncode)


@app.local_entrypoint()
def main(cmd: str = "python bench_gpu.py"):
    run.remote(cmd)
