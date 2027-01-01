# K6 on the laptop GPU (Intel Arc 140V, XPU): Coil+ seed 0, then seed 1. Muon + GELU, 300M tokens each,
# same settings as the Kaggle notebook. Baselines: Coil 3.805 / 3.806, dense8 3.827, dense12 3.776 (Kaggle T4).
#
# Run from the repo root in PowerShell (keep the laptop plugged in and stop it from sleeping):
#   git pull
#   powershell -ExecutionPolicy Bypass -File laptop_k6.ps1
# Safe to re-run after an interruption: data prep is skipped once done, and training resumes from
# runs_laptop\<name>\ckpt.pt. Results are copied to results\r9_laptop_coilplus\ at the end of each run.
$ErrorActionPreference = "Stop"

if (-not (Test-Path .venv-xpu)) { python -m venv .venv-xpu }
$py = ".\.venv-xpu\Scripts\python.exe"
& $py -m pip install -q --upgrade pip
& $py -m pip install -q torch --index-url https://download.pytorch.org/whl/xpu
& $py -m pip install -q numpy tiktoken datasets pyarrow
& $py -c "import torch; assert torch.xpu.is_available(), 'XPU not available: update the Intel Arc graphics driver'; print('torch', torch.__version__, '|', torch.xpu.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "PyTorch cannot see the Arc GPU" }

if (-not (Test-Path data\fwe\train.bin)) {
    & $py prepare_fineweb.py --tokens 1e9 --out data/fwe
    if ($LASTEXITCODE -ne 0) { throw "data prep failed" }
}

$common = @("--preset", "60m", "--tokens", "3e8", "--micro_bs", "8", "--data", "data/fwe", "--opt", "muon",
            "--eval_every", "50", "--ckpt_every", "50", "--device", "xpu",
            "--kind", "coil", "--n_pre", "2", "--n_core", "4", "--n_post", "2",
            "--R", "2", "--Rmin", "1", "--Rmax", "3", "--inject", "2", "--inject_init", "0.5", "--elastic_pR", "0.5",
            "--cr", "1.0", "--deep_sup", "0.3", "--deep_sup_frac", "0.25", "--coil_lora", "1", "--lora_rank", "8")
New-Item -ItemType Directory -Force runs_laptop | Out-Null
foreach ($s in 0, 1) {
    $name = "coil_plus_muon_s$s"
    if (Test-Path "results\r9_laptop_coilplus\$name\final.json") { Write-Host "$name already done"; continue }
    Write-Host "=== $name ==="
    & $py train_gpu.py @common --seed $s --out "runs_laptop/$name" | Tee-Object -FilePath "runs_laptop\$name.log" -Append
    if ($LASTEXITCODE -ne 0) { throw "$name failed (re-run this script to resume)" }
    $dst = "results\r9_laptop_coilplus\$name"
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item "runs_laptop\$name\final.json", "runs_laptop\$name\log.jsonl", "runs_laptop\$name\config.json" $dst
}
Write-Host "done. push the results with:"
Write-Host "  git add results/r9_laptop_coilplus; git commit -m 'K6 laptop: Coil+ seed 0/1'; git push"
