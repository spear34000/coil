#!/usr/bin/env bash
# Arena (r8): Coil vs loop-transformer competitors on CPU WikiText bytes, Muon, 3000 steps, 0.64M-class models.
# usage: ./arena.sh NAME [NAME ...]    e.g. ./arena.sh rrt_s0 ouro_s1     (runs 4 at a time, one thread each)
#        a _mlrXX suffix sets --muon_lr 0.XX, e.g. ./arena.sh dense6_mlr04_s0 coil_plus2_mlr01_s0
# outputs: runs_arena/NAME.{json,log,pt}; copy json/log to results/r8_arena/ when done
set -euo pipefail
COMMON="--data data/wt_train.txt --val_data data/wt_val.txt --out runs_arena --steps 3000 --opt muon --lat 0"
cfg() {
  case "$1" in
    dense6)   echo "--kind dense --n_layers 6" ;;
    dense3)   echo "--kind dense --n_layers 3" ;;
    dense4)   echo "--kind dense --n_layers 4" ;;
    dense5)   echo "--kind dense --n_layers 5" ;;
    loop)     echo "--kind loop --elastic 0" ;;
    coil)     echo "--kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0" ;;
    coil_legacy) echo "--kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0 --muon_legacy 1" ;;
    rrt)      echo "--kind rrt --R 4 --Rmax 4 --elastic 0 --lora_rank 4" ;;
    huginn)   echo "--kind huginn --R 4" ;;
    mor)      echo "--kind mor --R 4 --Rmax 4 --elastic 0" ;;
    ouro)     echo "--kind ouro --R 4 --Rmax 4 --elastic 0 --ouro_beta 0.1" ;;
    coil_ds)  echo "--kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0 --deep_sup 0.3" ;;
    coil_plus) echo "--kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0 --deep_sup 0.3 --coil_lora 1 --lora_rank 4" ;;
    coil_plus2) echo "--kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0 --deep_sup 0.3 --coil_lora 1 --lora_rank 2" ;;
    coil256)  echo "--d 256 --kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0" ;;
    coil_plus256) echo "--d 256 --kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0 --deep_sup 0.3 --coil_lora 1 --lora_rank 4" ;;
    rrt256)   echo "--d 256 --kind rrt --R 4 --Rmax 4 --elastic 0 --lora_rank 8" ;;
    dense3_256) echo "--d 256 --kind dense --n_layers 3" ;;
    coil_plus_c2) echo "--kind coil --n_core 2 --R 2 --Rmin 1 --Rmax 3 --inject 2 --inject_init 0.5 --elastic_pR 0.5 --cr 1.0 --deep_sup 0.3 --coil_lora 1 --lora_rank 2" ;;
    coil_plus_p2) echo "--kind coil --n_pre 2 --n_post 2 --R 2 --Rmin 1 --Rmax 3 --inject 2 --inject_init 0.5 --elastic_pR 0.5 --cr 1.0 --deep_sup 0.3 --coil_lora 1 --lora_rank 2" ;;
    coil_lora) echo "--kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0 --coil_lora 1 --lora_rank 4" ;;
    *) echo "unknown config $1" >&2; exit 1 ;;
  esac
}
mkdir -p runs_arena
for n in "$@"; do
  base="${n%_s*}"; seed="${n##*_s}"; extra=""
  if [[ $base == *_mlr* ]]; then extra="--muon_lr 0.${base##*_mlr}"; base="${base%_mlr*}"; fi
  c=$(cfg "$base") || exit 1
  echo "python train.py --name $n $c $extra --seed $seed $COMMON > runs_arena/$n.log 2>&1"
done | xargs -P 4 -I{} bash -c "{}"
