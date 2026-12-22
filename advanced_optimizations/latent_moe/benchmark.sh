#!/usr/bin/env bash
# Run from this folder. For CUDA expose a single free GPU via CUDA_VISIBLE_DEVICES.
set -eu
device=${1:-cuda}
out=${2:-runs/$device}
if [ "$#" -gt 0 ]; then shift; fi
if [ "$#" -gt 0 ]; then shift; fi
if [ "$#" -eq 0 ]; then set -- 1337 1338 1339; fi

case "$device" in
  cpu) options=(--device cpu --iters 500 --eval-interval 100 --eval-iters 20
                --batch-size 16 --block-size 64 --n-embd 64 --n-heads 4
                --n-layers 2 --dropout 0.1 --learning-rate 0.001 --sample-tokens 100) ;;
  cuda) options=(--device cuda --dtype bf16 --sample-tokens 100) ;;
  *) echo "Usage: bash benchmark.sh [cpu|cuda] [output directory] [seeds...]" >&2; exit 2 ;;
esac

for seed in "$@"; do
  python3 train.py "${options[@]}" --seed "$seed" --mode standard --out-dir "$out/standard-$seed"
  python3 train.py "${options[@]}" --seed "$seed" --mode latent --out-dir "$out/latent-$seed"
  python3 train.py "${options[@]}" --seed "$seed" --mode latent --n-experts 8 --top-k 4 \
    --out-dir "$out/expanded-$seed"
done
python3 compare_runs.py "$out" --seeds "$@" --out-dir "$out/results"
