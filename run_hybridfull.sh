#!/usr/bin/env bash
cd "$(dirname "$0")"
source ../.venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p logs
run () {
  echo "=== $* started $(date) ==="
  python train.py --data-dir "../plantvillage dataset/color" \
    --epochs 15 --finetune-epochs 10 --batch-size 16 "$@" 2>&1 | tee -a logs/hybridfull.log
  echo "=== $* finished $(date) ==="
}
run --model hybrid --embed-dim 128 --depth 2 --heads 4 --unfreeze 1000 --tag _d2e128_full
run --model hybrid --embed-dim 256 --depth 4 --heads 8 --unfreeze 1000 --tag _d4e256_full
echo "ALL DONE $(date)"
