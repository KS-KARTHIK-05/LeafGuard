#!/usr/bin/env bash
cd "$(dirname "$0")"
source ../.venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p logs
run () {
  echo "=== $* started $(date) ==="
  python train.py --data-dir "../plantvillage dataset/color" \
    --epochs 15 --finetune-epochs 10 --batch-size 16 "$@" 2>&1 | tee -a logs/overnight.log
  echo "=== $* finished $(date) ==="
}
run --model densenet121 --unfreeze 1000 --tag _full
run --model hybrid --embed-dim 128 --depth 2 --heads 4 --tag _d2e128
run --model hybrid --embed-dim 256 --depth 4 --heads 8 --tag _d4e256
run --model efficientnetb0      --unfreeze 1000 --tag _full
run --model efficientnetb0_cbam --unfreeze 1000 --tag _full
run --model resnet50            --unfreeze 1000 --tag _full
echo "ALL DONE $(date)"
