#!/usr/bin/env bash
cd "$(dirname "$0")"
source ../.venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p logs
for m in efficientnetb0 efficientnetb0_cbam resnet50 densenet121; do
  echo "=== $m started $(date) ==="
  python train.py --model "$m" --data-dir "../plantvillage dataset/color" \
    --epochs 15 --finetune-epochs 10 --batch-size 16 2>&1 | tee -a "logs/$m.log"
  echo "=== $m finished $(date) ==="
done
echo "ALL DONE $(date)"
