#!/usr/bin/env bash
set -euo pipefail
python validate.py \
  --data_dir ./data \
  --batch_size 32 \
  --n_batches 32 \
  --output results.json \
  --seed 42
