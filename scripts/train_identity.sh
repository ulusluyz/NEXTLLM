#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec bash run_training.sh \
  --preset tiny \
  --corpus_file data/identity/train.txt --val_file data/identity/val.txt \
  --checkpoint_dir checkpoints/identity-v1 \
  --epochs 40 --seq_len 256 --batch_size 4 --lr 0.001 \
  --save_every_steps 10 --save_every_seconds 30 --keep_checkpoints 3 \
  --seed 42 "$@"
