#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
PYTHON="${NEXTLLM_PYTHON:-$PROJECT_DIR/.venv/bin/python}"
PARENT_CHECKPOINT="$($PYTHON -c 'from checkpoint import find_latest_checkpoint; print(find_latest_checkpoint("checkpoints/drive-v3"))')"
exec "$PYTHON" -u sft_probe.py --parent "$PARENT_CHECKPOINT" \
 --train_file data/hf-native/train.jsonl --val_file data/hf-native/val.jsonl \
 --checkpoint_dir checkpoints/hf-native-sft --epochs 3 --batch_size 4 --lr 0.0003 --seed 42 "$@"
