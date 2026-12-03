#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
PYTHON="${NEXTLLM_PYTHON:-$PROJECT_DIR/.venv/bin/python}"
if compgen -G 'checkpoints/corpus-v2/checkpoint_*.pt' > /dev/null; then
  START=(--resume_from auto)
else
  INITIAL_CHECKPOINT="$($PYTHON -c 'from checkpoint import find_latest_checkpoint; print(find_latest_checkpoint("checkpoints/identity-v1"))')"
  START=(--init_from "$INITIAL_CHECKPOINT")
fi
exec "$PYTHON" -u train.py "${START[@]}" \
  --corpus_file data/corpus-v2/train.txt --val_file data/corpus-v2/val.txt \
  --checkpoint_dir checkpoints/corpus-v2 \
  --epochs 5 --batch_size 4 --lr 0.0003 --seed 42 \
  --save_every_steps 10 --save_every_seconds 30 --keep_checkpoints 3 "$@"
