#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -n "${NEXTLLM_PYTHON:-}" ]]; then
    recipe_python="$NEXTLLM_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    recipe_python=.venv/bin/python
else
    recipe_python=python3
fi
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
case "${1:-check}" in
    check)
        if [[ $# -gt 1 ]]; then echo 'Kullanım: run_olmo3.sh check' >&2; exit 2; fi
        exec "$recipe_python" -m nextllm_v2.flow
        ;;
    train|eval)
        case "${2:-}" in
            pretrain|midtrain|longcontext|sft|dpo|rlvr) ;;
            *) echo 'Aşama: pretrain | midtrain | longcontext | sft | dpo | rlvr' >&2; exit 2 ;;
        esac
        if [[ $# -ne 2 ]]; then echo 'Kullanım: run_olmo3.sh train|eval ASAMA' >&2; exit 2; fi
        if [[ $1 == eval ]]; then exec "$recipe_python" scripts/evaluate_olmo3_stage.py "$2"; fi
        exec "$recipe_python" -m nextllm_v2.flow --stage "$2" --train
        ;;
    *) echo 'Kullanım: run_olmo3.sh check | train ASAMA | eval ASAMA' >&2; exit 2 ;;
esac
