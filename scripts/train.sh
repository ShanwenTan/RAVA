#!/usr/bin/env bash
set -euo pipefail
MODE=${1:-C}
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in C|I) ;; *) echo 'Expected allocation schedule C or I' >&2; exit 2 ;; esac
: "${MODEL_PATH:?Set MODEL_PATH to pretrained model weights}"
: "${TRAIN_DATA:?Set TRAIN_DATA to the training parquet dataset}"
: "${VAL_DATA:?Set VAL_DATA to the validation parquet dataset}"
RELEASE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$RELEASE_ROOT"
export RUN_NAME=${RUN_NAME:-allocation-${MODE,,}}
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a checkpoint directory outside the repository}"
export OUTPUT_DIR
"${PYTHON_BIN:-python}" - "$OUTPUT_DIR" "$RELEASE_ROOT" <<'PY'
import sys
from pathlib import Path
output, repository = (Path(p).expanduser().resolve() for p in sys.argv[1:])
if output == repository or repository in output.parents:
    raise SystemExit("OUTPUT_DIR must be outside the code repository")
PY
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec "${PYTHON_BIN:-python}" -m rava.trainer.main config=configs/train.yaml \
    worker.actor.credit_schedule="$MODE" "$@"
