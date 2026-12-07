#!/usr/bin/env bash
set -euo pipefail
: "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to a saved global_step directory}"
RELEASE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$RELEASE_ROOT/scripts/train.sh" "${MODE:-C}" \
    trainer.val_only=true trainer.load_checkpoint_path="$CHECKPOINT_PATH" "$@"
