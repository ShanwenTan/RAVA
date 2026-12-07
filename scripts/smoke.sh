#!/usr/bin/env bash
set -euo pipefail
MODE=${1:-C}
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in C|I) ;; *) echo 'Expected C or I' >&2; exit 2 ;; esac
: "${SMOKE_DATA:?Set SMOKE_DATA to the external smoke-data directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a fresh external smoke checkpoint directory}"
RELEASE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export TRAIN_DATA="$SMOKE_DATA/train"
export VAL_DATA="$SMOKE_DATA/validation"
export RUN_NAME=${RUN_NAME:-smoke-${MODE,,}}
# Resume uses the same batch sizes and schedules, changing only max_steps and load_checkpoint_path.
exec bash "$RELEASE_ROOT/scripts/train.sh" "$MODE" \
    trainer.max_steps=2 trainer.total_epochs=2 trainer.save_freq=1 trainer.save_limit=3 \
    trainer.val_freq=2 trainer.val_before_train=false trainer.max_try_make_batch=4 \
    algorithm.online_filtering=false data.rollout_batch_size=8 data.val_batch_size=8 \
    data.max_response_length=256 data.filter_overlong_prompts_workers=1 \
    worker.actor.global_batch_size=8 worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.actor.use_torch_compile=false \
    worker.ref.offload.offload_params=true worker.rollout.enforce_eager=true \
    worker.rollout.gpu_memory_utilization=0.5 worker.rollout.max_num_batched_tokens=4352 \
    worker.rollout.val_override_config.n=1 "$@"
