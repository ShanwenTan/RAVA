# Training and resume

Run from the repository root after [downloading resources](DATA.md). The single-node recipe uses eight GPUs.
Larger models may require more memory, smaller microbatches or multi-node FSDP.

## Full training

Load the downloaded resource paths and choose a schedule. These commands use two training epochs:

```bash
source "$RAVA_STORAGE/paths-4b.env"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
RUN_NAME=rava-c OUTPUT_DIR="$RAVA_STORAGE/checkpoints/rava-c" \
  bash scripts/train.sh C trainer.total_epochs=2 trainer.max_steps=null
RUN_NAME=rava-i OUTPUT_DIR="$RAVA_STORAGE/checkpoints/rava-i" \
  bash scripts/train.sh I trainer.total_epochs=2 trainer.max_steps=null
```

The overrides remove the YAML's default **130-step cap** to use the **two-epoch duration described in the paper**.

Use I with a distinct output directory for the interleaved run. Defaults are 384 prompts per rollout, 8 responses
per prompt and actor minibatches of 128 prompts: three optimizer updates per trainer step. RAVA-I alternates
on optimizer updates, not gradient-accumulation microsteps. See [method settings](METHOD.md) for auxiliary losses
and reduction conventions. Smaller update/experience microbatches can reduce memory without changing global batches.
Multi-node execution requires a separately provisioned Ray cluster, RAY_ADDRESS and trainer.nnodes; do not attach
to another user's active cluster.

## Resume a full run

Wait for a completed checkpoint before stopping. Resume with the same training settings:

```bash
RUN_NAME=rava-c OUTPUT_DIR="$RAVA_STORAGE/checkpoints/rava-c" bash scripts/train.sh C \
  trainer.total_epochs=2 trainer.max_steps=null \
  trainer.load_checkpoint_path="$RAVA_STORAGE/checkpoints/rava-c/global_step_10"
```

For a two-epoch run retain `trainer.total_epochs=2 trainer.max_steps=null`. Checkpoints are saved every 10 steps;
the default `trainer.save_limit=2` prunes older ones. Use a new output directory for independent experiments.
Preserve world size, dataset, rollout batch, actor global batch, policy epochs and schedule when resuming.
Optimizer and dataloader state are required; merged Hugging Face weights alone cannot resume optimization.
`trainer.max_steps`, when set, is the total step target rather than the number of additional steps.

## Export for inference

```bash
python scripts/merge_checkpoint.py \
  --local_dir "$RAVA_STORAGE/checkpoints/rava-c/global_step_130/actor"
```

Choose a step your run actually saved. The output is `actor/huggingface/`. Export needs sufficient host memory
for all shards. Only load trusted checkpoints. Continue with [inference and scoring](EVALUATION.md).
