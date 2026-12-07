# Inference and evaluation

This repository includes a native Qwen3-VL inference entry point and a CPU-only scorer. They use the released
[VPPO-Eval data bundle](https://huggingface.co/datasets/chamber111/VPPO-Eval) and the same boxed-answer normalization,
extraction and `mathruler.grade_answer` rule as [PAPO-Eval](https://github.com/xhguo7/PAPO-Eval).
Installing PAPO-Eval separately is not required for these commands.

## 1. Download evaluation data outside the repository

```bash
hf download chamber111/VPPO-Eval --repo-type dataset \
  --local-dir "$RAVA_STORAGE/datasets/evaluation"
export EVAL_DATA="$RAVA_STORAGE/datasets/evaluation/data"
```

EVAL_DATA must contain `dataset_info.json`, `vppo/` and `images/`. Keep the released directory structure:
image references such as `./data/images/...` are resolved against this directory by the included loader.
No symlink or copy into the code repository is needed. Do not replace the released filtered subsets with the full
upstream datasets. For a fixed snapshot add `--revision <commit>` and retain the commit in your experiment records.

Supported benchmark keys:

| Benchmark | CLI key |
| --- | --- |
| Geo3K | `hiyouga_geometry3k` |
| We-Math | `We-Math_We-Math` |
| MMK12 | `FanqingM_MMK12` |
| MathVerse | `AI4Math_MathVerse` |
| MathVision | `MathLLMs_MathVision` |
| DynaMath | `DynaMath_DynaMath_Sample` |
| LogicVista | `lscpku_LogicVista` |
| MMMU-Pro | `MMMU_MMMU_Pro` |

## 2. Select a model

Use the `actor/huggingface/` directory produced by [checkpoint export](TRAINING.md#export-for-inference), or an
already merged trained model. To evaluate the base model, use the downloaded Qwen weights instead.
Do not pass an unmerged FSDP actor directory.

```bash
export EVAL_MODEL="$RAVA_STORAGE/checkpoints/rava-c/global_step_130/actor/huggingface"
```

Choose the actual checkpoint step. `config.json`, processor/tokenizer files and all weight shards must be present.

## 3. Full evaluation

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python scripts/infer.py \
  --model "$EVAL_MODEL" --data-dir "$EVAL_DATA" \
  --tensor-parallel-size 8 --n 8 --temperature 1.0 --top-p 1.0 \
  --max-new-tokens 8192 --output-dir "$RAVA_STORAGE/results/eight-benchmarks"
```

Omitting `--datasets` selects all eight. This portable command uses **tensor parallelism**, not eight independent
data shards. Preserve the same backend, model revision and settings across compared methods.
Use a fresh output directory. Empty answers remain in the scoring denominator; interrupted runs do not
produce a completed summary. Do not set `--max-samples` for full benchmark results.

The native model processor renders the released user question unchanged; the assistant reference is removed
before rendering. No system prompt is added. The dataset already includes the think/boxed instruction, so it is
not appended a second time. Defaults are 4096 prompt tokens, 8192 generated tokens, image pixel bounds
200704–1003520, temperature 1.0, top-p 1.0, top-k disabled and repetition penalty 1.0. Repeat seeds are
`seed, seed+1, ..., seed+n-1`. Overlong prompts fail explicitly rather than dropping benchmark questions.

The data and scoring rule follow VPPO/PAPO-Eval; this native Qwen3-VL runner is not a byte-identical copy of
PAPO-Eval's inference backend and does not guarantee bitwise reproduction across library versions or GPU layouts.
If using PAPO-Eval directly, follow its setup guide, supply this same data bundle and audit rendered prompts,
image limits and response caps: its default Qwen2-VL template and short response limit are not automatically
equivalent to these settings.

## 4. Read and independently rescore outputs

Each benchmark produces:

- `<benchmark>.jsonl`: question ID, repeat, seed, prompt, reference, prediction, finish reason and output length.
- `<benchmark>_eval.json`: mean accuracy, per-repeat accuracy, sample standard deviation, empty/truncated counts.
- `settings.json`: the resolved command-line settings and whether a sample limit was used.
- `summary.json`: completed benchmark results and their macro-average; it distinguishes partial runs.

```bash
python scripts/score.py \
  --predictions "$RAVA_STORAGE/results/eight-benchmarks/hiyouga_geometry3k.jsonl" \
  --n 8 --output "$RAVA_STORAGE/results/geometry3k-rescore.json"
```

Scoring needs no GPU or model. Every question must have exactly n uniquely indexed repeats with consistent
references. Empty or unparseable predictions stay in the denominator and are judged by the same verifier.
Missing or duplicate repeats are errors. Mean accuracy@n averages correctness over the repeats and questions;
it is **not pass@n** or majority-vote accuracy. `avg_mean_accuracy` is a fraction, while `accuracy_percent` is
0–100. `run_std_percent` uses sample standard deviation (ddof=1), and is null for a single repeat. This convention
is recorded in the output metadata.
