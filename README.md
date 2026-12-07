# RAVA: Rank-Aware Visual Allocation

Official implementation of **Rethinking Visual Credit Assignment in Multimodal Reinforcement Learning** (AAAI 2027).

Shanwen Tan, Haoxiang Cao, Yiwei Fu, Wei Ju, Deyi Ji, Qi Zhu, Chaoqun Wang, and Shaofeng Zhang

[Overview](#overview) · [Main Results](#main-results) · [Installation](#installation) · [Training](#training) · [Evaluation](#evaluation-and-checkpoint-export) · [Citation](#citation)

## Overview

Sequence-level rewards do not specify which tokens rely on visual evidence. **RAVA** turns
decision-relative visual responses into sequence-relative ranks, then allocates a bounded
gradient budget to visually supported tokens through sequence-structured credit transport.

![RAVA overview: original and intervened images are evaluated at the same generated prefix, followed by perceptual response estimation and rank-calibrated gradient allocation.](assets/method-overview.png)

*Method overview from Figure 2 of the paper.*

- **Decision-relative attribution:** compare visual support for the sampled token against plausible alternatives under clean and intervened images.
- **Rank calibration:** convert perceptual responses into within-sequence priorities.
- **Structured allocation:** distribute a fixed credit budget while controlling concentration and encouraging local coherence.
- **Two schedules:** **RAVA-C** uses continuous weights at every optimizer update; **RAVA-I** alternates continuous and sparse allocation.

The paper uses a competitor size of **K = 5**, allocation budget ratio **ρ = 0.4**, and
regularization coefficient **τ = 0.12**. See [Method and configuration](docs/METHOD.md) for implementation details.

## Main Results

Results below are reproduced from **Tables 2 and 3 of the paper**. Benchmark entries report
**mean accuracy@8 ± standard deviation (%)**, with decoding temperature **1.0** and eight
runs with distinct random seeds. **Avg.** is the paper-reported macro-average over eight benchmarks.

| Backbone | RAVA-I Avg. (%) | RAVA-C Avg. (%) |
| --- | ---: | ---: |
| Qwen3-VL-4B | 69.2 | **69.8** |
| Qwen3-VL-8B | 71.7 | **72.3** |
| Qwen3-VL-32B | 78.4 | **78.8** |

### Qwen3-VL-4B and Qwen3-VL-8B

[![Table 2: complete comparison on MathVerse, DynaMath, MMK12, Geo3K, MathVision, We-Math, LogicVista, and MMMU-Pro at 4B and 8B scales.](assets/main-results-4b-8b.png)](assets/main-results-4b-8b.png)

### Qwen3-VL-32B

[![Table 3: complete comparison on eight multimodal reasoning benchmarks at the Qwen3-VL-32B scale.](assets/main-results-32b.png)](assets/main-results-32b.png)

Click either table to view the complete paper-reported results at full resolution.

## Installation

Use Linux, Python 3.10 or later, a CUDA 12.8-compatible toolchain/driver, and eight GPUs for the
single-node training recipe. The 4B configuration has been run on eight 80-GB A800 GPUs;
memory requirements depend on model size and batch settings.
Clone the repository and enter its root:

```bash
git clone https://github.com/ShanwenTan/RAVA.git
cd RAVA
```

Create the environment and install dependencies:

```bash
conda create -n rava python=3.10 -y
conda activate rava
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pip install -e .
python -m pip check
```

FlashAttention must match the installed PyTorch/CUDA ABI. Optional experiment tracking is disabled by default;
install with `python -m pip install -e '.[tracking]'` and configure credentials in your environment if needed.
The installation recipe pins PyTorch 2.8.0, Transformers 4.57.0 and vLLM 0.11.0.

## Data and model inputs

Data and models are **not included in this repository**. Download them into an absolute external storage
directory. We use the same released ViRL39K training data, MMK12 validation data and eight-benchmark data
bundle as [VPPO](https://github.com/huaixuheqing/VPPO-RL). Model initialization uses the official
[4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct),
[8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), or
[32B](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) **Qwen3-VL-Instruct** weights.

```bash
export RAVA_STORAGE=/absolute/path/outside/repository/rava-assets-4b
export HF_HOME="$RAVA_STORAGE/cache/huggingface"
python scripts/prepare.py download --root "$RAVA_STORAGE" --model-size 4
source "$RAVA_STORAGE/paths-4b.env"
python scripts/prepare.py preflight --samples 8
```

The downloader records exact Hub revisions and generates MODEL_PATH, TRAIN_DATA and VAL_DATA settings.
Use local **Parquet directories**, not individual shard filenames. The released data needs no extra conversion.
See [data/model downloads](docs/DATA.md) for direct Hugging Face commands, other model scales and data format details.

## Training

Choose RAVA-C or RAVA-I. The following commands use the paper's two-epoch duration:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# RAVA-C
RUN_NAME=rava-c OUTPUT_DIR="$RAVA_STORAGE/checkpoints/rava-c" \
  bash scripts/train.sh C trainer.total_epochs=2 trainer.max_steps=null
# RAVA-I (alternative schedule)
RUN_NAME=rava-i OUTPUT_DIR="$RAVA_STORAGE/checkpoints/rava-i" \
  bash scripts/train.sh I trainer.total_epochs=2 trainer.max_steps=null
```

Each independent run needs its own output directory. The overrides above remove the YAML's default
130-step cap. See [training and checkpoint resume](docs/TRAINING.md) for configuration details.

## Evaluation and checkpoint export

```bash
python scripts/merge_checkpoint.py \
  --local_dir "$RAVA_STORAGE/checkpoints/rava-c/global_step_130/actor"
hf download chamber111/VPPO-Eval --repo-type dataset \
  --local-dir "$RAVA_STORAGE/datasets/evaluation"
CUDA_VISIBLE_DEVICES=0 python scripts/infer.py \
  --model "$RAVA_STORAGE/checkpoints/rava-c/global_step_130/actor/huggingface" \
  --data-dir "$RAVA_STORAGE/datasets/evaluation/data" \
  --n 8 --temperature 1.0 --top-p 1.0 --max-new-tokens 8192 \
  --output-dir "$RAVA_STORAGE/results/eight-benchmarks"
```

Replace the checkpoint step with one actually saved, or supply an already merged trained model. This command
loads the model, performs inference and writes predictions, benchmark scores and `summary.json` outside the
repository. It uses the same released data and boxed-answer grading rule as VPPO/PAPO-Eval with native Qwen3-VL
prompt rendering. Omitting `--datasets` selects all eight benchmarks.
See [evaluation settings, multi-GPU inference and CPU rescoring](docs/EVALUATION.md).
The separate `scripts/evaluate.sh` entry point runs training-time validation, not the eight-benchmark suite.

## Model checkpoints

Trained checkpoint download links are not currently provided. To evaluate a model trained with this
repository, export its checkpoint as described above. Base model downloads are listed in
[data and base models](docs/DATA.md).

## Citation

```bibtex
@inproceedings{tan2027rethinking,
  title     = {Rethinking Visual Credit Assignment in Multimodal Reinforcement Learning},
  author    = {Tan, Shanwen and Cao, Haoxiang and Fu, Yiwei and Ju, Wei and
               Ji, Deyi and Zhu, Qi and Wang, Chaoqun and Zhang, Shaofeng},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements and license

This implementation builds on open-source multimodal training infrastructure. Third-party
attributions are listed in [NOTICE](NOTICE); the source is distributed under the [Apache 2.0 license](LICENSE).

Additional documentation: [method and settings](docs/METHOD.md), [data preparation](docs/DATA.md),
[training](docs/TRAINING.md), and [evaluation](docs/EVALUATION.md).
