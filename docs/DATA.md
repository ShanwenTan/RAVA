# Data and base models

Store all downloads in an **absolute directory outside this repository**, visible to all training workers.
We use the same released data as [VPPO](https://github.com/huaixuheqing/VPPO-RL#-datasets):

| Purpose | Download |
| --- | --- |
| ViRL39K training | [chamber111/VPPO_ViRL39K_train](https://huggingface.co/datasets/chamber111/VPPO_ViRL39K_train) |
| MMK12 validation | [chamber111/VPPO_MMK12_validation](https://huggingface.co/datasets/chamber111/VPPO_MMK12_validation) |
| Eight-benchmark evaluation | [chamber111/VPPO-Eval](https://huggingface.co/datasets/chamber111/VPPO-Eval) |

The training release copies TIGER-Lab/ViRL39K. The validation release copies the **test split** of FanqingM/MMK12;
it is packaged as `train-*.parquet` and loaded with split `train`. This packaging name does not change its original
split. Do not present validation on it as a separate unseen MMK12 test. Respect upstream licenses and attribution.

| Base model | Hugging Face |
| --- | --- |
| 4B | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| 8B | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| 32B | [Qwen/Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) |

These are base instruction-tuned weights, not trained RAVA checkpoints. Use the complete **Instruct** snapshot,
including tokenizer and processor files, not a Thinking, quantized or MoE substitute.

## Download and check

After installing the environment, run from the repository root:

```bash
export RAVA_STORAGE=/absolute/path/outside/repository/rava-assets-4b
export HF_HOME="$RAVA_STORAGE/cache/huggingface"
python scripts/prepare.py download --root "$RAVA_STORAGE" --model-size 4
source "$RAVA_STORAGE/paths-4b.env"
python scripts/prepare.py preflight --samples 8
```

This downloads the base model and both datasets, checks model shard presence, and records resolved Hub commits
in `sources-4b.json`. The generated environment file sets MODEL_PATH, TRAIN_DATA and VAL_DATA. For 8B or 32B,
choose a fresh storage root and use `--model-size 8` or `32`. To repeat a download exactly, use the recorded
`--model-revision`, `--train-revision`, and `--validation-revision`. Changed revisions require a fresh root;
interrupted downloads of the same revision can resume. No credentials are written into these files.

Preflight tests sample rows through the actual image loader and processor without loading model weights.
On a GPU host, `--cuda` additionally checks eight visible devices. It is not a full dataset scan or training test.

## Manual download alternative

The [`hf` CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) is included with `huggingface_hub`.
If it is absent, install `huggingface_hub>=0.34,<1` in the prepared environment.

```bash
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir "$RAVA_STORAGE/models/Qwen3-VL-4B-Instruct"
hf download chamber111/VPPO_ViRL39K_train --repo-type dataset --local-dir "$RAVA_STORAGE/datasets/train"
hf download chamber111/VPPO_MMK12_validation --repo-type dataset --local-dir "$RAVA_STORAGE/datasets/validation"
export MODEL_PATH="$RAVA_STORAGE/models/Qwen3-VL-4B-Instruct"
export TRAIN_DATA="$RAVA_STORAGE/datasets/train"
export VAL_DATA="$RAVA_STORAGE/datasets/validation"
```

Replace the model ID for other scales. Add `--revision <commit>` to pin manual downloads. If authentication is
required, use `hf auth login` privately. Configure any required proxy in your own shell, never in committed code.

## Input schema

The released Parquet directories need **no conversion**. Pass the directory, not one Parquet filename:
the loader uses `datasets.load_dataset(directory, split="train")`. Do not manually merge the six training shards.

Each record contains a question string (`problem`), an answer reference (`answer`), and an `images` list.
Image entries may be filenames or image records understood by the dataset loader. Image paths must be accessible
from every training worker. The fields can be renamed through data.prompt_key, data.answer_key and data.image_key.

The processor renders a user-only question and image input. The response instruction requests reasoning between
`<think>` and `</think>` and a final answer in `\boxed{}`. No system message is added by the supplied template.
The answer reference is passed to the verifier, not inserted into the training question.

The count of `<image>` placeholders in each question must equal the number of images.
Model weights, images and datasets are downloaded separately and remain subject to their upstream licenses.
