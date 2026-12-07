"""Download external assets, check inputs, and prepare a small training smoke test."""

import argparse
import json
import os
import shlex
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
DATASETS = {
    "train": "chamber111/VPPO_ViRL39K_train",
    "validation": "chamber111/VPPO_MMK12_validation",
}


def external_path(value):
    path = Path(value).expanduser().resolve()
    if path == REPOSITORY or REPOSITORY in path.parents:
        raise ValueError("Store models, datasets and generated outputs outside the code repository.")
    return path


def model_files(path):
    """Check that a complete model snapshot, rather than only its config, is present."""
    if not (path / "config.json").is_file():
        raise ValueError(f"Missing model config: {path / 'config.json'}")
    index = path / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards:
            raise ValueError("The model weight index is empty.")
        for name in shards:
            shard = (path / name).resolve()
            if path not in shard.parents or not shard.is_file() or not shard.stat().st_size:
                raise ValueError(f"Missing or invalid weight shard: {name}")
    elif not (path / "model.safetensors").is_file():
        raise ValueError("Missing model.safetensors or its sharded index.")


def download(args):
    from huggingface_hub import HfApi, snapshot_download

    root = external_path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    model_id = f"Qwen/Qwen3-VL-{args.model_size}B-Instruct"
    resources = [("model", model_id, "model", args.model_revision, root / "models" / model_id.split("/")[1])]
    resources += [
        (key, repo, "dataset", getattr(args, f"{key}_revision"), root / "datasets" / key)
        for key, repo in DATASETS.items()
    ]
    records = []
    for key, repo, kind, revision, destination in resources:
        external_path(destination)
        sha = HfApi().repo_info(repo_id=repo, repo_type=kind, revision=revision).sha
        record = {"key": key, "repo_id": repo, "repo_type": kind, "revision": sha}
        lock = root / f"{key}-{args.model_size}b.source.json"
        # Do not mix files from two revisions in an existing snapshot directory.
        if destination.exists() and any(destination.iterdir()):
            if not lock.exists() or json.loads(lock.read_text()) != record:
                raise ValueError(f"Use a fresh external root for a changed or untracked snapshot: {destination}")
        lock.write_text(json.dumps(record, indent=2) + "\n")
        snapshot_download(repo_id=repo, repo_type=kind, revision=sha, local_dir=str(destination))
        records.append({**record, "directory": str(destination)})
    model_files(resources[0][-1])
    paths = {
        "RAVA_STORAGE": root,
        "MODEL_PATH": resources[0][-1],
        "TRAIN_DATA": root / "datasets/train",
        "VAL_DATA": root / "datasets/validation",
        "HF_HOME": root / "cache/huggingface",
    }
    env = root / f"paths-{args.model_size}b.env"
    env.write_text("".join(f"export {key}={shlex.quote(str(value))}\n" for key, value in paths.items()))
    (root / f"sources-{args.model_size}b.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Downloads complete. Run: source {shlex.quote(str(env))}")


def preflight(args):
    # The CLI --help and filesystem helpers intentionally do not import the GPU stack.
    from rava.utils.dataset import RLHFDataset
    from rava.utils.tokenizer import get_processor, get_tokenizer

    paths = {key: external_path(os.environ[key]) for key in ("MODEL_PATH", "TRAIN_DATA", "VAL_DATA")}
    model_files(paths["MODEL_PATH"])
    tokenizer = get_tokenizer(str(paths["MODEL_PATH"]), local_files_only=True)
    processor = get_processor(str(paths["MODEL_PATH"]), local_files_only=True)
    for key in ("TRAIN_DATA", "VAL_DATA"):
        dataset = RLHFDataset(
            str(paths[key]),
            tokenizer,
            processor,
            prompt_key="problem",
            answer_key="answer",
            image_key="images",
            max_prompt_length=4096,
            min_pixels=200704,
            max_pixels=1003520,
            format_prompt=str(REPOSITORY / "examples/prompts/reasoning.jinja"),
            filter_overlong_prompts=False,
        )
        if not len(dataset):
            raise ValueError(f"Empty dataset: {key}")
        for i in range(min(args.samples, len(dataset))):
            row = dataset.dataset[i]
            if not isinstance(row.get("problem"), str) or "answer" not in row:
                raise ValueError(f"{key} row {i}: expected problem and answer fields")
            images = row.get("images", [])
            if not images or row["problem"].count("<image>") != len(images):
                raise ValueError(f"{key} row {i}: image placeholders and images do not match")
            rendered = processor.apply_chat_template(
                dataset._build_messages(row), tokenize=False, add_generation_prompt=True
            )
            if "<|im_start|>system" in rendered:
                raise ValueError("Unexpected system message in the rendered training prompt")
            dataset[i]  # Exercise image decoding, rendering, tokenization and position IDs on CPU.
        print(f"{key}: {len(dataset)} rows; checked {min(args.samples, len(dataset))} complete input examples")
    if args.cuda:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() < 8:
            raise ValueError("This single-node recipe requires eight visible CUDA GPUs.")
        print("Eight CUDA devices visible; this does not yet validate distributed training.")
    print("Input preflight passed. No model weights were loaded into GPU memory.")


def smoke_data(args):
    from datasets import load_dataset

    output = external_path(args.output)
    if output.exists():
        raise ValueError(f"Smoke data destination already exists; choose a fresh path: {output}")
    # Validate both inputs before creating any output.
    datasets = {}
    for key, count in (("TRAIN_DATA", 32), ("VAL_DATA", 8)):
        source = external_path(os.environ[key])
        dataset = load_dataset(str(source), split="train")
        if len(dataset) < count:
            raise ValueError(f"{key}: need at least {count} examples for this smoke recipe")
        datasets[key] = dataset.select(range(count))
    for key, dataset in datasets.items():
        destination = output / ("train" if key == "TRAIN_DATA" else "validation")
        destination.mkdir(parents=True)
        dataset.to_parquet(str(destination / "train.parquet"))
    print(f"Smoke data prepared at {output}; these small subsets are not benchmark results.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dl = commands.add_parser("download", help="Download a base model and both datasets outside the repository")
    dl.add_argument("--root", required=True)
    dl.add_argument("--model-size", choices=("4", "8", "32"), default="4")
    for name in ("model", "train", "validation"):
        dl.add_argument(f"--{name}-revision", default="main")
    dl.set_defaults(func=download)
    check = commands.add_parser("preflight", help="Check local inputs with the actual training data loader")
    check.add_argument("--samples", type=int, default=8)
    check.add_argument("--cuda", action="store_true")
    check.set_defaults(func=preflight)
    smoke = commands.add_parser(
        "smoke-data", help="Create 32 training and 8 validation examples outside the repository"
    )
    smoke.add_argument("--output", required=True)
    smoke.set_defaults(func=smoke_data)
    args = parser.parse_args()
    if getattr(args, "samples", 1) < 1:
        parser.error("--samples must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
