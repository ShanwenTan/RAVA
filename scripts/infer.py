"""Run native Qwen3-VL inference and boxed-answer scoring on externally downloaded data."""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from rava.utils.evaluation import BENCHMARKS, load_rows, question_and_label, resolve_image, score_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Merged Hugging Face model directory, not an FSDP actor directory"
    )
    parser.add_argument(
        "--data-dir", required=True, help="External directory containing dataset_info.json and images/"
    )
    parser.add_argument("--output-dir", required=True, help="Fresh external result directory")
    parser.add_argument("--datasets", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--max-prompt-tokens", type=int, default=4096)
    parser.add_argument("--image-min-pixels", type=int, default=200704)
    parser.add_argument("--image-max-pixels", type=int, default=1003520)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, help="First N questions per benchmark; diagnostic only")
    args = parser.parse_args()
    if min(args.n, args.batch_size, args.max_new_tokens, args.max_prompt_tokens, args.tensor_parallel_size) < 1:
        parser.error("Counts and token limits must be positive")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("Do not repeat benchmark names")
    output = Path(args.output_dir).expanduser().resolve()
    repository = Path(__file__).resolve().parents[1]
    if output == repository or repository in output.parents:
        parser.error("Results must be stored outside the repository")
    if output.exists():
        parser.error("Output directory already exists; use a fresh directory to avoid mixed results")
    model = Path(args.model).expanduser().resolve()
    if not (model / "config.json").is_file():
        parser.error("--model must contain config.json; export FSDP weights first")

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from rava.utils.dataset import process_image

    benchmark_rows = {}
    for benchmark in args.datasets:
        rows = load_rows(args.data_dir, benchmark)
        if args.max_samples is not None:
            rows = rows[: args.max_samples]
        for row in rows:
            question_and_label(row)
            for path in row["images"]:
                resolve_image(args.data_dir, path)
        benchmark_rows[benchmark] = rows
    max_images = max(len(row["images"]) for rows in benchmark_rows.values() for row in rows)
    processor = AutoProcessor.from_pretrained(str(model), local_files_only=True)
    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_prompt_tokens + args.max_new_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        seed=args.seed,
        limit_mm_per_prompt={"image": max_images},
    )
    output.mkdir(parents=True)
    metadata = {
        **vars(args),
        "partial_dataset": args.max_samples is not None,
        "prompt": "native processor, user-only, released dataset question unchanged",
        "grader": "mathruler boxed_math",
        "top_k": -1,
        "repetition_penalty": 1.0,
        "versions": {package: version(package) for package in ("torch", "transformers", "vllm", "mathruler")},
    }
    (output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = {}
    for benchmark, rows in benchmark_rows.items():
        records = []
        with (output / f"{benchmark}.jsonl").open("x") as handle:
            for run in range(args.n):
                sampling = SamplingParams(
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=-1,
                    max_tokens=args.max_new_tokens,
                    seed=args.seed + run,
                )
                for start in range(0, len(rows), args.batch_size):
                    inputs, labels, prompts = [], [], []
                    for row in rows[start : start + args.batch_size]:
                        messages, label = question_and_label(row)
                        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                        if "<|im_start|>system" in prompt:
                            raise ValueError("Unexpected system message in the native prompt")
                        images = [
                            process_image(
                                str(resolve_image(args.data_dir, path)), args.image_min_pixels, args.image_max_pixels
                            )
                            for path in row["images"]
                        ]
                        encoded = processor(
                            images=images or None, text=[prompt], return_tensors="pt", add_special_tokens=False
                        )
                        ids = encoded["input_ids"][0].tolist()
                        if len(ids) > args.max_prompt_tokens:
                            raise ValueError(
                                "Prompt exceeds the configured cap; increase it rather than drop questions"
                            )
                        request = {"prompt_token_ids": ids}
                        if images:
                            request["multi_modal_data"] = {"image": images}
                        inputs.append(request)
                        labels.append(label)
                        prompts.append(prompt)
                    predictions = llm.generate(inputs, sampling, use_tqdm=True)
                    if len(predictions) != len(inputs):
                        raise RuntimeError("Missing inference outputs")
                    for j, prediction in enumerate(predictions):
                        answer = prediction.outputs[0]
                        record = {
                            "id": start + j,
                            "run": run,
                            "seed": args.seed + run,
                            "prompt": prompts[j],
                            "label": labels[j],
                            "predict": answer.text,
                            "finish_reason": answer.finish_reason,
                            "output_tokens": len(answer.token_ids),
                        }
                        records.append(record)
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
        score = score_records(records, args.n)
        score["partial_dataset"] = args.max_samples is not None
        (output / f"{benchmark}_eval.json").write_text(json.dumps(score, indent=2) + "\n")
        results[benchmark] = score
        print(benchmark, json.dumps(score), flush=True)
    summary = {
        "benchmarks": results,
        "macro_accuracy_percent": mean(r["accuracy_percent"] for r in results.values()),
        "complete_eight_benchmarks": set(results) == set(BENCHMARKS) and args.max_samples is None,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Completed inference and scoring: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
