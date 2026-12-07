"""Portable input handling and mean-accuracy scoring for the released benchmark data."""

import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

BENCHMARKS = (
    "hiyouga_geometry3k",
    "We-Math_We-Math",
    "FanqingM_MMK12",
    "AI4Math_MathVerse",
    "MathLLMs_MathVision",
    "DynaMath_DynaMath_Sample",
    "lscpku_LogicVista",
    "MMMU_MMMU_Pro",
)


def resolve_image(data_dir, value):
    root = Path(data_dir).resolve()
    relative = str(value).removeprefix("./")
    if relative.startswith("data/"):
        relative = relative[5:]
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"Image missing or outside the evaluation data directory: {value}")
    return path


def question_and_label(row):
    messages = row["messages"]
    if len(messages) != 2 or [m["role"] for m in messages] != ["user", "assistant"]:
        raise ValueError("Expected the released user-question / assistant-reference data format")
    question, label = messages[0]["content"], messages[1]["content"]
    if not isinstance(question, str) or not isinstance(label, str):
        raise ValueError("Question and answer reference must be strings")
    if question.count("<image>") != len(row["images"]):
        raise ValueError("Question image placeholders do not match the supplied images")
    content = []
    for i, part in enumerate(question.split("<image>")):
        if i:
            content.append({"type": "image"})
        if part:
            content.append({"type": "text", "text": part})
    return [{"role": "user", "content": content}], label


def boxed_accuracy(prediction, label):
    from mathruler.grader import extract_boxed_content, grade_answer

    # Same normalization, boxed extraction and answer verifier as PAPO-Eval's boxed_math.
    normalized = re.sub(r"\s*(<|>|/)\s*", r"\1", prediction)
    return float(grade_answer(extract_boxed_content(normalized), label))


def score_records(records, n, scorer=boxed_accuracy):
    if n < 1:
        raise ValueError("n must be positive")
    groups = defaultdict(dict)
    labels = {}
    for row in records:
        key, run = str(row["id"]), row["run"]
        if not isinstance(run, int) or not 0 <= run < n or run in groups[key]:
            raise ValueError(f"Duplicate or invalid repeat: question {key}, run {run}")
        if key in labels and labels[key] != row["label"]:
            raise ValueError(f"Conflicting labels for question {key}")
        labels[key] = row["label"]
        groups[key][run] = scorer(row["predict"], row["label"])
    if not groups or any(set(runs) != set(range(n)) for runs in groups.values()):
        raise ValueError("Incomplete evaluation: every question must have exactly n repeats")
    run_accuracies = [mean(runs[i] for runs in groups.values()) for i in range(n)]
    return {
        "n_rollout": n,
        "questions": len(groups),
        "total_examples": len(records),
        "avg_mean_accuracy": mean(run_accuracies),
        "accuracy_percent": 100 * mean(run_accuracies),
        "run_accuracy_percent": [100 * value for value in run_accuracies],
        "run_std_percent": 100 * stdev(run_accuracies) if n > 1 else None,
        "std_convention": "sample standard deviation across repeat accuracies (ddof=1)",
        "empty_outputs": sum(not row["predict"].strip() for row in records),
        "truncated_outputs": sum(row.get("finish_reason") == "length" for row in records),
    }


def load_rows(data_dir, benchmark):
    root = Path(data_dir).resolve()
    info = json.loads((root / "dataset_info.json").read_text())
    path = (root / info[benchmark]["file_name"]).resolve()
    if root not in path.parents:
        raise ValueError("Dataset file must remain inside the evaluation data directory")
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Empty or invalid benchmark: {benchmark}")
    return rows
