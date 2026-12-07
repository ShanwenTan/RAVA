"""Score an existing inference JSONL without loading a model or requiring GPUs."""

import argparse
import json
from pathlib import Path

from rava.utils.evaluation import score_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.output).expanduser().resolve()
    repo = Path(__file__).resolve().parents[1]
    if path == repo or repo in path.parents:
        parser.error("Results must be outside the repository")
    records = [json.loads(line) for line in Path(args.predictions).read_text().splitlines() if line.strip()]
    result = score_records(records, args.n)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
