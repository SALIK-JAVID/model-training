"""Create deterministic GSM8K train/validation/test JSONL files."""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


def gold_from_solution(solution: str) -> str:
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*$", solution.strip())
    if not match:
        raise ValueError(f"Could not find GSM8K final answer in: {solution[-80:]!r}")
    return match.group(1).replace(",", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--validation-fraction", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install dependencies with: pip install -r requirements.txt") from exc

    dataset = load_dataset("openai/gsm8k", "main")
    train = [{"question": r["question"], "solution": r["answer"], "gold_answer": gold_from_solution(r["answer"])} for r in dataset["train"]]
    test = [{"question": r["question"], "solution": r["answer"], "gold_answer": gold_from_solution(r["answer"])} for r in dataset["test"]]
    indices = list(range(len(train)))
    random.Random(args.seed).shuffle(indices)
    n_val = round(len(indices) * args.validation_fraction)
    val_ids = set(indices[:n_val])
    train_rows = [row for i, row in enumerate(train) if i not in val_ids]
    val_rows = [row for i, row in enumerate(train) if i in val_ids]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_rows), ("validation", val_rows), ("test", test)):
        with (args.output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {"dataset": "openai/gsm8k", "config": "main", "seed": args.seed,
                "validation_fraction": args.validation_fraction,
                "counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test)}}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
