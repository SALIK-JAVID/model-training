"""Create deterministic GSM8K train/validation/test JSONL files."""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


def gold_from_solution(solution: str) -> str:
    if not isinstance(solution, str):
        raise ValueError("GSM8K solution must be text")
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*$", solution.strip())
    if not match:
        raise ValueError(f"Could not find GSM8K final answer in: {solution[-80:]!r}")
    return match.group(1).replace(",", "")


def prepare_rows(records: list[dict[str, str]]) -> list[dict[str, str]]:
    """Validate source records and retain question, solution, and gold answer."""
    rows = []
    for index, record in enumerate(records):
        question = record.get("question")
        solution = record.get("answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Record {index} has an empty or invalid question")
        if not isinstance(solution, str) or not solution.strip():
            raise ValueError(f"Record {index} has an empty or invalid answer")
        rows.append({"question": question.strip(), "solution": solution,
                     "gold_answer": gold_from_solution(solution)})
    questions = [row["question"] for row in rows]
    if len(set(questions)) != len(questions):
        raise ValueError("Duplicate questions found within a dataset split")
    return rows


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
    train = prepare_rows(list(dataset["train"]))
    test = prepare_rows(list(dataset["test"]))
    indices = list(range(len(train)))
    random.Random(args.seed).shuffle(indices)
    n_val = round(len(indices) * args.validation_fraction)
    val_ids = set(indices[:n_val])
    train_rows = [row for i, row in enumerate(train) if i not in val_ids]
    val_rows = [row for i, row in enumerate(train) if i in val_ids]
    if set(row["question"] for row in train_rows) & set(row["question"] for row in val_rows):
        raise ValueError("Training and validation questions overlap")
    if set(row["question"] for train_row in train for row in [train_row]) & set(row["question"] for row in test):
        raise ValueError("Official train and test questions overlap")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_rows), ("validation", val_rows), ("test", test)):
        with (args.output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {"dataset": "openai/gsm8k", "config": "main", "seed": args.seed,
                "validation_fraction": args.validation_fraction,
                "counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test)}}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Prepared GSM8K splits (all questions nonempty, all answers parsed, no duplicates):")
    for name, rows in (("train", train_rows), ("validation", val_rows), ("test", test)):
        print(f"  {name:10} {len(rows):,} examples")
        for row in rows[:2]:
            print(f"    sample gold={row['gold_answer']!r}; question={row['question'][:100]!r}")


if __name__ == "__main__":
    main()
