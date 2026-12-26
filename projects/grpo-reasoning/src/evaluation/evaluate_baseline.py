"""Evaluate base or trained Qwen3 on GSM8K with Pass@1 and Pass@8."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.prompts.gsm8k import format_qwen3_chat_prompt
from src.rewards.answer_extractor import extract_final_answer
from src.rewards.correctness import correctness_reward


def load_jsonl(
    path: Path, limit: int | None = None, skip_first: int = 0
) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            if line_number <= skip_first:
                continue
            row = json.loads(line)
            if not row.get("question") or "gold_answer" not in row:
                raise ValueError(f"Invalid evaluation record at {path}:{line_number}")
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No evaluation records found in {path}")
    return rows


def generate_texts(
    model: Any,
    tokenizer: Any,
    rendered_prompt: str,
    *,
    count: int,
    sample: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[list[str], list[int]]:
    import torch

    encoded = tokenizer(rendered_prompt, return_tensors="pt").to(model.device)
    options: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sample,
        "num_return_sequences": count,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if sample:
        options.update(temperature=temperature, top_p=top_p)
    with torch.no_grad():
        generated = model.generate(**encoded, **options)
    prompt_tokens = encoded["input_ids"].shape[-1]
    texts, token_counts = [], []
    eos_id = tokenizer.eos_token_id
    eos_ids = set(eos_id if isinstance(eos_id, (list, tuple)) else [eos_id])
    eos_ids.discard(None)
    for sequence in generated:
        completion_ids = sequence[prompt_tokens:]
        token_list = completion_ids.tolist()
        for position, token_id in enumerate(token_list):
            if token_id in eos_ids:
                token_list = token_list[:position + 1]
                break
        completion_ids = sequence.new_tensor(token_list)
        texts.append(tokenizer.decode(completion_ids, skip_special_tokens=False))
        token_counts.append(int(completion_ids.shape[-1]))
    return texts, token_counts


def confidence_interval(rate: float, n: int) -> list[float]:
    """Wilson 95% interval, which remains useful for tiny smoke samples."""
    if n == 0:
        return [0.0, 0.0]
    z = 1.96
    denominator = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / denominator
    margin = z * ((rate * (1 - rate) / n + z * z / (4 * n * n)) ** 0.5) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--adapter-path", type=Path, default=None,
        help="Optional PEFT/LoRA adapter directory to load on top of --model",
    )
    parser.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/baseline"))
    parser.add_argument("--limit", type=int, default=None, help="Use a small subset for a smoke run")
    parser.add_argument(
        "--resume", action="store_true",
        help="Continue after already-saved predictions in the output directory",
    )
    parser.add_argument(
        "--skip-first", type=int, default=0,
        help="Exclude this many initial records (use 1 to reserve the smoke-tested test question)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--thinking-mode", choices=("non-thinking", "thinking"),
        default="non-thinking",
        help="Use concise non-thinking mode for the primary experiment, or thinking mode for a validation ablation",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.skip_first < 0:
        parser.error("--skip-first cannot be negative")
    if args.adapter_path is not None and not args.adapter_path.is_dir():
        parser.error(f"--adapter-path must be an existing directory: {args.adapter_path}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rows = load_jsonl(args.data, args.limit, args.skip_first)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype="auto", device_map="auto"
    )
    if args.adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(args.adapter_path), is_trainable=False
        )
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "predictions.jsonl"
    records = []
    if args.resume and predictions_path.exists():
        with predictions_path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                try:
                    saved = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid saved prediction at {predictions_path}:{line_number}"
                    ) from exc
                records.append(saved)
        if len(records) > len(rows):
            raise ValueError("Saved predictions exceed the current evaluation dataset")
        for index, saved in enumerate(records):
            if saved.get("question") != rows[index]["question"]:
                raise ValueError("Saved predictions do not match this evaluation dataset")
    write_mode = "a" if args.resume else "w"
    with predictions_path.open(write_mode, encoding="utf-8") as predictions_file:
        for index in range(len(records), len(rows)):
            row = rows[index]
            question_seed = args.seed + index + args.skip_first
            torch.manual_seed(question_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(question_seed)
            enable_thinking = args.thinking_mode == "thinking"
            prompt = format_qwen3_chat_prompt(
                tokenizer, row["question"], enable_thinking=enable_thinking
            )
            sampled_texts, sampled_lengths = generate_texts(
                model, tokenizer, prompt, count=8, sample=True,
                max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
            )
            gold = str(row["gold_answer"])
            sampled_answers = [extract_final_answer(text) for text in sampled_texts]
            record = {
                "question_id": index + args.skip_first,
                "question": row["question"],
                "gold_answer": gold,
                "sampled_completions": sampled_texts,
                "sampled_answers": sampled_answers,
                "sampled_correct": [bool(correctness_reward(text, gold)) for text in sampled_texts],
                "sampled_completion_tokens": sampled_lengths,
                "sampling_seed": question_seed,
            }
            records.append(record)
            predictions_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            predictions_file.flush()
            if (index + 1) % 25 == 0 or index + 1 == len(rows):
                print(f"Evaluated {index + 1}/{len(rows)} questions", flush=True)

    n = len(records)
    pass1 = sum(record["sampled_correct"][0] for record in records) / n
    pass8 = sum(any(record["sampled_correct"]) for record in records) / n
    valid_rate = sum(record["sampled_answers"][0] is not None for record in records) / n
    all_lengths = [length for record in records for length in record["sampled_completion_tokens"]]
    mean_length = sum(all_lengths) / len(all_lengths)
    summary = {
        "status": "complete",
        "model_id": args.model,
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "model_revision": None,
        "split": f"gsm8k_{args.data.stem}",
        "records_skipped_from_start": args.skip_first,
        "n_examples": n,
        "prompt_id": f"gsm8k_boxed_{args.thinking_mode}_v1",
        "thinking_mode": args.thinking_mode,
        "decoding": {
            "pass_at_1": {"do_sample": True, "sample_index": 0,
                           "temperature": args.temperature, "top_p": args.top_p,
                           "max_new_tokens": args.max_new_tokens},
            "pass_at_8": {"do_sample": True, "num_samples": 8,
                          "temperature": args.temperature, "top_p": args.top_p,
                          "max_new_tokens": args.max_new_tokens, "seed": args.seed},
        },
        "pass_at_1": pass1,
        "pass_at_1_ci95_wilson": confidence_interval(pass1, n),
        "pass_at_8": pass8,
        "pass_at_8_ci95_wilson": confidence_interval(pass8, n),
        "valid_answer_rate": valid_rate,
        "mean_completion_tokens": mean_length,
        "predictions_file": str(predictions_path),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
