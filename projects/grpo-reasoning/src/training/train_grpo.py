"""Run a small Qwen3 GSM8K GRPO training job."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from src.prompts.gsm8k import format_qwen3_chat_prompt
from src.rewards.correctness import correctness_reward


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def load_training_rows(data_path: Path, limit: int | None) -> list[dict[str, str]]:
    """Read only question and gold answer; never put the worked solution in prompts."""
    rows: list[dict[str, str]] = []
    with data_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            question = record.get("question")
            gold_answer = record.get("gold_answer")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Missing question on line {line_number} of {data_path}")
            if not isinstance(gold_answer, str) or not gold_answer.strip():
                raise ValueError(f"Missing gold_answer on line {line_number} of {data_path}")
            rows.append({"question": question, "gold_answer": gold_answer})
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No usable training rows found in {data_path}")
    return rows


def _completion_text(completion: Any) -> str:
    """Support TRL's plain-text and conversational completion formats."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get("content", "")
        return content if isinstance(content, str) else ""
    if isinstance(completion, list):
        parts = []
        for message in completion:
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                parts.append(message["content"])
        return "\n".join(parts)
    return ""


def gsm8k_correctness_reward(
    completions: list[Any], gold_answer: list[str], **kwargs: Any
) -> list[float]:
    """Give 1 for an exact normalized numeric answer and 0 for all other outputs."""
    if len(completions) != len(gold_answer):
        raise ValueError("TRL supplied different counts of completions and gold answers")
    return [
        correctness_reward(_completion_text(completion), target)
        for completion, target in zip(completions, gold_answer)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/grpo-smoke"))
    parser.add_argument("--limit", type=int, default=50, help="Training rows to use for this run")
    parser.add_argument("--max-steps", type=int, default=2, help="Optimizer updates; 2 is an integration smoke run")
    parser.add_argument(
        "--save-steps", type=int, default=50,
        help="Save a resumable Trainer checkpoint every N optimizer updates",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit < 1 or args.max_steps < 1 or args.save_steps < 1:
        raise ValueError("--limit, --max-steps, and --save-steps must all be positive")
    if not args.data.is_file():
        raise FileNotFoundError(
            f"Training data not found: {args.data}. Run src.data.prepare_gsm8k first."
        )

    rows = load_training_rows(args.data, args.limit)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    examples = [
        {
            # Render the same Qwen3 non-thinking chat input used by the baseline.
            "prompt": format_qwen3_chat_prompt(
                tokenizer, row["question"], enable_thinking=False
            ),
            # This field is passed to the reward function; it is not part of prompt.
            "gold_answer": row["gold_answer"],
        }
        for row in rows
    ]
    dataset = Dataset.from_list(examples)

    use_cuda = torch.cuda.is_available()
    config = GRPOConfig(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        learning_rate=1.0e-5,
        per_device_train_batch_size=1,
        # One prompt produces eight candidates; the effective batch must be divisible by 8.
        gradient_accumulation_steps=8,
        num_generations=8,
        max_prompt_length=512,
        max_completion_length=256,
        temperature=0.8,
        top_p=0.95,
        beta=0.0,
        gradient_checkpointing=True,
        fp16=use_cuda,
        bf16=False,
        model_init_kwargs={"dtype": torch.float16 if use_cuda else torch.float32},
        logging_steps=1,
        save_strategy="steps",
        save_steps=min(args.save_steps, args.max_steps),
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=args.seed,
    )
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=gsm8k_correctness_reward,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(args.output_dir)
    metadata = {
        "status": "complete",
        "model_id": args.model,
        "training_data": str(args.data),
        "training_examples_loaded": len(rows),
        "max_steps": args.max_steps,
        "save_steps": min(args.save_steps, args.max_steps),
        "thinking_mode": "non-thinking",
        "num_generations": 8,
        "max_prompt_length": 512,
        "max_completion_length": 256,
        "seed": args.seed,
        "adapter_output_dir": str(args.output_dir),
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
