# Small Model Reasoning with GRPO

Active project: study whether GRPO can improve **Qwen3-0.6B** mathematical reasoning on GSM8K. The detailed Qwen3-0.6B plan is in [spec (1).md](spec/spec%20(1).md). [spec.md](spec/spec.md) is an earlier Qwen3-1.7B plan and is retained as source material; this project follows the 0.6B choice.

## What is a training prompt?

A training prompt is the input shown to the model for one problem. It is made from a fixed instruction plus the question. For Natalia's GSM8K example, it would be:

```text
Solve the following math problem.
Give exactly one final numerical answer in the format \boxed{number}.
Do not write anything before or after the boxed answer.

Problem:
Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
```

The worked solution and `gold_answer` are not shown to the model. The gold answer is held by the reward code, which checks the model's generated answer.

## How the GRPO training example flows

```mermaid
flowchart TD
    A["GSM8K record: question + worked solution + gold answer"] --> B["Build prompt: fixed instruction + question only"]
    A --> E["Keep gold answer hidden from model"]
    B --> C["Qwen3-0.6B receives prompt"]
    C --> D["Generate 8 candidate answers: group size 8"]
    D --> F["Reward code extracts each candidate's final answer"]
    E --> F
    F --> G["Score candidates against the hidden gold answer"]
    G --> H["GRPO compares rewards within the group"]
    H --> I["Update model so better-scoring answers become more likely"]
```

The flow diagram illustrates outcome-based GRPO. For the primary experiment, Qwen3 non-thinking mode is used to keep generations concise; correctness is still checked against the GSM8K gold answer. Baseline and trained evaluations must use the same prompt, mode, and decoding settings.

## Current status

- GSM8K is prepared locally: 6,875 train, 598 validation, and 1,319 official test examples (seed 42, 8% validation). Generated data is ignored by Git.
- The active protocol is Qwen3-0.6B in non-thinking mode, with boxed numerical answers and a 256-token completion cap. Thinking mode remains a separate validation ablation because most thinking-mode samples reached the 1,024-token cap.
- The baseline is complete on 1,318 held-out test examples. The first official test question was used for smoke debugging and excluded.
- Base-model baseline: Pass@1 **50.68%** (95% Wilson CI 47.99–53.38%), Pass@8 **78.30%** (95% Wilson CI 75.99–80.44%), valid-answer rate **99.77%**, mean completion length **153.95 tokens**.
- The baseline is saved in `results/baseline.json`. GRPO training has not started yet; no post-training results exist.
- The local prompt/reward test suite previously passed 13 tests; the evaluator also completed the full baseline end to end on Kaggle.

## GRPO training smoke run

`src/training/train_grpo.py` is the first training entry point. It reads only `data/train.jsonl`, builds each prompt with the same Qwen3 non-thinking template as the baseline, and keeps `gold_answer` out of the model input. The reward code gives each completion `1` when its extracted numeric answer matches the gold answer and `0` otherwise.

The default smoke run loads at most 50 training examples and performs 2 optimizer updates. Each prompt generates a group of 8 candidates. This checks that data loading, prompt formatting, reward calculation, LoRA setup, generation, and a training update work together. It is too small to claim that GRPO improved the model. Longer runs save resumable checkpoints every 50 updates by default and keep the latest two.

Install the project requirements in the GPU runtime, then run from this project directory:

```bash
python -m src.training.train_grpo \
  --data data/train.jsonl \
  --limit 50 \
  --max-steps 2 \
  --save-steps 2 \
  --output-dir /kaggle/working/grpo-smoke
```

The output directory contains the LoRA adapter, tokenizer files, Trainer checkpoint, and `training_summary.json`. Keep that directory in Kaggle output or copy it to persistent Drive storage before the runtime ends; checkpoint/model files are not committed to Git. `--resume-from-checkpoint /kaggle/working/grpo-run/checkpoint-50` can resume from a saved Trainer checkpoint if the runtime was interrupted.

After the smoke run completes, inspect the training log for finite loss/reward values and check `training_summary.json`. Then evaluate the adapter on validation data with the same non-thinking prompt and decoding settings as the baseline. Do not use the smoke run as the final trained model or evaluate it on the held-out test set.

## Where model results are recorded

Use `results/baseline.json` for the original, untrained Qwen3-0.6B evaluation and `results/trained.json` for the trained checkpoint evaluation. Both files use the same fields and test-set protocol. Record actual **Pass@1 and Pass@8**, valid-answer rate, completion length, model identifier/revision, thinking mode, and decoding settings. Keep unknown values as `null`; never fill in target or guessed scores. See [results/README.md](results/README.md).

## Dependencies and commands

From this directory, activate the local environment and run the tests:

```bash
source .venv/bin/activate
pytest -q
```

To prepare the dataset (requires Hugging Face access):

```bash
python -m src.data.prepare_gsm8k
```

Generated data and checkpoints stay out of Git. See the repository `.gitignore`.

## Qwen3 chat-template formatting

`src/prompts/gsm8k.py` builds the instruction and question, then passes them as one `user` message through Qwen3's chat template. The primary default is `enable_thinking=False`; pass `enable_thinking=True` only for a validation ablation. The template appends the assistant generation prefix. The function returns visible special-token text; the model consumes token IDs.

A rendered Qwen3 input has this shape (the tokenizer supplies the actual control tokens):

```text
<|im_start|>user
Solve the following math problem.
Give exactly one final numerical answer in the format \boxed{number}.
Do not write anything before or after the boxed answer.

Problem:
[question text]
<|im_end|>
<|im_start|>assistant
```

The preview command uses non-thinking mode by default. The thinking setting is recorded in each evaluation summary so baseline and trained runs can be matched. For a validation-only thinking-mode ablation, pass `--thinking-mode thinking` to the evaluation command.

Print the actual Qwen3-rendered prompt (downloads tokenizer files on first run):

```bash
python -m src.prompts.preview
```

## Baseline evaluation

`src/evaluation/evaluate_baseline.py` evaluates the original model by sampling eight answers per question. Pass@1 is correctness of the first sample; Pass@8 is whether any of the eight is correct. Add `--adapter-path` to load a PEFT/LoRA adapter on top of the base model. A small smoke run should write to a separate output folder:

```bash
python -m src.evaluation.evaluate_baseline \
  --data data/validation.jsonl --limit 3 --output-dir results/smoke
```

After a GRPO smoke run, confirm that the adapter loads and generates on three validation examples:

```bash
python -m src.evaluation.evaluate_baseline \
  --model Qwen/Qwen3-0.6B \
  --adapter-path /kaggle/working/grpo-smoke \
  --data data/validation.jsonl --limit 3 --max-new-tokens 256 \
  --output-dir /kaggle/working/grpo-smoke-validation
```

The summary records both the base model identifier and adapter path. This three-example run only checks adapter loading and inference; it is not a trained-model benchmark.

The full baseline command (run in Colab/Kaggle with a GPU) uses the primary non-thinking mode by default:

```bash
python -m src.evaluation.evaluate_baseline \
  --data data/test.jsonl --skip-first 1 --max-new-tokens 256 \
  --output-dir /content/drive/MyDrive/grpo-results/baseline
```

Before this command in Colab, mount Drive with `from google.colab import drive; drive.mount('/content/drive')`. The script flushes each completed question to `predictions.jsonl`; if a runtime disconnects, rerun the same command with `--resume` to continue from saved rows. It writes aggregate metrics to `summary.json` at completion. It trims padding after each answer's first end token, so completion lengths reflect generated text rather than batch padding. The evaluation summary records the selected thinking mode. The confidence intervals use the Wilson method, including for small smoke runs. Do not use smoke output as a benchmark result. The first official test question was used for smoke debugging, so the final baseline skips that one record and reports n=1,318.
