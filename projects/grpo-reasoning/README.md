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

- GSM8K was downloaded and preprocessed locally: 6,875 train, 598 validation, and 1,319 official test examples (seed 42, validation fraction 8%). Generated dataset files are ignored by Git.
- Initial reward extraction/normalization code and preprocessing checks are in `src/`.
- Thinking-mode validation smoke runs showed very long completions (7 of 8 reached the 1,024-token cap on one validation example). The current plan is to use Qwen3 non-thinking mode for the primary experiment and keep thinking mode as a validation ablation; we still need to confirm concise mode on validation before freezing the baseline protocol.
- The prompt and evaluation code now default to non-thinking mode and record the selected mode; a non-thinking validation smoke run is still pending.
- The local prompt/reward unit suite passed 13 tests; the latest incremental-resume evaluator change has not been tested yet.
- A one-answer smoke test confirmed model loading and generation. No benchmark metrics have been recorded.
- No baseline evaluation or GRPO training has been run yet, so there are no measured before/after performance results.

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

`src/evaluation/evaluate_baseline.py` evaluates the original model by sampling eight answers per question. Pass@1 is correctness of the first sample; Pass@8 is whether any of the eight is correct. A small smoke run should write to a separate output folder:

```bash
python -m src.evaluation.evaluate_baseline \
  --data data/validation.jsonl --limit 3 --output-dir results/smoke
```

The full baseline command (run in Colab/Kaggle with a GPU) uses the primary non-thinking mode by default:

```bash
python -m src.evaluation.evaluate_baseline \
  --data data/test.jsonl --skip-first 1 --max-new-tokens 256 \
  --output-dir /content/drive/MyDrive/grpo-results/baseline
```

Before this command in Colab, mount Drive with `from google.colab import drive; drive.mount('/content/drive')`. The script flushes each completed question to `predictions.jsonl`; if a runtime disconnects, rerun the same command with `--resume` to continue from saved rows. It writes aggregate metrics to `summary.json` at completion. It trims padding after each answer's first end token, so completion lengths reflect generated text rather than batch padding. The evaluation summary records the selected thinking mode. The confidence intervals use the Wilson method, including for small smoke runs. Do not use smoke output as a benchmark result. The first official test question was used for smoke debugging, so the final baseline skips that one record and reports n=1,318.
