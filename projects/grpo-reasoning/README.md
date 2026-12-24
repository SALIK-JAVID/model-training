# Small Model Reasoning with GRPO

Active project: study whether GRPO can improve **Qwen3-0.6B** mathematical reasoning on GSM8K. The detailed Qwen3-0.6B plan is in [spec (1).md](spec/spec%20(1).md). [spec.md](spec/spec.md) is an earlier Qwen3-1.7B plan and is retained as source material; this project follows the 0.6B choice.

## What is a training prompt?

A training prompt is the input shown to the model for one problem. It is made from a fixed instruction plus the question. For Natalia's GSM8K example, it would be:

```text
Solve the following math problem. Think step by step.
After reasoning, give exactly one final numerical answer in the format \boxed{number}.
Do not write anything after the boxed answer.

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

The flow diagram uses Natalia's `72` example for illustration. The same process is repeated for training questions. Baseline and trained evaluations must use the same prompt and decoding settings.

## Current status

- GSM8K was downloaded and preprocessed locally: 6,875 train, 598 validation, and 1,319 official test examples (seed 42, validation fraction 8%). Generated dataset files are ignored by Git.
- Initial reward extraction/normalization code and preprocessing checks are in `src/`.
- The test suite passed 8 tests before the current prompt wording edit; rerun tests to verify this update.
- The one-answer smoke test on Colab produced the correct result (`72`), though Qwen generated extra explanation despite the format instruction.
- No baseline evaluation or GRPO training has been run yet, so there are no measured before/after performance results.

## Where model results are recorded

Use `results/baseline.json` for the original, untrained Qwen3-0.6B evaluation and `results/trained.json` for the trained checkpoint evaluation. Both files use the same fields and test-set protocol. Record actual **Pass@1 and Pass@8**, valid-answer rate, completion length, model identifier/revision, and decoding settings. Keep unknown values as `null`; never fill in target or guessed scores. See [results/README.md](results/README.md).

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

`src/prompts/gsm8k.py` has two steps: `build_gsm8k_prompt(question)` creates the readable instruction and question, then `format_qwen3_chat_prompt(tokenizer, question)` passes that text as one `user` message through the Qwen3 tokenizer's official chat template. It asks the template to keep thinking mode enabled and append the assistant generation prefix. The function returns the visible special-token text for inspection; the model later consumes token IDs.

A rendered Qwen3 input has this shape (the tokenizer supplies the actual control tokens):

```text
<|im_start|>user
Solve the following math problem carefully.
Reason step by step and put your final numerical answer in
\\boxed{...}.

Problem:
[question text]
<|im_end|>
<|im_start|>assistant
```

The actual prompt preview was rendered with the Qwen3-0.6B tokenizer. `enable_thinking=True` is passed to the template, but this tokenizer's visible prompt ends at the assistant prefix; it does not print a literal `<think>` token. The model can begin its response from that prefix.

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

The full baseline command (run in Colab/Kaggle with a GPU) is:

```bash
python -m src.evaluation.evaluate_baseline \
  --data data/test.jsonl --skip-first 1 --output-dir results/baseline
```

The script writes one JSONL record per question to `predictions.jsonl` and aggregate metrics to `summary.json`. It trims padding after each answer's first end token, so completion lengths reflect generated text rather than batch padding. The confidence intervals use the Wilson method, including for small smoke runs. Do not use smoke output as a benchmark result. The first official test question was used for smoke debugging, so the final baseline skips that one record and reports n=1,318.
