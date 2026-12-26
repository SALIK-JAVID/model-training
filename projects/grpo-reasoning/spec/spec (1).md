# Qwen3-0.6B Reasoning Improvement with GRPO

> **Project specification and implementation plan**  
> Status: Planned  
> Model: `Qwen/Qwen3-0.6B`  
> Primary task: Grade-school mathematical reasoning  
> Dataset: GSM8K  
> Training method: Group Relative Policy Optimization (GRPO)  
> Initial generation group size: 8  
> Primary metrics: Pass@1 and Pass@8

---

## 1. Project overview

### 1.1 Goal

Build a reproducible reinforcement-learning pipeline that tests whether a small language model can improve its mathematical problem-solving accuracy through outcome-based reinforcement learning.

We will start with the pretrained **Qwen3-0.6B** model, evaluate it on GSM8K, train it with GRPO using groups of eight sampled answers per question, and evaluate the resulting checkpoint on an untouched test set.

The central research question is:

> Can GRPO improve the mathematical reasoning accuracy of a 0.6-billion-parameter model while keeping the model architecture and parameter count unchanged?

This is a model post-training and evaluation project—not simply a chatbot or an application that calls an existing model.

### 1.2 Expected deliverables

By the end, the repository should contain:

1. Reproducible environment and configuration files.
2. Dataset preparation and validation scripts.
3. Baseline evaluation of the original model.
4. An automated mathematical answer verifier.
5. A GRPO training pipeline using eight generations per prompt.
6. Saved training checkpoints and logs.
7. Post-training evaluation using the same test protocol.
8. Pass@1 and Pass@8 comparisons.
9. A model card documenting the method, limitations and measured results.
10. A small demo/API for trying the trained model.
11. A technical report and resume-ready project description.

### 1.3 What success means

Success is **not** a predetermined accuracy number. Success means completing a sound experiment and reporting its actual results honestly.

A successful project should demonstrate:
- The base model was evaluated before training.
- The trained model was evaluated on the same held-out test questions.
- Evaluation prompts and decoding settings were kept consistent.
- Pass@1 and Pass@8 were calculated correctly.
- Training changes are reproducible from documented configurations.
- The final model and its limitations are publicly documented.

An improvement is desirable, but a negative or inconclusive result is still reportable if the experiment is rigorous.

---

## 2. Model selection

### 2.1 Selected model

Use:

```text
Qwen/Qwen3-0.6B
```

Official model page: https://huggingface.co/Qwen/Qwen3-0.6B

The model card describes Qwen3-0.6B as a 0.6-billion-parameter causal language model. It supports both thinking and non-thinking modes and has a stated context length of 32,768 tokens.

The model is small relative to modern LLMs, making it a sensible candidate for experimentation on a free or low-cost GPU. This does **not** guarantee that every training configuration will fit in a free GPU session. Generation length, number of generations, optimizer state, precision and batch size all affect memory use.

### 2.2 License and attribution

The Hugging Face model card lists the model under the Apache-2.0 license. Before publishing weights or a hosted demo:
- Preserve required model attribution and license notices.
- Check the current model card and license files.
- Document that the project is a fine-tuned derivative of Qwen3-0.6B.
- Do not imply that the base model was created by this project.

### 2.3 Fixed model settings for the first experiment

- Base checkpoint: `Qwen/Qwen3-0.6B`
- Model architecture: unchanged
- Training approach: parameter-efficient fine-tuning (LoRA) initially
- Primary mode: Qwen3 non-thinking mode (`enable_thinking=False`) for concise, scoreable completions.
- Optional ablation: thinking mode on validation only until a protocol is frozen.
- Prompt template: Qwen's official chat template
- Group size (`num_generations`): 8
- Maximum prompt and completion lengths: set conservatively for the available GPU, then record exact values in the run configuration

Use non-thinking mode for both the primary baseline and trained evaluation. Do not change mode between them. Thinking mode may be compared on validation as a separate ablation, never mixed into the primary result.

---

## 3. Task and dataset

### 3.1 Initial task: mathematical reasoning

The first version will focus on arithmetic word problems. This gives us answers that can be checked programmatically, avoiding the need for a second LLM to judge whether a response is correct.

We will use **GSM8K**.

Dataset: https://huggingface.co/datasets/openai/gsm8k  
Dataset paper: https://arxiv.org/abs/2110.14165

GSM8K contains grade-school mathematics word problems with worked solutions. The standard dataset has a training split and a test split.

### 3.2 Dataset split policy

Use the standard GSM8K `main` configuration.

- Training: use only the official `train` split.
- Validation: create a fixed, reproducible validation subset from the official training split (for example, 5–10%, using a fixed seed). Remove these examples from the training subset.
- Final test: use the official `test` split only for final evaluation.
- The first official test question was used in smoke debugging before we formalized the held-out protocol. Exclude that record from final evaluation; report the resulting test count as 1,318.

Never train on the official test split. Do not tune prompts, reward functions or hyperparameters against the test results.

Record:
- Dataset version/revision if available.
- Split sizes.
- Random seed.
- Any removed or malformed examples.
- Dataset preprocessing code.

### 3.3 Expected data fields

The GSM8K examples provide:
- `question`: the problem statement.
- `answer`: worked solution ending with a final answer marker, commonly `####`.

The preprocessing script must extract the final gold answer from the answer field. Keep the original question and answer available for audit/debugging, but do not expose the gold answer to the model prompt.

### 3.4 Prompt format

Use one consistent prompt for baseline and trained evaluation. Example:

```text
Solve the following math problem.
Give exactly one final numerical answer in the format \boxed{number}.
Do not write anything before or after the boxed answer.

Problem:
{question}
```

The gold answer must never be included in the prompt.

Use the tokenizer's official Qwen3 chat template with `enable_thinking=False` for the primary experiment. This is a deliberate adjustment: validation smoke generations with thinking enabled often reached the 1,024-token cap before producing a finished final response, which is too slow and makes scoring unreliable on the available T4. Record this mode in every run. Keep a thinking-enabled validation ablation separate if useful. The same prompt and mode must be used for baseline and trained evaluation.

---

## 4. Reinforcement-learning method: GRPO

### 4.1 Why GRPO?

Group Relative Policy Optimization (GRPO) is an online reinforcement-learning method for language models. For each question, the current policy generates multiple candidate completions. A reward function scores the completions, and the algorithm uses relative rewards within the group to calculate learning advantages.

For this project, the group contains eight completions for each prompt.

### 4.2 Training cycle

For each training question:

1. Send the question to the current Qwen3-0.6B policy.
2. Generate eight independent candidate solutions.
3. Extract the final numerical answer from each completion.
4. Compare each extracted answer with the verified GSM8K answer.
5. Assign a reward to every completion.
6. Calculate group-relative advantages through GRPO.
7. Update the policy using the configured training method.
8. Continue with subsequent prompts and periodically save checkpoints.

**Important:** We do not simply copy correct answers into the model. GRPO scores all eight outputs and uses their relative rewards to update the policy. Incorrect outputs matter too because they provide a comparison signal.

### 4.3 Initial reward function

Start with a simple, auditable binary correctness reward:

```python
def correctness_reward(completion, gold_answer):
    predicted = extract_final_answer(completion)
    if predicted is None:
        return 0.0
    return 1.0 if normalize(predicted) == normalize(gold_answer) else 0.0
```

Requirements:
- Parse the final answer, not an arbitrary number from the reasoning text.
- Handle commas, whitespace, currency symbols if present, and equivalent numeric representations safely.
- Use decimal/rational-aware comparison where appropriate; avoid fragile string-only comparison.
- Return zero for missing, ambiguous or unparsable final answers.
- Add unit tests for the answer extractor and normalizer.
- Never use an LLM judge for the primary correctness reward.

Do not add a large length or style reward. We want mathematical correctness to drive the first experiment.

### 4.4 Optional format reward experiment

After the correctness-only experiment works, run a separate ablation:

- Run A: correctness reward only.
- Run B: correctness reward plus a small reward for a parseable `\boxed{...}` final answer.

Keep the format reward small and report it separately. A model learning to follow an answer format is not necessarily learning better mathematics.

Do not silently change the reward function halfway through a run.

### 4.5 Reward and group diagnostics

Log:
- Mean reward per batch.
- Fraction of completions with correct answers.
- Fraction of prompts where all eight answers are wrong.
- Fraction of prompts where all eight answers are correct.
- Fraction of groups with zero reward variance.
- Missing/unparseable final-answer rate.
- Mean completion length.

Groups in which all candidates receive the same reward provide little or no relative learning signal. Monitor this, rather than assuming that eight generations always produce a useful update.

---

## 5. Metrics and evaluation protocol

Evaluation is a core deliverable. The project must report more than a training loss curve.

### 5.1 Pass@1

**Pass@1** measures the proportion of questions answered correctly by one model attempt.

For a deterministic/greedy evaluation protocol:

```text
Pass@1 = number of questions answered correctly
         ----------------------------------------
                   total questions
```

For sampled evaluation, use one sample per question and report the sampling settings. Do not mix greedy and sampled Pass@1 in one result column.

### 5.2 Pass@8

**Pass@8** measures the proportion of questions for which at least one of eight independent sampled attempts is correct.

```text
Pass@8 = number of questions with >= 1 correct answer
         ---------------------------------------------
                    total questions
```

For each question, generate eight candidates using the same documented sampling configuration. A question counts as correct if any one of its eight candidates has the right final answer.

Pass@8 measures whether the model can produce a correct answer within eight attempts. It does **not** mean the model's first answer is correct.

### 5.3 Report both metrics

The final report must contain at least:

| Model/checkpoint | Pass@1 | Pass@8 |
|---|---:|---:|
| Original Qwen3-0.6B | To measure | To measure |
| GRPO-trained Qwen3-0.6B | To measure | To measure |

Also report:
- Number of test questions.
- Number of generations per question.
- Decoding temperature, top-p and other sampling settings.
- Maximum completion length.
- Prompt/template version.
- Whether Pass@1 is greedy or sampled.
- Exact-match/normalisation rules.
- Evaluation code version and random seed.

### 5.4 Fair comparison

Use the same:
- Test examples.
- Prompt template.
- Thinking-mode setting.
- Answer extraction and normalisation.
- Maximum completion length.
- Decoding parameters for comparable sampled results.

For Pass@8, use eight independent samples for both base and trained models. Use the same sampling configuration. Record the seed where supported.

Keep the final test set untouched until the experiment configuration is frozen.

### 5.5 Additional metrics

Recommended supporting metrics:

| Metric | What it tells us |
|---|---|
| Exact answer accuracy | Fraction of responses with the correct final answer |
| Mean reward | Whether the training reward is increasing |
| Reward variance | Whether groups provide a useful learning signal |
| Invalid-answer rate | How often the final answer cannot be parsed |
| Mean completion tokens | Whether the model is becoming unnecessarily verbose |
| Inference latency | Time taken to generate an answer |
| Peak GPU memory | Training resource requirements |
| Training time | Cost of the experiment |

If possible, report confidence intervals or bootstrap intervals for accuracy. Do not claim a meaningful improvement based only on a tiny evaluation sample.

---

## 6. Baseline evaluation (before training)

This step is mandatory. Do not start GRPO before obtaining baseline results.

### Tasks

1. Load the original `Qwen/Qwen3-0.6B` checkpoint.
2. Load the GSM8K validation and official test data.
3. Implement and test final-answer extraction.
4. Run a small smoke test to confirm the model generates valid completions.
5. Evaluate Pass@1 on the validation split.
6. Evaluate Pass@8 on a manageable validation subset first.
7. Run the final baseline evaluation on the official test split once the protocol is fixed.
8. Save every prediction, extracted answer, gold answer and correctness flag.

Save results in a machine-readable format such as JSONL or CSV.

Example record:

```json
{
  "question_id": "example-001",
  "question": "Example question text",
  "gold_answer": "42",
  "completion": "Model output...",
  "predicted_answer": "42",
  "correct": true
}
```

Do not publish fabricated baseline values. The actual evaluation script must generate the numbers.

---

## 7. Training environment and hardware

### 7.1 Local development machine

The development laptop is a MacBook Air M1 with 8 GB RAM. Use it for:
- Editing code.
- Dataset inspection and small preprocessing tasks.
- Unit tests.
- Documentation.
- Lightweight inference experiments if practical.

Do not plan full GRPO training on this laptop.

### 7.2 Training GPU

First try a free GPU session on:
- Google Colab: https://colab.research.google.com/
- Kaggle Notebooks: https://www.kaggle.com/code

A T4-class GPU may be sufficient for a carefully configured Qwen3-0.6B LoRA/GRPO experiment, but free availability and memory limits vary. Treat this as a feasibility test, not a guarantee.

### 7.3 Memory-saving plan

Start conservatively:
- Use LoRA/PEFT rather than full fine-tuning.
- Use a supported reduced precision such as BF16 or FP16, depending on GPU support.
- Enable gradient checkpointing if supported.
- Keep prompt and completion lengths modest initially.
- Start with a small per-device batch size and gradient accumulation.
- Avoid loading unnecessary evaluation or generation models simultaneously.
- Save checkpoints to persistent storage or the model hub.
- Reduce generation length or batch size if CUDA out-of-memory errors occur.

The group size of eight is a project requirement for the main experiment. If the framework cannot fit eight completions in one configuration, use supported gradient/rollout scheduling or reduce sequence lengths; do not silently report a different group size.

### 7.4 Training framework

Use Hugging Face TRL's `GRPOTrainer` with Transformers and PEFT/LoRA as the initial implementation.

References:
- TRL GRPOTrainer: https://huggingface.co/docs/trl/grpo_trainer
- TRL repository: https://github.com/huggingface/trl
- PEFT: https://huggingface.co/docs/peft/index
- Transformers: https://huggingface.co/docs/transformers/index

Pin compatible library versions in `requirements.txt` or a lock file after the first successful GPU smoke test. GRPO and generation integrations evolve quickly; do not assume arbitrary latest versions are mutually compatible.

Do not add vLLM in the first training run. It is an optional generation optimisation and introduces additional compatibility and GPU-memory considerations.

---

## 8. Implementation phases: start to finish

### Phase 0 — Repository and project setup

Create a GitHub repository, for example:

```text
qwen3-small-reasoning-grpo
```

Suggested initial structure:

```text
qwen3-small-reasoning-grpo/
├── README.md
├── spec.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/
│   ├── baseline.yaml
│   ├── grpo.yaml
│   └── evaluation.yaml
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_environment_check.ipynb
│   ├── 02_dataset_exploration.ipynb
│   └── 03_training_experiment.ipynb
├── src/
│   ├── data/
│   │   └── prepare_gsm8k.py
│   ├── rewards/
│   │   ├── answer_extractor.py
│   │   ├── normalizer.py
│   │   └── correctness.py
│   ├── evaluation/
│   │   ├── evaluate.py
│   │   ├── metrics.py
│   │   └── compare_runs.py
│   ├── training/
│   │   └── train_grpo.py
│   └── inference/
│       └── predict.py
├── tests/
│   ├── test_answer_extractor.py
│   ├── test_normalizer.py
│   └── test_rewards.py
├── results/
│   ├── baseline/
│   ├── trained/
│   └── figures/
├── checkpoints/
│   └── README.md
├── app/
│   └── README.md
└── reports/
    └── experiment_report.md
```

Do not commit large datasets, model weights, API tokens, private credentials or temporary GPU files to Git. Use `.gitignore` and Git LFS/model hosting where appropriate.

### Phase 1 — Environment setup

1. Create a clean Python environment in Colab or Kaggle.
2. Confirm that CUDA is available.
3. Record GPU type and available memory.
4. Install the versions recorded in `requirements.txt`: Transformers 4.x, TRL 0.25.0, PEFT and Accelerate. The TRL version is pinned because GRPO configuration fields change between releases.
5. Load the tokenizer and Qwen3-0.6B.
6. Confirm the Qwen3 chat template works with non-thinking mode for the primary run; optionally compare thinking mode on validation.
7. Generate one short test completion.
8. Save package versions and hardware information.

**Exit criterion:** The model loads and generates a valid answer without an out-of-memory error.

### Phase 2 — Dataset preparation

1. Download GSM8K `main`.
2. Inspect examples and the `####` final-answer marker.
3. Extract gold final answers.
4. Create a reproducible train/validation split from the official training split.
5. Keep the official test split separate.
6. Check for empty, malformed or duplicate records.
7. Save preprocessing metadata and split sizes.

**Exit criterion:** Every retained example has a question and a valid gold answer, and no official test examples enter training.

### Phase 3 — Reward-function implementation

1. Implement final-answer extraction.
2. Implement numeric normalisation.
3. Implement binary correctness reward.
4. Write unit tests for integers, decimals, commas, whitespace, boxed answers, missing answers and malformed outputs.
5. Test the reward against known correct and incorrect completions.
6. Inspect false positives and false negatives manually.

**Exit criterion:** The verifier correctly scores a documented test suite. Ambiguous outputs must not be rewarded as correct.

### Phase 4 — Baseline evaluation

1. Freeze the prompt and decoding configuration.
2. Evaluate the original model on validation data.
3. Run a small Pass@8 smoke test.
4. Evaluate the official test set using the frozen protocol.
5. Save predictions and metrics.
6. Generate a baseline results file and plots.

**Exit criterion:** Baseline Pass@1 and Pass@8 are available, reproducible and backed by saved predictions.

Write each completed question's predictions incrementally to persistent storage. If a hosted notebook disconnects, resume from the saved JSONL predictions and record the run seed and settings.

### Phase 5 — GRPO training smoke test

Before a full run:
1. Run `python -m src.training.train_grpo --data data/train.jsonl --limit 50 --max-steps 2`.
2. The script uses `num_generations=8`, the non-thinking prompt, a 256-token completion limit and LoRA.
3. Verify that completions are generated and scored, rewards are finite, and training updates occur.
4. Confirm that an adapter/checkpoint and `training_summary.json` are saved under the output directory.
5. Run the evaluator with `--adapter-path` on three validation examples to confirm the saved adapter reloads and generates.

The 50-row, two-update run is an integration smoke test only. It does not establish that training improved GSM8K performance. Longer runs save resumable checkpoints every 50 updates by default and keep the latest two. Save artifacts to Kaggle output or mounted Drive because checkpoints are not committed to Git.

The evaluator accepts `--adapter-path` to attach the saved LoRA adapter to the base Qwen3-0.6B model. Use a three-example validation run to check loading before evaluating a larger validation subset. The summary records the base model ID and adapter path.

**Exit criterion:** A short run completes, performs an update and produces a reloadable checkpoint.

### Phase 6 — Main GRPO training

1. Load the base Qwen3-0.6B checkpoint.
2. Apply the documented LoRA configuration.
3. Load only the prepared training split.
4. Configure the correctness reward.
5. Configure eight generations per prompt.
6. Set learning rate, scheduler, maximum steps, batch size, accumulation and sequence lengths in `configs/grpo.yaml`.
7. Log reward and training diagnostics.
8. Save checkpoints at documented intervals.
9. Evaluate on validation data at selected checkpoints.
10. Select the checkpoint using validation performance, not final test performance.

All hyperparameters must be stored in a config file and logged with the run.

**Exit criterion:** A complete training run is saved with its configuration, logs and checkpoint.

### Phase 7 — Post-training evaluation

1. Load the selected trained checkpoint.
2. Use the exact same frozen evaluation protocol as the baseline.
3. Calculate Pass@1.
4. Calculate Pass@8 with eight independent samples per question.
5. Save all predictions and extracted answers.
6. Compare base and trained results.
7. Plot the metric differences and training reward curve.
8. Inspect examples where the model changed from wrong to correct and correct to wrong.
9. Record latency and GPU memory where available.

**Exit criterion:** A complete and reproducible before/after comparison exists.

### Phase 8 — Ablation and robustness experiments

Only after the main run works, consider:

- Correctness-only reward versus correctness-plus-format reward.
- Different LoRA ranks.
- Different learning rates.
- Different maximum completion lengths.
- Different training step budgets.
- Multiple random seeds for the strongest result.

Change one major factor at a time. Record failed runs too, with a short explanation.

Do not keep changing the experiment until the test score looks good. Use validation data for iteration and reserve the test split for final reporting.

### Phase 9 — Model packaging and hosting

The project should have both downloadable model artifacts and a usable demo.

1. Export the trained adapter/checkpoint in a documented format.
2. If using LoRA adapters, document the exact base model required to load them.
3. Test loading the adapter from a clean environment.
4. Publish the model or adapter to Hugging Face Hub if licensing and artifact size permit.
5. Include the model card, base-model attribution, training method, dataset, metrics and limitations.
6. Build a minimal Gradio demo or FastAPI endpoint.
7. Deploy the demo on Hugging Face Spaces or another suitable host.
8. Verify that a user can submit a math question and receive a response.
9. Display a note that generated answers may be incorrect.

Model hosting and application hosting are separate:
- Hugging Face Hub stores the model artifacts.
- Hugging Face Spaces or another compute host runs the application/inference.

A free demo host may have cold starts, limited RAM/CPU and usage restrictions. Verify current hosting limits before selecting the final deployment target.

### Phase 10 — Documentation and release

Complete:
- README with project overview and quick start.
- `spec.md` with the full plan.
- Experiment report with real results.
- Model card.
- Dataset and reward-function explanation.
- Architecture diagram.
- Training and evaluation commands.
- Hardware/software environment details.
- Limitations and future work.
- Screenshots or a short demo recording.
- Release tag and reproducible configuration.

---

## 9. Training configuration

The following is a starting configuration, not a guaranteed optimal configuration. Adjust it only after the GPU smoke test.

Example `configs/grpo.yaml`:

```yaml
model:
  name: Qwen/Qwen3-0.6B
  thinking_enabled: false

dataset:
  name: openai/gsm8k
  config: main
  train_split: train
  validation_fraction: 0.08
  seed: 42

grpo:
  num_generations: 8
  reward: correctness
  max_prompt_length: 512
  max_completion_length: 256

lora:
  enabled: true
  rank: 16
  alpha: 32
  dropout: 0.05

training:
  learning_rate: 1.0e-5
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 8
  gradient_checkpointing: true
  max_steps: 200
  logging_steps: 5
  save_steps: 50
  seed: 42

evaluation:
  thinking_mode: non-thinking
  max_new_tokens: 256
  metrics:
    - pass_at_1
    - pass_at_8
  generations_for_pass_at_8: 8
```

Important:
- `requirements.txt` pins TRL 0.25.0 and constrains Transformers to 4.x, which supports the fields used by the current training script.
- The single-GPU effective batch must be divisible by `num_generations`; batch size 1 times accumulation 8 makes one group of eight candidates.
- Do not treat 200 steps as a promise of convergence or a guaranteed result.
- Record any deviations from this configuration.

---

## 10. Suggested commands and workflow

The exact commands may change with the selected framework version. Keep scripts as the source of truth.

Example workflow:

```bash
# 1. Prepare data
python -m src.data.prepare_gsm8k

# 2. Run reward-function tests
pytest tests/ -q

# 3. Evaluate the original model
python -m src.evaluation.evaluate \
  --model Qwen/Qwen3-0.6B \
  --config configs/baseline.yaml \
  --output results/baseline/

# 4. Run the short GRPO integration smoke test first
python -m src.training.train_grpo \
  --data data/train.jsonl \
  --limit 50 \
  --max-steps 2 \
  --output-dir /kaggle/working/grpo-smoke

# 5. After the smoke run is reviewed, run a longer training experiment
python -m src.training.train_grpo \
  --data data/train.jsonl \
  --limit 6875 \
  --max-steps 200 \
  --save-steps 50 \
  --output-dir /kaggle/working/grpo-run-200

# 6. Evaluate the trained adapter on validation data
python -m src.evaluation.evaluate \
  --model path/to/trained-checkpoint \
  --config configs/evaluation.yaml \
  --output results/trained/

# 7. Compare results
python -m src.evaluation.compare_runs \
  --baseline results/baseline/ \
  --trained results/trained/ \
  --output results/comparison/
```

Implement the scripts and their CLI arguments to match this workflow. Do not leave placeholder commands in the final README once the code exists.

---

## 11. Experiment tracking and result tables

Every run must have a unique run ID and save:
- Base model ID and revision.
- Training configuration.
- Dataset split metadata.
- Library versions.
- GPU model and memory.
- Random seeds.
- Training start/end time.
- Checkpoint path or Hub ID.
- Reward curve.
- Validation metrics.
- Final test metrics.

Final comparison template:

| Metric | Base Qwen3-0.6B | GRPO Qwen3-0.6B | Difference |
|---|---:|---:|---:|
| Pass@1 | TBD | TBD | TBD |
| Pass@8 | TBD | TBD | TBD |
| Mean reward | N/A | TBD | N/A |
| Invalid-answer rate | TBD | TBD | TBD |
| Mean completion tokens | TBD | TBD | TBD |
| Inference latency | TBD | TBD | TBD |

Use percentage-point differences for accuracy, not vague claims such as "accuracy increased by 30%" unless the relative percentage calculation is explicitly shown.

Include the number of examples and, ideally, uncertainty intervals. Do not fill this table with illustrative or target values.

---

## 12. Risks and limitations

### 12.1 Free GPU availability

Free GPU access is not guaranteed. Sessions can expire and resources can be unavailable. Save checkpoints frequently and keep persistent copies of important artifacts.

### 12.2 Small-model limitations

A 0.6B model has limited capacity. It may fail on multi-step arithmetic problems even after training. Do not promise that reinforcement learning will make it outperform larger models.

### 12.3 Reward hacking and formatting

The model may learn to produce a parseable final answer without improving its reasoning. Use a robust verifier, inspect examples and report both correctness and formatting diagnostics.

### 12.4 Pass@8 interpretation

Pass@8 can be much higher than Pass@1 because it allows eight attempts. It measures sampling potential, not first-attempt reliability. Always report both metrics.

### 12.5 Test leakage

Repeatedly selecting prompts or hyperparameters based on test results invalidates the final comparison. Use validation for decisions and keep the test set held out.

### 12.6 Training instability

GRPO can be sensitive to learning rate, generation length, reward scale and group diversity. Monitor KL divergence if available, reward variance, entropy, gradient norms and completion lengths. Stop or investigate runs with unstable metrics or degenerate outputs.

### 12.7 Hardware and runtime

The free GPU may not fit the first configuration. Start with a smoke test, then adjust sequence lengths and memory settings. Report the actual hardware and runtime used.

---

## 13. Resume and portfolio presentation

### 13.1 Project title

**Small Language Model Reasoning Enhancement via Reinforcement Learning (GRPO)**

Alternative short title:

**Qwen3-0.6B: GRPO-Based Mathematical Reasoning**

### 13.2 Resume bullet template

Only fill in the bracketed values after completing the experiments:

> Fine-tuned Qwen3-0.6B using Group Relative Policy Optimization (GRPO) on GSM8K, implementing an automated mathematical correctness reward and eight-sample generation strategy; improved Pass@1 from **[baseline]%** to **[trained]%** and Pass@8 from **[baseline]%** to **[trained]%** on a held-out test set.

A second bullet, if space permits:

> Built a reproducible training and evaluation pipeline with LoRA, automated answer verification, experiment tracking and a hosted inference demo; documented GPU memory, training time and model performance.

Do not claim an improvement until it is measured. If accuracy does not improve, describe the pipeline and report the actual findings rather than inventing a gain.

### 13.3 Portfolio presentation

The project page should show:
- What problem the project addresses.
- Why a 0.6B model was selected.
- A simple GRPO workflow diagram.
- Baseline versus trained Pass@1 and Pass@8 chart.
- Training reward curve.
- GPU and training-cost information.
- Demo link and model repository.
- Limitations and lessons learned.

Prepare to explain:
- What GRPO does and how it differs from supervised fine-tuning.
- Why eight completions are generated.
- How the reward function verifies answers.
- Why Pass@1 and Pass@8 differ.
- How the model is updated.
- What LoRA changes.
- How test leakage was prevented.
- What the results do—and do not—prove.

---

## 14. Definition of done

The project is complete when all required items are checked.

### Research and training
- [ ] Qwen3-0.6B base model loaded successfully.
- [ ] GSM8K data prepared with a held-out test split.
- [ ] Answer extraction and numeric normalisation tested.
- [ ] Baseline Pass@1 and Pass@8 measured in Qwen3 non-thinking mode.
- [ ] GRPO training uses eight generations per prompt.
- [ ] At least one successful training update completed.
- [ ] Main training run and configuration saved.
- [ ] Trained checkpoint can be reloaded.
- [ ] Final Pass@1 and Pass@8 measured on the held-out test set with the exact baseline prompt, mode, and decoding settings.
- [ ] Base-versus-trained comparison generated.
- [ ] Limitations and failed experiments documented.

### Engineering and deployment
- [ ] Repository has a clear structure.
- [ ] Setup and training instructions work.
- [ ] Model or adapter is published with attribution.
- [ ] Inference API or demo is deployed.
- [ ] Demo has been tested from a fresh session.
- [ ] Model card and experiment report are published.

### Resume readiness
- [ ] Resume metrics are backed by saved evaluation results.
- [ ] GitHub repository is presentable.
- [ ] Demo and model links work.
- [ ] Training and evaluation process can be explained in an interview.

---

## 15. Official references

1. Qwen3-0.6B model card: https://huggingface.co/Qwen/Qwen3-0.6B
2. Qwen3 technical report: https://arxiv.org/abs/2505.09388
3. GSM8K dataset: https://huggingface.co/datasets/openai/gsm8k
4. GSM8K paper: https://arxiv.org/abs/2110.14165
5. Hugging Face TRL GRPOTrainer: https://huggingface.co/docs/trl/grpo_trainer
6. Hugging Face PEFT: https://huggingface.co/docs/peft/index
7. Hugging Face Transformers: https://huggingface.co/docs/transformers/index
8. Hugging Face Spaces: https://huggingface.co/docs/hub/spaces

---

## 16. Final project principle

The purpose of this project is not to manufacture an impressive accuracy number. It is to demonstrate that we can:

1. Select and understand a small pretrained language model.
2. Design a verifiable reward function.
3. implement a reinforcement-learning post-training pipeline.
4. Run controlled experiments under limited GPU resources.
5. Evaluate model quality with correct metrics.
6. Reproduce and communicate the results.
7. Package and deploy the resulting model.

**The final claim must be supported by the experiment.** A carefully measured improvement, including an honest account of limitations, is more valuable in a technical interview than an exaggerated benchmark result.
