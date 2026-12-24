# Project Spec: Teaching a Small Language Model to Reason with Reinforcement Learning (GRPO)

Owner: Salik Javid | Status: NOT STARTED | Target: 8-10 working days

## 1. One-line pitch
Train a small open model (Qwen3-1.7B) with GRPO (reinforcement learning with verifiable rewards) on grade-school math, and measure, with a clean baseline and held-out test set, how much its reasoning accuracy improves.

## 2. Why this project (resume relevance)
- Shows hands-on **PyTorch / Hugging Face / fine-tuning / reinforcement learning**, which the PayPal AI/ML internship and similar roles ask for.
- Includes a real **evaluation** component (metrics, baseline, ablations), which is the biggest gap on the resume today.
- Produces **real numbers** (before vs after) that can go into an XYZ resume bullet.
- Cheap: runs on a free Colab or Kaggle T4 GPU.

## 3. Goal and non-goals
**Goal:** a reproducible repo + trained adapter + results table showing before/after accuracy on GSM8K.

**Non-goals:** beating state-of-the-art, training a model from scratch, multi-GPU work, or building a chatbot UI.

## 4. Key decisions
| Item | Decision | Fallback |
|---|---|---|
| Base model | Qwen3-1.7B (instruct-capable) | Qwen3-0.6B, or Qwen2.5-1.5B-Instruct |
| Method | GRPO via Hugging Face TRL (`GRPOTrainer`) | Unsloth's GRPO notebook if memory is tight |
| Adapter | LoRA / QLoRA (4-bit), r=16 | Lower r or smaller model |
| Hardware | Free Colab T4 or Kaggle T4 | Smaller model / shorter completions |
| Task | GSM8K math word problems (`openai/gsm8k`) | MATH-lite subset later |
| Reward | Rule-based and automatic (no judge model) | n/a |

> Do not use a Mac laptop for training. Use Colab or Kaggle. Check their current GPU quotas and session limits before starting.

## 5. Data and splits (no leakage)
- **Train:** a random subset (start with 2,000) of the GSM8K **train** split. Fix the seed (`42`).
- **Final test:** the GSM8K **test** split. Use all 1,319 if time allows, otherwise a fixed random 300 (seed 42), and use the **same** set for every experiment.
- Never train on test questions. Never tune the prompt on the test set. If you need a dev set, split 200 questions off the train split.
- Gold answer = the number after `####` in the GSM8K solution.

## 6. Prompt and answer format
Use ONE fixed prompt for baseline and trained model (the baseline must not be handicapped by a worse prompt).

```
Solve the problem. Think step by step inside <reasoning></reasoning>,
then give only the final number inside <answer></answer>.
```

- **Strict extraction:** requires the `<answer>` tag.
- **Flexible extraction:** takes the last number anywhere in the output.
- Report BOTH. Much of an early jump is the model learning the format, and the strict vs flexible gap shows that honestly.
- Qwen3 can emit long `<think>` blocks by default. Disable thinking mode (or cap completion length) so runs stay short and comparable.

## 7. Reward design
| Reward | Value | Rule |
|---|---|---|
| Correctness | 1.0 | Extracted answer equals the gold number (numeric compare) |
| Format | 0.2 | Output contains exactly one `<reasoning>...</reasoning>` and one `<answer>...</answer>` in order |
| (optional) Length guard | -0.1 | Completion hits the max length without an answer |

Rules: rewards must be computed by code (no LLM judge), must be unit-tested on 10 hand-made examples, and must be hard to game (check what a model that outputs only `<answer>0</answer>` scores).

## 8. GRPO setup (starting values, tune from here)
Check the current TRL docs for exact argument names before running.

- `num_generations` (group size): **8** (the 8 answers per question)
- `temperature`: 0.8 to 1.0 (needs diversity, or all 8 answers look the same and nothing is learned)
- `max_prompt_length`: 256, `max_completion_length`: 256 to 384
- `learning_rate`: ~5e-6 to 2e-5 for LoRA (start low)
- `beta` (KL penalty): 0.0 to 0.04
- Batch: keep the effective batch size divisible by `num_generations`
- Steps: 200 first (a smoke test), then 500+ if the reward curve is still rising
- Save a checkpoint every 50 steps to Google Drive or Hugging Face (Colab sessions can die)

How GRPO works (for interviews): for each question the model samples 8 answers. Each answer gets a reward. Each answer's advantage is its reward relative to the group's mean (and spread). Above-average answers are made more likely, below-average ones less likely. There is no separate critic or value model.

## 9. Experiments
| ID | Run | Question it answers |
|---|---|---|
| E0 | Baseline, no training | Where do we start? (strict + flexible) |
| E1 | GRPO, correctness reward only | Does RL alone help? |
| E2 | GRPO, correctness + format reward | Does the format reward help or just game strict scoring? |
| E3 | Qwen3-0.6B vs 1.7B (best config) | Does model size change the gain? |
| E4 (optional) | Group size 4 vs 8 | Does a bigger group help? |

## 10. Metrics to report
- Accuracy, strict and flexible, on the fixed test set (with a 95% interval: about 1.96 x sqrt(p(1-p)/n))
- Format-compliance rate (share of outputs with a valid `<answer>`)
- Average completion length
- Training reward curve (mean reward vs step)
- 3-5 example outputs where the model improved, and 3-5 where it still fails

## 11. Honesty rules (so it holds up in interviews)
1. Same prompt, same test set, same decoding settings for baseline and trained model.
2. Report both strict and flexible accuracy, plus the format-compliance rate.
3. Run the key experiment with at least 2 seeds if time allows, and report both.
4. Include failures, limitations and anything that did not work in the README.
5. Never write a number in the resume that is not in `results/`.

## 12. Repo structure
```
grpo-small-reasoner/
  README.md              # pitch, results table, plots, how to reproduce
  spec.md                # this file
  requirements.txt
  src/
    data_prep.py         # builds train/test jsonl with fixed seed
    rewards.py           # correctness + format rewards (unit-tested)
    evaluate.py          # strict + flexible accuracy, format rate, length
    train_grpo.py        # TRL GRPOTrainer + LoRA config
  tests/test_rewards.py
  notebooks/colab_run.ipynb
  results/
    baseline.json  e1.json  e2.json  e3.json
    reward_curve.png  results_table.md
  adapters/              # or link to the Hugging Face repo
```

## 13. Step-by-step plan

### Phase 0: Setup (half a day)
1. Create the GitHub repo `grpo-small-reasoner` and add this `spec.md`.
2. Open a Colab (or Kaggle) notebook with a T4 GPU. Install the libraries (check current TRL / Unsloth / datasets docs).
3. Make a Hugging Face account and a write token. Optional: a Weights & Biases account for curves.
- **Done when:** the notebook can load Qwen3-1.7B and generate one answer.

### Phase 1: Data + rewards (1 day)
4. Write `data_prep.py`: load GSM8K, fixed-seed subsets, save jsonl.
5. Write `rewards.py` (correctness, format) and `tests/test_rewards.py` with 10 hand-made cases, including a cheating case.
- **Done when:** the tests pass.

### Phase 2: Baseline (half a day)
6. Write `evaluate.py` and run **E0** on the test set with the fixed prompt. Save `results/baseline.json`.
- **Done when:** you have strict accuracy, flexible accuracy and format rate for the untrained model. Commit it before training anything.

### Phase 3: First training run (1 day)
7. Write `train_grpo.py`. Smoke test with 20 steps on 50 questions.
8. Run **E1** for 200 steps. Watch the reward curve.
- **Done when:** mean reward is rising and no OOM. If loss/reward is flat at 0, see section 14.

### Phase 4: Experiments (2-3 days)
9. Run **E2** (add the format reward), then **E3** (0.6B vs 1.7B). Evaluate each on the same test set. Save JSON + plots.
10. Optional: **E4** and a second seed for the best config.
- **Done when:** `results_table.md` has every run, with intervals.

### Phase 5: Analysis (1 day)
11. Compare runs. Write down what the format reward changed, how much of the gain is format vs real accuracy (strict vs flexible), and what still fails (collect examples).

### Phase 6: Package and publish (1-2 days)
12. Push the adapter (and merged model if small) to Hugging Face with a model card: base model, data, method, results, limitations.
13. Write the README: pitch, results table, reward-curve plot, reproduce steps (one Colab link).
14. Optional: a small Hugging Face Space demo, or a short LinkedIn post with the results plot.
- **Done when:** a stranger could reproduce your result from the README.

### Phase 7: Resume (same day as Phase 6)
15. Send me the final numbers and links. I will update every resume PDF.

## 14. Common problems and fixes
| Problem | Likely cause | Fix |
|---|---|---|
| Out of memory | Completions too long or model too big | Shorter `max_completion_length`, 4-bit, smaller model |
| Loss / reward flat at ~0 | Answers in a group are all identical or all wrong | Raise temperature, check the reward function on real outputs, try an easier subset first |
| Model rambles or emits long `<think>` blocks | Thinking mode on | Disable thinking or cap completion length |
| Strict accuracy jumps but flexible barely moves | Model learned the format, not reasoning | Report honestly; this is a finding, not a failure |
| Reward goes up but accuracy does not | Reward hacking | Inspect samples; tighten format rule |
| Colab disconnects | Session limit | Save checkpoints every 50 steps to Drive or Hugging Face |

## 15. Deliverables checklist
- [ ] GitHub repo with README, code, tests and results
- [ ] Baseline and 3+ run results as JSON, plus a results table
- [ ] Reward-curve plot
- [ ] Hugging Face model or adapter page with a model card
- [ ] Optional demo Space and/or short write-up post
- [ ] Final numbers sent to Claude for the resume update

## 16. Resume plan
**Where it goes:** a new entry at the top of Projects (blue title, with the GitHub link), and the skills `Reinforcement Learning (GRPO)`, `PyTorch`, `Hugging Face (TRL, PEFT)` and `Model Evaluation`.

**Bullet template (fill with real numbers only):**
> **Small-Model Reasoning with RL (GRPO)** | GitHub link
> - Raised Qwen3-1.7B accuracy on GSM8K from [A]% to [B]% (n=[N] test questions, strict scoring), measured against a fixed-prompt baseline, by training with GRPO and rule-based correctness and format rewards on a free T4 GPU.
> - Separated format gains from reasoning gains by reporting strict vs flexible accuracy ([A2]% to [B2]% flexible), and ran ablations on reward design and model size ([0.6B result]).

**Summary line to add:** "trained a small model with reinforcement learning (GRPO)".

**Interview questions to prepare answers for:**
1. How does GRPO differ from PPO? (no critic; advantage computed relative to the group)
2. Why 8 generations per question? What happens at 2 or 32?
3. How did you design the reward? Did you see reward hacking?
4. How much of your gain was just format learning?
5. How did you avoid test leakage?
6. What would you try next? (bigger dataset, harder tasks, process rewards)

## 17. Progress tracker (update as you go)
| Phase | Status | Date done | Notes |
|---|---|---|---|
| 0 Setup | [ ] | | |
| 1 Data + rewards | [ ] | | |
| 2 Baseline | [ ] | | |
| 3 First training run | [ ] | | |
| 4 Experiments | [ ] | | |
| 5 Analysis | [ ] | | |
| 6 Package + publish | [ ] | | |
| 7 Resume update | [ ] | | |

**If you lose your place:** open this file, find the first unchecked phase, and message Claude: "I'm at Phase X, here's what I have."
