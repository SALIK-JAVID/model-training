# Small Model Reasoning with GRPO

Active project: study whether GRPO can improve Qwen3-0.6B mathematical reasoning on GSM8K. The detailed plan is in [spec (1).md](spec/spec%20(1).md); [spec.md](spec/spec.md) is the earlier Qwen3-1.7B plan. We have not selected a final protocol between these two specifications yet.

## Current files

- `src/data/prepare_gsm8k.py`: downloads GSM8K and writes local train, validation, and test JSONL files. It extracts the answer following `####` from each worked solution. The official test split is kept separate.
- `src/rewards/`: initial code for extracting a numeric answer, normalizing it, and scoring exact numeric correctness.
- `tests/test_rewards.py`: sample tests for that reward code.
- `spec/`: both supplied project specifications.

No dataset has been downloaded, no model has been trained, and no results have been measured. The test suite has not yet been run in this environment.

## Dependencies and commands

Install the project dependencies from this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then prepare data or run the reward tests:

```bash
python -m src.data.prepare_gsm8k
pytest -q
```

Generated data and checkpoints should stay out of Git. See `.gitignore`.
