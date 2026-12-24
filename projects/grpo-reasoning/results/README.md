# Results

Record measured results here; do not enter estimates or target values.

- `baseline.json`: original, untrained Qwen3-0.6B results.
- `trained.json`: selected GRPO checkpoint results.

Use the same official test examples, prompt, and decoding settings for both. Each JSON file should record the model identifier and revision/checkpoint, test example count, Pass@1, Pass@8, answer validity, and average completion length. Keep unavailable values as `null` until measured. Pass@8 means at least one correct response among eight independent samples; report it separately from single-sample Pass@1.
