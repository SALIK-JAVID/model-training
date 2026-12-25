"""Extract a final numeric answer from common GSM8K response formats."""
from __future__ import annotations

import re

_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}", re.IGNORECASE)
_ANSWER_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:\s*/\s*[-+]?\d[\d,]*)?")


def extract_final_answer(text: str) -> str | None:
    """Extract the answer after Qwen's thinking block when one is present."""
    if not isinstance(text, str) or not text.strip():
        return None
    think_open = re.search(r"<think>", text, re.IGNORECASE)
    think_closings = list(re.finditer(r"</think>", text, re.IGNORECASE))
    if think_open and not think_closings:
        return None  # truncated inside reasoning; do not score a thought as final
    final_text = text[think_closings[-1].end():] if think_closings else text

    boxed = _BOXED.findall(final_text)
    tagged = _ANSWER_TAG.findall(final_text)
    candidates = boxed or tagged
    if candidates:
        matches = _NUMBER.findall(candidates[-1])
        return matches[-1].replace(" ", "") if len(matches) == 1 else None
    matches = _NUMBER.findall(final_text)
    return matches[-1].replace(" ", "") if matches else None
