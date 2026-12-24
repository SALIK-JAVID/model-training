"""Extract a final numeric answer from common GSM8K response formats."""
from __future__ import annotations

import re

_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}", re.IGNORECASE)
_ANSWER_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:\s*/\s*[-+]?\d[\d,]*)?")


def extract_final_answer(text: str) -> str | None:
    """Prefer an explicit boxed/tagged answer; otherwise use the last number."""
    if not isinstance(text, str) or not text.strip():
        return None
    boxed = _BOXED.findall(text)
    tagged = _ANSWER_TAG.findall(text)
    candidates = boxed or tagged
    if candidates:
        matches = _NUMBER.findall(candidates[-1])
        return matches[-1].replace(" ", "") if len(matches) == 1 else None
    matches = _NUMBER.findall(text)
    return matches[-1].replace(" ", "") if matches else None
