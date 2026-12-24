"""Prompt text used for GSM8K questions with Qwen3-0.6B."""

PROMPT_INSTRUCTION = (
    "Solve the following math problem carefully.\n"
    "Reason step by step and put your final numerical answer in\n"
    "\\boxed{...}."
)


def build_gsm8k_prompt(question: str) -> str:
    """Build the plain-text prompt; the caller supplies only the question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    return f"{PROMPT_INSTRUCTION}\n\nProblem:\n{question.strip()}"
