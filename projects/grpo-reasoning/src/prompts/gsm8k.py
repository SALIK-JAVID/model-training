"""Build GSM8K prompts and format them with the Qwen3 chat template."""
from typing import Any

THINKING_PROMPT_INSTRUCTION = (
    "Solve the following math problem. Think step by step.\n"
    "After reasoning, give exactly one final numerical answer in the format \\boxed{number}.\n"
    "Do not write anything after the boxed answer."
)

DIRECT_PROMPT_INSTRUCTION = (
    "Solve the following math problem.\n"
    "Give exactly one final numerical answer in the format \\boxed{number}.\n"
    "Do not write anything before or after the boxed answer."
)


def build_gsm8k_prompt(question: str, *, enable_thinking: bool = False) -> str:
    """Build prompt text; default to concise Qwen3 non-thinking mode."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    instruction = THINKING_PROMPT_INSTRUCTION if enable_thinking else DIRECT_PROMPT_INSTRUCTION
    return f"{instruction}\n\nProblem:\n{question.strip()}"


def format_qwen3_chat_prompt(
    tokenizer: Any, question: str, *, enable_thinking: bool = False
) -> str:
    """Render a question with Qwen3's chat template and selected mode."""
    messages = [{
        "role": "user",
        "content": build_gsm8k_prompt(question, enable_thinking=enable_thinking),
    }]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
