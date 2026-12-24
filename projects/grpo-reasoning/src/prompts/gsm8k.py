"""Build GSM8K prompts and format them with the Qwen3 chat template."""
from typing import Any

PROMPT_INSTRUCTION = (
    "Solve the following math problem. Think step by step.\n"
    "After reasoning, give exactly one final numerical answer in the format \\boxed{number}.\n"
    "Do not write anything after the boxed answer."
)


def build_gsm8k_prompt(question: str) -> str:
    """Build readable prompt text from a question only."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    return f"{PROMPT_INSTRUCTION}\n\nProblem:\n{question.strip()}"


def format_qwen3_chat_prompt(tokenizer: Any, question: str) -> str:
    """Render the prompt with Qwen3's tokenizer chat template.

    Returns visible special-token spellings so a human can inspect the exact
    string supplied before tokenization. Uses Qwen3 thinking mode as specified
    for this project and leaves the assistant turn open for generation.
    """
    messages = [{"role": "user", "content": build_gsm8k_prompt(question)}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
