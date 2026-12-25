import pytest

from src.prompts.gsm8k import (
    DIRECT_PROMPT_INSTRUCTION,
    THINKING_PROMPT_INSTRUCTION,
    build_gsm8k_prompt,
    format_qwen3_chat_prompt,
)


def test_prompt_defaults_to_direct_final_answer_format():
    question = "How many clips did Natalia sell altogether?"
    prompt = build_gsm8k_prompt(question)
    assert prompt == f"{DIRECT_PROMPT_INSTRUCTION}\n\nProblem:\n{question}"
    assert "Think step by step" not in prompt
    assert "gold_answer" not in prompt
    assert "####" not in prompt


def test_thinking_prompt_is_available_as_validation_ablation():
    prompt = build_gsm8k_prompt("What is 2 + 2?", enable_thinking=True)
    assert prompt.startswith(THINKING_PROMPT_INSTRUCTION)


@pytest.mark.parametrize("question", ["", "   ", None])
def test_prompt_rejects_empty_or_invalid_question(question):
    with pytest.raises(ValueError, match="non-empty"):
        build_gsm8k_prompt(question)


class FakeQwenTokenizer:
    def __init__(self):
        self.arguments = None

    def apply_chat_template(self, messages, **kwargs):
        self.arguments = (messages, kwargs)
        return "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n"


def test_qwen_formatter_defaults_to_non_thinking_mode():
    tokenizer = FakeQwenTokenizer()
    rendered = format_qwen3_chat_prompt(tokenizer, "What is 2 + 2?")
    messages, kwargs = tokenizer.arguments
    assert messages[0]["role"] == "user"
    assert "What is 2 + 2?" in messages[0]["content"]
    assert kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    assert rendered.endswith("<|im_start|>assistant\n")


def test_qwen_formatter_can_enable_thinking_for_ablation():
    tokenizer = FakeQwenTokenizer()
    format_qwen3_chat_prompt(tokenizer, "What is 2 + 2?", enable_thinking=True)
    messages, kwargs = tokenizer.arguments
    assert "Think step by step" in messages[0]["content"]
    assert kwargs["enable_thinking"] is True
