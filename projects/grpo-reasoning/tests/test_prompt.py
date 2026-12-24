import pytest

from src.prompts.gsm8k import (
    PROMPT_INSTRUCTION,
    build_gsm8k_prompt,
    format_qwen3_chat_prompt,
)


def test_prompt_uses_fixed_instruction_and_question_only():
    question = "How many clips did Natalia sell altogether?"
    prompt = build_gsm8k_prompt(question)
    assert prompt == f"{PROMPT_INSTRUCTION}\n\nProblem:\n{question}"
    assert "gold_answer" not in prompt
    assert "####" not in prompt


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


def test_qwen_formatter_uses_chat_template_thinking_and_generation_prefix():
    tokenizer = FakeQwenTokenizer()
    rendered = format_qwen3_chat_prompt(tokenizer, "What is 2 + 2?")
    messages, kwargs = tokenizer.arguments
    assert messages[0]["role"] == "user"
    assert "What is 2 + 2?" in messages[0]["content"]
    assert "####" not in messages[0]["content"]
    assert kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": True,
    }
    assert rendered.startswith("<|im_start|>user")
    assert rendered.endswith("<|im_start|>assistant\n")
