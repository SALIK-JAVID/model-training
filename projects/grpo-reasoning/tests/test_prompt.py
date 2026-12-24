import pytest

from src.prompts.gsm8k import PROMPT_INSTRUCTION, build_gsm8k_prompt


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
