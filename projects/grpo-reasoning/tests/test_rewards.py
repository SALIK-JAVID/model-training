from src.rewards.answer_extractor import extract_final_answer
from src.rewards.correctness import correctness_reward
from src.rewards.normalizer import normalize_number
from src.data.prepare_gsm8k import gold_from_solution, prepare_rows


def test_extractor_and_normalizer_cases():
    cases = [
        ("Answer: 1,234", "1,234"),
        (r"Thus \boxed{42}", "42"),
        ("<answer> 3.50 </answer>", "3.50"),
        ("work 10 then 12", "12"),
        ("<answer>7/2</answer>", "7/2"),
        ("no number here", None),
        ("<answer>many</answer>", None),
        ("$0", "0"),
        ("-2.5", "-2.5"),
        ("<answer>0</answer>", "0"),  # cheating-style output earns only when gold is zero
    ]
    for text, expected in cases:
        assert extract_final_answer(text) == expected
    assert normalize_number("3.50") == normalize_number("7/2")
    assert correctness_reward("<answer>0</answer>", "1") == 0.0
    assert correctness_reward("<answer>0</answer>", "0") == 1.0


def test_gsm8k_gold_extraction_and_record_validation():
    sample = {
        "question": "How many clips altogether?",
        "answer": "She sold 48/2 = 24 in May. Then 48+24=72.\n#### 72",
    }
    assert gold_from_solution(sample["answer"]) == "72"
    prepared = prepare_rows([sample])
    assert prepared[0]["gold_answer"] == "72"
    assert prepared[0]["question"] == sample["question"]


def test_gsm8k_validation_rejects_missing_answer_and_duplicates():
    import pytest

    with pytest.raises(ValueError, match="Could not find"):
        prepare_rows([{"question": "A question", "answer": "No final marker"}])
    duplicate = {"question": "Same question", "answer": "Work\n#### 1"}
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_rows([duplicate, duplicate])


def test_extractor_uses_last_boxed_answer_after_qwen_thinking_output():
    completion = (
        "<think>Check arithmetic: 48 + 24 = 72. "
        r"\boxed{72}"
        "</think>Here is the final result: "
        r"\boxed{72}"
    )
    assert extract_final_answer(completion) == "72"
    assert correctness_reward(completion, "72") == 1.0


def test_extractor_does_not_score_boxed_answer_inside_truncated_thinking():
    completion = "<think>\nThe answer is \\boxed{400}.\n</think>To determine"
    assert extract_final_answer(completion) is None
    assert correctness_reward(completion, "400") == 0.0


def test_extractor_rejects_completion_truncated_before_thinking_closes():
    completion = "<think>\nThe answer is \\boxed{400}."
    assert extract_final_answer(completion) is None
