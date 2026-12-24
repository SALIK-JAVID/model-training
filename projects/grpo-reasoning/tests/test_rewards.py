from src.rewards.answer_extractor import extract_final_answer
from src.rewards.correctness import correctness_reward
from src.rewards.normalizer import normalize_number


def test_extractor_and_normalizer_cases():
    cases = [
        ("Answer: 1,234", "1234"),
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
