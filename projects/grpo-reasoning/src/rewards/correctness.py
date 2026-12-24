"""Deterministic GSM8K answer reward."""
from .answer_extractor import extract_final_answer
from .normalizer import normalize_number


def correctness_reward(completion: str, gold_answer: str) -> float:
    predicted = normalize_number(extract_final_answer(completion) or "")
    gold = normalize_number(gold_answer)
    return float(predicted is not None and gold is not None and predicted == gold)
