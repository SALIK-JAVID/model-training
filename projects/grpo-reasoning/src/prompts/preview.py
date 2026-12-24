"""Print the exact readable Qwen3 chat-template prompt for an example."""
import argparse

from .gsm8k import format_qwen3_chat_prompt

MODEL_ID = "Qwen/Qwen3-0.6B"
DEFAULT_QUESTION = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half "
    "as many clips in May. How many clips did Natalia sell altogether in April and May?"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    args = parser.parse_args()
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install dependencies first: pip install -r requirements.txt") from exc

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    print(format_qwen3_chat_prompt(tokenizer, args.question))


if __name__ == "__main__":
    main()
