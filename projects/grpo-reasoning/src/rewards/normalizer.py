"""Safe numeric normalization for verifier comparisons."""
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re


def normalize_number(value: str) -> Fraction | Decimal | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().replace(",", "").replace("$", "")
    cleaned = re.sub(r"\s+", "", cleaned)
    try:
        if "/" in cleaned:
            return Fraction(cleaned)
        return Decimal(cleaned)
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return None
