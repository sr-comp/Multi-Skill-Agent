
import pytest

from i4twins.agent.skills import calculate, extract_expression


def test_basic_addition():
    assert calculate("Calculate 10 + 20") == "10 + 20 = 30"


def test_multiplication():
    assert calculate("Calculate 25 * 12") == "25 * 12 = 300"


def test_division():
    assert calculate("Calculate 100 / 4") == "100 / 4 = 25.0"


def test_power():
    assert calculate("Calculate 2 ^ 3") == "2 ^ 3 = 8"


def test_persian_numbers():
    result = calculate("۱۲۵ * ۸")

    assert result == "125 * 8 = 1000"


def test_extract_expression():
    result = extract_expression(
        "What is 15 + 25?"
    )

    assert result == "15 + 25"


def test_invalid_expression():
    with pytest.raises(ValueError):
        calculate("Hello, how are you?")


def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        calculate("10 / 0")


def test_no_llm_required():
    # Calculator must work independently of the LLM.
    result = calculate("50 * 2")

    assert result == "50 * 2 = 100"
