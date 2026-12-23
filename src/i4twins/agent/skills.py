import re
from simpleeval import simple_eval

from i4twins.agent.router import llm


def summarize(prompt: str) -> str:
    return llm.invoke([
        (
            "system",
            "Summarize the user's input text. "
            "Preserve its original language."
        ),
        ("human", prompt)
    ]).content


def translate(prompt: str) -> str:
    return llm.invoke([
        (
            "system",
            "Translate the user's requested text accurately. "
            "Follow the requested target language. "
            "If no target language is specified, ask for clarification."
        ),
        ("human", prompt)
    ]).content


def extract_expression(prompt: str) -> str:
    normalized = prompt.translate(
        str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    )

    matches = re.findall(
        r"(?<![\w.])-?\d+(?:\.\d+)?"
        r"(?:\s*[\+\-*/%^]\s*-?\d+(?:\.\d+)?)*",
        normalized
    )

    if not matches:
        raise ValueError("No mathematical expression found.")

    return max(matches, key=len)


def calculate(prompt: str) -> str:
    expression = extract_expression(prompt)

    # Actual computational tool call
    result = simple_eval(
        expression.replace("^", "**")
    )

    return f"{expression} = {result}"


def general_chat(prompt: str) -> str:
    return llm.invoke([
        (
            "system",
            "You are a helpful conversational assistant. "
            "Respond in the user's language, including Persian."
        ),
        ("human", prompt)
    ]).content