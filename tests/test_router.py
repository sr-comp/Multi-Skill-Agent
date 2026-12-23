
import pytest

from i4twins.agent.schemas import RouteDecision
from i4twins.agent.router import route_prompt


@pytest.mark.parametrize(
    "skills",
    [
        ["summarizer"],
        ["translator"],
        ["calculator"],
        ["general_chat"],
        ["summarizer", "translator"],
        ["calculator", "translator"],
    ],
)
def test_valid_skill_selection(skills):
    decision = RouteDecision(skills=skills)

    assert decision.skills == skills
    assert len(decision.skills) <= 2


def test_empty_skills_fallback():
    decision = RouteDecision(skills=[])

    assert decision.skills == ["general_chat"]


def test_more_than_two_skills_rejected():
    with pytest.raises(ValueError):
        RouteDecision(
            skills=[
                "summarizer",
                "translator",
                "calculator",
            ]
        )


def test_duplicate_skills_rejected():
    with pytest.raises(ValueError):
        RouteDecision(
            skills=["translator", "translator"]
        )


def test_general_chat_cannot_be_combined():
    with pytest.raises(ValueError):
        RouteDecision(
            skills=["general_chat", "translator"]
        )


def test_persian_prompt_routing(monkeypatch):
    expected = RouteDecision(
        skills=["summarizer"]
    )

    monkeypatch.setattr(
        "i4twins.agent.router.router_llm.invoke",
        lambda messages: expected
    )

    result = route_prompt(
        "این متن را خلاصه کن: هوش مصنوعی در صنعت کاربرد دارد."
    )

    assert result.skills == ["summarizer"]


def test_english_prompt_routing(monkeypatch):
    expected = RouteDecision(
        skills=["translator"]
    )

    monkeypatch.setattr(
        "i4twins.agent.router.router_llm.invoke",
        lambda messages: expected
    )

    result = route_prompt(
        "Translate this text into Persian: Hello"
    )

    assert result.skills == ["translator"]
