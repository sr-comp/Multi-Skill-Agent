
import pytest

import i4twins.agent.graph as graph_module
from i4twins.agent.schemas import RouteDecision

def run_agent(prompt):
    return graph_module.agent.invoke({
        "prompt": prompt,
        "skills": [],
        "results": [],
        "final_response": ""
    })


def test_summarizer_execution(monkeypatch):

    monkeypatch.setattr(
        graph_module,
        "route_prompt",
        lambda prompt: RouteDecision(
            skills=["summarizer"]
        )
    )

    monkeypatch.setattr(
        graph_module,
        "summarize",
        lambda prompt: "This is a summary."
    )

    result = run_agent("Summarize this text")

    assert result["skills"] == ["summarizer"]

    assert result["results"][0]["output"] == (
        "This is a summary."
    )

    assert result["final_response"]


def test_translator_execution(monkeypatch):

    monkeypatch.setattr(
        graph_module,
        "route_prompt",
        lambda prompt: RouteDecision(
            skills=["translator"]
        )
    )

    monkeypatch.setattr(
        graph_module,
        "translate",
        lambda prompt: "سلام"
    )

    result = run_agent("Translate Hello to Persian")

    assert result["skills"] == ["translator"]

    assert result["results"][0]["output"] == "سلام"


def test_calculator_execution(monkeypatch):

    monkeypatch.setattr(
        graph_module,
        "route_prompt",
        lambda prompt: RouteDecision(
            skills=["calculator"]
        )
    )

    monkeypatch.setattr(
        graph_module,
        "calculate",
        lambda prompt: "25 * 12 = 300"
    )

    result = run_agent("Calculate 25 * 12")

    assert result["skills"] == ["calculator"]

    assert "300" in result["final_response"]


def test_general_chat_execution(monkeypatch):

    monkeypatch.setattr(
        graph_module,
        "route_prompt",
        lambda prompt: RouteDecision(
            skills=["general_chat"]
        )
    )

    monkeypatch.setattr(
        graph_module,
        "general_chat",
        lambda prompt: "Hello! How can I help you?"
    )

    result = run_agent("Hello!")

    assert result["skills"] == ["general_chat"]

    assert "Hello!" in result["final_response"]


def test_two_skills_parallel_execution(monkeypatch):

    monkeypatch.setattr(
        graph_module,
        "route_prompt",
        lambda prompt: RouteDecision(
            skills=["summarizer", "translator"]
        )
    )

    monkeypatch.setattr(
        graph_module,
        "summarize",
        lambda prompt: "Short summary"
    )

    monkeypatch.setattr(
        graph_module,
        "translate",
        lambda prompt: "خلاصه کوتاه"
    )

    result = run_agent(
        "Summarize this text and translate it into Persian"
    )

    assert len(result["results"]) == 2

    outputs = {
        item["skill"]: item["output"]
        for item in result["results"]
    }

    assert outputs["summarizer"] == "Short summary"

    assert outputs["translator"] == "خلاصه کوتاه"


def test_original_prompt_is_preserved(monkeypatch):

    original_prompt = "این متن را خلاصه کن"

    monkeypatch.setattr(
        graph_module,
        "route_prompt",
        lambda prompt: RouteDecision(
            skills=["summarizer"]
        )
    )

    captured = {}

    def fake_summarize(prompt):
        captured["prompt"] = prompt
        return "خلاصه"

    monkeypatch.setattr(
        graph_module,
        "summarize",
        fake_summarize
    )

    run_agent(original_prompt)

    assert captured["prompt"] == original_prompt
