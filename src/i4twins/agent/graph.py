from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from i4twins.agent.state import AgentState
from i4twins.agent.router import route_prompt
from i4twins.agent.skills import (
    summarize,
    translate,
    calculate,
    general_chat
)


# 1. Router Node
def router_node(state: AgentState):
    decision = route_prompt(state["prompt"])

    return {
        "skills": decision.skills
    }


# 2. Skill execution node
def skill_node(state: dict):

    skill = state["skill"]
    prompt = state["prompt"]

    if skill == "summarizer":
        result = summarize(prompt)

    elif skill == "translator":
        result = translate(prompt)

    elif skill == "calculator":
        result = calculate(prompt)

    elif skill == "general_chat":
        result = general_chat(prompt)

    else:
        raise ValueError(f"Unknown skill: {skill}")

    return {
        "results": [{
            "skill": skill,
            "output": result
        }]
    }


# 3. Final response node
def final_node(state: AgentState):

    results = state["results"]

    response = "\n\n".join(
        f"{item['skill']}:\n{item['output']}"
        for item in results
    )

    return {
        "final_response": response
    }


# 4. Conditional routing
def dispatch_skills(state: AgentState):

    return [
        Send(
            "skill_executor",
            {
                "skill": skill,
                "prompt": state["prompt"]
            }
        )
        for skill in state["skills"]
    ]


# 5. Build graph
builder = StateGraph(AgentState)

builder.add_node("router", router_node)
builder.add_node("skill_executor", skill_node)
builder.add_node("final", final_node)

builder.add_edge(START, "router")

builder.add_conditional_edges(
    "router",
    dispatch_skills,
    ["skill_executor"]
)

builder.add_edge("skill_executor", "final")
builder.add_edge("final", END)

agent = builder.compile()