from typing import TypedDict, Annotated
import operator


class AgentState(TypedDict):
    prompt: str
    skills: list[str]
    results: Annotated[list[dict], operator.add]
    final_response: str