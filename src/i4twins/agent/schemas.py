from typing import Literal
from pydantic import BaseModel, Field, model_validator

Skill = Literal[
    "summarizer",
    "translator",
    "calculator",
    "general_chat"
]


class RouteDecision(BaseModel):
    skills: list[Skill] = Field(
        description="Detected skills, maximum two"
    )

    @model_validator(mode="after")
    def validate_skills(self):
        if len(self.skills) > 2:
            raise ValueError("Maximum two skills allowed")

        if len(set(self.skills)) != len(self.skills):
            raise ValueError("Duplicate skills are not allowed")

        if "general_chat" in self.skills and len(self.skills) > 1:
            raise ValueError(
                "General chat cannot be combined with other skills"
            )

        if not self.skills:
            self.skills = ["general_chat"]

        return self