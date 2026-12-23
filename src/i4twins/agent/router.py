import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from i4twins.agent.schemas import RouteDecision


# Load environment variables
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY is not set in .env")

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    max_retries=2,
)

router_llm = llm.with_structured_output(RouteDecision)


def route_prompt(prompt: str) -> RouteDecision:

    messages = [
        (
            "system",
            """
            You are a skill routing system.

            Select exactly the relevant skills from:

            1. summarizer:
               Summarize user-provided text.

            2. translator:
               Translate text between languages.

            3. calculator:
               Perform mathematical calculations.

            4. general_chat:
               Handle greetings, small talk and general questions.

            Rules:
            - Select at most TWO skills.
            - A request may require two skills.
            - Use general_chat for ambiguous or unrelated requests.
            - Never select general_chat with another skill.
            - Understand both Persian and English.
            - Return only the required structured output.
            """
        ),
        ("human", prompt)
    ]

    return router_llm.invoke(messages)