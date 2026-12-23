# Multi-Skill-Agent
This project features a multi-skilled intelligent agent built using LangGraph and the Gemini model. Its overall structure is well-suited for educational purposes and prototyping, incorporating key concepts such as routing, skill modularization, parallel execution, and state management.
1. Overall Project Structure
The structure of the main modules is as follows:
```markdown
Multi-Skill-Agent/
│
├── src/
│   └── i4twins/
│       ├── __init__.py
│       ├── main.py
│       │
│       └── agent/
│           ├── __init__.py
│           ├── graph.py
│           ├── router.py
│           ├── schemas.py
│           ├── skills.py
│           └── state.py
│
├── tests/
│   ├── test_agent.py
│   ├── test_calculator.py
│   └── test_router.py
│
├── .gitignore
├── .python-version
├── LICENSE
├── README.md
├── pyproject.toml
└── uv.lock
```
Role of each module:
|module	| Responsibility|
|------|-----|
|main.py	|Receives user input and executes the Agent|
|graph.py	|Builds the LangGraph graph and manages the execution flow|
|router.py	|Identifies the required skill using Gemini|
|schemas.py	|Defines the structure and validates Router decisions|
|skills.py	|Implements the four skills|
|state.py	|Defines the shared graph state|
|test_agent.py	|Tests skill execution and the graph|
|test_calculator.py	|Tests the calculator|
|test_router.py	|Tests skill selection|
2. Overall Architecture of the Project

This project uses the Multi-Skill Agent pattern.
The user enters a prompt. First, the Router analyzes it and determines which skill or skills should be executed.

Four skills are defined:
1. summarizer: Summarization
2. translator: Translation
3. calculator: Mathematical calculations
4. general_chat: General conversation

## Building the Gemini model
The Gemini 3.5 Flash-Lite model has been used in this project. Gemini 3.5 Flash-Lite is a fast, lightweight, and cost-efficient AI model developed by Google. It is designed for high-volume tasks such as text classification, information extraction, translation, document analysis, and lightweight AI agents. It supports multimodal inputs, including text, images, audio, and video, and offers a large context window of up to 1 million tokens. Its speed and efficiency make it a suitable choice for applications that require low latency and structured outputs, such as intelligent routing in multi-skill AI agents.

```markdown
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
```
**Example:**

![](https://github.com/sr-comp/Multi-Skill-Agent/blob/main/Multi-Skill-Agent.png)
**Note: Artificial intelligence was used to create this project.**
   
