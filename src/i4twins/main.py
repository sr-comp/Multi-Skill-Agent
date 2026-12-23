from i4twins.agent.graph import agent

while True:

    prompt = input("\nYou: ")

    if prompt.lower() in ["exit", "quit"]:
        break

    result = agent.invoke({
        "prompt": prompt,
        "skills": [],
        "results": [],
        "final_response": ""
    })

    print("\nAgent:", result["final_response"])