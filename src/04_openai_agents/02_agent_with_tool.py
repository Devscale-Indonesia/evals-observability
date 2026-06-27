import os

from agents import Agent, Runner, function_tool
from dotenv import load_dotenv
from langfuse import get_client
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor


load_dotenv()
OpenAIAgentsInstrumentor().instrument()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
langfuse = get_client()

POLICIES = {
    "remote work": "Employees request remote work in writing. Managers review requests based on team coverage, role requirements, and security needs.",
    "observability": "Teams use logs, metrics, and traces to understand production systems.",
}


@function_tool
def get_policy_info(topic: str) -> str:
    """Return a short policy note for a topic."""
    normalized_topic = topic.lower()

    for policy_topic, policy in POLICIES.items():
        if policy_topic in normalized_topic or normalized_topic in policy_topic:
            return policy

    return "No policy found for that topic."


agent = Agent(
    name="Policy Helper",
    instructions="Use the policy tool when answering questions about company policy.",
    model=MODEL,
    tools=[get_policy_info],
)


def main() -> None:
    prompt = "How do employees request remote work?"

    with langfuse.start_as_current_observation(
        name="agent-with-tool",
        input=prompt,
    ):
        result = Runner.run_sync(agent, prompt)
        answer = result.final_output_as(str)
        langfuse.update_current_span(output=answer)

    print(answer)
    langfuse.flush()


if __name__ == "__main__":
    main()
