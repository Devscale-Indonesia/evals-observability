import os

from agents import Agent, Runner, function_tool
from dotenv import load_dotenv
from langfuse import get_client
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor


load_dotenv()
OpenAIAgentsInstrumentor().instrument()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
langfuse = get_client()

tool_calls: list[str] = []

POLICIES = {
    "remote work": "Employees request remote work in writing. Managers review requests based on team coverage, role requirements, and security needs.",
    "expenses": "Employees submit expenses with receipts within 30 days.",
}


@function_tool
def get_policy_info(topic: str) -> str:
    """Return a short policy note for a topic."""
    tool_calls.append(topic)
    normalized_topic = topic.lower()

    for policy_topic, policy in POLICIES.items():
        if policy_topic in normalized_topic or normalized_topic in policy_topic:
            return policy

    return "No policy found for that topic."


agent = Agent(
    name="Policy Helper",
    instructions="Use the policy tool before answering company policy questions.",
    model=MODEL,
    tools=[get_policy_info],
)


def main() -> None:
    prompt = "How do employees request remote work?"
    tool_calls.clear()

    with langfuse.start_as_current_observation(
        name="eval-agent-tool-use",
        input=prompt,
    ):
        result = Runner.run_sync(agent, prompt)
        answer = result.final_output_as(str)
        used_policy_tool = bool(tool_calls)
        used_right_topic = any("remote work" in topic.lower() for topic in tool_calls)
        langfuse.update_current_span(
            output={
                "answer": answer,
                "tool_calls": tool_calls,
                "used_policy_tool": used_policy_tool,
                "used_right_topic": used_right_topic,
            }
        )

        langfuse.score_current_trace(
            name="used_policy_tool",
            value=1.0 if used_policy_tool else 0.0,
            data_type="BOOLEAN",
            comment=f"Tool calls: {tool_calls}",
        )
        langfuse.score_current_trace(
            name="used_right_policy_topic",
            value=1.0 if used_right_topic else 0.0,
            data_type="BOOLEAN",
            comment=f"Tool calls: {tool_calls}",
        )

    print(answer)
    print(f"tool_calls: {tool_calls}")
    langfuse.flush()


if __name__ == "__main__":
    main()
