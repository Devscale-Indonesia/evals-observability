import os

from agents import Agent, Runner
from dotenv import load_dotenv
from langfuse import get_client
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor

load_dotenv()
OpenAIAgentsInstrumentor().instrument()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
langfuse = get_client()

agent = Agent(
    name="Observability Tutor",
    instructions="Explain observability concepts in simple language.",
    model=MODEL,
)


def main() -> None:
    prompt = "Explain what traces are in one sentence."

    with langfuse.start_as_current_observation(
        name="basic-agent",
        input=prompt,
    ):
        result = Runner.run_sync(agent, prompt)
        answer = result.final_output_as(str)
        langfuse.update_current_span(output=answer)

    print(answer)
    langfuse.flush()


if __name__ == "__main__":
    main()
