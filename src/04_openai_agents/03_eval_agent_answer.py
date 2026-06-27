import os
from typing import Literal, cast

from agents import Agent, Runner, function_tool
from dotenv import load_dotenv
from langfuse import get_client
from openai import OpenAI
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor
from pydantic import BaseModel, Field


load_dotenv()
OpenAIAgentsInstrumentor().instrument()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = OpenAI()
langfuse = get_client()

POLICIES = {
    "remote work": "Employees request remote work in writing. Managers review requests based on team coverage, role requirements, and security needs.",
}


class AnswerJudgeResult(BaseModel):
    score: float = Field(ge=0, le=1)
    verdict: Literal["GOOD", "NEEDS_REVIEW"]
    comment: str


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
    instructions="Use the policy tool and answer in one short paragraph.",
    model=MODEL,
    tools=[get_policy_info],
)


def judge_answer(question: str, answer: str) -> AnswerJudgeResult:
    completion = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Judge whether the answer correctly and completely answers the question.\n"
                    f"Question: {question}\n"
                    f"Answer: {answer}"
                ),
            },
        ],
        response_format=AnswerJudgeResult,
    )

    return cast(AnswerJudgeResult, completion.choices[0].message.parsed)


def main() -> None:
    prompt = "How do employees request remote work?"

    with langfuse.start_as_current_observation(
        name="eval-agent-answer",
        input=prompt,
    ):
        result = Runner.run_sync(agent, prompt)
        answer = result.final_output_as(str)
        judge_result = judge_answer(prompt, answer)
        langfuse.update_current_span(
            output={"answer": answer, "judge": judge_result.model_dump()}
        )

        langfuse.score_current_trace(
            name="agent_answer_quality",
            value=judge_result.score,
            data_type="NUMERIC",
            comment=judge_result.comment,
        )
        langfuse.score_current_trace(
            name="agent_answer_verdict",
            value=judge_result.verdict,
            data_type="CATEGORICAL",
            comment=judge_result.comment,
        )

    print(answer)
    print(judge_result.model_dump_json(indent=2))
    langfuse.flush()


if __name__ == "__main__":
    main()
