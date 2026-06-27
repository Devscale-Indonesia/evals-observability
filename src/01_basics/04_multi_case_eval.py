import os
from importlib import import_module
from typing import TypedDict

from dotenv import load_dotenv
from langfuse import get_client
from openai import OpenAI


load_dotenv()
import_module("langfuse.openai")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = OpenAI()
langfuse = get_client()


class EvalCase(TypedDict):
    name: str
    prompt: str
    expected_terms: list[str]


CASES: list[EvalCase] = [
    {
        "name": "logs",
        "prompt": "In one sentence, what are logs?",
        "expected_terms": ["event", "record"],
    },
    {
        "name": "metrics",
        "prompt": "In one sentence, what are metrics?",
        "expected_terms": ["number", "measure"],
    },
    {
        "name": "traces",
        "prompt": "In one sentence, what are traces?",
        "expected_terms": ["request", "path"],
    },
]


def run_case(case: EvalCase) -> None:
    with langfuse.start_as_current_observation(
        name=f"multi-case-eval-{case['name']}",
        input=case["prompt"],
    ):
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": case["prompt"],
                },
            ],
        )

        answer = completion.choices[0].message.content or ""
        lower_answer = answer.lower()
        expected_terms = case["expected_terms"]
        matches = sum(term in lower_answer for term in expected_terms)
        score = matches / len(expected_terms)
        langfuse.update_current_span(output=answer)

        langfuse.score_current_trace(
            name=f"{case['name']}_term_match",
            value=score,
            data_type="NUMERIC",
            comment=f"Expected terms: {', '.join(expected_terms)}. Model answer: {answer}",
        )

    print(f"{case['name']}: {answer}")


def main() -> None:
    for case in CASES:
        run_case(case)

    langfuse.flush()


if __name__ == "__main__":
    main()
