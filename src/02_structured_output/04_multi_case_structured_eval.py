import os
from importlib import import_module
from typing import TypedDict, cast

from dotenv import load_dotenv
from langfuse import get_client
from openai import OpenAI
from pydantic import BaseModel


load_dotenv()
import_module("langfuse.openai")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = OpenAI()
langfuse = get_client()


class EvalCase(TypedDict):
    name: str
    prompt: str
    expected_terms: list[str]


class StructuredAnswer(BaseModel):
    topic: str
    definition: str
    key_terms: list[str]


CASES: list[EvalCase] = [
    {
        "name": "logs",
        "prompt": "Define logs for observability.",
        "expected_terms": ["event", "record"],
    },
    {
        "name": "metrics",
        "prompt": "Define metrics for observability.",
        "expected_terms": ["measure", "number"],
    },
    {
        "name": "traces",
        "prompt": "Define traces for observability.",
        "expected_terms": ["request", "path"],
    },
]


def run_case(case: EvalCase) -> None:
    with langfuse.start_as_current_observation(
        name=f"structured-multi-case-{case['name']}",
        input=case["prompt"],
    ):
        completion = client.chat.completions.parse(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": case["prompt"],
                },
            ],
            response_format=StructuredAnswer,
        )

        result = cast(StructuredAnswer, completion.choices[0].message.parsed)
        output = result.model_dump()
        lower_output = " ".join(
            [result.topic, result.definition, " ".join(result.key_terms)]
        ).lower()
        matches = sum(term in lower_output for term in case["expected_terms"])
        score = matches / len(case["expected_terms"])
        langfuse.update_current_span(output=output)

        langfuse.score_current_trace(
            name=f"structured_{case['name']}_term_match",
            value=score,
            data_type="NUMERIC",
            comment=f"Expected terms: {', '.join(case['expected_terms'])}",
        )

    print(result.model_dump_json(indent=2))


def main() -> None:
    for case in CASES:
        run_case(case)

    langfuse.flush()


if __name__ == "__main__":
    main()
