import os
from importlib import import_module
from typing import Literal, cast

from dotenv import load_dotenv
from langfuse import get_client
from openai import OpenAI
from pydantic import BaseModel


load_dotenv()
import_module("langfuse.openai")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = OpenAI()
langfuse = get_client()


class ExplanationReview(BaseModel):
    quality: Literal["GOOD", "NEEDS_REVIEW"]
    missing_terms: list[str]
    comment: str


def main() -> None:
    answer = (
        "Metrics show system health as numbers, and traces show a request path "
        "through services."
    )
    prompt = (
        "Review this observability explanation. It should mention logs, metrics, "
        f"and traces. Explanation: {answer}"
    )

    with langfuse.start_as_current_observation(
        name="structured-categorical-score",
        input={"answer": answer},
    ):
        completion = client.chat.completions.parse(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            response_format=ExplanationReview,
        )

        result = cast(ExplanationReview, completion.choices[0].message.parsed)
        langfuse.update_current_span(output=result.model_dump())

        langfuse.score_current_trace(
            name="structured_explanation_quality",
            value=result.quality,
            data_type="CATEGORICAL",
            comment=result.comment,
        )

    print(result.model_dump_json(indent=2))
    langfuse.flush()


if __name__ == "__main__":
    main()
