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


class YesNoAnswer(BaseModel):
    answer: Literal["yes", "no"]
    reason: str


def main() -> None:
    prompt = "Is observability useful for debugging production systems? Answer yes or no."

    with langfuse.start_as_current_observation(
        name="structured-boolean-score",
        input=prompt,
    ):
        completion = client.chat.completions.parse(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            response_format=YesNoAnswer,
        )

        result = cast(YesNoAnswer, completion.choices[0].message.parsed)
        passed = result.answer == "yes"
        langfuse.update_current_span(output=result.model_dump())

        langfuse.score_current_trace(
            name="structured_answers_yes",
            value=1.0 if passed else 0.0,
            data_type="BOOLEAN",
            comment=result.reason,
        )

    print(result.model_dump_json(indent=2))
    langfuse.flush()


if __name__ == "__main__":
    main()
