import os
from importlib import import_module
from typing import cast

from dotenv import load_dotenv
from langfuse import get_client
from openai import OpenAI
from pydantic import BaseModel


load_dotenv()
import_module("langfuse.openai")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = OpenAI()
langfuse = get_client()


class ObservabilityDefinition(BaseModel):
    concept: str
    definition: str
    signals: list[str]


def main() -> None:
    prompt = "Define observability and list the three main signal types."

    with langfuse.start_as_current_observation(
        name="structured-basic-completion",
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
            response_format=ObservabilityDefinition,
        )

        result = cast(ObservabilityDefinition, completion.choices[0].message.parsed)
        langfuse.update_current_span(output=result.model_dump())

    print(result.model_dump_json(indent=2))
    langfuse.flush()


if __name__ == "__main__":
    main()
