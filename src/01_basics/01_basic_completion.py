import os
from importlib import import_module

from dotenv import load_dotenv
from langfuse import get_client
from openai import OpenAI

load_dotenv()
import_module("langfuse.openai")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = OpenAI(base_url="http://localhost:20128/v1")
langfuse = get_client()


def main() -> None:
    prompt = "Write a one-sentence explanation of observability for a beginner."

    with langfuse.start_as_current_observation(
        name="basic-completion",
        input=prompt,
    ):
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )

        answer = completion.choices[0].message.content
        langfuse.update_current_span(output=answer)

    print(answer)
    langfuse.flush()


if __name__ == "__main__":
    main()
