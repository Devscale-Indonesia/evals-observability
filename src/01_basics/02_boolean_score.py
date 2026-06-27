import os
from importlib import import_module

from dotenv import load_dotenv
from langfuse import get_client
from openai import OpenAI

load_dotenv()
import_module("langfuse.openai")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = OpenAI()
langfuse = get_client()


def main() -> None:
    prompt = "Answer with only yes or no: Is observability useful for debugging production systems?"

    with langfuse.start_as_current_observation(
        name="boolean-score-case",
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

        answer = completion.choices[0].message.content or ""
        passed = answer.strip().lower().startswith("yes")
        langfuse.update_current_span(output=answer)

        langfuse.score_current_trace(
            name="answers_yes",
            value=1.0 if passed else 0.0,
            data_type="BOOLEAN",
            comment=f"Model answer: {answer}",
        )

    print(answer)
    langfuse.flush()


if __name__ == "__main__":
    main()
