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
    prompt = "Explain tracing, metrics, and logs in exactly one short paragraph."

    with langfuse.start_as_current_observation(
        name="categorical-score-case",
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
        lower_answer = answer.lower()
        has_core_terms = all(
            term in lower_answer for term in ["tracing", "metrics", "logs"]
        )
        quality = "GOOD" if has_core_terms else "NEEDS_REVIEW"
        langfuse.update_current_span(output=answer)

        langfuse.score_current_trace(
            name="covers_core_terms",
            value=quality,
            data_type="CATEGORICAL",
            comment=f"Checked for tracing, metrics, and logs. Model answer: {answer}",
        )

    print(answer)
    langfuse.flush()


if __name__ == "__main__":
    main()
